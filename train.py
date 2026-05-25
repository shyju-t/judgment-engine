"""
Main training script for the Universal Judgment Engine.

Usage:
    python3 train.py [--episodes N] [--lr LR] [--eval-domains D1,D2,...]
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch

from src.encoder.binary_encoder import BinaryEncoder
from src.codebook.codebook_builder import CodebookBuilder
from src.retriever.hamming_retriever import HammingRetriever
from src.judgment.engine import JudgmentEngine, EmbeddingAdapter, MultiHeadAdapter, LFMAdapter
from src.training.episode_builder import EpisodeBuilder, DomainDataset
from src.training.trainer import Trainer, TrainConfig


DATA_DIR = "data/domains"

# Hold out these domains for zero-shot evaluation (never seen during training)
HELD_OUT_DOMAINS = {"financial_sentiment", "news_category", "cola_grammar", "tweet_irony", "trec_question_type", "trec_coarse"}


def load_domains(data_dir: str) -> tuple[list[DomainDataset], list[DomainDataset]]:
    """Load all domain datasets, split into train and held-out eval sets."""
    train_domains = []
    eval_domains = []

    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".pkl"):
            continue
        path = os.path.join(data_dir, fname)
        with open(path, "rb") as f:
            domain = pickle.load(f)

        present = set(domain.examples_labels)
        if len(present) < 2:
            print(f"  SKIP {domain.name}: only {len(present)} class(es)")
            continue

        if domain.name in HELD_OUT_DOMAINS:
            eval_domains.append(domain)
        else:
            train_domains.append(domain)

    return train_domains, eval_domains


def quick_eval(
    engine: JudgmentEngine,
    retriever: HammingRetriever,
    encoder: BinaryEncoder,
    codebook_builder: CodebookBuilder,
    eval_domains: list[DomainDataset],
    max_per_domain: int = 500,
    adapter: EmbeddingAdapter | None = None,
) -> dict:
    """Quick evaluation on held-out domains in zero-shot mode (descriptions only, no examples)."""
    engine.eval()
    if adapter is not None:
        adapter.eval()
    results = {}

    for domain in eval_domains:
        from src.codebook.codebook_builder import DomainConfig
        config = DomainConfig(
            name=domain.name,
            classes={},
            domain_context=domain.domain_context,
        )
        for i, name in enumerate(domain.class_names):
            desc = domain.class_descriptions[i] if i < len(domain.class_descriptions) else name
            config.classes[name] = desc

        entries = codebook_builder.from_config(config)
        codebook_arrays = CodebookBuilder.to_arrays(entries)

        # Build label remap for this domain
        present = sorted(set(domain.examples_labels))
        label_remap = {orig: new for new, orig in enumerate(present)}
        num_classes = len(present)

        # Remap codebook class_ids
        cb_class_ids = codebook_arrays["class_ids"].copy()
        name_to_orig = {}
        for orig_id, name in enumerate(domain.class_names):
            name_to_orig[name] = orig_id
        class_name_list = list(config.classes.keys())
        for j in range(len(cb_class_ids)):
            if cb_class_ids[j] >= 0:
                cname = class_name_list[cb_class_ids[j]] if cb_class_ids[j] < len(class_name_list) else None
                if cname and cname in name_to_orig and name_to_orig[cname] in label_remap:
                    cb_class_ids[j] = label_remap[name_to_orig[cname]]

        # Sample eval queries
        indices = list(range(len(domain.examples_text)))
        np.random.shuffle(indices)
        indices = [i for i in indices if domain.examples_labels[i] in label_remap][:max_per_domain]

        if not indices:
            continue

        query_fps = domain.fingerprints[indices]
        query_labels = np.array([label_remap[domain.examples_labels[i]] for i in indices], dtype=np.int64)

        cb_entry_types = codebook_arrays.get("entry_types", None)
        retrieved = retriever.retrieve_batch(
            query_fps, codebook_arrays["fingerprints"], cb_class_ids,
            codebook_entry_types=cb_entry_types,
        )

        entry_types_t = None
        if "entry_types" in retrieved:
            entry_types_t = torch.from_numpy(retrieved["entry_types"].astype(np.int64))

        # Use adapter + float embeddings when available
        use_adapter = (
            adapter is not None
            and domain.float_embeddings is not None
            and codebook_arrays.get("float_embeddings") is not None
        )

        with torch.no_grad():
            if use_adapter:
                query_fp_t = adapter(torch.from_numpy(
                    domain.float_embeddings[indices].astype(np.float32)
                ))
                cb_floats = codebook_arrays["float_embeddings"].astype(np.float32)
                ret_indices = retrieved["indices"]
                entry_raw = torch.from_numpy(cb_floats[ret_indices])
                B, K, D = entry_raw.shape
                entry_fps_t = adapter(entry_raw.reshape(B * K, D)).reshape(B, K, D)
            else:
                query_fp_t = torch.from_numpy(query_fps.astype(np.float32))
                entry_fps_t = torch.from_numpy(retrieved["fingerprints"].astype(np.float32))

            logits = engine(
                query_fp_t,
                entry_fps_t,
                torch.from_numpy(retrieved["distances"]),
                torch.from_numpy(retrieved["class_ids"].astype(np.int64)),
                num_classes,
                entry_types=entry_types_t,
            )

        preds = logits.argmax(dim=-1).numpy()
        acc = (preds == query_labels).mean()
        results[domain.name] = {"accuracy": float(acc), "samples": len(indices), "classes": num_classes}

    engine.train()
    if adapter is not None:
        adapter.train()
    avg_acc = np.mean([v["accuracy"] for v in results.values()]) if results else 0
    results["_avg"] = float(avg_acc)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train Universal Judgment Engine")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--checkpoint-interval", type=int, default=2000)
    parser.add_argument("--quantization", type=str, default="binary", choices=["binary", "int8"])
    parser.add_argument("--data-dir", type=str, default=None,
                       help="Override data directory (default: data/domains or data/domains_int8)")
    parser.add_argument("--adapter", action="store_true", default=False,
                       help="Enable trainable embedding adapter (requires float embeddings in data)")
    parser.add_argument("--adapter-bottleneck", type=int, default=256,
                       help="Bottleneck dimension for embedding adapter")
    parser.add_argument("--adapter-heads", type=int, default=1,
                       help="Number of adapter heads (1=single adapter, >1=multi-head with routing)")
    parser.add_argument("--adapter-type", type=str, default="mlp", choices=["mlp", "lfm"],
                       help="Adapter architecture: mlp (simple residual) or lfm (gated+CfC)")
    parser.add_argument("--balanced-sampling", action="store_true", default=False,
                       help="Enable task-type-balanced domain sampling")
    parser.add_argument("--model", type=str, default=None,
                       help="Override encoder model name (e.g. paraphrase-MiniLM-L3-v2)")
    parser.add_argument("--eval-top-k", type=int, default=None,
                       help="Top-K for eval retrieval (default: same as --top-k). Set higher to pass all codebook entries.")
    args = parser.parse_args()

    data_dir = args.data_dir
    if data_dir is None:
        data_dir = "data/domains_int8" if args.quantization == "int8" else DATA_DIR

    print("=" * 60)
    print("Universal Judgment Engine -- Training")
    print("=" * 60)

    # Load encoder
    model_name = args.model or "all-MiniLM-L6-v2"
    print(f"\n[1/5] Loading encoder (model={model_name}, quantization={args.quantization})...")
    encoder = BinaryEncoder(model_name=model_name, quantization=args.quantization)
    codebook_builder = CodebookBuilder(encoder)
    retriever = HammingRetriever(top_k=args.top_k)
    eval_top_k = args.eval_top_k or args.top_k
    eval_retriever = HammingRetriever(top_k=eval_top_k) if eval_top_k != args.top_k else retriever
    print(f"  Encoder: {encoder.dim}-dim, {encoder.fingerprint_bits}-bit fingerprints")
    if eval_top_k != args.top_k:
        print(f"  Eval retriever: top_k={eval_top_k} (train: {args.top_k})")

    # Load domains
    print(f"\n[2/5] Loading domains from {data_dir}...")
    train_domains, eval_domains = load_domains(data_dir)
    total_train = sum(len(d.examples_text) for d in train_domains)
    total_eval = sum(len(d.examples_text) for d in eval_domains)
    print(f"  Train: {len(train_domains)} domains, {total_train:,} samples")
    print(f"  Eval (held-out): {len(eval_domains)} domains, {total_eval:,} samples")
    for d in train_domains:
        print(f"    train: {d.name} ({len(d.examples_text)} samples, {d.num_classes} classes)")
    for d in eval_domains:
        print(f"    eval:  {d.name} ({len(d.examples_text)} samples, {d.num_classes} classes)")

    # Build engine + optional adapter
    print(f"\n[3/5] Building judgment engine (hidden_dim={args.hidden_dim})...")
    engine = JudgmentEngine(fp_dim=encoder.dim, hidden_dim=args.hidden_dim)
    counts = engine.count_parameters()
    print(f"  Engine params: {counts['total']:,} ({counts['total']/1e6:.2f}M)")

    adapter = None
    if args.adapter:
        if args.adapter_type == "lfm":
            adapter = LFMAdapter(dim=encoder.dim, bottleneck=args.adapter_bottleneck)
            adapter_params = sum(p.numel() for p in adapter.parameters())
            print(f"  LFM adapter: gated+CfC, bottleneck={args.adapter_bottleneck}, {adapter_params:,} params")
        elif args.adapter_heads > 1:
            adapter = MultiHeadAdapter(
                dim=encoder.dim, num_heads=args.adapter_heads, bottleneck=args.adapter_bottleneck
            )
            adapter_params = sum(p.numel() for p in adapter.parameters())
            print(f"  Multi-head adapter: {args.adapter_heads} heads, bottleneck={args.adapter_bottleneck}, {adapter_params:,} params")
        else:
            adapter = EmbeddingAdapter(dim=encoder.dim, bottleneck=args.adapter_bottleneck)
            adapter_params = sum(p.numel() for p in adapter.parameters())
            print(f"  Single adapter: bottleneck={args.adapter_bottleneck}, {adapter_params:,} params")
        total = counts['total'] + adapter_params
        print(f"  Total trainable params: {total:,} ({total/1e6:.2f}M)")
    else:
        print(f"  Total trainable params: {counts['total']:,} ({counts['total']/1e6:.2f}M)")

    # Build episode builder
    print(f"\n[4/5] Setting up episodic training ({args.episodes} episodes)...")
    episode_builder = EpisodeBuilder(
        encoder=encoder,
        codebook_builder=codebook_builder,
        domains=train_domains,
        queries_per_episode=args.batch_size,
        balanced_sampling=args.balanced_sampling,
    )

    config = TrainConfig(
        num_episodes=args.episodes,
        lr=args.lr,
        top_k=args.top_k,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        checkpoint_interval=args.checkpoint_interval,
    )

    def eval_fn(eng, ret):
        return quick_eval(eng, eval_retriever, encoder, codebook_builder, eval_domains, adapter=adapter)

    trainer = Trainer(engine, episode_builder, retriever, config, eval_fn=eval_fn, adapter=adapter)

    # Train
    print(f"\n[5/5] Training...")
    print(f"  Episodes: {args.episodes}")
    print(f"  LR: {args.lr}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Top-K retrieval: {args.top_k}")
    print()

    summary = trainer.train()

    # Final eval
    print("\n" + "=" * 60)
    print("FINAL EVALUATION (zero-shot on held-out domains)")
    print("=" * 60)
    final_eval = quick_eval(engine, eval_retriever, encoder, codebook_builder, eval_domains, adapter=adapter)
    for domain_name, metrics in sorted(final_eval.items()):
        if domain_name == "_avg":
            continue
        print(f"  {domain_name:30s}  acc={metrics['accuracy']:.3f}  ({metrics['samples']} samples, {metrics['classes']} classes)")
    print(f"\n  {'AVERAGE':30s}  acc={final_eval['_avg']:.3f}")

    print(f"\nTraining time: {summary['elapsed_seconds']:.1f}s ({summary['episodes_per_second']:.1f} ep/s)")
    print(f"Model saved to: {config.checkpoint_dir}/")


if __name__ == "__main__":
    main()
