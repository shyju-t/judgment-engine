"""
Progressive codebook evaluation: measure accuracy at each information level.

Tests the SAME trained model (best checkpoint) with different codebook modes:
  1. BARE: only class names
  2. DESCRIBED: class names + descriptions + domain context
  3. KEYWORDS: descriptions + keywords (FULL mode but no examples)
  4. FEW_SHOT: descriptions + 3 examples per class
  5. FULL: descriptions + keywords + 5 examples per class

This does NOT retrain -- it loads the best checkpoint and evaluates.
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import torch

from src.encoder.binary_encoder import BinaryEncoder
from src.codebook.codebook_builder import CodebookBuilder, DomainConfig
from src.retriever.hamming_retriever import HammingRetriever
from src.judgment.engine import JudgmentEngine
from src.training.episode_builder import DomainDataset
from train import load_domains, DATA_DIR


def eval_mode(
    engine: JudgmentEngine,
    retriever: HammingRetriever,
    encoder: BinaryEncoder,
    codebook_builder: CodebookBuilder,
    eval_domains: list[DomainDataset],
    mode: str,
    max_per_domain: int = 500,
    num_shots: int = 3,
) -> dict:
    """Evaluate with a specific codebook mode."""
    engine.eval()
    results = {}

    for domain in eval_domains:
        domain.ensure_index()
        present = sorted(set(domain.examples_labels))
        num_classes = len(present)
        label_remap = {orig: new for new, orig in enumerate(present)}

        config = DomainConfig(
            name=domain.name,
            classes={},
            keywords={},
            domain_context="",
        )

        for cid in present:
            name = domain.class_names[cid] if cid < len(domain.class_names) else f"class_{cid}"

            if mode in ("described", "keywords", "few_shot", "full"):
                desc = domain.class_descriptions[cid] if cid < len(domain.class_descriptions) else ""
                config.classes[name] = desc
            else:
                config.classes[name] = ""

            if mode in ("keywords", "full"):
                if cid < len(domain.class_keywords) and domain.class_keywords[cid]:
                    config.keywords[name] = domain.class_keywords[cid]

        if mode in ("described", "keywords", "few_shot", "full"):
            config.domain_context = domain.domain_context

        entries = codebook_builder.from_config(config)

        for entry in entries:
            if entry.class_id >= 0:
                class_name = list(config.classes.keys())[entry.class_id]
                orig_idx = [i for i, cn in enumerate(domain.class_names) if cn == class_name]
                if orig_idx and orig_idx[0] in label_remap:
                    entry.class_id = label_remap[orig_idx[0]]

        # Add examples for few_shot and full modes
        if mode in ("few_shot", "full"):
            shots = 5 if mode == "full" else num_shots
            support_indices = []
            rng = np.random.RandomState(42)
            for cid in present:
                class_examples = domain.get_class_examples(cid)
                k = min(shots, len(class_examples))
                if k > 0:
                    chosen = rng.choice(class_examples, k, replace=False).tolist()
                    support_indices.extend(chosen)

            support_texts = [domain.examples_text[i] for i in support_indices]
            support_labels = [label_remap[domain.examples_labels[i]] for i in support_indices]
            entries = codebook_builder.add_examples(entries, support_texts, support_labels)
        else:
            support_indices = []

        exclude = set(support_indices)

        rng = np.random.RandomState(42)
        available = [i for i in range(len(domain.examples_text))
                     if domain.examples_labels[i] in set(present) and i not in exclude]
        k = min(max_per_domain, len(available))
        indices = rng.choice(available, k, replace=False)

        if domain.fingerprints is not None:
            query_fps = domain.fingerprints[indices]
        else:
            texts = [domain.examples_text[i] for i in indices]
            query_fps = encoder.encode(texts)

        query_labels = np.array([label_remap[domain.examples_labels[i]] for i in indices], dtype=np.int32)

        codebook_arrays = CodebookBuilder.to_arrays(entries)

        retrieved = retriever.retrieve_batch(
            query_fps,
            codebook_arrays["fingerprints"],
            codebook_arrays["class_ids"],
        )

        with torch.no_grad():
            query_fp_t = torch.from_numpy(query_fps.astype(np.float32))
            entry_fps_t = torch.from_numpy(retrieved["fingerprints"].astype(np.float32))
            entry_dists_t = torch.from_numpy(retrieved["distances"])
            entry_class_ids_t = torch.from_numpy(retrieved["class_ids"].astype(np.int64))
            targets_t = torch.from_numpy(query_labels.astype(np.int64))

            logits = engine(query_fp_t, entry_fps_t, entry_dists_t, entry_class_ids_t, num_classes)

        preds = logits.argmax(dim=-1).numpy()
        acc = (preds == query_labels).mean()
        results[domain.name] = float(acc)

    results["_avg"] = float(np.mean([v for k, v in results.items() if k != "_avg"]))
    engine.train()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/judgment_engine_best.pt")
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()

    print("=" * 60)
    print("PROGRESSIVE CODEBOOK EVALUATION")
    print("=" * 60)

    encoder = BinaryEncoder()
    codebook_builder = CodebookBuilder(encoder)
    retriever = HammingRetriever(top_k=16)

    _, eval_domains = load_domains(DATA_DIR)
    print(f"  Eval domains: {[d.name for d in eval_domains]}")

    engine = JudgmentEngine(fp_dim=encoder.dim, hidden_dim=args.hidden_dim)
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        engine.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded checkpoint: {args.checkpoint} (episode {ckpt.get('episode', '?')})")
    else:
        print(f"  WARNING: No checkpoint at {args.checkpoint}, using random weights")

    modes = ["bare", "described", "keywords", "few_shot", "full"]
    all_results = {}

    for mode in modes:
        print(f"\n  Evaluating mode: {mode}...")
        results = eval_mode(engine, retriever, encoder, codebook_builder, eval_domains, mode)
        all_results[mode] = results
        print(f"    avg={results['_avg']:.3f}  {results}")

    # Summary table
    print("\n\n" + "=" * 80)
    print("PROGRESSIVE CODEBOOK RESULTS")
    print("=" * 80)

    domains = [d.name for d in eval_domains]
    header = f"{'Mode':<15s}  {'Avg':>6s}"
    for d in domains:
        header += f"  {d[:15]:>15s}"
    print(header)
    print("-" * len(header))

    for mode in modes:
        r = all_results[mode]
        line = f"{mode:<15s}  {r['_avg']:>6.3f}"
        for d in domains:
            line += f"  {r.get(d, 0):>15.3f}"
        print(line)


if __name__ == "__main__":
    main()
