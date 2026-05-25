"""
Ablation study: remove each architectural component independently.

Tests:
  1. Full model (baseline)
  2. No CfC deliberation (replace with identity)
  3. No cross-attention (skip cross-attn layer)
  4. No gating (pass entries through without gating)
  5. No prototypical decision (replace with simple linear head)

Each variant is trained for 20K episodes and evaluated on held-out domains.
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoder.binary_encoder import BinaryEncoder
from src.codebook.codebook_builder import CodebookBuilder
from src.retriever.hamming_retriever import HammingRetriever
from src.judgment.engine import (
    JudgmentEngine, InputProjection, GatedLocalProcessing,
    CfCDeliberation, CrossAttentionLayer, PrototypicalDecision,
)
from src.training.episode_builder import EpisodeBuilder, DomainDataset
from src.training.trainer import Trainer, TrainConfig

from train import load_domains, quick_eval, DATA_DIR


class IdentityModule(nn.Module):
    def forward(self, x):
        return x


class NoGating(nn.Module):
    """Skip gating: just concatenate query+entries and project."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, query_embed, entry_embeds):
        B, K, H = entry_embeds.shape
        q_expanded = query_embed.unsqueeze(1).expand(-1, K, -1)
        combined = torch.cat([q_expanded, entry_embeds], dim=-1)
        return self.proj(combined)


class LinearDecision(nn.Module):
    """Replace prototypical decision with simple linear classifier."""
    def __init__(self, hidden_dim: int, max_classes: int = 256):
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, max_classes)
        self.max_classes = max_classes

    def forward(self, query_embed, entry_embeds, entry_class_ids, num_classes):
        logits = self.classifier(query_embed)
        return logits[:, :num_classes]


class AblatedEngine(JudgmentEngine):
    """JudgmentEngine with optional component removal."""

    def __init__(
        self, fp_dim=384, hidden_dim=128, max_classes=256,
        remove_cfc=False, remove_cross_attn=False,
        remove_gating=False, remove_prototypical=False,
    ):
        nn.Module.__init__(self)
        self.fp_dim = fp_dim
        self.hidden_dim = hidden_dim

        self.input_proj = InputProjection(fp_dim, hidden_dim)

        if remove_gating:
            self.gated = NoGating(hidden_dim)
        else:
            self.gated = GatedLocalProcessing(hidden_dim)

        if remove_cfc:
            self.cfc = IdentityModule()
        else:
            self.cfc = CfCDeliberation(hidden_dim)

        if remove_cross_attn:
            self.cross_attn = IdentityModule()
        else:
            self.cross_attn = CrossAttentionLayer(hidden_dim)

        if remove_prototypical:
            self.decision = LinearDecision(hidden_dim, max_classes)
        else:
            self.decision = PrototypicalDecision(hidden_dim, max_classes)

        self._remove_cross_attn = remove_cross_attn

    def forward(self, query_fp, entry_fps, entry_dists, entry_class_ids, num_classes):
        q_embed, e_embeds = self.input_proj(query_fp, entry_fps, entry_dists)
        gated_entries = self.gated(q_embed, e_embeds)

        attn_weights = F.softmax(-entry_dists / 0.3, dim=-1)
        aggregated = (gated_entries * attn_weights.unsqueeze(-1)).sum(dim=1)

        judgment = self.cfc(aggregated)

        if self._remove_cross_attn:
            attended = judgment
        else:
            attended = self.cross_attn(judgment, gated_entries)

        logits = self.decision(attended, gated_entries, entry_class_ids, num_classes)
        return logits


ABLATION_CONFIGS = {
    "full": {},
    "no_cfc": {"remove_cfc": True},
    "no_cross_attn": {"remove_cross_attn": True},
    "no_gating": {"remove_gating": True},
    "no_prototypical": {"remove_prototypical": True},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()

    print("=" * 60)
    print("ABLATION STUDY")
    print("=" * 60)

    encoder = BinaryEncoder()
    codebook_builder = CodebookBuilder(encoder)
    retriever = HammingRetriever(top_k=16)

    train_domains, eval_domains = load_domains(DATA_DIR)
    print(f"  Train: {len(train_domains)} domains, Eval: {len(eval_domains)} domains\n")

    results = {}

    for name, ablation_kwargs in ABLATION_CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"  Variant: {name}")
        print(f"{'='*60}")

        engine = AblatedEngine(
            fp_dim=encoder.dim,
            hidden_dim=args.hidden_dim,
            **ablation_kwargs,
        )
        total_params = sum(p.numel() for p in engine.parameters())
        print(f"  Params: {total_params:,}")

        episode_builder = EpisodeBuilder(
            encoder=encoder,
            codebook_builder=codebook_builder,
            domains=train_domains,
            queries_per_episode=32,
        )

        config = TrainConfig(
            num_episodes=args.episodes,
            lr=3e-4,
            log_interval=5000,
            eval_interval=5000,
            checkpoint_interval=args.episodes + 1,
        )

        def eval_fn(eng, ret):
            return quick_eval(eng, ret, encoder, codebook_builder, eval_domains)

        trainer = Trainer(engine, episode_builder, retriever, config, eval_fn=eval_fn)

        t0 = time.time()
        summary = trainer.train()
        elapsed = time.time() - t0

        final_eval = quick_eval(engine, retriever, encoder, codebook_builder, eval_domains)
        results[name] = {
            "params": total_params,
            "best_avg": trainer.best_eval_avg,
            "best_episode": trainer.best_eval_episode,
            "final_avg": final_eval["_avg"],
            "per_domain": {k: v for k, v in final_eval.items() if k != "_avg"},
            "elapsed": elapsed,
        }

        print(f"\n  >> {name}: best_avg={trainer.best_eval_avg:.3f} final_avg={final_eval['_avg']:.3f}")

    print("\n\n" + "=" * 80)
    print("ABLATION RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Variant':<20s}  {'Params':>8s}  {'Best Avg':>9s}  {'Final Avg':>10s}  {'Time':>8s}")
    print("-" * 65)
    for name, r in results.items():
        print(f"{name:<20s}  {r['params']:>8,}  {r['best_avg']:>9.3f}  {r['final_avg']:>10.3f}  {r['elapsed']:>7.1f}s")


if __name__ == "__main__":
    main()
