"""
Training loop with curriculum learning.

Curriculum schedule:
  - Phase 1 (0-25%): Easy episodes (full codebooks)
  - Phase 2 (25-50%): Medium (mixed modes)
  - Phase 3 (50-75%): Hard (bare labels, few domains)
  - Phase 4 (75-100%): Random (uniform mix)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ..judgment.engine import JudgmentEngine
from ..retriever.hamming_retriever import HammingRetriever
from .episode_builder import EpisodeBuilder, Episode
from .losses import CompositeLoss


@dataclass
class TrainConfig:
    num_episodes: int = 10000
    lr: float = 3e-4
    weight_decay: float = 1e-4
    top_k: int = 16
    log_interval: int = 100
    eval_interval: int = 1000
    checkpoint_interval: int = 2000
    checkpoint_dir: str = "models"


class Trainer:
    def __init__(
        self,
        engine: JudgmentEngine,
        episode_builder: EpisodeBuilder,
        retriever: HammingRetriever,
        config: TrainConfig,
        eval_fn=None,
        adapter: nn.Module | None = None,
    ):
        self.engine = engine
        self.episode_builder = episode_builder
        self.retriever = retriever
        self.config = config
        self.eval_fn = eval_fn
        self.adapter = adapter

        params = list(engine.parameters())
        if adapter is not None:
            params += list(adapter.parameters())

        self.optimizer = torch.optim.AdamW(
            params, lr=config.lr, weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.num_episodes, eta_min=1e-6
        )
        self.loss_fn = CompositeLoss()
        self.history: list[dict] = []
        self.best_eval_avg: float = -1.0
        self.best_eval_episode: int = 0

    def train(self) -> dict:
        """Run the full training loop. Returns training summary."""
        self.engine.train()
        t_start = time.time()
        total_episodes = self.config.num_episodes

        for ep in range(total_episodes):
            difficulty = self._curriculum_difficulty(ep, total_episodes)
            episode = self.episode_builder.build_episode(difficulty=difficulty)

            loss, metrics = self._train_step(episode)

            self.optimizer.step()
            self.scheduler.step()

            metrics["episode"] = ep
            metrics["difficulty"] = difficulty
            metrics["lr"] = self.scheduler.get_last_lr()[0]
            metrics["mode"] = episode.codebook_mode.name
            self.history.append(metrics)

            if ep % self.config.log_interval == 0:
                elapsed = time.time() - t_start
                eps_per_sec = (ep + 1) / elapsed if elapsed > 0 else 0
                print(
                    f"[{ep:>6d}/{total_episodes}] "
                    f"loss={metrics['loss_total']:.4f} "
                    f"acc={metrics.get('train_acc', 0):.3f} "
                    f"mode={metrics['mode']:>9s} "
                    f"diff={difficulty:.2f} "
                    f"({eps_per_sec:.1f} ep/s)"
                )

            if self.eval_fn and ep % self.config.eval_interval == 0 and ep > 0:
                eval_metrics = self.eval_fn(self.engine, self.retriever)
                avg = eval_metrics.get("_avg", 0)
                is_best = avg > self.best_eval_avg
                if is_best:
                    self.best_eval_avg = avg
                    self.best_eval_episode = ep
                    self._save_checkpoint(ep, tag="best")
                star = " ** BEST **" if is_best else ""
                print(f"  >> EVAL avg={avg:.3f}{star}  {eval_metrics}")

            if ep % self.config.checkpoint_interval == 0 and ep > 0:
                self._save_checkpoint(ep)

        self._save_checkpoint(total_episodes, final=True)
        elapsed = time.time() - t_start
        summary = {
            "total_episodes": total_episodes,
            "elapsed_seconds": elapsed,
            "episodes_per_second": total_episodes / elapsed,
            "final_loss": self.history[-1]["loss_total"] if self.history else 0,
            "best_eval_avg": self.best_eval_avg,
            "best_eval_episode": self.best_eval_episode,
        }
        print(f"\nTraining complete: {elapsed:.1f}s ({summary['episodes_per_second']:.1f} ep/s)")
        print(f"Best eval avg={self.best_eval_avg:.3f} at episode {self.best_eval_episode}")
        return summary

    def _train_step(self, episode: Episode) -> tuple[torch.Tensor, dict]:
        """Single training step from an episode."""
        self.optimizer.zero_grad()

        retrieved = self.retriever.retrieve_batch(
            episode.query_fps, episode.codebook_fps, episode.codebook_class_ids,
            codebook_entry_types=episode.codebook_entry_types,
        )

        # Use adapter + float embeddings when available, else fall back to int8-as-float
        use_adapter = (
            self.adapter is not None
            and episode.query_float_embs is not None
            and episode.codebook_float_embs is not None
        )

        if use_adapter:
            query_fp_t = torch.from_numpy(episode.query_float_embs.astype(np.float32))
            indices = retrieved["indices"]  # (B, K) int64
            cb_floats = episode.codebook_float_embs.astype(np.float32)
            entry_fps_raw = cb_floats[indices]  # (B, K, dim)
            entry_fps_t = torch.from_numpy(entry_fps_raw)

            query_fp_t = self.adapter(query_fp_t)
            B, K, D = entry_fps_t.shape
            entry_fps_t = self.adapter(entry_fps_t.reshape(B * K, D)).reshape(B, K, D)
        else:
            query_fp_t = torch.from_numpy(episode.query_fps.astype(np.float32))
            entry_fps_t = torch.from_numpy(retrieved["fingerprints"].astype(np.float32))

        entry_dists_t = torch.from_numpy(retrieved["distances"])
        entry_class_ids_t = torch.from_numpy(retrieved["class_ids"].astype(np.int64))
        targets_t = torch.from_numpy(episode.query_labels.astype(np.int64))

        entry_types_t = None
        if "entry_types" in retrieved:
            entry_types_t = torch.from_numpy(retrieved["entry_types"].astype(np.int64))

        logits = self.engine(
            query_fp_t, entry_fps_t, entry_dists_t, entry_class_ids_t, episode.num_classes,
            entry_types=entry_types_t,
        )

        loss, metrics = self.loss_fn(logits, targets_t)
        loss.backward()

        clip_params = list(self.engine.parameters())
        if self.adapter is not None:
            clip_params += list(self.adapter.parameters())
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)

        preds = logits.argmax(dim=-1)
        acc = (preds == targets_t).float().mean().item()
        metrics["train_acc"] = acc

        return loss, metrics

    def _save_checkpoint(self, episode: int, final: bool = False, tag: str | None = None):
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        if tag is None:
            tag = "final" if final else f"ep{episode}"
        path = os.path.join(self.config.checkpoint_dir, f"judgment_engine_{tag}.pt")
        checkpoint = {
            "episode": episode,
            "model_state_dict": self.engine.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        if self.adapter is not None:
            checkpoint["adapter_state_dict"] = self.adapter.state_dict()
        torch.save(checkpoint, path)

        hist_path = os.path.join(self.config.checkpoint_dir, "training_history.json")
        with open(hist_path, "w") as f:
            json.dump(self.history, f)

    @staticmethod
    def _curriculum_difficulty(episode: int, total: int) -> float:
        """Curriculum schedule: easy -> hard -> random."""
        progress = episode / total
        if progress < 0.25:
            return progress * 2  # 0.0 -> 0.5
        elif progress < 0.75:
            return 0.5 + (progress - 0.25)  # 0.5 -> 1.0
        else:
            return 0.5  # random mix
