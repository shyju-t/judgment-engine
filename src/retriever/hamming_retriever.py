"""
Top-K retrieval over quantized codebooks.

Supports:
  - binary: Hamming distance (XOR + popcount)
  - int8:   normalized L1 distance
"""

from __future__ import annotations

import numpy as np


class HammingRetriever:
    """Retrieve top-K codebook entries by distance to a query fingerprint."""

    def __init__(self, top_k: int = 16, metric: str = "auto"):
        self.top_k = top_k
        self.metric = metric  # "auto", "hamming", or "l1"

    def _detect_metric(self, fps: np.ndarray) -> str:
        if self.metric != "auto":
            return self.metric
        if fps.dtype == np.int8:
            return "l1"
        return "hamming"

    def _compute_dists(self, query_fp: np.ndarray, codebook_fps: np.ndarray) -> np.ndarray:
        """Compute distances between a single query and all codebook entries. Returns (N,) float32."""
        metric = self._detect_metric(codebook_fps)
        if metric == "l1":
            return np.mean(np.abs(query_fp.astype(np.float32) - codebook_fps.astype(np.float32)), axis=1).astype(np.float32)
        else:
            return np.mean(query_fp != codebook_fps, axis=1).astype(np.float32)

    def _compute_dists_batch(self, query_fps: np.ndarray, codebook_fps: np.ndarray) -> np.ndarray:
        """Compute (B, N) distance matrix."""
        metric = self._detect_metric(codebook_fps)
        if metric == "l1":
            # Cast to float32 for subtraction to avoid int8 overflow
            q = query_fps[:, None, :].astype(np.float32)  # (B, 1, dim)
            c = codebook_fps[None, :, :].astype(np.float32)  # (1, N, dim)
            return np.mean(np.abs(q - c), axis=2).astype(np.float32)
        else:
            return np.mean(
                query_fps[:, None, :] != codebook_fps[None, :, :], axis=2
            ).astype(np.float32)

    def retrieve(
        self,
        query_fp: np.ndarray,
        codebook_fps: np.ndarray,
        codebook_class_ids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        dists = self._compute_dists(query_fp, codebook_fps)

        k = min(self.top_k, len(dists))
        top_indices = np.argpartition(dists, k)[:k]
        top_indices = top_indices[np.argsort(dists[top_indices])]

        return {
            "indices": top_indices,
            "distances": dists[top_indices],
            "fingerprints": codebook_fps[top_indices],
            "class_ids": codebook_class_ids[top_indices],
        }

    def retrieve_batch(
        self,
        query_fps: np.ndarray,
        codebook_fps: np.ndarray,
        codebook_class_ids: np.ndarray,
        codebook_entry_types: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        B = query_fps.shape[0]
        N = codebook_fps.shape[0]
        k = min(self.top_k, N)

        dists = self._compute_dists_batch(query_fps, codebook_fps)

        top_indices = np.zeros((B, k), dtype=np.int64)
        top_dists = np.zeros((B, k), dtype=np.float32)

        for i in range(B):
            if k < N:
                idx = np.argpartition(dists[i], k)[:k]
            else:
                idx = np.arange(N)
            idx = idx[np.argsort(dists[i, idx])]
            top_indices[i, :len(idx)] = idx
            top_dists[i, :len(idx)] = dists[i, idx]
            if len(idx) < k:
                top_indices[i, len(idx):] = idx[-1]
                top_dists[i, len(idx):] = dists[i, idx[-1]]

        top_fps = codebook_fps[top_indices]
        top_class_ids = codebook_class_ids[top_indices]

        result = {
            "indices": top_indices,
            "distances": top_dists,
            "fingerprints": top_fps,
            "class_ids": top_class_ids,
        }

        if codebook_entry_types is not None:
            result["entry_types"] = codebook_entry_types[top_indices]

        return result
