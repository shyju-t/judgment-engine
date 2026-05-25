"""
Frozen text encoder that produces quantized fingerprints.

Uses paraphrase-MiniLM-L3-v2 (15M params, 384-dim).
Supports quantization modes:
  - binary: sign(x) -> {0, 1}, 384 bits per text (Hamming distance)
  - int8:   calibrated per-dimension scaling -> [-128, 127] (L1 distance)
"""

from __future__ import annotations

import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

CALIBRATION_TEXTS = [
    "This is a positive movie review.",
    "The product quality is terrible and I want a refund.",
    "Breaking news: earthquake hits coastal region.",
    "Machine learning models can classify text into categories.",
    "I love this restaurant, the food was amazing!",
    "The stock market crashed today amid recession fears.",
    "How do I reset my password?",
    "Scientific research shows promising results for cancer treatment.",
    "This email contains important information about your account.",
    "The weather forecast predicts rain for the weekend.",
    "Customer support was unhelpful and rude.",
    "Technology companies are investing heavily in AI research.",
    "Sports update: team wins championship after dramatic finale.",
    "The political debate centered on healthcare reform.",
    "Entertainment industry faces challenges from streaming platforms.",
    "Educational resources for learning programming languages.",
    "Travel advisory: avoid this region due to safety concerns.",
    "Financial analysis suggests buying opportunities in tech sector.",
    "Health experts recommend regular exercise and balanced diet.",
    "Environmental groups protest against deforestation policies.",
    "A quick brown fox jumps over the lazy dog.",
    "Quantum computing may revolutionize cryptography.",
    "The recipe calls for two cups of flour and one egg.",
    "Legal proceedings have been initiated against the company.",
    "The new smartphone features an improved camera system.",
    "Abstract art challenges traditional notions of beauty.",
    "The algorithm runs in O(n log n) time complexity.",
    "Local community organizes charity event for homeless shelter.",
    "Cybersecurity threats continue to evolve in sophistication.",
    "The documentary explores life in remote tribal communities.",
    "Inflation rates have reached their highest level in decades.",
    "Electric vehicles are becoming more affordable for consumers.",
]


class BinaryEncoder:
    """Encodes text into quantized fingerprints using a frozen sentence transformer."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        quantization: str = "binary",
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.dim = self.model.get_sentence_embedding_dimension()
        self.quantization = quantization

        self._int8_scale = None
        self._int8_zero = None
        if quantization == "int8":
            self._calibrate_int8()

    def _calibrate_int8(self):
        """Compute per-dimension scale/zero-point from a calibration set."""
        cal_emb = self.encode_float(CALIBRATION_TEXTS)  # (32, 384)
        dim_min = cal_emb.min(axis=0)  # (384,)
        dim_max = cal_emb.max(axis=0)  # (384,)
        # Add margin: expand range by 20% to cover unseen data
        margin = (dim_max - dim_min) * 0.1
        dim_min = dim_min - margin
        dim_max = dim_max + margin
        # Avoid zero-range dimensions
        span = np.maximum(dim_max - dim_min, 1e-6)
        # Map [dim_min, dim_max] -> [-127, 127]
        self._int8_scale = 254.0 / span   # (384,)
        self._int8_zero = dim_min          # (384,)

    @torch.no_grad()
    def encode_float(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts to float32 embeddings. Shape: (N, dim)."""
        return self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True
        )

    def quantize(self, embeddings: np.ndarray) -> np.ndarray:
        """Quantize float embeddings according to self.quantization mode."""
        if self.quantization == "binary":
            return (embeddings > 0).astype(np.uint8)
        elif self.quantization == "int8":
            scaled = (embeddings - self._int8_zero) * self._int8_scale - 127.0
            return np.clip(np.round(scaled), -128, 127).astype(np.int8)
        else:
            raise ValueError(f"Unknown quantization: {self.quantization}")

    def binarize(self, embeddings: np.ndarray) -> np.ndarray:
        """Legacy name, calls quantize()."""
        return self.quantize(embeddings)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts to quantized fingerprints. Shape: (N, dim)."""
        float_emb = self.encode_float(texts, batch_size=batch_size)
        return self.quantize(float_emb)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text to quantized fingerprint. Shape: (dim,)."""
        return self.encode([text])[0]

    @property
    def fingerprint_bits(self) -> int:
        if self.quantization == "int8":
            return self.dim * 8
        return self.dim

    @property
    def fingerprint_bytes(self) -> int:
        return self.dim
