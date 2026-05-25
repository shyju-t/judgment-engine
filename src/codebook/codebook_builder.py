"""
Codebook builder: converts domain descriptions, keywords, and examples
into a binary codebook with orthogonal novelty filtering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np


class EntryType(IntEnum):
    LABEL = 0
    DESCRIPTION = 1
    KEYWORD = 2
    CONTEXT = 3
    EXAMPLE = 4


@dataclass
class CodebookEntry:
    fingerprint: np.ndarray  # shape (dim,), dtype=int8 or uint8
    class_id: int
    entry_type: EntryType
    source_text: str = ""
    float_embedding: np.ndarray | None = None  # shape (dim,), dtype=float16


@dataclass
class DomainConfig:
    name: str
    classes: dict[str, str]  # class_name -> description
    keywords: dict[str, list[str]] = field(default_factory=dict)  # class_name -> keyword list
    domain_context: str = ""


def fingerprint_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized distance between two quantized vectors. Range [0, 1].
    Works for both binary (Hamming) and int8 (normalized L1)."""
    if a.dtype == np.int8:
        return np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 256.0
    return np.mean(a != b)


def hamming_distance_normalized(a: np.ndarray, b: np.ndarray) -> float:
    """Legacy alias."""
    return fingerprint_distance(a, b)


def split_description(text: str) -> list[str]:
    """Split a description into sentences/phrases for separate encoding."""
    parts = re.split(r"[.;,]\s*", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


class CodebookBuilder:
    """Builds a binary codebook from domain configuration."""

    ORTHOGONAL_THRESHOLD = 0.25  # ~45 degrees in binary space

    def __init__(self, encoder):
        self.encoder = encoder

    def _encode_with_float(self, texts: list[str]):
        """Encode texts, returning (int8_fps, float16_embs) arrays."""
        float_embs = self.encoder.encode_float(texts)
        int8_fps = self.encoder.quantize(float_embs)
        return int8_fps, float_embs.astype(np.float16)

    def from_config(self, config: DomainConfig) -> list[CodebookEntry]:
        """Build a codebook from a DomainConfig (no labeled examples needed)."""
        entries: list[CodebookEntry] = []
        class_names = list(config.classes.keys())
        class_to_id = {name: i for i, name in enumerate(class_names)}

        for class_name, description in config.classes.items():
            cid = class_to_id[class_name]

            label_float = self.encoder.encode_float([class_name])
            label_fp = self.encoder.quantize(label_float)[0]
            label_fl = label_float[0].astype(np.float16)
            entries.append(CodebookEntry(label_fp, cid, EntryType.LABEL, class_name, label_fl))

            if description:
                desc_parts = split_description(description)
                if desc_parts:
                    desc_fps, desc_floats = self._encode_with_float(desc_parts)
                    for text, fp, fl in zip(desc_parts, desc_fps, desc_floats):
                        if self._is_novel(fp, entries, cid, EntryType.DESCRIPTION):
                            entries.append(CodebookEntry(fp, cid, EntryType.DESCRIPTION, text, fl))

            if class_name in config.keywords:
                kw_texts = config.keywords[class_name]
                if kw_texts:
                    kw_fps, kw_floats = self._encode_with_float(kw_texts)
                    for text, fp, fl in zip(kw_texts, kw_fps, kw_floats):
                        entries.append(CodebookEntry(fp, cid, EntryType.KEYWORD, text, fl))

        if config.domain_context:
            ctx_parts = split_description(config.domain_context)
            if ctx_parts:
                ctx_fps, ctx_floats = self._encode_with_float(ctx_parts)
                for text, fp, fl in zip(ctx_parts, ctx_fps, ctx_floats):
                    entries.append(CodebookEntry(fp, -1, EntryType.CONTEXT, text, fl))

        return entries

    def add_examples(
        self,
        entries: list[CodebookEntry],
        texts: list[str],
        class_ids: list[int],
    ) -> list[CodebookEntry]:
        """Add example entries with orthogonal filtering. Returns updated list."""
        fps = self.encoder.encode(texts)
        added = 0
        for text, fp, cid in zip(texts, fps, class_ids):
            if self._is_novel(fp, entries, cid, EntryType.EXAMPLE):
                entries.append(CodebookEntry(fp, cid, EntryType.EXAMPLE, text))
                added += 1
        return entries

    def _is_novel(
        self,
        fingerprint: np.ndarray,
        existing: list[CodebookEntry],
        class_id: int,
        entry_type: EntryType,
    ) -> bool:
        """Check if a fingerprint is orthogonal enough to existing same-class, same-type entries."""
        for entry in existing:
            if entry.class_id == class_id and entry.entry_type == entry_type:
                dist = fingerprint_distance(fingerprint, entry.fingerprint)
                if dist < self.ORTHOGONAL_THRESHOLD:
                    return False
        return True

    @staticmethod
    def to_arrays(entries: list[CodebookEntry]) -> dict[str, np.ndarray]:
        """Convert entries to numpy arrays for fast retrieval and training."""
        fingerprints = np.stack([e.fingerprint for e in entries])
        class_ids = np.array([e.class_id for e in entries], dtype=np.int32)
        entry_types = np.array([int(e.entry_type) for e in entries], dtype=np.int32)
        result = {
            "fingerprints": fingerprints,
            "class_ids": class_ids,
            "entry_types": entry_types,
            "n_entries": len(entries),
        }
        if all(e.float_embedding is not None for e in entries):
            result["float_embeddings"] = np.stack([e.float_embedding for e in entries])
        return result
