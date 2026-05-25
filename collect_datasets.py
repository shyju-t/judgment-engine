"""
Download HuggingFace datasets, pre-compute binary fingerprints, save as DomainDataset objects.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
from datasets import load_dataset

from src.encoder.binary_encoder import BinaryEncoder
from src.training.domain_registry import DOMAINS, DomainSpec
from src.training.episode_builder import DomainDataset

DATA_DIR = "data/domains"
PAIRED_DATASETS = {"snli", "mrpc_paraphrase", "qnli", "wnli"}


def extract_texts(spec: DomainSpec, dataset) -> tuple[list[str], list[int]]:
    """Extract (texts, labels) from a HuggingFace dataset split."""
    texts, labels = [], []

    for row in dataset:
        label = row[spec.label_column]
        if label is None or label < 0:
            continue

        if spec.name == "snli":
            text = f"Premise: {row['premise']} Hypothesis: {row['hypothesis']}"
        elif spec.name == "mrpc_paraphrase":
            text = f"Sentence 1: {row['sentence1']} Sentence 2: {row['sentence2']}"
        elif spec.name == "qnli":
            text = f"Question: {row['question']} Sentence: {row['sentence']}"
        elif spec.name == "wnli":
            text = f"Sentence 1: {row['sentence1']} Sentence 2: {row['sentence2']}"
        else:
            text = row[spec.text_column]

        if not text or len(text.strip()) < 3:
            continue

        # Truncate very long texts
        if len(text) > 1000:
            text = text[:1000]

        texts.append(text)
        labels.append(label)

        if len(texts) >= spec.max_samples:
            break

    return texts, labels


def build_domain_dataset(
    spec: DomainSpec, texts: list[str], labels: list[int], fingerprints: np.ndarray
) -> DomainDataset:
    """Convert spec + data into a DomainDataset."""
    inv_map = spec.label_map or {i: name for i, name in enumerate(spec.class_names)}

    class_descriptions = []
    class_keywords = []
    for name in spec.class_names:
        class_descriptions.append(spec.class_descriptions.get(name, name))
        class_keywords.append(spec.class_keywords.get(name, []))

    return DomainDataset(
        name=spec.name,
        num_classes=len(spec.class_names),
        class_names=spec.class_names,
        class_descriptions=class_descriptions,
        class_keywords=class_keywords,
        domain_context=spec.domain_context,
        examples_text=texts,
        examples_labels=labels,
        fingerprints=fingerprints,
    )


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    encoder = BinaryEncoder()
    print(f"Encoder loaded: {encoder.dim}-dim, {encoder.fingerprint_bits}-bit fingerprints\n")

    results = []
    failed = []

    for i, spec in enumerate(DOMAINS):
        tag = f"[{i+1}/{len(DOMAINS)}]"
        out_path = os.path.join(DATA_DIR, f"{spec.name}.pkl")

        if os.path.exists(out_path):
            print(f"{tag} {spec.name}: already cached, skipping")
            results.append(spec.name)
            continue

        print(f"{tag} {spec.name}: loading from {spec.hf_path}", end="", flush=True)
        t0 = time.time()

        try:
            if spec.hf_config:
                ds = load_dataset(spec.hf_path, spec.hf_config, split=spec.split, trust_remote_code=True)
            else:
                ds = load_dataset(spec.hf_path, split=spec.split, trust_remote_code=True)

            texts, labels = extract_texts(spec, ds)
            if len(texts) < 50:
                print(f" -- SKIP: only {len(texts)} samples")
                failed.append((spec.name, f"only {len(texts)} samples"))
                continue

            print(f" ({len(texts)} samples)", end="", flush=True)

            # Map labels using label_map if class_names were provided
            if spec.label_map and spec.class_names:
                # label_map maps int -> class_name, we need to verify labels match
                valid_label_ids = set(spec.label_map.keys())
                filtered_texts, filtered_labels = [], []
                for text, label in zip(texts, labels):
                    if label in valid_label_ids:
                        filtered_texts.append(text)
                        filtered_labels.append(label)
                texts, labels = filtered_texts, filtered_labels

            fingerprints = encoder.encode(texts, batch_size=128)
            elapsed = time.time() - t0

            domain_ds = build_domain_dataset(spec, texts, labels, fingerprints)

            with open(out_path, "wb") as f:
                pickle.dump(domain_ds, f)

            label_dist = {}
            for lbl in labels:
                label_dist[lbl] = label_dist.get(lbl, 0) + 1

            print(f" -> {elapsed:.1f}s, saved to {out_path}")
            print(f"    classes={len(spec.class_names)}, dist={dict(sorted(label_dist.items()))}")
            results.append(spec.name)

        except Exception as e:
            print(f" -- FAILED: {e}")
            failed.append((spec.name, str(e)))
            continue

    print(f"\n{'='*60}")
    print(f"Done: {len(results)} domains collected, {len(failed)} failed")
    if failed:
        print("Failed:")
        for name, err in failed:
            print(f"  {name}: {err}")

    summary = {
        "total": len(results),
        "failed": len(failed),
        "domains": results,
        "failed_details": failed,
    }
    with open(os.path.join(DATA_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to {DATA_DIR}/summary.json")


if __name__ == "__main__":
    main()
