"""
Run zero-shot classification baselines on our exact eval splits.

Models:
  1. bart-large-mnli (406M params) -- Facebook's BART for zero-shot via NLI
  2. DeBERTa-v3-base-mnli (184M params) -- Microsoft's DeBERTa fine-tuned on MNLI

Both use the Hugging Face zero-shot-classification pipeline.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from src.training.episode_builder import DomainDataset
from train import load_domains, DATA_DIR, HELD_OUT_DOMAINS


BASELINE_MODELS = {
    "bart-large-mnli": "facebook/bart-large-mnli",
    "deberta-v3-base-mnli": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
}


def run_baseline(model_name: str, model_path: str, eval_domains: list[DomainDataset], max_per_domain: int):
    from transformers import pipeline

    print(f"\n  Loading {model_name}...")
    t0 = time.time()
    classifier = pipeline("zero-shot-classification", model=model_path, device=-1)
    load_time = time.time() - t0
    print(f"  Loaded in {load_time:.1f}s")

    results = {}
    for domain in eval_domains:
        domain.ensure_index()
        present = sorted(set(domain.examples_labels))
        candidate_labels = [
            domain.class_names[c] if c < len(domain.class_names) else f"class_{c}"
            for c in present
        ]

        rng = np.random.RandomState(42)
        indices = rng.choice(len(domain.examples_text), min(max_per_domain, len(domain.examples_text)), replace=False)
        texts = [domain.examples_text[i] for i in indices]
        true_labels = [domain.examples_labels[i] for i in indices]

        t0 = time.time()
        correct = 0
        for text, true_label in zip(texts, true_labels):
            true_name = domain.class_names[true_label] if true_label < len(domain.class_names) else f"class_{true_label}"
            try:
                result = classifier(text[:512], candidate_labels)
                pred_name = result["labels"][0]
                if pred_name == true_name:
                    correct += 1
            except Exception:
                pass

        acc = correct / len(texts) if texts else 0
        elapsed = time.time() - t0
        results[domain.name] = {
            "accuracy": acc,
            "samples": len(texts),
            "classes": len(candidate_labels),
            "time": elapsed,
        }
        print(f"    {domain.name:30s}  acc={acc:.3f}  ({len(texts)} samples, {elapsed:.1f}s)")

    avg = np.mean([v["accuracy"] for v in results.values()])
    results["_avg"] = float(avg)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-domain", type=int, default=200,
                       help="Max samples per domain (baselines are slow)")
    parser.add_argument("--models", nargs="+", default=list(BASELINE_MODELS.keys()))
    args = parser.parse_args()

    print("=" * 60)
    print("ZERO-SHOT CLASSIFICATION BASELINES")
    print("=" * 60)

    _, eval_domains = load_domains(DATA_DIR)
    print(f"  Eval domains: {[d.name for d in eval_domains]}")

    all_results = {}
    for model_name in args.models:
        if model_name not in BASELINE_MODELS:
            print(f"  Unknown model: {model_name}")
            continue

        model_path = BASELINE_MODELS[model_name]
        results = run_baseline(model_name, model_path, eval_domains, args.max_per_domain)
        all_results[model_name] = results
        print(f"\n  >> {model_name}: avg={results['_avg']:.3f}")

    print("\n\n" + "=" * 80)
    print("BASELINE RESULTS SUMMARY")
    print("=" * 80)

    domains = [d.name for d in eval_domains]
    header = f"{'Model':<30s}  {'Avg':>6s}"
    for d in domains:
        header += f"  {d[:15]:>15s}"
    print(header)
    print("-" * len(header))

    for model_name, results in all_results.items():
        line = f"{model_name:<30s}  {results['_avg']:>6.3f}"
        for d in domains:
            if d in results:
                line += f"  {results[d]['accuracy']:>15.3f}"
            else:
                line += f"  {'N/A':>15s}"
        print(line)


if __name__ == "__main__":
    main()
