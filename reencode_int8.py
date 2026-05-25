"""Re-encode all domain fingerprints with calibrated int8 quantization.

Also stores float32 embeddings alongside int8 for adapter training (Phase 2).
"""

from __future__ import annotations

import os
import pickle
import time

import numpy as np

from src.encoder.binary_encoder import BinaryEncoder
from src.training.episode_builder import DomainDataset

DATA_DIR = "data/domains"
OUT_DIR = "data/domains_int8_v3"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    encoder = BinaryEncoder(quantization="int8")
    print(f"Encoder: model={encoder.model.model_card_data.model_name or 'unknown'}, "
          f"{encoder.dim}-dim, quantization={encoder.quantization}")

    total_samples = 0
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith(".pkl"):
            continue

        src = os.path.join(DATA_DIR, fname)
        dst = os.path.join(OUT_DIR, fname)

        with open(src, "rb") as f:
            domain: DomainDataset = pickle.load(f)

        n = len(domain.examples_text)
        print(f"  {domain.name}: {n} samples...", end="", flush=True)
        t0 = time.time()

        float_emb = encoder.encode_float(domain.examples_text, batch_size=128)
        int8_fps = encoder.quantize(float_emb)

        domain.fingerprints = int8_fps
        domain.float_embeddings = float_emb.astype(np.float16)

        with open(dst, "wb") as f:
            pickle.dump(domain, f)

        elapsed = time.time() - t0
        total_samples += n
        print(f" {elapsed:.1f}s  int8=[{int8_fps.min()}, {int8_fps.max()}]"
              f"  float16={float_emb.astype(np.float16).nbytes / 1024:.0f}KB")

    print(f"\nDone! {total_samples} samples re-encoded to {OUT_DIR}/")
    print(f"Each domain now has .fingerprints (int8) and .float_embeddings (float16)")


if __name__ == "__main__":
    main()
