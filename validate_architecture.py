"""
Validate architecture: parameter counts, forward pass, and training time estimate.
"""

import time
import numpy as np
import torch

from src.judgment.engine import JudgmentEngine
from src.retriever.hamming_retriever import HammingRetriever


def main():
    print("=" * 60)
    print("Universal Judgment Engine -- Architecture Validation")
    print("=" * 60)

    FP_DIM = 384
    HIDDEN_DIM = 128
    MAX_CLASSES = 256
    TOP_K = 16
    BATCH_SIZE = 32
    NUM_CLASSES = 10

    engine = JudgmentEngine(fp_dim=FP_DIM, hidden_dim=HIDDEN_DIM, max_classes=MAX_CLASSES)

    print("\n--- Parameter Counts ---")
    counts = engine.count_parameters()
    for name, count in counts.items():
        print(f"  {name:>20s}: {count:>10,d}")
    print(f"\n  Total params: {counts['total']:,d} ({counts['total']/1e6:.2f}M)")

    print("\n--- Forward Pass Test ---")
    query_fp = torch.randn(BATCH_SIZE, FP_DIM)
    entry_fps = torch.randn(BATCH_SIZE, TOP_K, FP_DIM)
    entry_dists = torch.rand(BATCH_SIZE, TOP_K)
    entry_class_ids = torch.randint(0, NUM_CLASSES, (BATCH_SIZE, TOP_K))

    logits = engine(query_fp, entry_fps, entry_dists, entry_class_ids, NUM_CLASSES)
    print(f"  Input shapes: query={query_fp.shape}, entries={entry_fps.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Output sample: {logits[0, :5].detach().numpy()}")

    print("\n--- Training Speed Estimate ---")
    optimizer = torch.optim.AdamW(engine.parameters(), lr=3e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    targets = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))

    # Warmup
    for _ in range(10):
        optimizer.zero_grad()
        out = engine(query_fp, entry_fps, entry_dists, entry_class_ids, NUM_CLASSES)
        loss = loss_fn(out, targets)
        loss.backward()
        optimizer.step()

    # Timed run
    N_STEPS = 200
    t0 = time.time()
    for _ in range(N_STEPS):
        optimizer.zero_grad()
        out = engine(query_fp, entry_fps, entry_dists, entry_class_ids, NUM_CLASSES)
        loss = loss_fn(out, targets)
        loss.backward()
        optimizer.step()
    elapsed = time.time() - t0
    step_ms = (elapsed / N_STEPS) * 1000

    print(f"  {N_STEPS} steps in {elapsed:.2f}s")
    print(f"  {step_ms:.1f} ms/step (forward + backward + optimizer)")

    print("\n--- Training Time Estimates ---")
    print(f"  (Note: these are PURE training step time, excluding codebook building")
    print(f"   and fingerprint encoding which adds ~30-50% overhead)")
    print()
    for episodes in [5000, 10000, 20000, 50000]:
        total_s = (step_ms / 1000) * episodes * 1.4  # 1.4x for episode-building overhead
        total_min = total_s / 60
        total_hr = total_s / 3600
        if total_hr >= 1:
            print(f"  {episodes:>6,d} episodes: ~{total_hr:.1f} hours")
        else:
            print(f"  {episodes:>6,d} episodes: ~{total_min:.1f} minutes")

    print("\n--- Retriever Test ---")
    retriever = HammingRetriever(top_k=TOP_K)
    query_bin = np.random.randint(0, 2, (FP_DIM,), dtype=np.uint8)
    codebook_bin = np.random.randint(0, 2, (500, FP_DIM), dtype=np.uint8)
    codebook_cids = np.random.randint(0, NUM_CLASSES, (500,), dtype=np.int32)

    t0 = time.time()
    for _ in range(10000):
        retriever.retrieve(query_bin, codebook_bin, codebook_cids)
    elapsed = time.time() - t0
    print(f"  Single retrieve (500 entries): {elapsed/10000*1e6:.0f} µs")

    batch_bin = np.random.randint(0, 2, (BATCH_SIZE, FP_DIM), dtype=np.uint8)
    t0 = time.time()
    for _ in range(1000):
        retriever.retrieve_batch(batch_bin, codebook_bin, codebook_cids)
    elapsed = time.time() - t0
    print(f"  Batch retrieve (32 queries x 500 entries): {elapsed/1000*1000:.1f} ms")

    print("\n--- System Size Summary ---")
    enc_params = 15_000_000
    judgment_params = counts["total"]
    total = enc_params + judgment_params
    print(f"  Encoder (MiniLM-L3, frozen): {enc_params:>12,d} (15.0M)")
    print(f"  Judgment engine (trainable): {judgment_params:>12,d} ({judgment_params/1e6:.2f}M)")
    print(f"  Total system:               {total:>12,d} ({total/1e6:.1f}M)")
    print(f"  Codebook size per domain:    ~1KB-50KB (depending on entries)")

    print("\n" + "=" * 60)
    print("Validation complete!")


if __name__ == "__main__":
    main()
