"""
Live demo: classify search queries into categories using the v6 Judgment Engine.
No training data needed -- just descriptions and the trained engine.
"""
from __future__ import annotations

import time
import numpy as np
import torch

from src.encoder.binary_encoder import BinaryEncoder
from src.codebook.codebook_builder import CodebookBuilder, DomainConfig
from src.retriever.hamming_retriever import HammingRetriever
from src.judgment.engine import JudgmentEngine


SEARCH_CATEGORIES = DomainConfig(
    name="search_query_classification",
    classes={
        "electronics": "Searching for electronic devices, gadgets, computers, phones, cameras, accessories, chargers, cables, or tech products",
        "clothing": "Searching for clothes, shoes, fashion items, apparel, dresses, jackets, sneakers, or wearable accessories like watches and jewelry",
        "home": "Searching for furniture, home decor, kitchen appliances, bedding, garden tools, cleaning supplies, or household items",
        "health": "Searching for vitamins, supplements, skincare, beauty products, medications, fitness equipment, or personal care items",
        "food": "Searching for groceries, snacks, beverages, cooking ingredients, meal kits, organic food, or restaurant recommendations",
        "sports": "Searching for sports equipment, outdoor gear, camping supplies, bicycles, running shoes, gym accessories, or athletic wear",
        "books": "Searching for books, ebooks, audiobooks, magazines, educational materials, courses, or learning resources",
        "automotive": "Searching for car parts, vehicle accessories, tires, motor oil, car electronics, or automotive tools and maintenance products",
        "toys": "Searching for children's toys, games, puzzles, board games, video games, dolls, action figures, or craft kits for kids",
        "travel": "Searching for flights, hotels, vacation packages, travel gear, luggage, travel adapters, or destination guides",
    },
    keywords={
        "electronics": ["laptop", "phone", "headphones", "charger", "bluetooth", "USB", "monitor", "tablet"],
        "clothing": ["dress", "shirt", "jeans", "sneakers", "jacket", "size", "cotton", "leather"],
        "home": ["sofa", "lamp", "curtains", "blender", "mattress", "shelf", "vacuum", "garden"],
        "health": ["vitamin", "sunscreen", "protein", "moisturizer", "supplement", "yoga mat", "bandage"],
        "food": ["organic", "chocolate", "coffee", "recipe", "gluten-free", "snack", "meal prep"],
        "sports": ["running", "bicycle", "camping", "tennis", "weights", "hiking", "kayak"],
        "books": ["novel", "textbook", "kindle", "audiobook", "bestseller", "author", "paperback"],
        "automotive": ["brake pads", "motor oil", "car seat", "wiper blades", "tire", "OBD", "dashcam"],
        "toys": ["lego", "board game", "action figure", "playset", "puzzle", "nerf", "plush"],
        "travel": ["flight", "hotel", "luggage", "passport", "backpack", "travel pillow", "booking"],
    },
    domain_context="E-commerce search queries classified by product category or shopping intent",
)

TEST_QUERIES = [
    # Electronics
    "wireless noise cancelling headphones",
    "macbook pro 16 inch 2026",
    "USB-C hub with HDMI",
    "best budget smartphone under 300",
    "4K monitor for coding",

    # Clothing
    "men's slim fit chinos navy blue",
    "waterproof winter jacket women",
    "nike air max 90 white",
    "silk wedding dress plus size",
    "leather belt brown 34 inch",

    # Home
    "robot vacuum cleaner pet hair",
    "memory foam queen mattress",
    "stainless steel kitchen knife set",
    "indoor herb garden kit",
    "blackout curtains 84 inch",

    # Health
    "vitamin D3 5000 IU supplements",
    "CeraVe moisturizing cream",
    "adjustable dumbbells set 50 lbs",
    "electric toothbrush replacement heads",
    "collagen peptides powder",

    # Food
    "organic matcha green tea powder",
    "protein bars variety pack",
    "instant pot recipes for beginners",
    "gluten free pasta",
    "single origin coffee beans",

    # Sports
    "carbon fiber road bicycle",
    "two person camping tent lightweight",
    "resistance bands set for home gym",
    "trail running shoes waterproof",
    "swimming goggles anti fog",

    # Books
    "best sci-fi novels 2026",
    "python machine learning textbook",
    "kindle unlimited membership",
    "audiobook thriller recommendations",
    "SAT prep study guide",

    # Automotive
    "synthetic motor oil 5w30 full",
    "car phone mount magnetic",
    "all weather floor mats honda civic",
    "jump starter portable battery",
    "dash cam front and rear 4K",

    # Toys
    "lego star wars millennium falcon",
    "educational toys for 3 year old",
    "nintendo switch games for kids",
    "wooden train set toddler",
    "science experiment kit children",

    # Travel
    "carry on luggage with spinner wheels",
    "flight deals to tokyo",
    "travel adapter universal all countries",
    "packing cubes compression set",
    "noise cancelling for airplane",

    # Ambiguous / cross-category
    "yoga mat thick non slip",          # health or sports?
    "smart watch fitness tracker",       # electronics or sports?
    "cookbook italian cuisine",           # books or food?
    "kids bicycle with training wheels", # toys or sports?
    "portable power bank 20000mah",      # electronics or travel?
]

EXPECTED = (
    ["electronics"] * 5 +
    ["clothing"] * 5 +
    ["home"] * 5 +
    ["health"] * 5 +
    ["food"] * 5 +
    ["sports"] * 5 +
    ["books"] * 5 +
    ["automotive"] * 5 +
    ["toys"] * 5 +
    ["travel"] * 5 +
    ["health", "electronics", "books", "toys", "electronics"]  # reasonable answers for ambiguous
)


def main():
    print("=" * 70)
    print("  DEMO: Search Query Classification with Judgment Engine v7")
    print("=" * 70)

    encoder = BinaryEncoder(model_name="paraphrase-MiniLM-L3-v2", quantization="int8")
    cb_builder = CodebookBuilder(encoder)
    retriever = HammingRetriever(top_k=64)

    ckpt = torch.load("models/judgment_engine_best.pt", map_location="cpu", weights_only=False)
    engine = JudgmentEngine(fp_dim=encoder.dim, hidden_dim=128)
    engine.load_state_dict(ckpt["model_state_dict"])
    engine.eval()

    print(f"\n  Engine: 0.43M params (checkpoint ep {ckpt.get('episode', '?')})")
    print(f"  Categories: {len(SEARCH_CATEGORIES.classes)}")
    print(f"  Test queries: {len(TEST_QUERIES)}")

    entries = cb_builder.from_config(SEARCH_CATEGORIES)
    arrays = CodebookBuilder.to_arrays(entries)
    class_names = list(SEARCH_CATEGORIES.classes.keys())
    num_classes = len(class_names)
    print(f"  Codebook entries: {len(entries)}")

    query_fps_list = []
    for q in TEST_QUERIES:
        fp = encoder.encode([q])
        query_fps_list.append(fp[0])
    query_fps = np.stack(query_fps_list)

    cb_entry_types = arrays.get("entry_types", None)
    retrieved = retriever.retrieve_batch(
        query_fps, arrays["fingerprints"], arrays["class_ids"],
        codebook_entry_types=cb_entry_types,
    )

    entry_types_t = None
    if "entry_types" in retrieved:
        entry_types_t = torch.from_numpy(retrieved["entry_types"].astype(np.int64))

    t0 = time.time()
    with torch.no_grad():
        logits = engine(
            torch.from_numpy(query_fps.astype(np.float32)),
            torch.from_numpy(retrieved["fingerprints"].astype(np.float32)),
            torch.from_numpy(retrieved["distances"]),
            torch.from_numpy(retrieved["class_ids"].astype(np.int64)),
            num_classes,
            entry_types=entry_types_t,
        )
    elapsed = time.time() - t0

    probs = torch.softmax(logits, dim=-1).numpy()
    preds = logits.argmax(dim=-1).numpy()

    print(f"  Inference time: {elapsed*1000:.1f}ms for {len(TEST_QUERIES)} queries ({elapsed/len(TEST_QUERIES)*1000:.2f}ms/query)")

    print(f"\n{'─' * 70}")
    print(f"  {'Query':<45s} {'Predicted':<14s} {'Expected':<14s} {'Conf':>5s}")
    print(f"{'─' * 70}")

    correct = 0
    by_category = {}
    for i, (query, expected) in enumerate(zip(TEST_QUERIES, EXPECTED)):
        pred_name = class_names[preds[i]]
        conf = probs[i, preds[i]]
        match = pred_name == expected
        correct += int(match)
        mark = "  " if match else " *"
        print(f"{mark}{query:<45s} {pred_name:<14s} {expected:<14s} {conf:>5.1%}")

        by_category.setdefault(expected, {"correct": 0, "total": 0})
        by_category[expected]["total"] += 1
        if match:
            by_category[expected]["correct"] += 1

    acc = correct / len(TEST_QUERIES)
    print(f"{'─' * 70}")
    print(f"  Overall accuracy: {correct}/{len(TEST_QUERIES)} = {acc:.1%}")

    print(f"\n  Per-category:")
    for cat in class_names:
        if cat in by_category:
            c = by_category[cat]
            bar = "█" * int(c["correct"] / c["total"] * 20) if c["total"] > 0 else ""
            print(f"    {cat:<14s} {c['correct']}/{c['total']}  {bar}")

    print(f"\n  Misclassified queries:")
    for i, (query, expected) in enumerate(zip(TEST_QUERIES, EXPECTED)):
        pred_name = class_names[preds[i]]
        if pred_name != expected:
            top3_idx = np.argsort(-probs[i])[:3]
            top3 = [(class_names[j], probs[i, j]) for j in top3_idx]
            top3_str = ", ".join(f"{n}({p:.0%})" for n, p in top3)
            print(f"    \"{query}\"")
            print(f"      predicted: {pred_name}, expected: {expected}")
            print(f"      top-3: {top3_str}")


if __name__ == "__main__":
    main()
