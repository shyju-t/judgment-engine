"""Collect replacement datasets for the 4 that failed with legacy scripts."""

from __future__ import annotations

import os
import pickle
import time

import numpy as np
from datasets import load_dataset

from src.encoder.binary_encoder import BinaryEncoder
from src.training.episode_builder import DomainDataset

DATA_DIR = "data/domains"

REPLACEMENTS = [
    {
        "name": "trec_question_type",
        "hf_path": "SetFit/TREC-QC",
        "text_col": "text",
        "label_col": "label_coarse",
        "class_names": ["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"],
        "class_descriptions": [
            "Question asking about an abbreviation or its expansion",
            "Question asking about an entity such as a thing, product, or event",
            "Question asking for a description or explanation of something",
            "Question asking about a person or group of people",
            "Question asking about a place or location",
            "Question asking for a number, date, quantity, or measurement",
        ],
        "class_keywords": [
            ["stand for", "abbreviation", "short for"],
            ["what is", "what are", "which", "name the"],
            ["how", "why", "define", "describe", "explain"],
            ["who", "whom", "whose", "person", "inventor"],
            ["where", "city", "country", "state", "located"],
            ["how many", "how much", "when", "date", "year"],
        ],
        "domain_context": "Factoid questions classified by the expected answer type",
        "max_samples": 5000,
    },
    {
        "name": "financial_sentiment",
        "hf_path": "zeroshot/twitter-financial-news-sentiment",
        "text_col": "text",
        "label_col": "label",
        "class_names": ["bearish", "bullish", "neutral"],
        "class_descriptions": [
            "Financial news or tweet expressing negative market outlook or declining sentiment",
            "Financial news or tweet expressing positive market outlook or rising sentiment",
            "Financial news or tweet that is factual without clear positive or negative bias",
        ],
        "class_keywords": [
            ["crash", "loss", "drop", "sell", "decline", "bear", "downturn"],
            ["rally", "gain", "rise", "buy", "surge", "bull", "growth"],
            ["reported", "announced", "unchanged", "steady", "flat"],
        ],
        "domain_context": "Financial tweets and news classified by market sentiment",
        "max_samples": 5000,
    },
    {
        "name": "sst5_sentiment",
        "hf_path": "SetFit/sst5",
        "text_col": "text",
        "label_col": "label",
        "class_names": ["very_negative", "negative", "neutral", "positive", "very_positive"],
        "class_descriptions": [
            "Strongly negative movie review, harsh criticism",
            "Mildly negative movie review, some disappointment",
            "Neutral or mixed movie review, neither positive nor negative",
            "Mildly positive movie review, general approval",
            "Strongly positive movie review, enthusiastic praise",
        ],
        "class_keywords": [
            ["terrible", "worst", "painful", "atrocious", "unwatchable"],
            ["disappointing", "bland", "weak", "mediocre", "forgettable"],
            ["okay", "average", "mixed", "some good"],
            ["enjoyable", "good", "solid", "entertaining", "pleasant"],
            ["masterpiece", "brilliant", "outstanding", "incredible", "best"],
        ],
        "domain_context": "Movie review sentences with fine-grained sentiment from Stanford Sentiment Treebank",
        "max_samples": 5000,
    },
    {
        "name": "news_category",
        "hf_path": "valurank/News_Articles_Categorization",
        "text_col": "Text",
        "label_col": "Category",
        "class_names": [],  # will discover from data
        "class_descriptions": [],
        "class_keywords": [],
        "domain_context": "News articles classified into topic categories",
        "max_samples": 3722,
        "label_is_string": True,
    },
]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    encoder = BinaryEncoder()
    print(f"Encoder ready: {encoder.dim}-dim\n")

    for spec in REPLACEMENTS:
        name = spec["name"]
        out_path = os.path.join(DATA_DIR, f"{name}.pkl")
        if os.path.exists(out_path):
            print(f"{name}: already cached")
            continue

        print(f"{name}: loading {spec['hf_path']}...", end="", flush=True)
        t0 = time.time()

        try:
            ds = load_dataset(spec["hf_path"], split="train")
        except Exception as e:
            print(f" FAILED: {e}")
            continue

        texts, labels = [], []
        label_is_string = spec.get("label_is_string", False)
        str_to_id = {}

        for row in ds:
            text = row[spec["text_col"]]
            label = row[spec["label_col"]]
            if text is None or label is None:
                continue
            if not isinstance(text, str) or len(text.strip()) < 3:
                continue

            if label_is_string:
                if label not in str_to_id:
                    str_to_id[label] = len(str_to_id)
                label = str_to_id[label]
            elif isinstance(label, int) and label < 0:
                continue

            if len(text) > 1000:
                text = text[:1000]

            texts.append(text)
            labels.append(label)
            if len(texts) >= spec["max_samples"]:
                break

        if len(texts) < 50:
            print(f" SKIP: only {len(texts)} samples")
            continue

        print(f" ({len(texts)} samples)", end="", flush=True)

        # Discover class names from string labels
        if label_is_string and not spec["class_names"]:
            class_names = [name for name, _ in sorted(str_to_id.items(), key=lambda x: x[1])]
            class_descriptions = [f"News article about {name.lower()}" for name in class_names]
            class_keywords = [[] for _ in class_names]
        else:
            class_names = spec["class_names"]
            class_descriptions = spec["class_descriptions"]
            class_keywords = spec["class_keywords"]

        fingerprints = encoder.encode(texts, batch_size=128)

        domain_ds = DomainDataset(
            name=name,
            num_classes=len(class_names),
            class_names=class_names,
            class_descriptions=class_descriptions,
            class_keywords=class_keywords,
            domain_context=spec["domain_context"],
            examples_text=texts,
            examples_labels=labels,
            fingerprints=fingerprints,
        )

        with open(out_path, "wb") as f:
            pickle.dump(domain_ds, f)

        elapsed = time.time() - t0
        label_dist = {}
        for lbl in labels:
            label_dist[lbl] = label_dist.get(lbl, 0) + 1
        print(f" -> {elapsed:.1f}s, classes={len(class_names)}, dist={dict(sorted(label_dist.items()))}")

    print("\nDone!")


if __name__ == "__main__":
    main()
