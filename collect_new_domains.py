"""
Collect additional diverse training domains to fill coverage gaps.

Current gaps:
  - No question-type classification in training (trec_question_type is eval-only)
  - No multi-topic with many classes (news_category is eval-only)
  - No pragmatics/irony training (tweet_irony is eval-only)
  - No grammar/linguistic training (cola_grammar is eval-only)
  - Sentiment is overrepresented (6/20 domains)

New domains chosen for maximum task diversity.
"""

from __future__ import annotations

import os
import pickle
import time

import numpy as np
from datasets import load_dataset

from src.encoder.binary_encoder import BinaryEncoder
from src.training.episode_builder import DomainDataset

DATA_DIR = "data/domains_int8_v2"

NEW_DOMAINS = [
    {
        "name": "trec_coarse",
        "hf_path": "CogComp/trec",
        "split": "train",
        "text_col": "text",
        "label_col": "coarse_label",
        "max_samples": 5000,
        "class_names": ["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"],
        "class_descriptions": [
            "A question asking about an abbreviation or what an acronym stands for, expecting an expanded form as the answer",
            "A question asking about a specific entity such as a thing, substance, event, product, invention, or technique",
            "A question seeking a description, explanation, definition, or reason for something, often starting with 'how' or 'why'",
            "A question asking about a person, group, or organization, expecting a human name or title as the answer",
            "A question asking about a geographical place, city, country, address, or physical location",
            "A question asking for a numerical answer including dates, counts, measurements, percentages, ages, or time durations",
        ],
        "class_keywords": [
            ["stand for", "abbreviation", "short for", "stands for", "acronym", "initials"],
            ["what is", "what are", "which", "name the", "define", "what kind"],
            ["how", "why", "describe", "explain", "what does", "what causes", "purpose"],
            ["who", "whom", "whose", "person", "inventor", "founder", "author", "president"],
            ["where", "city", "country", "state", "continent", "located", "capital", "region"],
            ["how many", "how much", "when", "date", "year", "how old", "percentage", "number"],
        ],
        "domain_context": "Factoid questions from the TREC dataset classified by the type of answer expected",
        "label_map": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
    },
    {
        "name": "tweet_topic",
        "hf_path": "cardiffnlp/tweet_topic_single",
        "split": "train_all",
        "text_col": "text",
        "label_col": "label",
        "max_samples": 5000,
        "class_names": [
            "arts_and_culture", "business_and_entrepreneurs", "celebrity_and_pop_culture",
            "diaries_and_daily_life", "family", "fashion_and_style",
            "film_tv_and_video", "fitness_and_health", "food_and_dining",
            "gaming", "learning_and_educational", "music",
            "news_and_social_concern", "other_hobbies", "relationships",
            "science_and_technology", "sports", "travel_and_adventure",
            "youth_and_student_life",
        ],
        "class_descriptions": [
            "Tweets about visual art, performing arts, museums, theater, cultural heritage, and cultural events or festivals",
            "Tweets about business news, startups, entrepreneurship, marketing strategies, and professional development",
            "Tweets about celebrities, reality TV, entertainment gossip, fan culture, and pop culture trends",
            "Tweets about daily routines, personal updates, mundane activities, and casual life observations",
            "Tweets about family relationships, parenting, children, siblings, and family gatherings or traditions",
            "Tweets about clothing brands, fashion trends, outfit choices, beauty products, and personal style",
            "Tweets about movies, TV shows, streaming platforms, video content, directors, and actors",
            "Tweets about exercise routines, gym workouts, diets, wellness tips, mental health, and physical fitness goals",
            "Tweets about recipes, restaurants, cooking, food reviews, dining experiences, and culinary culture",
            "Tweets about video games, esports, gaming platforms, game reviews, and gaming community culture",
            "Tweets about school, classes, studying, educational resources, online courses, and academic achievements",
            "Tweets about songs, albums, concerts, music festivals, musicians, bands, and music streaming",
            "Tweets about current events, politics, social justice, activism, protests, and community issues",
            "Tweets about miscellaneous hobbies like crafts, collecting, gardening, photography, or DIY projects",
            "Tweets about romantic relationships, dating, breakups, love, and relationship advice",
            "Tweets about scientific discoveries, tech gadgets, software, AI, space exploration, and innovation",
            "Tweets about sports events, game scores, team updates, athlete news, fantasy sports, and competitions",
            "Tweets about vacation destinations, travel tips, adventure activities, sightseeing, and cultural exploration",
            "Tweets about college life, student struggles, campus events, youth culture, and coming-of-age experiences",
        ],
        "class_keywords": [
            ["museum", "art", "exhibition", "theater", "culture", "gallery"],
            ["startup", "CEO", "business", "brand", "marketing", "entrepreneur"],
            ["celebrity", "star", "gossip", "famous", "fan", "paparazzi"],
            ["today", "morning", "tired", "coffee", "day off", "routine"],
            ["mom", "dad", "kids", "family", "parenting", "baby", "siblings"],
            ["outfit", "style", "fashion", "wearing", "brand", "beauty"],
            ["movie", "show", "Netflix", "film", "episode", "season"],
            ["gym", "workout", "fitness", "health", "diet", "running"],
            ["food", "recipe", "restaurant", "cooking", "delicious", "eating"],
            ["game", "playing", "PS5", "Xbox", "gamer", "level"],
            ["school", "class", "studying", "homework", "exam", "learning"],
            ["song", "album", "concert", "music", "listening", "playlist"],
            ["news", "politics", "protest", "justice", "election", "crisis"],
            ["hobby", "craft", "garden", "photo", "DIY", "collection"],
            ["love", "boyfriend", "girlfriend", "dating", "relationship", "crush"],
            ["tech", "AI", "software", "science", "research", "innovation"],
            ["game", "team", "score", "win", "championship", "player"],
            ["travel", "trip", "vacation", "beach", "adventure", "explore"],
            ["college", "campus", "student", "dorm", "finals", "freshman"],
        ],
        "domain_context": "Tweets classified by their primary subject matter or topic area",
        "label_map": None,
    },
    {
        "name": "sst5_fine",
        "hf_path": "SetFit/sst5",
        "split": "train",
        "text_col": "text",
        "label_col": "label",
        "max_samples": 5000,
        "class_names": ["very_negative", "negative", "neutral", "positive", "very_positive"],
        "class_descriptions": [
            "A movie review sentence expressing extreme negativity, contempt, or harsh criticism of the filmmaking",
            "A movie review sentence expressing mild negativity, disappointment, or lukewarm criticism",
            "A movie review sentence that is balanced, descriptive, or states facts without clear sentiment",
            "A movie review sentence expressing mild positivity, moderate praise, or qualified enjoyment",
            "A movie review sentence expressing strong enthusiasm, high praise, or exceptional admiration for the filmmaking",
        ],
        "class_keywords": [
            ["terrible", "worst", "unbearable", "waste of time", "painful", "atrocious"],
            ["disappointing", "mediocre", "weak", "unimpressive", "forgettable", "flawed"],
            ["decent", "ordinary", "standard", "neither", "mixed", "typical"],
            ["good", "enjoyable", "solid", "pleasant", "entertaining", "nicely done"],
            ["masterpiece", "brilliant", "outstanding", "must-see", "phenomenal", "extraordinary"],
        ],
        "domain_context": "Stanford Sentiment Treebank fine-grained movie review sentences with 5 sentiment levels",
        "label_map": None,
    },
    {
        "name": "hate_speech18",
        "hf_path": "hate_speech18",
        "split": "train",
        "text_col": "text",
        "label_col": "label",
        "max_samples": 5000,
        "class_names": ["not_hate", "hate_speech"],
        "class_descriptions": [
            "A social media post or comment that does not contain hate speech, slurs, or dehumanizing language against any group",
            "A social media post or comment containing hate speech that attacks, demeans, or incites violence against people based on race, religion, ethnicity, gender, or sexual orientation",
        ],
        "class_keywords": [
            ["discussion", "opinion", "debate", "disagree", "perspective"],
            ["slur", "racist", "bigot", "supremacy", "inferior", "subhuman", "go back"],
        ],
        "domain_context": "Online forum posts and comments classified for hate speech content",
        "label_map": None,
    },
    {
        "name": "app_reviews",
        "hf_path": "mteb/tweet_sentiment_extraction",
        "split": "train",
        "text_col": "text",
        "label_col": "label",
        "max_samples": 5000,
        "class_names": ["negative", "neutral", "positive"],
        "class_descriptions": [
            "A tweet or short text expressing dissatisfaction, frustration, complaint, or negative emotion about a situation or experience",
            "A tweet or short text that is factual, informational, or emotionally neutral without clear positive or negative stance",
            "A tweet or short text expressing satisfaction, happiness, gratitude, excitement, or positive emotion about a situation",
        ],
        "class_keywords": [
            ["hate", "awful", "terrible", "disappointed", "worst", "annoyed", "frustrated"],
            ["just", "today", "going", "new", "via", "says", "report"],
            ["love", "great", "amazing", "happy", "awesome", "thanks", "beautiful"],
        ],
        "domain_context": "Short tweets classified by the overall sentiment they express",
        "label_map": {0: 0, 1: 1, 2: 2},
    },
]


def collect_domain(spec: dict, encoder: BinaryEncoder) -> DomainDataset | None:
    """Download and process a single domain."""
    name = spec["name"]
    print(f"  {name}: loading from {spec['hf_path']}...", end="", flush=True)
    t0 = time.time()

    try:
        ds = load_dataset(spec["hf_path"], split=spec["split"])
    except Exception as e:
        print(f" FAILED to load: {e}")
        return None

    texts, labels = [], []
    indices = list(range(len(ds)))
    np.random.shuffle(indices)

    for idx in indices:
        row = ds[int(idx)]
        label = row[spec["label_col"]]
        if label is None or label < 0:
            continue
        text = row[spec["text_col"]]
        if not text or len(str(text).strip()) < 3:
            continue
        text = str(text)[:1000]
        texts.append(text)
        labels.append(int(label))
        if len(texts) >= spec["max_samples"]:
            break

    if len(texts) < 50:
        print(f" SKIP: only {len(texts)} samples")
        return None

    print(f" ({len(texts)} samples)", end="", flush=True)

    fingerprints = encoder.encode(texts, batch_size=128)

    n_classes = len(spec["class_names"])
    domain = DomainDataset(
        name=name,
        num_classes=n_classes,
        class_names=spec["class_names"],
        class_descriptions=spec["class_descriptions"],
        class_keywords=spec["class_keywords"],
        domain_context=spec["domain_context"],
        examples_text=texts,
        examples_labels=labels,
        fingerprints=fingerprints,
    )

    elapsed = time.time() - t0
    label_dist = {}
    for lbl in labels:
        label_dist[lbl] = label_dist.get(lbl, 0) + 1
    print(f" {elapsed:.1f}s, classes={n_classes}, dist={dict(sorted(label_dist.items()))}")
    return domain


def main():
    encoder = BinaryEncoder(quantization="int8")
    print(f"Encoder: {encoder.dim}-dim, quantization={encoder.quantization}\n")

    for spec in NEW_DOMAINS:
        out_path = os.path.join(DATA_DIR, f"{spec['name']}.pkl")
        if os.path.exists(out_path):
            print(f"  {spec['name']}: already exists, skipping")
            continue

        domain = collect_domain(spec, encoder)
        if domain is not None:
            with open(out_path, "wb") as f:
                pickle.dump(domain, f)
            print(f"    -> saved to {out_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
