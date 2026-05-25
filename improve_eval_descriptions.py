"""Improve class descriptions and keywords for eval domains that had weak metadata."""

from __future__ import annotations

import os
import pickle

from src.encoder.binary_encoder import BinaryEncoder
from src.training.episode_builder import DomainDataset

DATA_DIR = "data/domains"


IMPROVEMENTS = {
    "news_category": {
        "class_descriptions": {
            "Business": "News articles about corporate earnings, stock markets, mergers and acquisitions, economic policy, and business strategy",
            "Entertainment": "News articles about movies, TV shows, music, celebrities, and the entertainment industry",
            "general": "General interest news stories covering a broad range of topics and current events",
            "Health": "News articles about medical research, public health, diseases, treatments, and healthcare policy",
            "science": "News articles about scientific discoveries, space exploration, climate research, and technological breakthroughs",
            "Sports": "News articles about athletic competitions, teams, players, scores, and sporting events",
            "Tech": "News articles about software, hardware, internet companies, AI, and digital innovation",
            "Politics": "News articles about government, elections, political parties, legislation, and policy debates",
            "World": "International news about global events, geopolitics, foreign affairs, and diplomatic relations",
        },
        "class_keywords": {
            "Business": ["stock", "CEO", "revenue", "profit", "merger", "quarterly", "Wall Street", "billion"],
            "Entertainment": ["movie", "actor", "album", "Netflix", "celebrity", "box office", "Grammy", "Oscar"],
            "general": ["community", "local", "event", "report", "today", "people"],
            "Health": ["vaccine", "FDA", "clinical trial", "pandemic", "hospital", "disease", "treatment", "WHO"],
            "science": ["NASA", "research", "study", "species", "climate", "discovery", "experiment", "journal"],
            "Sports": ["game", "championship", "goal", "season", "coach", "team", "match", "tournament"],
            "Tech": ["AI", "Google", "Apple", "startup", "software", "data", "app", "chip", "cloud"],
            "Politics": ["president", "Senate", "election", "Congress", "vote", "bill", "campaign", "Democrat", "Republican"],
            "World": ["United Nations", "NATO", "diplomacy", "conflict", "summit", "foreign", "international"],
        },
        "domain_context": "News articles from various publications classified into broad topic categories",
    },
    "cola_grammar": {
        "class_descriptions": {
            "ungrammatical": "A sentence with grammatical errors such as incorrect word order, missing elements, agreement violations, or improper use of syntactic constructions that make it unacceptable to native English speakers",
            "grammatical": "A well-formed English sentence that follows standard grammatical rules including proper word order, agreement, tense consistency, and syntactic structure",
        },
        "class_keywords": {
            "ungrammatical": ["incorrect syntax", "agreement error", "missing subject", "wrong word order", "unacceptable sentence"],
            "grammatical": ["correct syntax", "proper grammar", "well-formed", "acceptable sentence", "native-like"],
        },
        "domain_context": "Linguistically annotated English sentences from published sources, judged for grammatical acceptability by expert linguists in the Corpus of Linguistic Acceptability",
    },
    "trec_question_type": {
        "class_descriptions": {
            "ABBR": "Questions asking what an abbreviation or acronym stands for, or the full form of a shortened expression",
            "ENTY": "Questions asking about a specific entity, thing, substance, product, color, technique, event, invention, or creative work",
            "DESC": "Questions asking for a definition, explanation, description of how something works, or the reason why something happens",
            "HUM": "Questions asking about a specific person, group, organization, or the identity of who did something",
            "LOC": "Questions asking about a physical location, address, country, city, mountain, body of water, or geographic region",
            "NUM": "Questions asking for a numerical answer such as a count, date, age, distance, temperature, price, speed, weight, or percentage",
        },
        "class_keywords": {
            "ABBR": ["stand for", "abbreviation", "short for", "stands for", "acronym", "initials"],
            "ENTY": ["what is", "what are", "which", "name the", "what kind", "what type", "what color"],
            "DESC": ["how", "why", "define", "describe", "explain", "what does", "what causes", "what is the purpose"],
            "HUM": ["who", "whom", "whose", "person", "inventor", "founder", "author", "who was"],
            "LOC": ["where", "city", "country", "state", "continent", "located", "capital", "what country"],
            "NUM": ["how many", "how much", "when", "date", "year", "how old", "how far", "how long", "what year"],
        },
        "domain_context": "Factoid questions from the TREC Question Classification dataset, classified by the type of answer expected such as a person, location, number, entity, description, or abbreviation",
    },
    "financial_sentiment": {
        "class_descriptions": {
            "bearish": "Financial news or social media post expressing pessimism about a stock, market, or economy with expectations of decline, losses, or negative outlook",
            "bullish": "Financial news or social media post expressing optimism about a stock, market, or economy with expectations of growth, gains, or positive outlook",
            "neutral": "Financial news or social media post that reports facts, data, or events without expressing a clear positive or negative opinion on market direction",
        },
        "class_keywords": {
            "bearish": ["crash", "loss", "drop", "sell", "decline", "bear", "downturn", "recession", "plunge", "short"],
            "bullish": ["rally", "gain", "rise", "buy", "surge", "bull", "growth", "breakout", "long", "moon"],
            "neutral": ["reported", "announced", "unchanged", "steady", "flat", "update", "filed", "data", "IPO"],
        },
        "domain_context": "Financial tweets and news headlines about stocks, markets, and economic conditions classified by investor sentiment direction",
    },
    "tweet_irony": {
        "class_descriptions": {
            "not_ironic": "A straightforward tweet where the author means exactly what they write, with no hidden or opposite meaning intended",
            "ironic": "A tweet using irony, sarcasm, or verbal irony where the intended meaning is the opposite of or different from the literal words, often for humorous or critical effect",
        },
        "class_keywords": {
            "not_ironic": ["genuinely", "actually", "really", "sincerely", "truly"],
            "ironic": ["love how", "great job", "thanks so much", "just what I needed", "wow really", "so glad", "what a surprise"],
        },
        "domain_context": "Tweets from social media classified for the presence of verbal irony or sarcasm, where the speaker says one thing but means another",
    },
}


def main():
    encoder = BinaryEncoder()
    print(f"Encoder ready: {encoder.dim}-dim\n")

    for domain_name, updates in IMPROVEMENTS.items():
        path = os.path.join(DATA_DIR, f"{domain_name}.pkl")
        if not os.path.exists(path):
            print(f"  SKIP {domain_name}: no pickle file found")
            continue

        with open(path, "rb") as f:
            domain: DomainDataset = pickle.load(f)

        # Map class descriptions from dict to list, matching domain.class_names order
        if "class_descriptions" in updates:
            desc_dict = updates["class_descriptions"]
            new_descs = []
            for cn in domain.class_names:
                cn_lower = cn.lower()
                if cn in desc_dict:
                    new_descs.append(desc_dict[cn])
                elif cn_lower in desc_dict:
                    new_descs.append(desc_dict[cn_lower])
                else:
                    new_descs.append(f"Category: {cn}")
                    print(f"  WARNING: no description for {domain_name}/{cn}")
            domain.class_descriptions = new_descs

        if "class_keywords" in updates:
            kw_dict = updates["class_keywords"]
            new_kws = []
            for cn in domain.class_names:
                cn_lower = cn.lower()
                if cn in kw_dict:
                    new_kws.append(kw_dict[cn])
                elif cn_lower in kw_dict:
                    new_kws.append(kw_dict[cn_lower])
                else:
                    new_kws.append([])
            domain.class_keywords = new_kws

        if "domain_context" in updates:
            domain.domain_context = updates["domain_context"]

        with open(path, "wb") as f:
            pickle.dump(domain, f)

        print(f"  Updated {domain_name}: {len(domain.class_names)} classes, "
              f"{len(domain.examples_text)} samples")
        for i, cn in enumerate(domain.class_names):
            desc = domain.class_descriptions[i][:80] if i < len(domain.class_descriptions) else "?"
            kws = domain.class_keywords[i][:3] if i < len(domain.class_keywords) else []
            print(f"    {cn}: {desc}... kw={kws}")

    print("\nDone! Re-run training to see effect.")


if __name__ == "__main__":
    main()
