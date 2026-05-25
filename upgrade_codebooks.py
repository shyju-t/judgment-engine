"""
Upgrade codebook descriptions and keywords for all domains.

Current descriptions are generic (e.g., "A negative movie review"). This script
replaces them with rich, discriminative descriptions that help the engine
distinguish between similar-sounding classes across different domains.

Key principles:
  1. Descriptions should mention what makes THIS class unique vs siblings
  2. Include domain-specific vocabulary and typical patterns
  3. Keywords should be concrete, not abstract
  4. Domain context should be informative about the data source and task
"""

from __future__ import annotations

import os
import pickle

from src.training.episode_builder import DomainDataset

DATA_DIR = "data/domains_int8_v2"

UPGRADES = {
    # === TRAINING DOMAINS ===

    "ag_news": {
        "class_descriptions": [
            "International and world news covering geopolitics, diplomacy, armed conflicts, elections, trade agreements, natural disasters, and diplomatic relations between nations",
            "Sports news about professional and amateur athletic competitions, player transfers, tournament results, league standings, Olympic events, and team management decisions",
            "Business and financial news about corporate earnings, stock market movements, mergers and acquisitions, economic policy, trade deals, and industry trends",
            "Science and technology news about research breakthroughs, new gadgets and software releases, space exploration, medical advances, and patent filings",
        ],
        "class_keywords": [
            ["president", "government", "war", "UN", "elections", "minister", "treaty", "troops", "diplomat", "summit"],
            ["game", "team", "championship", "coach", "player", "score", "season", "match", "tournament", "medal"],
            ["stock", "CEO", "profit", "merger", "market", "billion", "revenue", "earnings", "shares", "company"],
            ["research", "NASA", "software", "patent", "internet", "device", "study", "satellite", "genome", "AI"],
        ],
        "domain_context": "News articles from major wire services (Reuters, AP) classified into four broad topic categories",
    },

    "imdb_sentiment": {
        "class_descriptions": [
            "A movie review expressing dissatisfaction with the film, criticizing elements like weak plot, poor acting, confusing direction, or lack of entertainment value, often using words like 'boring', 'waste', or 'disappointing'",
            "A movie review praising the film's qualities such as compelling story, strong performances, skilled direction, or emotional impact, often using words like 'brilliant', 'masterpiece', or 'must-see'",
        ],
        "class_keywords": [
            ["terrible", "boring", "waste", "awful", "worst", "disappointing", "bad", "poorly", "dull", "unwatchable"],
            ["excellent", "amazing", "loved", "great", "masterpiece", "wonderful", "best", "outstanding", "superb", "must-see"],
        ],
        "domain_context": "Long-form movie reviews from the Internet Movie Database where viewers share detailed opinions about films they watched",
    },

    "sst2": {
        "class_descriptions": [
            "A single sentence from a movie review expressing negative judgment about a film through criticism, disappointment, or unfavorable comparison",
            "A single sentence from a movie review expressing positive judgment about a film through praise, enthusiasm, or favorable assessment",
        ],
    },

    "rotten_tomatoes": {
        "class_descriptions": [
            "A short professional movie critic's review snippet expressing negative evaluation, pointing out flaws in storytelling, performances, or execution",
            "A short professional movie critic's review snippet expressing positive evaluation, highlighting strengths in storytelling, performances, or artistic merit",
        ],
    },

    "emotion": {
        "class_descriptions": [
            "Text expressing sadness, grief, loss, loneliness, or melancholy -- the feeling of something missing or a painful absence",
            "Text expressing joy, happiness, excitement, celebration, or delight -- the feeling of something wonderful happening",
            "Text expressing love, deep affection, tenderness, devotion, or romantic attachment toward someone",
            "Text expressing anger, rage, frustration, or resentment -- the feeling of injustice or violation of boundaries",
            "Text expressing fear, anxiety, worry, dread, or nervousness about potential threats or uncertain outcomes",
            "Text expressing surprise, shock, astonishment, or disbelief about something unexpected or unforeseen",
        ],
        "domain_context": "Short informal English texts labeled with the single dominant emotion being expressed by the writer",
    },

    "banking77": {
        "domain_context": "Real customer service messages sent to a digital-only bank's support system, covering account management, payments, cards, transfers, and verification -- 77 fine-grained intent categories",
    },

    "dbpedia_14": {
        "class_descriptions": [
            "Wikipedia article about a commercial business organization, corporation, startup, or company, typically mentioning founding date, headquarters, products, and industry",
            "Wikipedia article about a university, college, school, or academic institution, typically mentioning founding, location, enrollment, and academic programs",
            "Wikipedia article about a creative professional such as a musician, painter, actor, or writer, typically mentioning their works, style, and career highlights",
            "Wikipedia article about a sports player or competitive athlete, typically mentioning teams played for, career statistics, and competitive achievements",
            "Wikipedia article about a political figure, government official, or public office holder, mentioning elections, positions held, and political career",
            "Wikipedia article about a vehicle, aircraft, ship, train, or other mode of transportation, mentioning specifications, manufacturer, and service history",
            "Wikipedia article about a physical structure such as a church, bridge, stadium, or skyscraper, mentioning architecture, construction, and location",
            "Wikipedia article about a geographical feature such as a mountain, river, lake, island, or nature reserve, mentioning coordinates, dimensions, and ecology",
            "Wikipedia article about a small settlement, village, or rural community, typically mentioning population census data, administrative division, and location",
            "Wikipedia article about an animal species including mammals, birds, reptiles, fish, and insects, mentioning taxonomy, habitat, behavior, and conservation status",
            "Wikipedia article about a plant species including trees, flowers, ferns, and algae, mentioning taxonomy, native range, morphology, and uses",
            "Wikipedia article about a music album or EP, mentioning track listing, release date, record label, chart performance, and critical reception",
            "Wikipedia article about a feature film or documentary, mentioning plot summary, cast, director, box office performance, and critical reception",
            "Wikipedia article about a written work such as a book, novel, poem, or academic paper, mentioning author, publication date, genre, and synopsis",
        ],
        "domain_context": "Abstracts from Wikipedia articles classified according to the DBpedia ontology into 14 entity type categories",
    },

    "sms_spam": {
        "class_descriptions": [
            "A genuine personal text message between real people, discussing everyday topics like plans, greetings, questions, or casual conversation",
            "An unsolicited commercial or fraudulent text message trying to sell products, claim fake prizes, extract personal information, or direct the recipient to click a link",
        ],
        "class_keywords": [
            ["hey", "thanks", "okay", "see you", "call me", "sorry", "later", "home", "coming"],
            ["free", "win", "prize", "click", "claim", "urgent", "congratulations", "offer", "£", "txt", "reply"],
        ],
    },

    "tweet_hate": {
        "class_descriptions": [
            "A tweet that discusses topics normally without targeting or dehumanizing any demographic group, even if the language is informal or critical",
            "A tweet containing hate speech that attacks, dehumanizes, or calls for violence against people based on their race, ethnicity, religion, gender, sexual orientation, or disability",
        ],
    },

    "tweet_offensive": {
        "class_descriptions": [
            "A tweet using civil or neutral language without personal attacks, insults, profanity directed at individuals, or deliberately demeaning expressions",
            "A tweet containing offensive language including personal insults, profanity targeted at individuals, deliberately demeaning expressions, or vulgar attacks",
        ],
    },

    "tweet_sentiment": {
        "class_descriptions": [
            "A tweet expressing negative emotion such as dissatisfaction, complaint, anger, disappointment, or criticism about a person, event, or situation",
            "A tweet that is emotionally neutral, informational, or factual, reporting events or sharing content without expressing personal sentiment",
            "A tweet expressing positive emotion such as happiness, gratitude, excitement, satisfaction, or praise about a person, event, or situation",
        ],
    },

    "tweet_emotion": {
        "class_descriptions": [
            "A tweet where the dominant emotion is anger -- expressing outrage, frustration, irritation, or indignation about something perceived as wrong or unjust",
            "A tweet where the dominant emotion is joy -- expressing happiness, delight, celebration, amusement, or satisfaction about something good",
            "A tweet where the dominant emotion is optimism -- expressing hope, confidence, excitement about the future, or positive anticipation of upcoming events",
            "A tweet where the dominant emotion is sadness -- expressing grief, disappointment, loss, loneliness, or emotional pain",
        ],
    },

    "snli": {
        "class_descriptions": [
            "The hypothesis is necessarily true given the premise -- the premise directly supports or logically implies the hypothesis with no reasonable alternative interpretation",
            "The hypothesis could be true or false given the premise -- the premise neither supports nor contradicts the hypothesis, and additional information is needed",
            "The hypothesis cannot be true if the premise is true -- the premise and hypothesis express incompatible or directly opposing facts",
        ],
        "domain_context": "Pairs of sentences from image captions judged for whether the premise logically entails, is neutral to, or contradicts the hypothesis",
    },

    "mrpc_paraphrase": {
        "class_descriptions": [
            "Two news sentences that discuss related topics but convey different specific information, facts, or perspectives -- they are NOT semantically equivalent",
            "Two news sentences that express essentially the same meaning using different wording or sentence structure -- they ARE semantically equivalent paraphrases",
        ],
        "domain_context": "Pairs of sentences from online news sources judged for whether they are paraphrases expressing the same underlying meaning",
    },

    "qnli": {
        "class_descriptions": [
            "The sentence contains information that directly answers or satisfactorily addresses the question being asked",
            "The sentence does not contain information that answers the question -- it may be on a related topic but does not address the specific question",
        ],
        "domain_context": "Question-sentence pairs from Wikipedia, judged for whether the sentence contains the answer to the question",
    },

    "yelp_polarity": {
        "class_descriptions": [
            "A 1-star Yelp review expressing extreme dissatisfaction with a terrible experience, usually describing rude service, disgusting food, or a completely unacceptable visit",
            "A 2-star Yelp review expressing mostly negative feelings with specific complaints about below-average quality, noting a few tolerable but ultimately disappointing aspects",
            "A 3-star Yelp review expressing a mixed or average experience, acknowledging both positive and negative aspects, neither recommending nor discouraging the business",
            "A 4-star Yelp review expressing a mostly positive experience with minor imperfections, generally recommending the business while noting small areas for improvement",
            "A 5-star Yelp review expressing an outstanding experience with enthusiastic recommendation, praising exceptional quality, service, atmosphere, or value",
        ],
    },

    "amazon_categories": {
        "class_descriptions": [
            "An Amazon product review that describes the actual experience with the product as it is, stating factual observations about what happened when using or receiving it",
            "An Amazon product review containing hypothetical, wishful, or counterfactual language about what the product could or should have been, or speculating about alternative outcomes",
        ],
    },

    "tweet_emoji": {
        "domain_context": "Tweets where the task is to predict which emoji best captures the tweet's emotional tone, covering 20 emoji categories from love to sarcasm",
    },

    # === EVAL DOMAINS ===

    "financial_sentiment": {
        "class_descriptions": [
            "A financial news sentence conveying negative outlook -- reporting losses, revenue declines, layoffs, downgrades, legal troubles, market crashes, or deteriorating business conditions",
            "A financial news sentence that is factually descriptive and neutral -- reporting events, appointments, figures, or operations without implying positive or negative market impact",
            "A financial news sentence conveying positive outlook -- reporting profit growth, revenue increases, successful launches, upgrades, market gains, or improving business conditions",
        ],
        "class_keywords": [
            ["loss", "decline", "fell", "decreased", "downturn", "layoffs", "closure", "bankruptcy", "writedown", "slump"],
            ["reported", "announced", "according", "stated", "million", "EUR", "appointed", "agreement", "plans to"],
            ["growth", "profit", "rose", "increased", "strong", "improved", "record", "exceeded", "upgrade", "expansion"],
        ],
        "domain_context": "Sentences from financial news articles and press releases, classified by whether they indicate positive, negative, or neutral market sentiment for the company discussed",
    },

    # class order: Entertainment, science, Health, Politics, Sports, World, Tech, Business
    "news_category": {
        "class_descriptions": [
            "A HuffPost article about entertainment including movies, TV shows, music, celebrities, books, awards shows, and pop culture",
            "A HuffPost article about science including scientific discoveries, research findings, space exploration, environmental science, and natural phenomena",
            "A HuffPost article about health, wellness, fitness, mental health, medical conditions, nutrition, exercise, or healthcare policy",
            "A HuffPost article about U.S. or international politics, government policy, elections, legislation, political parties, and partisan debate",
            "A HuffPost article about sports including professional leagues, college athletics, athletes, games, tournaments, and sports business",
            "A HuffPost article about international news, world events, foreign policy, global conflicts, international organizations, and cross-border issues",
            "A HuffPost article about technology, internet culture, social media, apps, gadgets, cybersecurity, AI, and digital trends",
            "A HuffPost article about business, economics, finance, markets, companies, trade, jobs, real estate, or economic policy",
        ],
        "class_keywords": [
            ["movie", "show", "star", "award", "music", "celebrity", "film", "album", "Netflix", "season"],
            ["research", "scientists", "NASA", "climate", "discovery", "species", "space", "earth", "study"],
            ["health", "study", "patients", "exercise", "mental", "disease", "doctors", "wellness", "diet", "medical"],
            ["Trump", "Biden", "Congress", "GOP", "Democrat", "Republican", "Senate", "White House", "election", "vote"],
            ["game", "team", "season", "player", "coach", "NFL", "NBA", "championship", "win", "score"],
            ["country", "president", "minister", "war", "peace", "refugees", "UN", "sanctions", "crisis", "allies"],
            ["app", "data", "internet", "Google", "Apple", "Facebook", "hack", "AI", "software", "digital"],
            ["company", "market", "stock", "CEO", "billion", "revenue", "jobs", "economy", "trade", "growth"],
        ],
        "domain_context": "HuffPost news article headlines and short descriptions classified into 8 editorial section categories",
    },

    "cola_grammar": {
        "class_descriptions": [
            "An English sentence that is grammatically unacceptable -- containing structural errors like wrong word order, agreement violations, island constraint violations, or impossible syntactic constructions that native speakers would reject",
            "An English sentence that is grammatically acceptable -- structurally well-formed according to English syntax rules, regardless of whether the meaning is strange or unusual",
        ],
        "class_keywords": [
            ["seems wrong", "sounds odd", "unnatural", "agreement error", "missing element"],
            ["natural", "well-formed", "correct", "standard English", "proper grammar"],
        ],
        "domain_context": "Isolated English sentences from linguistics publications, judged by expert linguists for syntactic acceptability regardless of semantic plausibility",
    },

    "trec_question_type": {
        "class_descriptions": [
            "A question asking about an abbreviation or what an acronym stands for, expecting an expanded form as the answer",
            "A question asking about a specific entity such as a thing, substance, event, product, invention, or technique",
            "A question seeking a description, explanation, definition, or reason for something, often starting with 'how' or 'why'",
            "A question asking about a person, group, or organization, expecting a human name or title as the answer",
            "A question asking about a geographical place, city, country, address, or physical location",
            "A question asking for a numerical answer including dates, counts, measurements, percentages, ages, or time durations",
        ],
        "class_keywords": [
            ["stand for", "abbreviation", "short for", "stands for", "acronym"],
            ["what is", "what are", "which", "name the", "what kind"],
            ["how", "why", "describe", "explain", "what does", "what causes"],
            ["who", "whom", "whose", "person", "inventor", "founder", "author"],
            ["where", "city", "country", "state", "continent", "located", "capital"],
            ["how many", "how much", "when", "date", "year", "how old", "percentage"],
        ],
        "domain_context": "Factoid questions from the TREC dataset classified by the type of answer expected -- abbreviation, entity, description, human, location, or number",
    },

    "tweet_irony": {
        "class_descriptions": [
            "A tweet that communicates its intended meaning directly and literally -- the words mean exactly what they say without hidden sarcasm or reversed intent",
            "A tweet that uses irony or sarcasm where the surface meaning is opposite to the intended meaning -- typically using exaggerated positivity to express negativity, or stating something obviously false for rhetorical effect",
        ],
        "class_keywords": [
            ["directly", "literally", "sincere", "genuine", "straightforward"],
            ["yeah right", "love how", "great job", "thanks a lot", "so glad", "just wonderful", "oh joy"],
        ],
        "domain_context": "Tweets annotated for the presence of verbal irony or sarcasm, where the speaker's intended meaning differs from the literal interpretation of their words",
    },
}


def main():
    upgraded = 0
    skipped = 0

    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith(".pkl"):
            continue

        path = os.path.join(DATA_DIR, fname)
        with open(path, "rb") as f:
            domain: DomainDataset = pickle.load(f)

        name = domain.name
        if name not in UPGRADES:
            skipped += 1
            continue

        spec = UPGRADES[name]
        changes = []

        if "class_descriptions" in spec:
            domain.class_descriptions = spec["class_descriptions"]
            changes.append(f"descriptions({len(spec['class_descriptions'])})")

        if "class_keywords" in spec:
            domain.class_keywords = spec["class_keywords"]
            changes.append(f"keywords({len(spec['class_keywords'])})")

        if "domain_context" in spec:
            domain.domain_context = spec["domain_context"]
            changes.append("context")

        with open(path, "wb") as f:
            pickle.dump(domain, f)

        print(f"  {name}: upgraded [{', '.join(changes)}]")
        upgraded += 1

    print(f"\nUpgraded {upgraded} domains, skipped {skipped}")


if __name__ == "__main__":
    main()
