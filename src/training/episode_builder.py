"""
Episodic training pipeline.

Each episode = one domain classification task:
  1. Sample a domain
  2. Assemble codebook from pre-cached fingerprints (choosing a mode: bare/described/few-shot/full)
  3. Sample query batch
  4. Return (query_fps, codebook_fps, codebook_class_ids, query_labels, num_classes)

Codebook fingerprints for labels, descriptions, keywords, and context are pre-computed
once at init time, eliminating the encoder bottleneck during training.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from ..codebook.codebook_builder import EntryType


class CodebookMode(IntEnum):
    BARE = 0          # labels only
    DESCRIBED = 1     # labels + descriptions
    FEW_SHOT = 2      # labels + descriptions + 3-5 examples per class
    FULL = 3          # labels + descriptions + keywords + many examples


@dataclass
class DomainDataset:
    name: str
    num_classes: int
    class_names: list[str]
    class_descriptions: list[str]
    class_keywords: list[list[str]]
    domain_context: str
    examples_text: list[str]      # all example texts
    examples_labels: list[int]    # class ids for each example
    fingerprints: np.ndarray | None = None  # pre-computed int8, shape (N, dim)
    float_embeddings: np.ndarray | None = None  # pre-computed float16, shape (N, dim)

    _class_index: dict[int, list[int]] = field(default=None, repr=False)

    def __post_init__(self):
        self._build_class_index()

    def _build_class_index(self):
        self._class_index = {}
        for i, label in enumerate(self.examples_labels):
            self._class_index.setdefault(label, []).append(i)

    def ensure_index(self):
        """Rebuild class index if missing (e.g. after unpickling)."""
        if self._class_index is None:
            self._build_class_index()

    def get_class_examples(self, class_id: int) -> list[int]:
        """Return indices of examples belonging to class_id."""
        self.ensure_index()
        return self._class_index.get(class_id, [])


@dataclass
class CachedCodebookEntry:
    fingerprint: np.ndarray  # (dim,) int8
    class_id: int            # original class id in domain
    entry_type: int          # EntryType int value
    float_embedding: np.ndarray | None = None  # (dim,) float16


@dataclass
class CachedDomainCodebook:
    """Pre-computed codebook entries for a single domain, grouped by type."""
    label_entries: list[CachedCodebookEntry]       # one per class
    desc_entries: list[CachedCodebookEntry]         # description fragments
    keyword_entries: list[CachedCodebookEntry]      # keyword anchors
    context_entries: list[CachedCodebookEntry]       # domain context fragments


@dataclass
class Episode:
    query_fps: np.ndarray          # (B, dim) int8
    query_labels: np.ndarray       # (B,) int32
    codebook_fps: np.ndarray       # (C, dim) int8
    codebook_class_ids: np.ndarray # (C,) int32
    codebook_entry_types: np.ndarray  # (C,) int32
    num_classes: int
    domain_name: str
    codebook_mode: CodebookMode
    query_float_embs: np.ndarray | None = None     # (B, dim) float16
    codebook_float_embs: np.ndarray | None = None  # (C, dim) float16


DOMAIN_TASK_TYPES: dict[str, str] = {
    "imdb_sentiment": "sentiment", "rotten_tomatoes": "sentiment",
    "sst2": "sentiment", "sst5_fine": "sentiment", "sst5_sentiment": "sentiment",
    "tweet_sentiment": "sentiment", "yelp_polarity": "sentiment",
    "app_reviews": "sentiment", "tweet_emotion": "sentiment", "emotion": "sentiment",
    "ag_news": "topic", "dbpedia_14": "topic", "amazon_categories": "topic",
    "snli": "nli", "qnli": "nli", "wnli": "nli", "mrpc_paraphrase": "nli",
    "banking77": "intent", "sms_spam": "intent",
    "tweet_emoji": "other", "tweet_hate": "other", "tweet_offensive": "other",
}


class EpisodeBuilder:
    """Builds training episodes from a pool of domain datasets with pre-cached codebooks."""

    def __init__(
        self,
        encoder,
        codebook_builder,
        domains: list[DomainDataset],
        queries_per_episode: int = 32,
        rng_seed: int = 42,
        balanced_sampling: bool = False,
    ):
        self.encoder = encoder
        self.codebook_builder = codebook_builder
        self.domains = domains
        self.queries_per_episode = queries_per_episode
        self.rng = random.Random(rng_seed)
        self.balanced_sampling = balanced_sampling

        self._domain_by_name: dict[str, DomainDataset] = {d.name: d for d in domains}
        self._type_to_domains: dict[str, list[DomainDataset]] = {}
        if balanced_sampling:
            for domain in domains:
                ttype = DOMAIN_TASK_TYPES.get(domain.name, "other")
                self._type_to_domains.setdefault(ttype, []).append(domain)
            self._task_types = list(self._type_to_domains.keys())
            print(f"  Task-type balanced sampling: {', '.join(f'{t}({len(ds)})' for t, ds in self._type_to_domains.items())}")

        self._cache: dict[str, CachedDomainCodebook] = {}
        self._precompute_codebooks()

    def _precompute_codebooks(self):
        """Pre-compute all codebook fingerprints for every domain. Called once at init."""
        t0 = time.time()
        for domain in self.domains:
            domain.ensure_index()
            present = sorted(domain._class_index.keys())
            cache = CachedDomainCodebook(
                label_entries=[], desc_entries=[], keyword_entries=[], context_entries=[]
            )

            def _encode_with_float(texts):
                """Encode texts, returning both int8 fingerprints and float16 embeddings."""
                float_embs = self.encoder.encode_float(texts)
                int8_fps = self.encoder.quantize(float_embs)
                return int8_fps, float_embs.astype(np.float16)

            # Label fingerprints (one per class)
            label_texts = []
            label_cids = []
            for cid in present:
                name = domain.class_names[cid] if cid < len(domain.class_names) else f"class_{cid}"
                label_texts.append(name)
                label_cids.append(cid)
            if label_texts:
                fps, floats = _encode_with_float(label_texts)
                for fp, fl, cid in zip(fps, floats, label_cids):
                    cache.label_entries.append(
                        CachedCodebookEntry(fp, cid, int(EntryType.LABEL), fl)
                    )

            # Description fingerprints
            from ..codebook.codebook_builder import split_description
            desc_texts = []
            desc_cids = []
            for cid in present:
                if cid < len(domain.class_descriptions) and domain.class_descriptions[cid]:
                    parts = split_description(domain.class_descriptions[cid])
                    for p in parts:
                        desc_texts.append(p)
                        desc_cids.append(cid)
            if desc_texts:
                fps, floats = _encode_with_float(desc_texts)
                for fp, fl, cid in zip(fps, floats, desc_cids):
                    cache.desc_entries.append(
                        CachedCodebookEntry(fp, cid, int(EntryType.DESCRIPTION), fl)
                    )

            # Keyword fingerprints
            kw_texts = []
            kw_cids = []
            for cid in present:
                if cid < len(domain.class_keywords) and domain.class_keywords[cid]:
                    for kw in domain.class_keywords[cid]:
                        kw_texts.append(kw)
                        kw_cids.append(cid)
            if kw_texts:
                fps, floats = _encode_with_float(kw_texts)
                for fp, fl, cid in zip(fps, floats, kw_cids):
                    cache.keyword_entries.append(
                        CachedCodebookEntry(fp, cid, int(EntryType.KEYWORD), fl)
                    )

            # Context fingerprints
            if domain.domain_context:
                parts = split_description(domain.domain_context)
                if parts:
                    fps, floats = _encode_with_float(parts)
                    for fp, fl in zip(fps, floats):
                        cache.context_entries.append(
                            CachedCodebookEntry(fp, -1, int(EntryType.CONTEXT), fl)
                        )

            self._cache[domain.name] = cache

        elapsed = time.time() - t0
        print(f"  Codebook cache built for {len(self.domains)} domains in {elapsed:.1f}s")

    def build_episode(
        self,
        difficulty: float = 0.5,
    ) -> Episode:
        """Build a single training episode from cached codebook entries (no encoder calls)."""
        if self.balanced_sampling and self._task_types:
            task_type = self.rng.choice(self._task_types)
            domain = self.rng.choice(self._type_to_domains[task_type])
        else:
            domain = self.rng.choice(self.domains)
        # NOTE: balanced_sampling defaults to True but can be disabled for A/B testing
        cache = self._cache[domain.name]

        active_classes = self._get_active_classes(domain)
        num_classes = len(active_classes)
        label_remap = {orig: new for new, orig in enumerate(active_classes)}
        active_set = set(active_classes)

        mode = self._select_mode(difficulty)

        # Assemble codebook from cached entries (no encoder calls)
        fps_list = []
        float_list = []
        cids_list = []
        types_list = []
        has_floats = True

        def _append_entry(entry, cid):
            nonlocal has_floats
            fps_list.append(entry.fingerprint)
            cids_list.append(cid)
            types_list.append(entry.entry_type)
            if entry.float_embedding is not None:
                float_list.append(entry.float_embedding)
            else:
                has_floats = False

        # Always include labels for active classes
        for entry in cache.label_entries:
            if entry.class_id in active_set:
                _append_entry(entry, label_remap[entry.class_id])

        # DESCRIBED+: add descriptions and context
        if mode >= CodebookMode.DESCRIBED:
            for entry in cache.desc_entries:
                if entry.class_id in active_set:
                    _append_entry(entry, label_remap[entry.class_id])
            for entry in cache.context_entries:
                _append_entry(entry, -1)

        # FULL: add keywords
        if mode >= CodebookMode.FULL:
            for entry in cache.keyword_entries:
                if entry.class_id in active_set:
                    _append_entry(entry, label_remap[entry.class_id])

        # FEW_SHOT+: add example support fingerprints (from pre-computed domain fps)
        if mode >= CodebookMode.FEW_SHOT:
            shots = 5 if mode == CodebookMode.FULL else 3
            support_indices = self._sample_support_from(domain, active_classes, shots)
            for idx in support_indices:
                fps_list.append(domain.fingerprints[idx])
                cids_list.append(label_remap[domain.examples_labels[idx]])
                types_list.append(int(EntryType.EXAMPLE))
                if domain.float_embeddings is not None:
                    float_list.append(domain.float_embeddings[idx])
                else:
                    has_floats = False
        else:
            support_indices = []

        if not fps_list:
            for entry in cache.label_entries:
                _append_entry(entry, 0)

        codebook_fps = np.stack(fps_list)
        codebook_cids = np.array(cids_list, dtype=np.int32)
        codebook_types = np.array(types_list, dtype=np.int32)
        codebook_floats = np.stack(float_list) if has_floats and float_list else None

        # Sample queries
        query_indices = self._sample_queries_from(
            domain, active_classes, exclude=set(support_indices)
        )
        query_fps = domain.fingerprints[query_indices]
        query_labels = np.array(
            [label_remap[domain.examples_labels[i]] for i in query_indices], dtype=np.int32
        )
        query_floats = None
        if domain.float_embeddings is not None:
            query_floats = domain.float_embeddings[query_indices]

        return Episode(
            query_fps=query_fps,
            query_labels=query_labels,
            codebook_fps=codebook_fps,
            codebook_class_ids=codebook_cids,
            codebook_entry_types=codebook_types,
            num_classes=num_classes,
            domain_name=domain.name,
            codebook_mode=mode,
            query_float_embs=query_floats,
            codebook_float_embs=codebook_floats,
        )

    def _get_active_classes(self, domain: DomainDataset, max_classes: int = 30) -> list[int]:
        """Get active classes. Subsample if domain has too many."""
        domain.ensure_index()
        present = sorted(domain._class_index.keys())
        if len(present) <= max_classes:
            return present
        return sorted(self.rng.sample(present, max_classes))

    def _select_mode(self, difficulty: float) -> CodebookMode:
        """Curriculum: easier modes at low difficulty, harder at high.
        
        BARE mode is critical regularization -- prevents over-dependence on 
        descriptions and forces robustness with minimal info.
        """
        if difficulty < 0.25:
            return CodebookMode.FULL
        elif difficulty < 0.5:
            weights = [0.1, 0.2, 0.3, 0.4]
        elif difficulty < 0.75:
            weights = [0.2, 0.3, 0.3, 0.2]
        else:
            weights = [0.4, 0.3, 0.2, 0.1]
        modes = list(CodebookMode)
        return self.rng.choices(modes, weights=weights)[0]

    def _sample_support_from(
        self, domain: DomainDataset, active_classes: list[int], shots: int
    ) -> list[int]:
        """Sample balanced support examples from active classes."""
        support = []
        for c in active_classes:
            class_indices = domain.get_class_examples(c)
            k = min(shots, len(class_indices))
            if k > 0:
                support.extend(self.rng.sample(class_indices, k))
        return support

    def _sample_queries_from(
        self,
        domain: DomainDataset,
        active_classes: list[int],
        exclude: set[int] | None = None,
    ) -> list[int]:
        """Sample query batch from active classes, avoiding support set overlap."""
        exclude = exclude or set()
        active_set = set(active_classes)
        available = [
            i for i in range(len(domain.examples_text))
            if i not in exclude and domain.examples_labels[i] in active_set
        ]
        k = min(self.queries_per_episode, len(available))
        return self.rng.sample(available, k)
