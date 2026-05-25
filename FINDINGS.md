# Universal Judgment Engine: Separating Knowledge from Reasoning in Tiny Models

## Abstract

We investigate whether classification *knowledge* (what defines each class) can be cleanly separated from classification *reasoning* (how to make decisions given evidence) in a tiny neural architecture. We propose the **Universal Judgment Engine**, a 0.43M-parameter model that receives pre-computed codebook entries representing domain knowledge and learns a domain-agnostic judgment process. Through iterative improvements -- from binary to calibrated int8 quantization, entry-type awareness, DRIFT-inspired query-conditioned projection, encoder upgrades, a trainable embedding adapter, retrieval tuning (K=64), and training domain diversification -- the engine achieves **0.467 best average zero-shot accuracy** across 6 held-out classification domains (v6), reaching **0.732 on financial sentiment** (exceeding DeBERTa-v3-base by 14%) and **0.612 on 8-class news categorization** with the adapter. In v7, adding a product categorization training domain tripled search query classification from 16.4% to 50.9% with negligible held-out regression, demonstrating that the engine generalizes within task families but needs exposure to each task family during training. Our exploration of encoder adaptation reveals a fundamental trade-off between structural classification and sentiment analysis in global embedding transformations.

---

## 1. Research Question

**Can we build a tiny model (~0.4M params) that learns universal "classification intuition" -- the ability to make judgments given any domain's knowledge codebook -- without being trained on the target domain?**

This explores a fundamental question in SLM research: whether knowledge and reasoning can be separated so that:
- Knowledge is stored as compact domain codebooks (quantized fingerprints)
- Reasoning is handled by a small, transferable engine
- New domains require only a codebook, not retraining

## 2. Architecture

### 2.1 System Overview

```
Text -> [Frozen Encoder (15-22M)] -> float384 -> [Optional Adapter (0.2M)]
                                        |                    |
                                   [int8 quant]      [adapted float]
                                        |                    |
                                 [L1 Retrieval]    [Engine input]
                                        |                    |
                     [Universal Judgment Engine v3 (0.43M trainable)]
                            |-- QueryProjector: DRIFT-inspired residual projection
                            |-- InputProjection + 16-dim type embeddings
                            |-- Gated Local Processing (LFM2-inspired)
                            |-- CfC Deliberation (Liquid Neural Network-inspired)
                            |-- Cross-Attention
                            |-- Prototypical Decision
                                        |
                                 Class prediction
```

**Total system**: ~15-22M frozen encoder + 0.43-0.63M trainable.

### 2.2 Knowledge Representation: Quantized Codebooks

Each domain's knowledge is encoded as a codebook of 384-dimensional int8 fingerprints using calibrated per-dimension quantization.

**Quantization evolution**:
- **Binary (v1)**: sign(x) -> {0, 1}, Hamming distance -- fast but lossy
- **Fixed int8**: global scale factor of 200 -- better but wastes range
- **Calibrated int8 (v2)**: per-dimension min/max from calibration set, maps each dimension to full [-128, 127] range -- best fidelity

Codebook entry types:
- **Label** (type 0): class name encoded as fingerprint
- **Description** (type 1): class description fragments
- **Keyword** (type 2): domain-specific anchor terms
- **Context** (type 3): domain context information
- **Example** (type 4): labeled example fingerprints (for few-shot modes)

### 2.3 Judgment Engine v3 Components

| Component | Parameters | Purpose |
|-----------|-----------|---------|
| QueryProjector | 49K | DRIFT-inspired residual query-conditioned modulation |
| Input Projection + Type Embed | 103K | Fingerprints + 16-dim type embedding -> dense |
| Gated Local Processing | 132K | Input-dependent relevance filtering (LFM2-inspired) |
| CfC Deliberation | 99K | Adaptive "thinking time" (Liquid Neural Network-inspired) |
| Cross-Attention | 66K | Inter-entry relationship reasoning |
| Prototypical Decision | 17K | Distance-based class scoring with temperature calibration |
| **Engine Total** | **431K** | |
| *Optional: EmbeddingAdapter* | *197K* | *Residual MLP between encoder and engine* |

### 2.4 DRIFT-Inspired Query-Conditioned Projection (v3)

Inspired by DRIFT (Decoupled Reasoning with Implicit Fact Tokens), the **QueryProjector** learns a query-dependent modulation of all fingerprint representations:

```
modulation = tanh(MLP(query_fp))           # what to emphasize for this query
q_enriched = query_fp + α · modulation     # enriched query representation
e_enriched = entry_fps + α · modulation    # entries viewed through query's lens
```

**Critical design decisions**:
- **Residual, not replacing**: The modulation is *added* to fingerprints, preserving original information
- **Learned alpha (init=0.1)**: Allows the model to start near the v2 baseline
- **Original distances preserved**: The retriever's L1 distances drive distance-based weighting

### 2.5 Trainable Embedding Adapter

The optional **EmbeddingAdapter** sits between the frozen encoder's float output and the judgment engine. It learns a residual transformation (384 -> 256 -> 384 bottleneck + residual) that reshapes the embedding space for classification:

```
adapted = original + α · MLP(original)    # α initialized to 0.1
```

Retrieval still uses pre-computed int8 fingerprints for speed. The adapter transforms float embeddings of the top-K retrieved entries before feeding them to the engine.

### 2.6 Training: Episodic Meta-Learning

Training uses episodic meta-learning across 23 diverse classification domains:
- Each episode samples one domain, builds a codebook, and classifies a query batch
- Codebook mode is curriculum-scheduled (full -> described -> bare)
- Composite loss: cross-entropy + confidence penalty + margin loss
- BARE mode acts as regularization (see Section 3.7)

## 3. Experimental Results

### 3.1 Architecture Evolution

| Configuration | Params | Best Eval Avg | Notes |
|---|---|---|---|
| v1 + binary | 380K | 0.391 | Baseline |
| v1 + int8 (fixed scale) | 380K | 0.432 | +10% from int8 |
| v2 (16-dim type embed) + calibrated int8 | 382K | 0.430 | Solid v2 baseline |
| v3 (QueryProjector, distance recompute) | 530K | 0.421 | Recomputing distances hurts |
| **v3 (residual + original dists) + L3 encoder** | **431K** | **0.441** | **Best overall average** |
| v3 + L6 encoder (no adapter) | 431K | 0.437 | Better on structural tasks |
| v3 + L6 encoder + adapter | 628K | 0.439 | Best on news_category |

### 3.2 Encoder Comparison: L3 vs L6

Upgrading from `paraphrase-MiniLM-L3-v2` (15M, 3 layers) to `all-MiniLM-L6-v2` (22M, 6 layers) -- same 384-dim output, drop-in replacement:

| Domain | L3 (15M) Peak | L6 (22M) Peak | Change |
|--------|--------------|--------------|--------|
| cola_grammar | 0.616 | **0.664** | **+7.8%** |
| financial_sentiment | **0.732** | 0.648 | -11.5% |
| news_category | **0.476** | 0.454 | -4.6% |
| trec_coarse | 0.266 | **0.310** | **+16.5%** |
| trec_question_type | 0.178 | **0.246** | **+38.2%** |
| tweet_irony | 0.542 | 0.538 | ~same |

**Finding**: The L6 encoder dramatically improves structural/semantic tasks (trec_question_type +38%, trec_coarse +16%, cola +8%) but regresses on financial_sentiment. Different encoder models have different strengths -- L3's embedding space happens to separate financial sentiment terms well, while L6 better captures structural question-type distinctions.

### 3.3 Embedding Adapter Impact

Adding the trainable adapter (197K params) on top of the L6 encoder:

| Domain | L6 No Adapter | L6 + Adapter | Change |
|--------|--------------|-------------|--------|
| cola_grammar | 0.664 | **0.696** | +4.8% |
| financial_sentiment | 0.648 | 0.294 | **-54.6%** |
| **news_category** | 0.454 | **0.612** | **+34.8%** |
| trec_coarse | 0.310 | **0.348** | +12.3% |
| trec_question_type | **0.246** | 0.248 | ~same |
| tweet_irony | 0.538 | 0.540 | ~same |

**The adapter reveals a fundamental trade-off**: it dramatically improves structural classification (news_category 0.612 is our all-time best by a wide margin -- 95% of DeBERTa) but catastrophically hurts sentiment analysis. The adapter learns a global embedding transformation optimized for the average training domain (mostly topical/structural classification), which suppresses the subtle affect dimensions needed for financial sentiment.

This is a key finding: **a single global embedding adapter cannot serve all task types**. Structural classification and sentiment analysis require different emphasis on the embedding space.

### 3.4 Best Results Per Domain (Across All Configurations)

| Domain | Classes | Best Accuracy | Configuration | DeBERTa (184M) |
|--------|---------|--------------|---------------|----------------|
| cola_grammar | 2 | **0.696** | L6 + adapter | 0.655 |
| financial_sentiment | 3 | **0.732** | L3 + v3 | 0.640 |
| **news_category** | **8** | **0.612** | **L6 + adapter** | **0.645** |
| trec_coarse | 6 | **0.348** | L6 + adapter | -- |
| trec_question_type | 6 | **0.248** | L6 + adapter | 0.160 |
| tweet_irony | 2 | **0.542** | L3 + v3 | 0.530 |

The engine **exceeds DeBERTa-v3-base on 4 of 5 comparable domains** when using the best configuration per task. The catch: no single configuration achieves this -- the best config differs by task type.

### 3.5 Ablation Study

Each component removed independently, trained for 20K episodes:

| Variant | Params | Best Avg | Drop |
|---------|--------|----------|------|
| Full model | 380K | **0.434** | -- |
| No CfC | 281K | 0.399 | -8.1% |
| No Cross-Attn | 313K | 0.387 | -10.8% |
| **No Gating** | 314K | **0.375** | **-13.6%** |
| No Prototypical | 396K | 0.390 | -10.1% |

### 3.6 Progressive Codebook Enrichment

| Mode | Description | Avg Accuracy |
|------|-------------|-------------|
| Bare | Class names only | 0.372 |
| Described | + class descriptions + context | 0.405 (+9%) |
| **Keywords** | **+ keyword anchors** | **0.425 (+14%)** |
| Few-shot | + 3 examples per class | 0.394 (+6%) |
| Full | + keywords + 5 examples | 0.393 (+6%) |

### 3.7 Curriculum: BARE Mode as Regularization

| Curriculum | Best Eval Avg |
|---|---|
| With BARE (original) | **0.430** |
| Without BARE | 0.401 |

BARE mode forces the engine to make decisions with minimal information, which acts as dropout-like regularization.

### 3.8 Codebook Description Quality

| Domain | Generic Descriptions | Rich Descriptions | Lift |
|--------|---------------------|-------------------|------|
| financial_sentiment | 0.558 | **0.690** | **+24%** |
| cola_grammar | 0.558 | **0.632** | +13% |
| tweet_irony | 0.516 | **0.578** | +12% |
| news_category | 0.462 | 0.408 | -12% |

## 4. Key Insights

1. **Knowledge-reasoning separation works**: A tiny engine can learn transferable judgment patterns from diverse classification tasks and apply them to unseen domains via codebook retrieval.

2. **Query-conditioned projection is the right direction**: DRIFT-inspired residual projection improved the best average by +2.6% and financial sentiment by +6.1%. Residual design is essential -- replacing fingerprints with projected versions hurts; adding modulation works.

3. **Encoder quality helps structural tasks but can hurt sentiment**: Upgrading from MiniLM-L3 to L6 boosted trec_question_type by +38% but dropped financial_sentiment by -11%. Different encoders have different inductive biases.

4. **Global embedding adapters create a structural-vs-sentiment trade-off**: A trainable adapter dramatically improved news_category (+35%) and cola_grammar (+5%) but devastated financial_sentiment (-55%). The adapter learns transformations optimized for the average training domain, which suppresses nuanced affect dimensions. This suggests future work on **task-conditioned adapters**.

5. **Quantization fidelity is critical**: Calibrated per-dimension int8 outperforms both binary and fixed-scale int8. Financial sentiment improved +53% from calibrated int8 alone.

6. **Description quality is the highest-leverage improvement**: Rich, discriminative class descriptions produced +24% on financial sentiment.

7. **BARE mode is regularization**: Training with labels-only codebooks prevents overfitting to rich descriptions. Removing it hurts by ~7%.

8. **Input-dependent gating is the most critical component**: -13.6% without it.

9. **No single configuration wins everywhere**: The best per-domain results come from different configurations. This is a fundamental challenge for universal models -- different task types require different emphasis on the embedding space.

## 5. Limitations

- **Overall accuracy gap**: Our best averages 0.441 vs 0.526 for DeBERTa, though we exceed it on 4/5 individual tasks with per-task config selection.
- **Adapter trade-off**: The embedding adapter cannot improve all task types simultaneously. A domain-conditioned or task-type-aware adapter is needed.
- **Encoder dependency**: The frozen encoder determines the quality ceiling; the judgment engine cannot compensate for encoding limitations.
- **Example integration**: Adding support examples still hurts; the engine needs better mechanisms to distinguish entry types during prototype computation.

## 6. Future Directions

- **Task-conditioned adapter**: Instead of a global adapter, learn multiple adapter "heads" selected based on the codebook structure (e.g., sentiment vs structural classification)
- **Adapter ensemble**: Train separate adapters for different task families; select at inference time based on codebook metadata
- **Deeper query-conditioned retrieval**: Apply the query projector *before* retrieval so that retrieved entries are already query-relevant
- **Multi-head query projection**: Different "lenses" for different aspects of the query
- **Codebook refinement via feedback**: Online codebook update from classification errors
- **Domain-specific warmup**: Rapid calibration of temperature and bias parameters on a small labeled set

## 7. Training Details

- **Encoder**: `all-MiniLM-L6-v2` (22M, 384-dim) or `paraphrase-MiniLM-L3-v2` (15M, 384-dim)
- **Training domains**: 23 HuggingFace datasets (~112K samples)
- **Eval domains**: 6 held-out datasets (~27K samples)
- **Training speed**: ~60-87 episodes/second on Apple M-series CPU
- **Training time**: ~6-8 minutes for 30K episodes (with codebook caching)
- **Optimizer**: AdamW (lr=3e-4, weight_decay=1e-4)
- **Curriculum**: Easy (full codebooks) -> Hard (bare labels) -> Random mix
- **Quantization**: Calibrated per-dimension int8 (32-text calibration set)
- **Best checkpoint**: Episode 24K-28K for v3 (later convergence vs 6K-10K for v2)

## 8. Later Results: v6 and v7

### 8.1 v6: Retrieval Tuning (K=64)

Increasing top-K retrieval from 16 to 64 for both training and evaluation achieved our best held-out eval average of **0.467** (+5.9% over v3 baseline). With K=64, every class is always represented in the retrieved entries, particularly benefiting multi-class domains (news_category +24%, cola_grammar +30%).

Benchmark comparison against published zero-shot baselines (BTZSC, ICLR 2026) showed the engine beats all LLMs up to 3.8B on FinancialPhraseBank (F1=0.424 vs gemma-3-1b-it 0.25, Llama-3.2-3B 0.28, Phi-4-mini 0.23) while being 18x-250x smaller.

### 8.2 v7: Training Domain Diversity

Adding `ecommerce_products` (32-class product categorization, 5K samples) as the 23rd training domain tripled search query classification accuracy from 16.4% to **50.9%** on a 55-query, 10-category demo, with negligible regression on held-out eval domains (-0.6%).

**Key finding**: The engine generalizes within task families (sentiment→sentiment, topic→topic) but requires exposure to each distinct task family during training. It had learned "classify by what text *says*" (sentiment, topic) but not "classify by what text *refers to*" (products). One domain was sufficient to unlock an entire new task family.

## Appendix: Reproducibility

All code is in this repository:
- `src/encoder/binary_encoder.py` -- MiniLM-based fingerprinting with calibrated int8
- `src/codebook/codebook_builder.py` -- Domain codebook construction with float + int8 embeddings
- `src/retriever/hamming_retriever.py` -- Fast L1/Hamming distance retrieval
- `src/judgment/engine.py` -- Judgment engine v3 with QueryProjector + EmbeddingAdapter
- `src/training/` -- Episodic training pipeline with adapter support
- `train.py` -- Main training script (`--adapter-type`, `--top-k`, `--eval-top-k` flags)
- `eval_v6.py` -- Full evaluation on all held-out samples + benchmark comparison
- `demo_search_queries.py` -- Search query classification demo (10 categories, 55 queries)
- `reencode_int8.py` -- Re-encode domains (stores both int8 and float16 embeddings)
- `run_ablation.py` -- Ablation study
- `run_progressive.py` -- Progressive codebook evaluation
- `run_baselines.py` -- DeBERTa/BART zero-shot baselines
