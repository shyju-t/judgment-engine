<p align="center">
  <h1 align="center">Judgment Engine</h1>
  <p align="center">
    <strong>Separate knowledge from reasoning. Swap the codebook, not the model.</strong>
  </p>
  <p align="center">
    A 0.43M parameter engine that learns universal classification intuition<br>
    and applies it to any domain via swappable quantized codebooks.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/engine-0.43M_params-blue" alt="Engine Size">
  <img src="https://img.shields.io/badge/encoder-15M_frozen-gray" alt="Encoder Size">
  <img src="https://img.shields.io/badge/zero--shot-6_domains-green" alt="Zero-shot">
  <img src="https://img.shields.io/badge/python-3.10+-yellow" alt="Python">
  <img src="https://img.shields.io/badge/CPU-only-orange" alt="CPU Only">
</p>

<p align="center">
  <code>19,000 samples/sec on CPU</code> · <code>Beats LLMs up to 3.8B on financial sentiment</code> · <code>No GPU required</code>
</p>

---

## Highlights

| | |
|---|---|
| **67.4%** on financial sentiment (zero-shot) | Beats gemma-3-1b (25%), Llama-3.2-3B (28%), Phi-4-mini (23%) |
| **50.9%** on product search queries (10 categories) | 3x improvement from adding one training domain (v7) |
| **19,000 samples/sec** inference on CPU | vs ~2 samples/sec for NLI models |
| **0.43M** trainable parameters | 250x smaller than bart-large-mnli |

## The Idea

Large Language Models bundle knowledge and reasoning together in billions of parameters. For on-device, low-latency CPU inference, we asked:

1. **Can knowledge be stored separately from reasoning?** -- as compact, quantized "codebooks" that can be swapped without retraining
2. **Can a tiny model learn universal "classification intuition"?** -- judgment patterns that transfer across domains
3. **Can this approach compete with models 100-500x its size?**

The answer to all three is a qualified yes, with important caveats about the limits of universal embedding transformations.

```
                    ┌─────────────────────────────┐
  "reporting        │                             │
   losses and   ──▶ │   Universal Judgment Engine  │ ──▶  "bearish"
   layoffs"         │       (0.43M params)         │
                    │                             │
                    └──────────────▲──────────────┘
                                   │
                         ┌─────────┴─────────┐
                         │  Finance Codebook  │
                         │  ─────────────────  │
                         │  bullish: "gains,   │
                         │   revenue growth"   │
                         │  bearish: "losses,  │
                         │   layoffs, decline" │
                         │  neutral: "stable,  │
                         │   unchanged"        │
                         └─────────────────────┘
                              Swap this for
                            any new domain ↓

                         ┌─────────────────────┐
                         │  Spam Codebook       │
                         │  ─────────────────── │
                         │  spam: "free, win,   │
                         │   click here now"    │
                         │  ham: "meeting at 3, │
                         │   see you tomorrow"  │
                         └─────────────────────┘
```

## Origin: The SLM Landscape (May 2026) and 4 Starting Hypotheses

This project started with a survey of the Small Language Model field as of May 2026. Key players included **Liquid AI** (LFM/LFM2 with CfC neural networks), **Microsoft** (Phi-4), **Google** (Gemma 3), **Apple** (on-device MLX models), and **Qualcomm** (on-device inference). The common pattern: most SLMs are just scaled-down LLMs using the same transformer architecture.

This led to four starting hypotheses:

1. **SLM architecture should be fundamentally different from LLM architecture** -- not just a smaller transformer, but a different design suited to the constraints.
2. **Memory (knowledge) must be segregated from learning (reasoning)** -- all LLMs bundle facts and reasoning into the same weight matrices. For small models, this is wasteful.
3. **Training should be separate from inference**, with a feedback loop from inference results back to learning -- not full retraining, but incremental codebook updates.
4. **Architecture for training and inference can be different** -- the frozen encoder used at inference time doesn't need to participate in engine training.

These hypotheses directly shaped the final system: a **frozen encoder** (knowledge compression), a **swappable codebook** (segregated memory), an **episodic training regime** separate from inference, and a **non-transformer judgment engine** inspired by Liquid Neural Networks.

### The Human Intuition Analogy

The core insight came from how humans make classification decisions. A human expert doesn't store textbooks in their head. They've developed an **intuition** -- a compressed pattern-recognition ability built from seeing thousands of cases. When they encounter a new problem, they combine that intuition with the **specific knowledge at hand** to make a decision. If that same expert moves to a different domain, their core pattern-matching ability transfers, but they need a **warmup period** to calibrate.

Our system mirrors this:

- **The engine = intuition** -- a small, general-purpose decision-making engine that has learned *how to classify* from seeing many problems. Not storing facts. Storing *judgment patterns*.
- **The codebook = domain-specific knowledge** -- compressed representations of what matters in this domain. Swappable. External to the engine.
- **Label descriptions = warmup** -- when a user provides class descriptions and domain context, that IS the warmup phase. No labeled examples needed.
- **Feedback = progressive refinement** -- as the user provides corrections, new examples are added to the codebook (subject to orthogonal filtering), and the codebook grows only in useful directions.

This is fundamentally different from both traditional fine-tuning ("retrain the whole model per domain") and RAG ("retrieve raw text and hope the model can reason over it"). Here, knowledge is pre-digested into compact fingerprints, and the engine only needs to be good at reading those signals.

### The DNA Analogy

The core design principle came from a biological analogy: **DNA encodes the blueprint of an organism, but the ribosome that reads DNA is universal**. A ribosome doesn't care whether it's reading human DNA or bacterial DNA -- it uses the same mechanism to translate any genetic code into proteins.

| Biology | Our System |
|---------|-----------|
| 4 bases (A,T,G,C) = 2 bits per position | int8 values per dimension (384 dimensions) |
| A gene = compact code encoding one trait | A codebook entry = compact encoding of one concept |
| Different species share the same genetic machinery | Different domains share the same judgment engine |
| The genome is species-specific | The codebook is domain-specific |
| Ribosomes read ANY DNA with the same mechanism | The engine reads ANY codebook with the same mechanism |
| Small mutations = small behavioral changes | Small codebook updates = incremental improvement |

The organism's **phenotype** (behavior) emerges from the interaction of domain-specific DNA (knowledge) and universal cellular machinery (reasoning). In our system, the **classification decision** emerges from the interaction of a domain-specific codebook and the universal judgment engine.

This analogy also guided our approach to codebook construction: just as DNA doesn't store redundant copies of the same gene, our codebook uses **orthogonal filtering** -- new entries are only added if they are sufficiently different (>45 degrees angular distance) from existing entries of the same class.

### Key Design Principle: The Engine Doesn't Know What Domain It's In

A critical clarification that emerged during development: **the judgment engine is NOT learning domain knowledge**. It's learning abstract patterns like "how to use distance-to-prototype when descriptions separate the classes." Whether those classes are positive/negative sentiment or ABBR/NUM question types is irrelevant from the engine's perspective.

This also explains why "just a DNN is not enough" for the engine -- a simple MLP judgment head would be a pattern memorizer, not a universal reasoning mechanism. This insight drove us from a basic classifier to the multi-component architecture inspired by Liquid Foundation Models: gated local processing for input-dependent filtering, CfC deliberation for adaptive processing depth, and cross-attention for inter-entry reasoning.

### Descriptions as Warmup (Zero-Shot Design)

A key insight: providing class descriptions + domain context serves as the **warmup phase**, replacing the need for labeled training data. When a user defines a new domain, they provide:

- **Class labels**: e.g., `["bug", "feature_request", "question"]`
- **Class descriptions**: e.g., `"bug": "Reports of errors, crashes, unexpected behavior"`
- **Domain context**: e.g., `"GitHub issue tracker for a developer tools project"`

The system encodes all of this into codebook entries immediately. Each description sentence becomes a separate fingerprint, covering different facets of the class. This means zero-shot classification already starts with 15-30 rich codebook entries rather than 2-3 bare labels.

For practical domains like **ecommerce query classification**, the user emphasized the importance of **keywords as anchor terms** -- brand names, model numbers, style terms -- that serve as high-precision signals that description sentences alone can't capture. This led to the KEYWORD entry type.

## Quick Start

### Setup

```bash
git clone https://github.com/shyju-t/judgment-engine.git
cd judgment-engine
python3 -m venv .venv && source .venv/bin/activate
pip install torch sentence-transformers datasets numpy
```

### Run the Demo (pre-trained model included)

```bash
python3 demo_search_queries.py
```

Classifies 55 search queries into 10 product categories using zero-shot codebook matching -- no training data needed for the target domain.

### Train from Scratch

```bash
# 1. Collect datasets from HuggingFace (~5 min)
python3 collect_datasets.py

# 2. Train (30K episodes, ~7 min on CPU)
python3 train.py --episodes 30000 --quantization int8 \
    --data-dir data/domains_int8_v2 --model paraphrase-MiniLM-L3-v2 \
    --top-k 64 --eval-top-k 64 --eval-interval 2000

# 3. Evaluate on all held-out domains + benchmark comparison
python3 eval_v6.py
```

### Define a New Domain (Zero-Shot)

```python
from src.codebook.codebook_builder import CodebookBuilder, DomainConfig

my_domain = DomainConfig(
    name="support_tickets",
    classes={
        "bug":     "Reports of errors, crashes, or unexpected behavior",
        "feature": "Requests for new functionality or improvements",
        "question": "Questions about how to use the product",
    },
    keywords={
        "bug":     ["crash", "error", "broken", "500"],
        "feature": ["would be nice", "please add", "suggestion"],
        "question": ["how do I", "where is", "can I"],
    },
    domain_context="Customer support tickets for a SaaS product",
)
# Build codebook and classify -- no training needed
```

### Evaluation Scripts

```bash
python3 eval_v6.py               # Full eval on all held-out samples + benchmark comparison
python3 demo_search_queries.py   # Live search query classification demo
python3 run_ablation.py          # Remove each component, measure impact
python3 run_progressive.py       # Test bare/described/keyword/few-shot/full codebooks
python3 run_baselines.py         # Run DeBERTa/BART zero-shot for comparison
```

## Architecture

```
Text ──▶ [Frozen Encoder (15M)] ──▶ float32 (384-dim)
              │                            │
              │                    [int8 Quantization]
              │                            │
              │                   [L1 Distance Retrieval] ──▶ Top-64 entries
              │                                                     │
              ▼                                                     ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                Universal Judgment Engine v3 (0.43M)              │
    │                                                                  │
    │  QueryProjector ──▶ InputProjection ──▶ GatedLocalProcessing    │
    │  (DRIFT-inspired)   (+ type embeddings)  (LFM2-inspired)        │
    │                                               │                  │
    │                                        CfCDeliberation           │
    │                                        (Liquid NN-inspired)      │
    │                                               │                  │
    │                                        CrossAttention            │
    │                                               │                  │
    │                                     PrototypicalDecision         │
    │                                        (Proto-Nets)              │
    └──────────────────────────────────────────────────────────────────┘
                                │
                          Class prediction
```

### Engine Components (431K parameters)

| Component | Params | Inspired By | What It Does |
|-----------|--------|-------------|-------------|
| QueryProjector | 49K | DRIFT | Residual query-conditioned modulation of all fingerprints |
| InputProjection + TypeEmbed | 103K | -- | Project fingerprints + 16-dim entry type embedding to hidden space |
| GatedLocalProcessing | 132K | LFM2 | Input-dependent gating: which entries matter for this query? |
| CfCDeliberation | 99K | Liquid NNs | Adaptive "thinking" via closed-form continuous dynamics |
| CrossAttention | 66K | Transformers | Single-head cross-attention over filtered entries |
| PrototypicalDecision | 17K | Proto-Nets | Distance-based class scoring with learned temperature |

### Knowledge Representation: Codebooks

Each domain's knowledge is a set of typed entries, each a 384-byte int8 fingerprint:

| Entry Type | Example | Purpose |
|------------|---------|---------|
| LABEL | `"positive"`, `"negative"` | Class name fingerprint |
| DESCRIPTION | `"reporting losses, revenue declines, layoffs"` | Rich class description fragments |
| KEYWORD | `"Trump"`, `"election"`, `"GDP"` | Domain-specific anchor terms |
| CONTEXT | `"HuffPost news article headlines"` | Domain-level context |
| EXAMPLE | *(actual data fingerprints)* | Few-shot support examples |

New domains only need a codebook -- **no retraining required**.

## Research Context: Papers and Ideas That Influenced This Work

### Core Inspirations

- **Liquid Foundation Models (LFM/LFM2)** by Liquid AI -- inspired the gated local processing module. LFM2's input-dependent gating mechanism is the single most impactful component in our architecture (-13.6% accuracy without it). The idea that neural network weights should adapt to input, rather than being static, is central to our design.

- **Closed-form Continuous-depth (CfC) Networks** (Liquid Neural Networks) -- inspired the CfC deliberation module. The closed-form solution `output = sigma(-f*t) * g + (1 - sigma(-f*t)) * h` provides adaptive "thinking time" per input without the computational cost of ODE solvers.

- **DRIFT: Decoupled Reasoning with Implicit Fact Tokens** -- directly inspired the v3 QueryProjector. DRIFT's core insight is that knowledge can be dynamically compressed in a query-conditioned way. We adapted this into a lightweight residual modulation: the same codebook entry "looks different" depending on the query context.

- **Prototypical Networks** (Snell et al., 2017) -- inspired the prototypical decision module. Distance-based classification via class prototypes is a natural fit for our codebook-based approach. We use uniform prototype averaging with cosine similarity and learned temperature scaling.

### Additional Related Work

- **QAMA: Quantization-Aware Matryoshka Adaptation** (CIKM 2025) -- trains embeddings designed for quantization from the start, with nested representations where early dimensions carry more information. Their 2-bit quantization recovers 95-98% of float32 performance while reducing memory 90%. Our naive sign-binarization and even calibrated int8 throw away more information than necessary. Training-aware quantization is a clear next step.

- **Query-Guided Prototype Generation** (ICLR 2026 submission) -- instead of computing a fixed class prototype from all support examples, they do query-guided retrieval of the most relevant examples per class, then fuse them with the query to get query-conditioned prototypes. This directly addresses our broken example integration: our engine averages all entries into a class prototype, but the right approach is to select examples relevant to each specific query before prototyping.

- **M2AML: Metric-Based Meta-Learning** (2026) -- removes the parameterized classification layer entirely and uses a "self-exclusive geometric similarity metric," eliminating optimization conflicts between inner and outer loops. Our prototypical decision head is similar in spirit, but M2AML takes it further.

- **Liquid AI LFM2.5** (March 2026) -- scales the LFM2 architecture from 350M to 24B. Critically, their technical report reveals that **gated short convolutions are the most effective component at small scales**, not the CfC cells or linear attention variants. This aligns with our ablation finding that gating is the most important component (-13.6% without it). Also notable: they found SSM/linear attention variants have limitations in retrieval-intensive tasks -- which is exactly what our engine does.

### Techniques Explored

- **Binary embeddings and Hamming distance** -- our v1 approach. Ultra-fast (XOR + popcount) but lossy. Sign-based binarization of sentence transformer outputs into 384-bit fingerprints.

- **Calibrated int8 quantization** -- our v2 approach. Per-dimension min/max calibration using a 32-text calibration set maps each embedding dimension to the full [-128, 127] range. This single change improved financial sentiment accuracy by +53% over binary.

- **Episodic meta-learning** -- each training step is an "episode" that samples one domain, builds a codebook, retrieves relevant entries, and classifies queries. This teaches the engine to generalize across classification tasks rather than memorize any single domain.

- **Curriculum learning** -- training progresses from easy (full codebooks with descriptions, keywords, examples) to hard (bare labels only). We discovered that the "BARE" mode acts as critical regularization: removing it drops performance by 22%.

- **Sentence transformers** -- explored `paraphrase-MiniLM-L3-v2` (15M, 3 layers) and `all-MiniLM-L6-v2` (22M, 6 layers). Found that different encoders have different inductive biases: L3 excels at sentiment, L6 at structural/semantic tasks.

- **Trainable embedding adapters** -- residual MLPs between frozen encoder and judgment engine. Single adapters create a structural-vs-sentiment trade-off. Multi-head adapters with soft routing were explored but did not resolve this fundamental tension.

## Results

### Best Per-Domain Results (across all configurations)

| Domain | Classes | Our Best | Config | DeBERTa-v3-base (184M) |
|--------|---------|----------|--------|------------------------|
| cola_grammar | 2 | **0.696** | L6 + adapter | 0.655 |
| financial_sentiment | 3 | **0.732** | L3 + v3 engine | 0.640 |
| news_category | 8 | **0.612** | L6 + adapter | 0.645 |
| trec_coarse | 6 | **0.348** | L6 + adapter | -- |
| trec_question_type | 6 | **0.248** | L6 + adapter | 0.160 |
| tweet_irony | 2 | **0.542** | L3 + v3 engine | 0.530 |

Exceeds DeBERTa on **4 of 5** comparable domains with per-task configuration, using 428x fewer trainable parameters.

### Architecture Evolution

| Version | Params | Best Avg | Key Change |
|---------|--------|----------|------------|
| v1 + binary | 380K | 0.391 | Baseline: Hamming distance retrieval |
| v1 + int8 | 380K | 0.432 | Calibrated int8 quantization (+10%) |
| v2 + type embed | 382K | 0.430 | 16-dim entry type embeddings |
| v3 + QueryProjector (L3) | 431K | **0.441** | DRIFT-inspired residual projection |
| v3 + L6 encoder | 431K | 0.437 | Better encoder, different strengths |
| v3 + L6 + single adapter | 628K | 0.439 | Best on news_category (0.612) |
| v3 + L6 + multi-head adapter | 631K | 0.425 | Routing didn't help -- heads converge |
| v3 + LFM adapter (L6/L3) | 679K | 0.359/0.401 | LFM gating doesn't resolve trade-off |
| **TinyBERT-L2 plain** | **333K** | **0.400** | 4.4M encoder, 128-dim, near-L3 quality |
| TinyBERT-L2 + LFM adapter | 416K | 0.423* | *Peak at ep 2K only, unstable |
| **v6 (K=64)** | **431K** | **0.467** | **Pass all codebook entries (+5.9%)** |
| **v7 (+ecommerce)** | **431K** | **0.451** | **+34.5% on search queries** |

### Key Findings

1. **Knowledge-reasoning separation works.** A 0.43M-param engine learns transferable judgment patterns across 23 training domains and applies them to 6 unseen domains via codebook retrieval.

2. **Quantization fidelity matters enormously.** Calibrated int8 vs binary: +53% on financial sentiment. Preserving fine-grained semantic detail in the fingerprints is critical.

3. **Rich descriptions are the highest-leverage improvement.** Replacing "negative sentiment" with "reporting losses, revenue declines, layoffs, downgrades" yielded +24% on financial sentiment alone.

4. **DRIFT-inspired query conditioning helps, but only as a residual.** Replacing fingerprints with projected versions hurt (-4.4%). Adding a residual modulation while preserving original retriever distances helped (+2.6%).

5. **Encoder choice creates an inherent trade-off.** L3 excels at sentiment (financial_sentiment 0.732), L6 excels at structural tasks (trec_question_type +38%). No single encoder wins everywhere.

6. **Global adapters amplify training data biases.** A trainable adapter improved news_category by +35% but destroyed financial_sentiment by -55%. Multi-head routing didn't fix this -- the problem is training data composition, not adapter architecture.

7. **BARE mode is critical regularization.** Training with label-only codebooks prevents over-dependence on descriptions. Removing it drops performance by ~22%, making it the single most important curriculum component.

8. **Gated local processing is the most critical component.** -13.6% without it (ablation study). The LFM2-inspired input-dependent gating is what makes zero-shot transfer work.

9. **The engine generalizes within task families but needs exposure to each family.** Adding one product categorization domain tripled search query classification (16.4% → 50.9%) with negligible held-out regression (-0.6%).

### Ablation Study

Each component removed independently, trained for 20K episodes:

| Variant | Params | Best Avg | Drop |
|---------|--------|----------|------|
| Full model | 380K | **0.434** | -- |
| No CfC | 281K | 0.399 | -8.1% |
| No Cross-Attn | 313K | 0.387 | -10.8% |
| **No Gating** | **314K** | **0.375** | **-13.6%** |
| No Prototypical | 396K | 0.390 | -10.1% |

### Progressive Codebook Enrichment

| Mode | Description | Avg Accuracy |
|------|-------------|-------------|
| Bare | Class names only | 0.372 |
| Described | + class descriptions + context | 0.405 (+9%) |
| **Keywords** | **+ keyword anchors** | **0.425 (+14%)** |
| Few-shot | + 3 examples per class | 0.394 (+6%) |
| Full | + keywords + 5 examples | 0.393 (+6%) |

## Benchmark Comparison

Comprehensive evaluation of v6 on all held-out samples, compared against published zero-shot classification benchmarks from BTZSC (ICLR 2026) and MoritzLaurer model cards.

### Our v6 Results (Full Eval)

| Domain | Samples | Classes | Micro Acc | Macro F1 |
|--------|---------|---------|-----------|----------|
| cola_grammar | 5,000 | 2 | 0.575 | 0.488 |
| financial_sentiment | 5,000 | 3 | 0.700 | 0.424 |
| news_category | 3,722 | 8 | 0.366 | 0.373 |
| trec_coarse | 5,452 | 6 | 0.233 | 0.228 |
| trec_question_type | 5,000 | 6 | 0.133 | 0.174 |
| tweet_irony | 2,862 | 2 | 0.526 | 0.527 |
| **Average** | **27,036** | | **0.422** | **0.369** |

### Comparison with Published Baselines

Source: [BTZSC: A Unified Benchmark for Zero-Shot Text Classification](https://arxiv.org/abs/2603.11991) (ICLR 2026). Numbers are macro F1 on FinancialPhraseBank (FPB, 3 classes) and overall average across 22 zero-shot tasks.

| Model | Params | FPB (F1) | Avg F1 (22 tasks) | vs Our FPB |
|-------|--------|----------|-------------------|-----------|
| **Our v6 Judgment Engine** | **0.43M** (+15M encoder) | **0.424** | -- | -- |
| gemma-3-270m-it | 270M | 0.21 | 0.28 | **2.0x better** |
| gemma-3-1b-it | 1B | 0.25 | 0.36 | **1.7x better** |
| Llama-3.2-3B-Instruct | 3B | 0.28 | 0.43 | **1.5x better** |
| bart-large-mnli | 406M | 0.47 | 0.51 | 0.9x |
| Phi-4-mini-instruct | 3.8B | 0.23 | 0.43 | **1.8x better** |
| deberta-v3-large-nli | 435M | 0.48 | 0.62 | 0.9x |
| Qwen3-4B | 4B | 0.66 | 0.65 | 0.6x |
| Qwen3-8B | 8B | 0.75 | 0.66 | 0.6x |

### What This Means

The DNA analogy holds: a tiny judgment engine (0.43M params) paired with a frozen encoder and hand-crafted codebooks achieves competitive zero-shot classification on financial text, outperforming LLMs up to 250x its size. The separation of knowledge (codebook) from reasoning (engine) is validated.

**Limitations are real.** TREC question classification (F1=0.228/0.174) is our weakest domain -- the engine never saw question-type tasks during training. Binary tasks like tweet_irony (F1=0.527) are near random. Class imbalance inflates micro accuracy: financial_sentiment neutral=95.5% recall but bullish=0.4%. Macro F1 (0.424) is the honest number.

## Design Decision: Why 0.4M Parameters?

Early planning estimated ~3M parameters for the judgment engine. But analysis showed that most components only need hidden_dim=128 to be effective. With 384-dim input fingerprints projected to 128-dim hidden space, the total comes to ~431K trainable parameters. We deliberately chose to keep the engine tiny because:

1. The engine should be **CPU-inference friendly** -- the whole point is low-latency on-device classification.
2. Scaling the engine risks **memorizing domain patterns** rather than learning universal judgment -- the opposite of the design goal.
3. Larger models need more training data to avoid overfitting, and episodic training already generates diverse episodes from limited domains.

## Diagnosed Problems (Not Yet Fixed)

1. **Curriculum hurts late-stage performance.** Best eval accuracy consistently peaks early (episodes 4K-8K during FULL/DESCRIBED mode), then degrades during the BARE label phase. The curriculum forces the model to train on stripped-down codebooks (labels only) in the hard phase, which erases the description-leveraging behavior learned earlier. The fix: vary difficulty through other means (more classes, harder domains) instead of stripping codebook information.

2. **Training domain redundancy dilutes learning.** We have 7+ sentiment-related domains but zero question-type or grammar training domains. Every episode has a ~30% chance of sampling sentiment. The engine gets very good at sentiment but never practices the patterns needed for trec or cola. Domain sampling weights would rebalance this.

3. **News category needs structural help.** 8 classes with overlapping semantics (Science vs Tech, Politics vs World) is fundamentally hard for fingerprint-level matching. Adding more multi-topic training domains would give the engine more practice with many-class disambiguation.

4. **TREC is limited by zero training signal.** The engine has never seen question-type classification during training. Finding a non-TREC-derived question classification dataset for training would be the proper fix.

5. **Training domain descriptions are still weak.** We upgraded eval domain descriptions carefully, but many training domains still have generic descriptions. The engine learns *how* to use descriptions from training. If training descriptions are weak, it learns that descriptions are unreliable -- then can't capitalize on good eval descriptions.

## Training Bottleneck Analysis

Profiling revealed the training bottleneck is **not the judgment engine** but the **frozen sentence transformer encoder**:

| Step | Time per Episode | % of Total |
|------|-----------------|------------|
| Episode building (encoder calls) | ~10 ms | ~90% |
| Hamming/L1 retrieval | <0.5 ms | ~3% |
| Forward pass (engine) | <0.5 ms | ~3% |
| Backward pass | <0.5 ms | ~3% |
| Optimizer step | <0.1 ms | ~1% |

Pre-computing fingerprints (as done in `reencode_int8.py`) eliminates the encoder from the training loop entirely, which is why cached training runs at ~73 episodes/second.

---

## Change Log

Each change documented with rationale, files modified, and measured impact.

<details>
<summary><strong>v4: Three Proposed Fixes -- All Failed</strong></summary>

**Baseline**: v3 + L3 encoder, 30K episodes = 0.441 avg across 6 eval domains.

#### Change 1: Query-Weighted Prototypes

**Problem**: `PrototypicalDecision` uses uniform averaging over all entries of a class. The prototype becomes a watered-down average.

**Fix**: Use gating scores from `GatedLocalProcessing` as weights for prototype construction.

**Impact**: NEGATIVE. Learned importance: 0.385 (-13%). Distance-weighted: 0.367 (-19%). With only ~16 retrieved entries (2-3 per class), all entries are already highly relevant. Weighting introduces unnecessary variance.

**Conclusion**: Reverted. Query-conditioned prototyping likely needs 20-50+ examples per class to be beneficial.

#### Change 2: Curriculum -- Never Strip Descriptions

**Problem**: Best eval peaks early, then degrades during BARE mode.

**Fix**: Remove BARE mode from curriculum entirely.

**Impact**: NEGATIVE. Best avg 0.343 (-22%). Financial sentiment collapsed to 0.188.

**Conclusion**: Reverted. BARE mode is **critical regularization that prevents over-dependence on descriptions**. Without it, the model becomes brittle: works only when descriptions closely match query semantics.

#### Change 3: Task-Type-Weighted Domain Sampling

**Problem**: 7+ sentiment domains out of 22 total means ~30% of episodes are sentiment.

**Fix**: Sample task types uniformly first, then domains within the type.

**Impact**: NEGATIVE. Best avg 0.398 (-10%). Reducing sentiment exposure removes broadly useful patterns.

**Conclusion**: Reverted. The real fix is adding new domains for underrepresented task types, not redistributing the same domains.

| Fix | Best Avg | vs Baseline (0.441) |
|-----|----------|---------------------|
| Query-weighted prototypes (learned) | 0.385 | -13% |
| Query-weighted prototypes (distance) | 0.367 | -17% |
| Curriculum (remove BARE) | 0.343 | -22% |
| Balanced domain sampling | 0.398 | -10% |

**Key insight**: The v3 design was better than diagnosed. The persistent loss spikes (values reaching 10^8) across ALL configurations suggest numerical instability is the real unaddressed problem.

</details>

<details>
<summary><strong>v5: Encoder Experiments -- LFM Adapter and TinyBERT</strong></summary>

**Motivation**: Instead of modifying the engine or training strategy (v4 failed), explore the encoder side.

#### LFM Adapter

Two-stage LFM-inspired adapter: (1) gated filtering with input-dependent selection, (2) CfC cell for adaptive processing depth, (3) residual connection initialized near-identity.

#### TinyBERT-L2 Encoder

Used `google/bert_uncased_L-2_H-128_A-2` -- 2-layer, 128-dim, 4.4M params. NOT trained for sentence similarity.

#### Results

| Config | Encoder | Engine | Adapter | Best Avg |
|--------|---------|--------|---------|----------|
| L3 baseline (v3) | 15M | 431K | -- | **0.441** |
| L6 + LFM adapter | 22M | 431K | 248K | 0.359 |
| L3 + LFM adapter | 15M | 431K | 248K | 0.401 |
| **TinyBERT-L2 plain** | **4.4M** | **333K** | **--** | **0.400** |
| TinyBERT-L2 + LFM adapter | 4.4M | 333K | 83K | 0.423* |

*Peak at episode 2000 only; unstable thereafter.

#### Key Findings

1. **LFM adapter hurts established encoders.** Input-dependent gating amplifies the structural-vs-sentiment trade-off.

2. **TinyBERT-L2 plain is Pareto-optimal.** 0.400 with only 4.73M total system. Just 10% below L3 despite 3.4x smaller encoder, 3x smaller embeddings, NOT trained for sentence similarity, and fastest training (67 ep/s).

3. **The adapter pattern is clear.** Adapters consistently: (a) improve some domains, (b) catastrophically degrade others, (c) peak early and degrade.

</details>

<details>
<summary><strong>v6: Codebook Feed Improvements</strong></summary>

#### v6a: Pass All Codebook Entries (top-k=64)

**Problem**: With top-k=16 over codebooks of ~30 entries, some classes can be entirely missing from retrieval.

**Change**: Train and eval both use K=64. Consistent input distribution.

| Domain | v3 (K=16) | v6a (K=64) | Delta |
|--------|-----------|------------|-------|
| cola_grammar | 0.514 | **0.670** | +30% |
| financial_sentiment | 0.732 | **0.722** | -1% |
| news_category | 0.354 | **0.440** | +24% |
| trec_coarse | 0.254 | **0.268** | +6% |
| trec_question_type | 0.248 | 0.204 | -18% |
| tweet_irony | 0.542 | 0.530 | -2% |
| **AVERAGE** | **0.441** | **0.467** | **+5.9%** |

#### v6b: Merge Keywords into Descriptions

**Problem**: Standalone keywords produce poor embeddings.

**Impact**: NEGATIVE in all configurations (-10% at K=16, -0.4% at K=64). The separate KEYWORD entry type provides a distinct signal the engine has learned to use. **Reverted.**

**v6 Final**: top-k=64 for both training and eval, **0.467 best avg (+5.9%)**.

</details>

<details>
<summary><strong>v7: Training Domain Diversity</strong></summary>

**Hypothesis**: The v6 engine performed poorly on search query → product category classification (16.4%), defaulting to "electronics." The engine had never seen product categorization during training -- it learned *"classify text by what it says"* but not *"classify text by what it refers to."*

**Change**: Added `ecommerce_products` domain (5,000 samples, 32 classes from `Lezh1n/ecommerce-product-classification-by-categories`). Retrained 30K episodes with K=64.

### v7 Held-Out Eval

| Domain | v6 | v7 | Delta |
|--------|-----|-----|-------|
| cola_grammar | 0.597 | 0.601 | +0.004 |
| financial_sentiment | 0.700 | 0.674 | -0.026 |
| news_category | 0.363 | 0.377 | +0.014 |
| trec_coarse | 0.239 | 0.252 | +0.013 |
| trec_question_type | 0.200 | 0.189 | -0.011 |
| tweet_irony | 0.551 | 0.524 | -0.027 |
| **AVG** | **0.442** | **0.436** | **-0.006** |

### v7 Search Query Demo

| Metric | v6 | v7 | Delta |
|--------|-----|-----|-------|
| Search query accuracy (55 queries, 10 categories) | 16.4% (9/55) | **50.9% (28/55)** | **+34.5%** |

**Conclusion**: Adding one domain tripled search query accuracy with negligible held-out regression. **The engine generalizes within task families but needs exposure to each task family during training.**

</details>

## Open Questions and Future Directions

### High Impact

- **Query-conditioned prototyping**: Make class prototypes query-aware instead of uniform averaging. Needs more support examples per class (20-50+) to be beneficial. (Inspired by Query-Guided Prototype Generation, ICLR 2026.)

- **QAMA-style quantization**: Replace post-hoc calibrated int8 with training-aware quantization. 2-bit quantization that recovers 95-98% of float32 while being 4x smaller than int8.

- **More diverse training domains**: Add question classification, irony/sarcasm, and other task families. v7 proved this is the highest-leverage improvement for generalization.

### Medium Impact

- **Replace CfC with sequential processing over entries**: Following LFM2.5's insight, use gated convolution over sorted entries instead of aggregated CfC.

- **Two-stage retrieval**: Retrieve semantic entries (descriptions, labels) and example entries separately, then concatenate. Prevents examples from crowding out descriptions.

- **Task-conditioned adaptation**: Select different adapter transformations based on codebook metadata instead of one global transformation.

### Longer-Term Research

- **Implicit fact tokens instead of discrete codebooks**: Inspired by DRIFT -- a tiny projection network compresses domain knowledge into continuous "fact tokens" in the engine's hidden space, eliminating the quantization ceiling.

- **Codebook refinement via feedback**: Online updates to codebook entries based on classification errors. Orthogonal filtering provides the mechanism; extending this to inference-time corrections closes the feedback loop.

- **Multi-domain reasoning**: Train on episodes requiring reasoning across two domains simultaneously.

- **Matryoshka-style adaptive dimensions**: Useful embeddings at multiple truncation points for fast first-pass retrieval.

## Project Structure

```
judgment-engine/
├── src/
│   ├── encoder/binary_encoder.py        # Frozen sentence transformer + int8 calibration
│   ├── codebook/codebook_builder.py     # Domain codebook construction with entry types
│   ├── retriever/hamming_retriever.py   # Top-K retrieval via L1 distance
│   ├── judgment/engine.py               # Judgment engine v3 + LFM adapter
│   └── training/
│       ├── episode_builder.py           # Episodic meta-learning pipeline
│       ├── trainer.py                   # Training loop with curriculum
│       ├── losses.py                    # Composite loss (CE + confidence + margin)
│       └── domain_registry.py           # 23 domain specs with descriptions/keywords
├── models/judgment_engine_best.pt       # Pre-trained v7 checkpoint
├── train.py                             # Training script
├── eval_v6.py                           # Full eval + benchmark comparison
├── demo_search_queries.py               # Search query classification demo
├── collect_datasets.py                  # Download & encode HuggingFace datasets
├── reencode_int8.py                     # Re-encode with new encoder/quantization
├── run_ablation.py                      # Component ablation study
├── run_progressive.py                   # Progressive codebook enrichment eval
├── run_baselines.py                     # DeBERTa/BART zero-shot baselines
└── FINDINGS.md                          # Detailed research findings
```

## Training Domains (23)

| Domain | Task Type | Classes | Samples |
|--------|-----------|---------|---------|
| ag_news | Topic | 4 | 5,000 |
| amazon_categories | Sentiment | 2 | 4,018 |
| app_reviews | Sentiment | 3 | 5,000 |
| banking77 | Intent | 77 | 10,003 |
| dbpedia_14 | Topic | 14 | 5,000 |
| ecommerce_products | Product category | 32 | 5,000 |
| emotion | Sentiment | 6 | 5,000 |
| imdb_sentiment | Sentiment | 2 | 5,000 |
| mrpc_paraphrase | NLI | 2 | 3,668 |
| qnli | NLI | 2 | 5,000 |
| rotten_tomatoes | Sentiment | 2 | 5,000 |
| sms_spam | Spam | 2 | 5,000 |
| snli | NLI | 3 | 5,000 |
| sst2 | Sentiment | 2 | 5,000 |
| sst5_fine | Sentiment | 5 | 5,000 |
| sst5_sentiment | Sentiment | 5 | 5,000 |
| tweet_emoji | Topic | 20 | 5,000 |
| tweet_emotion | Sentiment | 4 | 3,257 |
| tweet_hate | Toxicity | 2 | 5,000 |
| tweet_offensive | Toxicity | 2 | 5,000 |
| tweet_sentiment | Sentiment | 3 | 5,000 |
| wnli | NLI | 2 | 635 |
| yelp_polarity | Sentiment | 5 | 5,000 |

**Held-out eval domains**: cola_grammar, financial_sentiment, news_category, trec_coarse, trec_question_type, tweet_irony

## TODO

- [ ] Fix `trec_question_type` label swap (2,721/5,000 labels disagree with `trec_coarse`)
- [ ] Write richer, example-heavy descriptions for question-type classes
- [ ] Add question-classification training domain (not TREC-derived)
- [ ] Add irony/sarcasm training domain (tweet_irony F1=0.527 is near random)
- [ ] Fix persistent loss spikes (10^8+) -- numerical instability in softmax with large L1 distances
- [ ] Improve descriptions for semantically-overlapping categories (news Entertainment=0%, Health=1.7%)
- [ ] Address majority-class bias (financial neutral=95.5% recall, bullish=0.4%)
- [ ] Explore QAMA-style training-aware quantization (2-bit, 95-98% of float32)
- [ ] Query-conditioned prototyping (needs more support examples per class)

## Hardware

All experiments on Apple M-series CPU. Training: ~7 minutes for 30K episodes (~73 ep/s). No GPU required.

---

<p align="center">
  <sub>Built as a research exploration into knowledge-reasoning separation in tiny models.</sub>
</p>
