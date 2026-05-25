"""
Judgment Engine v3: DRIFT-inspired architecture with query-conditioned projection.

Key change from v2: a lightweight QueryProjector enriches fingerprint representations
in a query-dependent way, while preserving the original retriever distances for
distance-based weighting. The projector is residual -- it adds a query-conditioned
offset rather than replacing the fingerprints entirely.

Components:
  0. QueryProjector: residual query-conditioned enrichment of fingerprints (NEW)
  1. Input projection: enriched fingerprints + entry type -> dense representation
  2. Gated local processing: input-dependent relevance filtering (LFM2-inspired)
  3. CfC deliberation: adaptive "thinking time" (Liquid Neural Network-inspired)
  4. Cross-attention: inter-entry relationship reasoning
  5. Prototypical decision: distance-based class scoring + calibration
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ENTRY_TYPES = 6
TYPE_EMBED_DIM = 16


class EmbeddingAdapter(nn.Module):
    """
    Trainable adapter between frozen encoder floats and the judgment engine.
    
    Learns a residual transformation that reshapes the embedding space
    for better classification. Trained jointly with the engine.
    Initialized near-identity so training starts from the encoder baseline.
    """

    def __init__(self, dim: int = 384, bottleneck: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dim),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

        nn.init.xavier_normal_(self.net[0].weight, gain=0.1)
        nn.init.zeros_(self.net[0].bias)
        nn.init.xavier_normal_(self.net[2].weight, gain=0.1)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Residual adaptation: x + alpha * MLP(x)."""
        alpha = self.alpha.abs().clamp(max=1.0)
        return x + alpha * self.net(x)


class MultiHeadAdapter(nn.Module):
    """
    Multi-head embedding adapter with soft routing.
    
    Multiple small adapter heads each learn a different transformation.
    A lightweight router decides the per-embedding mix of heads based on
    the input, allowing different heads to specialize (e.g., one for
    structural classification, one for sentiment).
    
    Same interface as EmbeddingAdapter -- drop-in replacement.
    """

    def __init__(self, dim: int = 384, num_heads: int = 4, bottleneck: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, bottleneck),
                nn.SiLU(),
                nn.Linear(bottleneck, dim),
            )
            for _ in range(num_heads)
        ])
        self.router = nn.Linear(dim, num_heads)
        self.alpha = nn.Parameter(torch.tensor(0.1))

        for head in self.heads:
            nn.init.xavier_normal_(head[0].weight, gain=0.1)
            nn.init.zeros_(head[0].bias)
            nn.init.xavier_normal_(head[2].weight, gain=0.1)
            nn.init.zeros_(head[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multi-head residual adaptation with soft routing."""
        weights = F.softmax(self.router(x), dim=-1)           # (*, N)
        head_outs = torch.stack([h(x) for h in self.heads], dim=-2)  # (*, N, dim)
        mixed = (weights.unsqueeze(-1) * head_outs).sum(dim=-2)      # (*, dim)
        alpha = self.alpha.abs().clamp(max=1.0)
        return x + alpha * mixed


class LFMAdapter(nn.Module):
    """
    LFM-inspired embedding adapter with input-dependent gating and CfC processing.

    Two-stage residual transformation:
      1. Gated filtering: input-dependent selection of which dimensions matter
         (LFM2.5's most effective component at small scale)
      2. CfC cell: adaptive processing depth per embedding via closed-form
         continuous dynamics

    Same interface as EmbeddingAdapter -- drop-in replacement.
    Initialized near-identity so training starts from the encoder baseline.
    """

    def __init__(self, dim: int = 384, bottleneck: int = 64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dim),
            nn.Sigmoid(),
        )
        self.value = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dim),
        )
        self.f_net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dim),
        )
        self.g_net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dim),
        )
        self.h_net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dim),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

        for subnet in [self.gate, self.value, self.f_net, self.g_net, self.h_net]:
            last_linear = [m for m in subnet if isinstance(m, nn.Linear)][-1]
            nn.init.xavier_normal_(last_linear.weight, gain=0.1)
            nn.init.zeros_(last_linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LFM-style residual adaptation: gated filtering -> CfC dynamics."""
        gated = self.gate(x) * self.value(x)

        f = self.f_net(gated)
        g = self.g_net(gated)
        h = self.h_net(gated)
        time_gate = torch.sigmoid(-f)
        cfc_out = time_gate * g + (1 - time_gate) * h

        alpha = self.alpha.abs().clamp(max=1.0)
        return x + alpha * cfc_out


class QueryProjector(nn.Module):
    """
    DRIFT-inspired query-conditioned projection (residual version).
    
    Given a query, computes a per-dimension modulation that is ADDED to both
    query and entry fingerprints. This preserves the original information while
    injecting query-dependent emphasis.
    
    The residual strength is controlled by a learned scalar (alpha) initialized
    near zero so the model starts from the v2 baseline and gradually learns
    how much query-conditioning helps.
    """

    def __init__(self, fp_dim: int = 384, bottleneck: int = 64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(fp_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, fp_dim),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        query_fp: torch.Tensor,   # (B, fp_dim)
        entry_fps: torch.Tensor,  # (B, K, fp_dim)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Residual query-conditioned enrichment."""
        modulation = torch.tanh(self.gate(query_fp))  # (B, fp_dim) in [-1, 1]
        alpha = self.alpha.abs().clamp(max=1.0)

        q_enriched = query_fp + alpha * modulation
        e_enriched = entry_fps + alpha * modulation.unsqueeze(1)

        return q_enriched, e_enriched


class InputProjection(nn.Module):
    """Project fingerprints + distance + lightweight type signal into dense feature space."""

    def __init__(self, fp_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.query_proj = nn.Linear(fp_dim, hidden_dim)
        self.entry_proj = nn.Linear(fp_dim + 1 + TYPE_EMBED_DIM, hidden_dim)
        self.type_embed = nn.Embedding(NUM_ENTRY_TYPES, TYPE_EMBED_DIM)

    def forward(
        self,
        query_fp: torch.Tensor,       # (B, fp_dim)
        entry_fps: torch.Tensor,       # (B, K, fp_dim)
        entry_dists: torch.Tensor,     # (B, K)
        entry_types: torch.Tensor,     # (B, K) long
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (query_embed, entry_embeds): (B, H), (B, K, H)."""
        q = self.query_proj(query_fp)

        type_emb = self.type_embed(entry_types)
        entry_with_meta = torch.cat([
            entry_fps,
            entry_dists.unsqueeze(-1),
            type_emb,
        ], dim=-1)
        e = self.entry_proj(entry_with_meta)

        return q, e


class GatedLocalProcessing(nn.Module):
    """Input-dependent gating over codebook entries (LFM2 gated conv inspired)."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        query_embed: torch.Tensor,   # (B, H)
        entry_embeds: torch.Tensor,   # (B, K, H)
    ) -> torch.Tensor:
        """Returns gated entries: (B, K, H)."""
        B, K, H = entry_embeds.shape
        q_expanded = query_embed.unsqueeze(1).expand(-1, K, -1)
        combined = torch.cat([q_expanded, entry_embeds], dim=-1)

        gate = self.gate_net(combined)
        value = self.value_net(combined)

        return gate * value


class CfCDeliberation(nn.Module):
    """
    Closed-form Continuous-depth cell (Liquid Neural Network inspired).
    output = sigma(-f*t) * g + (1 - sigma(-f*t)) * h
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.f_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.g_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.h_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.t = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.f_net(x)
        g = self.g_net(x)
        h = self.h_net(x)
        time_gate = torch.sigmoid(-f * self.t)
        return time_gate * g + (1 - time_gate) * h


class CrossAttentionLayer(nn.Module):
    """Single-head cross-attention: judgment embedding attends to gated entries."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.scale = 1.0 / math.sqrt(hidden_dim)

    def forward(
        self,
        query: torch.Tensor,          # (B, H)
        entries: torch.Tensor,         # (B, K, H)
    ) -> torch.Tensor:
        """Returns attended output: (B, H)."""
        Q = self.q_proj(query).unsqueeze(1)
        K = self.k_proj(entries)
        V = self.v_proj(entries)

        attn_weights = torch.bmm(Q, K.transpose(1, 2)) * self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attended = torch.bmm(attn_weights, V).squeeze(1)

        out = self.out_proj(attended)
        return self.norm(query + out)


class PrototypicalDecision(nn.Module):
    """Prototypical decision with uniform class prototype averaging.

    Computes class prototypes by uniformly averaging entry embeddings per class,
    then scores classes by cosine similarity to the query. Learned temperature
    and per-class bias provide calibration.
    """

    def __init__(self, hidden_dim: int = 128, max_classes: int = 256):
        super().__init__()
        self.prototype_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.class_bias = nn.Parameter(torch.zeros(max_classes))
        self.max_classes = max_classes

    def forward(
        self,
        query_embed: torch.Tensor,     # (B, H)
        entry_embeds: torch.Tensor,     # (B, K, H)
        entry_class_ids: torch.Tensor,  # (B, K) long
        num_classes: int,
    ) -> torch.Tensor:
        """Returns class logits: (B, num_classes)."""
        B, K, H = entry_embeds.shape
        device = query_embed.device

        q = self.prototype_proj(query_embed)

        logits = torch.full((B, num_classes), -1e9, device=device)

        for c in range(num_classes):
            mask = (entry_class_ids == c).float()
            has_entries = mask.sum(dim=1) > 0  # (B,)

            counts = mask.sum(dim=1, keepdim=True).clamp(min=1e-8)
            weights = mask / counts

            prototype = (entry_embeds * weights.unsqueeze(-1)).sum(dim=1)

            sim = F.cosine_similarity(q, prototype, dim=-1)
            sim = sim.masked_fill(~has_entries, -1e9)
            logits[:, c] = sim

        logits = logits / self.temperature.abs().clamp(min=0.01)
        logits = logits + self.class_bias[:num_classes].unsqueeze(0)

        return logits


class JudgmentEngine(nn.Module):
    """
    Judgment engine v3 with DRIFT-inspired residual query projection.
    
    The QueryProjector adds a learned, query-conditioned modulation to all
    fingerprints while preserving the original retriever distances for
    distance-based weighting. This avoids disrupting what already works.
    """

    def __init__(self, fp_dim: int = 384, hidden_dim: int = 128, max_classes: int = 256):
        super().__init__()
        self.fp_dim = fp_dim
        self.hidden_dim = hidden_dim

        self.query_projector = QueryProjector(fp_dim, bottleneck=64)
        self.input_proj = InputProjection(fp_dim, hidden_dim)
        self.gated = GatedLocalProcessing(hidden_dim)
        self.cfc = CfCDeliberation(hidden_dim)
        self.cross_attn = CrossAttentionLayer(hidden_dim)
        self.decision = PrototypicalDecision(hidden_dim, max_classes)
        self.dist_temperature = nn.Parameter(torch.tensor(0.3))

    def forward(
        self,
        query_fp: torch.Tensor,        # (B, fp_dim)
        entry_fps: torch.Tensor,        # (B, K, fp_dim)
        entry_dists: torch.Tensor,      # (B, K)
        entry_class_ids: torch.Tensor,  # (B, K) long
        num_classes: int,
        entry_types: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns class logits: (B, num_classes)."""
        B, K = entry_dists.shape

        if entry_types is None:
            entry_types = torch.zeros(B, K, dtype=torch.long, device=query_fp.device)

        # DRIFT-inspired: residual query-conditioned enrichment
        q_enriched, e_enriched = self.query_projector(query_fp, entry_fps)

        # Use ORIGINAL retriever distances for distance weighting (proven to work)
        q_embed, e_embeds = self.input_proj(q_enriched, e_enriched, entry_dists, entry_types)

        gated_entries = self.gated(q_embed, e_embeds)

        dist_weights = F.softmax(
            -entry_dists / self.dist_temperature.abs().clamp(min=0.01), dim=-1
        )
        aggregated = (gated_entries * dist_weights.unsqueeze(-1)).sum(dim=1)

        judgment = self.cfc(aggregated)

        attended = self.cross_attn(judgment, gated_entries)

        logits = self.decision(
            attended, gated_entries, entry_class_ids, num_classes,
        )

        return logits

    def count_parameters(self) -> dict[str, int]:
        components = {
            "query_projector": self.query_projector,
            "input_proj": self.input_proj,
            "gated": self.gated,
            "cfc": self.cfc,
            "cross_attn": self.cross_attn,
            "decision": self.decision,
        }
        counts = {}
        for name, module in components.items():
            counts[name] = sum(p.numel() for p in module.parameters())
        counts["total"] = sum(counts.values())
        return counts

    def calibration_params(self) -> list[nn.Parameter]:
        return [self.decision.temperature, self.decision.class_bias]
