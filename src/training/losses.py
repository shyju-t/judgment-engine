"""
Composite loss function for judgment engine training.

Components:
  1. Classification loss: cross-entropy on logits
  2. Confidence loss: calibrate softmax confidence with correctness
  3. Consistency loss: invariance across codebook modes
  4. Margin loss: push correct class above others by a margin
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def classification_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy. logits: (B, C), targets: (B,) long."""
    return F.cross_entropy(logits, targets)


def confidence_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Penalize overconfident wrong predictions and underconfident correct predictions.
    Uses binary cross-entropy between max softmax prob and correctness indicator.
    """
    probs = F.softmax(logits, dim=-1)
    max_probs = probs.max(dim=-1).values
    preds = logits.argmax(dim=-1)
    correct = (preds == targets).float()
    return F.binary_cross_entropy(max_probs.clamp(1e-6, 1 - 1e-6), correct)


def margin_loss(
    logits: torch.Tensor, targets: torch.Tensor, margin: float = 0.3
) -> torch.Tensor:
    """
    Push correct class logit above the highest wrong class logit by a margin.
    """
    B, C = logits.shape
    correct_logits = logits.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)

    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, targets.unsqueeze(1), False)
    wrong_logits = logits.masked_fill(~mask, -1e9).max(dim=-1).values  # (B,)

    losses = F.relu(margin - (correct_logits - wrong_logits))
    return losses.mean()


class CompositeLoss:
    """Weighted combination of classification, confidence, and margin losses."""

    def __init__(
        self,
        cls_weight: float = 1.0,
        conf_weight: float = 0.3,
        margin_weight: float = 0.2,
        margin: float = 0.3,
    ):
        self.cls_weight = cls_weight
        self.conf_weight = conf_weight
        self.margin_weight = margin_weight
        self.margin = margin

    def __call__(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cls = classification_loss(logits, targets)
        conf = confidence_loss(logits, targets)
        mrg = margin_loss(logits, targets, self.margin)

        total = (
            self.cls_weight * cls
            + self.conf_weight * conf
            + self.margin_weight * mrg
        )

        breakdown = {
            "loss_total": total.item(),
            "loss_cls": cls.item(),
            "loss_conf": conf.item(),
            "loss_margin": mrg.item(),
        }
        return total, breakdown
