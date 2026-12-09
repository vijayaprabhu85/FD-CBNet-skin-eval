"""Focal loss with optional class weighting.

Skin datasets are severely skewed: in HAM10000 roughly 67% of images are
melanocytic nevi while dermatofibroma is under 1.2%. Plain cross-entropy
converges to a model that is accurate overall and useless on the rare
malignant classes, which are the ones that matter clinically.

Focal loss down-weights examples the model already classifies confidently
(the easy nevi) so gradient signal concentrates on the hard, rare classes.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, target,
            weight=self.weight.to(logits.device) if self.weight is not None else None,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce)
        loss = (1.0 - pt) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(cfg: dict, class_weights: Optional[torch.Tensor] = None) -> nn.Module:
    lcfg = cfg["loss"]
    weight = class_weights if lcfg.get("use_class_weights", True) else None
    smoothing = cfg["train"].get("label_smoothing", 0.0)
    name = lcfg["name"].lower()
    if name == "focal":
        return FocalLoss(lcfg.get("focal_gamma", 2.0), weight, smoothing)
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=smoothing)
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=smoothing)
    raise ValueError(f"Unknown loss {name!r}")
