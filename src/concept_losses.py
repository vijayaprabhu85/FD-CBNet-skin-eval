"""Joint loss for FD-CBNet with partially annotated data.

    L = mean_{i: label_mask_i} Focal(y_i)  +  lambda_c * mean_{(i,j): concept_mask_ij} BCE(c_ij)

Images from datasets without concept annotation (HAM10000, ISIC 2019, the
non-SkinCon part of Fitzpatrick17k) carry concept_mask = 0, so they train only
the label path. Derm7pt cases whose diagnosis has no canonical class (MISC)
carry label_mask = 0, so they train only the concept heads.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import FocalLoss


class ConceptBottleneckLoss(nn.Module):
    def __init__(
        self,
        concept_weight: float = 1.0,
        gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
        concept_pos_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.focal = FocalLoss(gamma, class_weights, reduction="none")
        self.concept_weight = concept_weight
        self.register_buffer("pos_weight", concept_pos_weight if concept_pos_weight is not None else None)

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        lm = batch["label_mask"].float()
        cls = (self.focal(out["logits"].float(), batch["label"]) * lm).sum() / lm.sum().clamp_min(1.0)

        cm = batch["concept_mask"].float()
        bce = F.binary_cross_entropy_with_logits(
            out["concept_logits"].float(), batch["concepts"].float(),
            pos_weight=self.pos_weight, reduction="none",
        )
        con = (bce * cm).sum() / cm.sum().clamp_min(1.0)
        return {"loss": cls + self.concept_weight * con, "cls": cls.detach(), "concept": con.detach()}
