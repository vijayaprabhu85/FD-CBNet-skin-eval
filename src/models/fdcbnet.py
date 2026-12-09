"""FD-CBNet: Frequency-Disentangled Concept Bottleneck hybrid CNN-Transformer.

    x --HaarBandSplit--> x_L (shape/colour), x_H (texture)
    x_L, x_H --shared CNN backbone--> F_L, F_H        (band-specific input norm)
    F_b --CBAM_b--> 1x1 proj --> tokens_b + band embedding + position
    [CLS_L, CLS_H, tokens_L, tokens_H] --cross-band transformer--> z_L, z_H
    z_L --> low-band concept head   -> c_L   (e.g. blue-whitish veil, regression)
    z_H --> high-band concept head  -> c_H   (e.g. atypical network, streaks)
    [sigmoid(c), r] --> linear label predictor -> y
        r = optional low-dimensional residual (r_dim=0 gives a strict CBM)

Routing modes (used for the routing ablation):
    "prior"  - concepts routed to the band given by the concept vocabulary
    "swap"   - every concept routed to the opposite band
    "shared" - every concept predicted from [z_L ; z_H]

Test-time intervention: pass `concept_override` (probabilities in [0,1]) and
`override_mask` (1 = replace) to forward() to substitute expert concepts.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import timm
import torch
import torch.nn as nn

from .cbam import CBAM
from .wavelet import HaarBandSplit


class FDCBNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        concept_bands: List[str],
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        wavelet_levels: int = 2,
        use_cbam: bool = True,
        dim: int = 384,
        depth: int = 2,
        heads: int = 8,
        dropout: float = 0.3,
        residual_dim: int = 16,
        residual_dropout: float = 0.5,
        routing: str = "prior",
        use_wavelet: bool = True,
        concept_source: str = "post",
    ) -> None:
        super().__init__()
        if routing not in {"prior", "swap", "shared"}:
            raise ValueError(f"routing must be prior|swap|shared, got {routing!r}")
        self.num_concepts = len(concept_bands)
        self.routing = routing
        self.use_wavelet = use_wavelet
        self.residual_dim = residual_dim
        # "post": concept heads read the class tokens after the cross-band Transformer (bands already mixed).
        # "pre":  concept heads read each band's own pooled features before any cross-band exchange
        #         (band-isolated test of the routing hypothesis).
        if concept_source not in {"post", "pre"}:
            raise ValueError(f"concept_source must be post|pre, got {concept_source!r}")
        self.concept_source = concept_source

        bands = list(concept_bands)
        if routing == "swap":
            bands = ["high" if b == "low" else "low" for b in bands]
        low_idx = [i for i, b in enumerate(bands) if b == "low"]
        high_idx = [i for i, b in enumerate(bands) if b == "high"]
        self.register_buffer("low_idx", torch.tensor(low_idx, dtype=torch.long), persistent=False)
        self.register_buffer("high_idx", torch.tensor(high_idx, dtype=torch.long), persistent=False)

        self.split = HaarBandSplit(wavelet_levels)
        # x_H is near zero-mean with small variance; give each band its own input norm.
        self.in_norm_low = nn.BatchNorm2d(3)
        self.in_norm_high = nn.BatchNorm2d(3)

        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(-1,))
        feat_dim = self.backbone.feature_info.channels()[-1]

        self.cbam_low = CBAM(feat_dim) if use_cbam else nn.Identity()
        self.cbam_high = CBAM(feat_dim) if use_cbam else nn.Identity()
        self.proj_low = nn.Conv2d(feat_dim, dim, 1)
        self.proj_high = nn.Conv2d(feat_dim, dim, 1)

        self.cls_low = nn.Parameter(torch.zeros(1, 1, dim))
        self.cls_high = nn.Parameter(torch.zeros(1, 1, dim))
        self.band_embed = nn.Parameter(torch.zeros(2, 1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, dim))
        for p in (self.cls_low, self.cls_high, self.band_embed, self.pos_embed):
            nn.init.trunc_normal_(p, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=4 * dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.pre_norm_low = nn.LayerNorm(dim)
        self.pre_norm_high = nn.LayerNorm(dim)

        if routing == "shared":
            self.head_all = nn.Linear(2 * dim, self.num_concepts)
        else:
            self.head_low = nn.Linear(dim, len(low_idx)) if low_idx else None
            self.head_high = nn.Linear(dim, len(high_idx)) if high_idx else None

        if residual_dim > 0:
            self.residual = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * dim, residual_dim))
            self.residual_drop = nn.Dropout(residual_dropout)
        self.label_head = nn.Linear(self.num_concepts + residual_dim, num_classes)

        self._fmaps: Dict[str, torch.Tensor] = {}

    # Grad-CAM hook points, one per band.
    @property
    def cam_target_layer(self) -> nn.Module:
        return self.proj_high

    @property
    def cam_target_layer_low(self) -> nn.Module:
        return self.proj_low

    def _encode(self, x: torch.Tensor, band: str) -> torch.Tensor:
        fmap = self.backbone(x)[-1]
        fmap = (self.cbam_low if band == "low" else self.cbam_high)(fmap)
        fmap = (self.proj_low if band == "low" else self.proj_high)(fmap)
        self._fmaps[band] = fmap
        return fmap.flatten(2).transpose(1, 2)  # B, N, D

    def forward(
        self,
        x: torch.Tensor,
        concept_override: Optional[torch.Tensor] = None,
        override_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.use_wavelet:
            x_low, x_high = self.split(x)
        else:  # ablation: both streams see the raw image
            x_low, x_high = x, x
        t_low = self._encode(self.in_norm_low(x_low), "low")
        t_high = self._encode(self.in_norm_high(x_high), "high")
        b, n, _ = t_low.shape
        pos = self.pos_embed[:, :n]
        tokens = torch.cat([
            self.cls_low.expand(b, -1, -1) + self.band_embed[0],
            self.cls_high.expand(b, -1, -1) + self.band_embed[1],
            t_low + pos + self.band_embed[0],
            t_high + pos + self.band_embed[1],
        ], dim=1)
        tokens = self.norm(self.transformer(tokens))
        z_low, z_high = tokens[:, 0], tokens[:, 1]
        if self.concept_source == "pre":
            c_low, c_high = self.pre_norm_low(t_low.mean(1)), self.pre_norm_high(t_high.mean(1))
        else:
            c_low, c_high = z_low, z_high

        c_logits = x.new_zeros(b, self.num_concepts)
        if self.routing == "shared":
            c_logits = self.head_all(torch.cat([c_low, c_high], 1))
        else:
            if self.head_low is not None:
                c_logits = c_logits.index_copy(1, self.low_idx, self.head_low(c_low).to(c_logits.dtype))
            if self.head_high is not None:
                c_logits = c_logits.index_copy(1, self.high_idx, self.head_high(c_high).to(c_logits.dtype))

        c_prob = torch.sigmoid(c_logits)
        if concept_override is not None:
            m = override_mask if override_mask is not None else torch.ones_like(c_prob)
            c_prob = m * concept_override + (1 - m) * c_prob

        feats = [c_prob]
        if self.residual_dim > 0:
            feats.append(self.residual_drop(self.residual(torch.cat([z_low, z_high], 1))))
        logits = self.label_head(torch.cat(feats, 1))
        return {"logits": logits, "concept_logits": c_logits, "z_low": z_low, "z_high": z_high}
