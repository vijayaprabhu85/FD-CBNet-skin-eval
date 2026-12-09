"""Hybrid CNN-Transformer classifier.

Architecture:

    image -> CNN backbone (ConvNeXt-Tiny or EfficientNet-B3)
          -> CBAM attention on the final feature map
          -> 1x1 projection to transformer width
          -> flatten HxW into tokens, prepend CLS, add learned position embedding
          -> N transformer encoder layers (global context over the whole lesion)
          -> CLS token -> linear head

Why this shape. The CNN supplies local texture, pigment network and border
detail, which is what convolution is good at and what dermoscopy depends on.
The transformer then relates distant parts of the lesion to each other, which
is how asymmetry and irregular border - the A and B of the ABCD rule - are
actually judged. A pure ViT would need far more data than these datasets hold;
a pure CNN never sees the whole lesion at once.

The final conv feature map is exposed as `cam_target_layer` so Grad-CAM has a
well-defined hook point.
"""
from __future__ import annotations

from typing import Tuple

import timm
import torch
import torch.nn as nn

from .cbam import CBAM

BACKBONE_SPECS = {
    "convnext_tiny": ("convnext_tiny", 768),
    "efficientnet_b3": ("efficientnet_b3", 1536),
    "convnext_small": ("convnext_small", 768),
    "efficientnet_b0": ("efficientnet_b0", 1280),
}


class HybridCNNTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        use_cbam: bool = True,
        dim: int = 384,
        depth: int = 2,
        heads: int = 8,
        dropout: float = 0.3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if backbone not in BACKBONE_SPECS:
            raise ValueError(f"Unknown backbone {backbone!r}; choose from {list(BACKBONE_SPECS)}")
        timm_name, feat_dim = BACKBONE_SPECS[backbone]

        self.backbone = timm.create_model(
            timm_name, pretrained=pretrained, features_only=True, out_indices=(-1,)
        )
        feat_dim = self.backbone.feature_info.channels()[-1]

        self.use_cbam = use_cbam
        self.cbam = CBAM(feat_dim) if use_cbam else nn.Identity()
        self.proj = nn.Conv2d(feat_dim, dim, kernel_size=1)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024 + 1, dim))  # sliced to need
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

        self._feature_map: torch.Tensor | None = None

    @property
    def cam_target_layer(self) -> nn.Module:
        """Grad-CAM hook point: the last conv stage, after CBAM re-weighting."""
        return self.proj

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fmap = self.backbone(x)[-1]          # B, C, H, W
        fmap = self.cbam(fmap)
        fmap = self.proj(fmap)               # B, D, H, W
        self._feature_map = fmap
        b, d, h, w = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)        # B, HW, D
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed[:, : tokens.size(1)]
        tokens = self.transformer(tokens)
        return self.norm(tokens[:, 0]), fmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls, _ = self.forward_features(x)
        return self.head(cls)

    def attention_map(self) -> torch.Tensor | None:
        """CBAM spatial map from the last forward pass, for figures."""
        if self.use_cbam and isinstance(self.cbam, CBAM):
            return self.cbam.spatial.last_map
        return None
