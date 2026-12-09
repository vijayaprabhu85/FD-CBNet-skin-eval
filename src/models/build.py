"""Model factory: the hybrid plus every baseline the paper benchmarks against.

Baselines are created through timm with the same input size and the same
training recipe as the hybrid, which is the only way the comparison table
means anything.
"""
from __future__ import annotations

import timm
import torch.nn as nn

from .hybrid import HybridCNNTransformer

BASELINE_NAMES = {
    "resnet50": "resnet50",
    "vgg16": "vgg16_bn",
    "densenet121": "densenet121",
    "vit_base": "vit_base_patch16_224",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "convnext_tiny": "convnext_tiny",
    "efficientnet_b3": "efficientnet_b3",
}


def build_model(cfg: dict, num_classes: int) -> nn.Module:
    mcfg = cfg["model"]
    name = mcfg["name"].lower()

    if name == "hybrid":
        return HybridCNNTransformer(
            num_classes=num_classes,
            backbone=mcfg.get("backbone", "convnext_tiny"),
            pretrained=mcfg.get("pretrained", True),
            use_cbam=mcfg.get("use_cbam", True),
            dim=mcfg.get("transformer_dim", 384),
            depth=mcfg.get("transformer_layers", 2),
            heads=mcfg.get("transformer_heads", 8),
            dropout=mcfg.get("dropout", 0.3),
        )

    if name in BASELINE_NAMES:
        return timm.create_model(
            BASELINE_NAMES[name],
            pretrained=mcfg.get("pretrained", True),
            num_classes=num_classes,
            drop_rate=mcfg.get("dropout", 0.3),
        )

    raise ValueError(f"Unknown model {name!r}. Options: hybrid, {', '.join(BASELINE_NAMES)}")


def param_groups(model: nn.Module, lr: float, backbone_mult: float):
    """Lower LR on pretrained weights, full LR on the new transformer and head."""
    backbone, head = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if pname.startswith("backbone") else head).append(p)
    if not backbone:
        return [{"params": head, "lr": lr}]
    return [
        {"params": backbone, "lr": lr * backbone_mult},
        {"params": head, "lr": lr},
    ]
