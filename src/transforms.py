"""Augmentation pipelines for dermoscopic images.

Dermoscopy-specific choices:
 - Full dihedral symmetry (flips + 90 degree rotations). A lesion has no
   canonical orientation, so this is free data rather than a distortion.
 - Mild colour jitter only. Colour carries diagnostic signal (blue-white veil,
   regression structures), so aggressive jitter destroys the feature you need.
 - Synthetic hair occlusion. Hair is the most common artefact in dermoscopy and
   a model that has never seen it fails on hairy test images.
"""
from __future__ import annotations

import random

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SyntheticHair(A.ImageOnlyTransform):
    """Draws thin dark curves to imitate body hair over the lesion."""

    def __init__(self, n_hairs: tuple[int, int] = (4, 18), always_apply=False, p=0.15):
        super().__init__(always_apply, p)
        self.n_hairs = n_hairs

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        img = img.copy()
        h, w = img.shape[:2]
        for _ in range(random.randint(*self.n_hairs)):
            x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
            x2, y2 = random.randint(0, w - 1), random.randint(0, h - 1)
            ctrl_x = (x1 + x2) // 2 + random.randint(-w // 6, w // 6)
            ctrl_y = (y1 + y2) // 2 + random.randint(-h // 6, h // 6)
            pts = []
            for t in np.linspace(0, 1, 24):
                px = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * ctrl_x + t**2 * x2
                py = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * ctrl_y + t**2 * y2
                pts.append([int(px), int(py)])
            shade = random.randint(10, 60)
            cv2.polylines(
                img, [np.array(pts, dtype=np.int32)], False,
                (shade, shade, shade), random.randint(1, 3), cv2.LINE_AA,
            )
        return img

    def get_transform_init_args_names(self):
        return ("n_hairs",)


def build_transforms(cfg: dict):
    size = cfg["data"]["image_size"]
    a = cfg["augment"]
    train = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=a["hflip"]),
        A.VerticalFlip(p=a["vflip"]),
        A.RandomRotate90(p=a["rotate90"]),
        A.Affine(  # shift +-6%, scale 0.85-1.15, rotate +-25 deg (ShiftScaleRotate equivalent)
            translate_percent=(-0.06, 0.06), scale=(0.85, 1.15), rotate=(-25, 25),
            border_mode=cv2.BORDER_REFLECT_101, p=a["shift_scale_rotate"],
        ),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02, p=a["color_jitter"]),
        SyntheticHair(p=a["hair_augment"]),
        A.CoarseDropout(  # albumentations >= 2.0 API
            num_holes_range=(1, 6), hole_height_range=(size // 24, size // 12),
            hole_width_range=(size // 24, size // 12), fill=0, p=a["coarse_dropout"],
        ),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ToTensorV2(),
    ])
    evaluate = A.Compose([
        A.Resize(size, size),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ToTensorV2(),
    ])
    return train, evaluate


def denormalize(tensor):
    """Undo normalisation for Grad-CAM overlays."""
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    img = tensor.detach().cpu().numpy() * std + mean
    return np.clip(img.transpose(1, 2, 0), 0, 1)
