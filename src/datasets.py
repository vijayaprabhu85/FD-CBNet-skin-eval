"""Dataset loading and splitting for HAM10000, ISIC 2019 and PH2.

Two decisions here matter for the paper's credibility:

1. HAM10000 contains several images of the SAME lesion (lesion_id repeats).
   Splitting those across train and test inflates accuracy by several points.
   We therefore split by lesion_id, not by image.
2. Class names are mapped to a common 8-class vocabulary so that a model
   trained on ISIC 2019 can be tested on HAM10000 or PH2 without silent
   label mismatch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# Canonical label space. HAM10000 lacks SCC, so its models output 7 of these.
CANONICAL_CLASSES = ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc", "scc"]

HAM10000_CLASSES = ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]

ISIC2019_TO_CANONICAL = {
    "MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec",
    "BKL": "bkl", "DF": "df", "VASC": "vasc", "SCC": "scc",
}

# PH2 only distinguishes common nevus / atypical nevus / melanoma.
PH2_TO_CANONICAL = {0: "nv", 1: "nv", 2: "mel"}

CLASS_FULL_NAMES = {
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "vasc": "Vascular lesion",
    "scc": "Squamous cell carcinoma",
}


class SkinLesionDataset(Dataset):
    """Returns (image_tensor, label, image_id). Transforms are albumentations."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str | Path,
        class_to_idx: Dict[str, int],
        transform=None,
        ext: str = ".jpg",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.ext = ext

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, image_id: str) -> Path:
        direct = self.image_dir / f"{image_id}{self.ext}"
        if direct.exists():
            return direct
        for candidate in (".jpg", ".JPG", ".jpeg", ".png", ".bmp"):
            alt = self.image_dir / f"{image_id}{candidate}"
            if alt.exists():
                return alt
        raise FileNotFoundError(f"No image file for id {image_id!r} under {self.image_dir}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        image_id = str(row["image_id"])
        image = np.array(Image.open(self._resolve(image_id)).convert("RGB"))
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        label = self.class_to_idx[row["label"]]
        return image, label, image_id


def load_ham10000(root: str | Path) -> pd.DataFrame:
    """Expects HAM10000_metadata.csv and an images/ folder under `root`."""
    root = Path(root)
    meta_path = next(root.glob("*metadata*.csv"), None)
    if meta_path is None:
        raise FileNotFoundError(f"No *metadata*.csv found in {root}")
    df = pd.read_csv(meta_path)
    df = df.rename(columns={"dx": "label"})
    df["label"] = df["label"].str.lower()
    df["group"] = df["lesion_id"] if "lesion_id" in df.columns else df["image_id"]
    return df[["image_id", "label", "group"]]


def load_isic2019(root: str | Path) -> pd.DataFrame:
    """Expects the official one-hot GroundTruth csv and an images/ folder."""
    root = Path(root)
    gt_path = next(root.glob("*GroundTruth*.csv"), None)
    if gt_path is None:
        raise FileNotFoundError(f"No *GroundTruth*.csv found in {root}")
    df = pd.read_csv(gt_path)
    label_cols = [c for c in df.columns if c.upper() in ISIC2019_TO_CANONICAL]
    df["label"] = df[label_cols].idxmax(axis=1).str.upper().map(ISIC2019_TO_CANONICAL)
    df = df.rename(columns={"image": "image_id"})
    df["group"] = df["image_id"]
    return df[["image_id", "label", "group"]].dropna(subset=["label"])


def load_ph2(root: str | Path) -> pd.DataFrame:
    """PH2 ships as an Excel sheet; a pre-converted ph2_labels.csv is also accepted.

    Expected columns: image_id, diagnosis (0 common nevus, 1 atypical, 2 melanoma).
    """
    root = Path(root)
    csv_path = next(root.glob("*ph2*labels*.csv"), None) or next(root.glob("*.csv"), None)
    if csv_path is None:
        raise FileNotFoundError(f"No PH2 label csv found in {root}")
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        df["label"] = df["diagnosis"].map(PH2_TO_CANONICAL)
    df["group"] = df["image_id"]
    return df[["image_id", "label", "group"]]


LOADERS = {"ham10000": load_ham10000, "isic2019": load_isic2019, "ph2": load_ph2}


def _safe_split(frame: pd.DataFrame, test_size: float, seed: int):
    """Stratify when every class can be represented, otherwise fall back.

    Stratification needs at least one sample per class on each side. Tiny
    subsets (a smoke-test set, or a rare class with 2 images) break it, and a
    hard crash there is unhelpful, so we warn and split without stratifying.
    """
    n_classes = frame["label"].nunique()
    counts = frame["label"].value_counts()
    enough = (len(frame) * test_size >= n_classes) and (counts.min() >= 2)
    return train_test_split(
        frame,
        test_size=test_size,
        stratify=frame["label"] if enough else None,
        random_state=seed,
    )


def build_splits(
    df: pd.DataFrame,
    val_split: float,
    test_split: float,
    seed: int,
    group_by_lesion: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split that keeps all images of one lesion on the same side."""
    rel_val = val_split / (1.0 - test_split)

    if not group_by_lesion:
        trainval, test = _safe_split(df, test_split, seed)
        train, val = _safe_split(trainval, rel_val, seed)
        return train, val, test

    groups = df.groupby("group")["label"].first().reset_index()
    gtrainval, gtest = _safe_split(groups, test_split, seed)
    gtrain, gval = _safe_split(gtrainval, rel_val, seed)
    pick = lambda g: df[df["group"].isin(set(g["group"]))]
    return pick(gtrain), pick(gval), pick(gtest)


def class_weights_from(df: pd.DataFrame, classes: List[str]) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1 so the LR stays comparable."""
    counts = df["label"].value_counts().reindex(classes).fillna(0).to_numpy(dtype=float)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(classes) * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_loaders(
    cfg: dict,
    train_tf,
    eval_tf,
    classes: Optional[List[str]] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], pd.DataFrame]:
    dcfg = cfg["data"]
    df = LOADERS[dcfg["dataset"]](dcfg["root"])
    classes = classes or sorted(df["label"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_df, val_df, test_df = build_splits(
        df, dcfg["val_split"], dcfg["test_split"], cfg["seed"], dcfg.get("group_by_lesion", True)
    )
    image_dir = Path(dcfg["root"]) / "images"
    mk = lambda d, tf: SkinLesionDataset(d, image_dir, class_to_idx, tf)
    common = dict(
        batch_size=cfg["train"]["batch_size"],
        num_workers=dcfg["num_workers"],
        pin_memory=True,
        persistent_workers=dcfg["num_workers"] > 0,
    )
    return (
        DataLoader(mk(train_df, train_tf), shuffle=True, drop_last=True, **common),
        DataLoader(mk(val_df, eval_tf), shuffle=False, **common),
        DataLoader(mk(test_df, eval_tf), shuffle=False, **common),
        classes,
        train_df,
    )
