"""Data for FD-CBNet: unified frames with optional labels and concepts.

Every loader returns a DataFrame with columns
    path      absolute image path
    label     class name, or None when the image has no usable diagnosis
    group     lesion / patient id, used to keep splits leakage-free
    domain    dataset name
    fst       Fitzpatrick skin type group (or None)
    c::<name> one column per concept, NaN when not annotated

Protocol A (dermoscopic generalisation)
    source: ISIC 2019 (contains HAM10000; split by lesion_id) + Derm7pt train
    external test: Derm7pt test, PH2, PAD-UFES-20
Protocol B (skin-tone fairness)
    source: Fitzpatrick17k (SkinCon subset carries concepts)
    external test: DDI (stratified by FST I-II / III-IV / V-VI)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .concepts import derm7pt_concept_frame, skincon_concepts

PROTOCOL_A_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "scc", "vasc"]
PROTOCOL_B_CLASSES = ["non_malignant", "malignant"]

ISIC2019_MAP = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl",
                "DF": "df", "VASC": "vasc", "SCC": "scc"}
PAD_MAP = {"BCC": "bcc", "SCC": "scc", "ACK": "akiec", "SEK": "bkl", "MEL": "mel", "NEV": "nv"}


def _find_image(img_dir: Path, stem: str) -> Path:
    for ext in ("", ".jpg", ".JPG", ".jpeg", ".png", ".bmp"):
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return img_dir / f"{stem}.jpg"  # reported as missing at load time


def _derm7pt_dx(d: str) -> Optional[str]:
    d = str(d).lower()
    if "melanoma" in d:
        return "mel"
    if "basal cell" in d:
        return "bcc"
    if "nevus" in d:
        return "nv"
    if "seborrheic" in d or "lentigo" in d:
        return "bkl"
    if "dermatofibroma" in d:
        return "df"
    if "vascular" in d:
        return "vasc"
    return None  # miscellaneous: concepts only


def load_isic2019(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    gt = pd.read_csv(next(root.glob("*GroundTruth*.csv")))
    cols = [c for c in gt.columns if c.upper() in ISIC2019_MAP]
    gt["label"] = gt[cols].idxmax(axis=1).str.upper().map(ISIC2019_MAP)
    meta_path = next(root.glob("*Metadata*.csv"), None)
    gt["group"] = gt["image"]
    if meta_path is not None:
        meta = pd.read_csv(meta_path)
        if "lesion_id" in meta.columns:
            gt = gt.merge(meta[["image", "lesion_id"]], on="image", how="left")
            gt["group"] = gt["lesion_id"].fillna(gt["image"])
    img_dir = root / "images"
    return pd.DataFrame({
        "path": [str(_find_image(img_dir, s)) for s in gt["image"]],
        "label": gt["label"], "group": gt["group"].astype(str), "domain": "isic2019", "fst": None,
    })


def load_derm7pt(root: str | Path) -> Tuple[Dict[str, pd.DataFrame], List[str], List[str]]:
    """Official split from meta/{train,valid,test}_indexes.csv; dermoscopic image only."""
    root = Path(root)
    meta = pd.read_csv(root / "meta" / "meta.csv")
    conc, names, bands = derm7pt_concept_frame(meta)
    base = pd.DataFrame({
        "path": [str(root / "images" / p) for p in meta["derm"]],
        "label": meta["diagnosis"].map(_derm7pt_dx),
        "group": "d7_" + meta["case_num"].astype(str), "domain": "derm7pt", "fst": None,
    })
    for n in names:
        base[f"c::{n}"] = conc[n].values
    splits = {}
    for name, fname in (("train", "train_indexes.csv"), ("val", "valid_indexes.csv"), ("test", "test_indexes.csv")):
        idx = pd.read_csv(root / "meta" / fname)["indexes"].values
        splits[name] = base.iloc[idx].reset_index(drop=True)
    return splits, names, bands


def load_ph2(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(next(root.glob("*.csv")))
    lab = df["label"] if "label" in df.columns else df["diagnosis"].map({0: "nv", 1: "nv", 2: "mel"})
    return pd.DataFrame({"path": [str(_find_image(root / "images", s)) for s in df["image_id"]],
                         "label": lab, "group": df["image_id"].astype(str), "domain": "ph2", "fst": None})


def load_pad_ufes(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(root / "metadata.csv")
    fst = df["fitspatrick"] if "fitspatrick" in df.columns else None
    return pd.DataFrame({
        "path": [str(root / "images" / s) for s in df["img_id"]],
        "label": df["diagnostic"].map(PAD_MAP), "group": df["patient_id"].astype(str),
        "domain": "pad_ufes20", "fst": fst,
    })


def _fst_group(v) -> Optional[str]:
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}.get(v)


def load_fitzpatrick17k(root: str | Path, skincon_csv: Optional[str | Path] = None,
                        min_count: int = 50) -> Tuple[pd.DataFrame, List[str], List[str]]:
    root = Path(root)
    df = pd.read_csv(next(root.glob("fitzpatrick17k*.csv")))
    fst_col = "fitzpatrick_scale" if "fitzpatrick_scale" in df.columns else "fitzpatrick"
    out = pd.DataFrame({
        "path": [str(_find_image(root / "images", h)) for h in df["md5hash"]],
        "label": np.where(df["three_partition_label"].str.lower() == "malignant", "malignant", "non_malignant"),
        "group": df["md5hash"].astype(str), "domain": "fitzpatrick17k",
        "fst": df[fst_col].map(_fst_group),
    })
    names, bands = [], []
    if skincon_csv is not None:
        sc = pd.read_csv(skincon_csv)
        sc["md5hash"] = sc["ImageID"].astype(str).str.replace(r"\.[a-zA-Z]+$", "", regex=True)
        names, bands, unrouted = skincon_concepts(sc, min_count)
        if unrouted:
            print(f"[skincon] columns without band routing (ignored): {unrouted}")
        dnc = "Do not consider this image"
        if dnc in sc.columns:  # images the annotators flagged as unusable carry no concept labels
            sc.loc[sc[dnc].fillna(0).astype(float) > 0, names] = float("nan")
        sc = sc.set_index("md5hash")
        for n in names:
            out[f"c::{n}"] = out["group"].map(sc[n]).astype(float)
    return out, names, bands


def load_ddi(root: str | Path, skincon_csv: Optional[str | Path] = None,
             concept_names: Optional[List[str]] = None) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(next(root.glob("*ddi*metadata*.csv")))
    out = pd.DataFrame({
        "path": [str(root / "images" / f) for f in df["DDI_file"]],
        "label": np.where(df["malignant"].astype(str).str.lower() == "true", "malignant", "non_malignant"),
        "group": df["DDI_file"].astype(str), "domain": "ddi",
        "fst": df["skin_tone"].map({12: "I-II", 34: "III-IV", 56: "V-VI"}),
    })
    if skincon_csv is not None and concept_names and not Path(skincon_csv).exists():
        print(f"[ddi] SkinCon DDI annotations not found ({skincon_csv}); DDI concept AUROC will be skipped")
    elif skincon_csv is not None and concept_names:
        sc = pd.read_csv(skincon_csv).set_index("ImageID")
        for n in concept_names:
            if n in sc.columns:
                out[f"c::{n}"] = out["group"].map(sc[n]).astype(float)
    return out


class ConceptDataset(Dataset):
    def __init__(self, df: pd.DataFrame, classes: List[str], concept_names: List[str], transform=None):
        self.df = df.reset_index(drop=True)
        self.c2i = {c: i for i, c in enumerate(classes)}
        self.concept_names = concept_names
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        img = np.array(Image.open(r["path"]).convert("RGB"))
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        lab = r["label"]
        has_label = isinstance(lab, str) and lab in self.c2i
        cv = np.array([r.get(f"c::{n}", np.nan) for n in self.concept_names], dtype=np.float32)
        cmask = ~np.isnan(cv)
        return {
            "image": img,
            "label": torch.tensor(self.c2i[lab] if has_label else 0),
            "label_mask": torch.tensor(float(has_label)),
            "concepts": torch.tensor(np.nan_to_num(cv, nan=0.0)),
            "concept_mask": torch.tensor(cmask.astype(np.float32)),
            "index": torch.tensor(i),
        }


def concept_oversampling_weights(df: pd.DataFrame, concept_names: List[str], target_frac: float = 0.25) -> np.ndarray:
    """Sampler weights so ~target_frac of each batch carries concept labels."""
    has_c = df[[f"c::{n}" for n in concept_names]].notna().any(axis=1).values if concept_names else np.zeros(len(df), bool)
    n_c, n_u = has_c.sum(), (~has_c).sum()
    if n_c == 0 or n_u == 0:
        return np.ones(len(df))
    w = np.where(has_c, target_frac / n_c, (1 - target_frac) / n_u)
    return w / w.sum() * len(df)
