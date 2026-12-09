"""Concept vocabularies and their frequency-band routing.

Routing principle: colour and gross morphology are spatially smooth and live
in the Haar approximation band ("low"); fine surface and network texture lives
in the detail bands ("high").

Dermoscopic concepts follow the 7-point checklist (Argenziano et al., 1998)
binarised to the clinically scored positive criterion, using the Derm7pt
annotation values (Kawahara et al., JBHI 2019).

Clinical concepts follow SkinCon (Daneshjou et al., NeurIPS 2022). The final
SkinCon set is every concept with >= `min_count` positive images in the
training split (22 concepts at min_count=50 in the original paper); concepts
not in the routing table are reported and routed to "low" by default.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

# name -> (band, derm7pt column, set of raw values that make the concept positive)
DERM7PT_CONCEPTS: Dict[str, Tuple[str, str, set]] = {
    "atypical_pigment_network": ("high", "pigment_network", {"atypical"}),
    "irregular_streaks": ("high", "streaks", {"irregular"}),
    "irregular_dots_globules": ("high", "dots_and_globules", {"irregular"}),
    "atypical_vascular": ("high", "vascular_structures", {"dotted", "linear irregular", "within regression"}),
    "blue_whitish_veil": ("low", "blue_whitish_veil", {"present"}),
    "regression_structures": ("low", "regression_structures", {
        "blue areas", "white areas", "combinations"}),
    "irregular_pigmentation": ("low", "pigmentation", {"diffuse irregular", "localized irregular"}),
}

# SkinCon concept name (as in the released csv header) -> band.
SKINCON_BANDS: Dict[str, str] = {
    # colour descriptors -> low
    "Erythema": "low", "Brown(Hyperpigmentation)": "low", "White(Hypopigmentation)": "low",
    "Purple": "low", "Yellow": "low", "Black": "low", "Blue": "low", "Pigmented": "low",
    # gross morphology / elevation -> low
    "Papule": "low", "Plaque": "low", "Nodule": "low", "Patch": "low", "Macule": "low",
    "Dome-shaped": "low", "Flat topped": "low", "Pedunculated": "low", "Exophytic/Fungating": "low",
    "Bulla": "low", "Vesicle": "low", "Pustule": "low", "Wheal": "low", "Cyst": "low", "Induration": "low",
    # surface texture -> high
    "Scale": "high", "Crust": "high", "Erosion": "high", "Ulcer": "high", "Telangiectasia": "high",
    "Xerosis": "high", "Warty/Papillomatous": "high", "Lichenification": "high", "Exudate": "high",
    "Fissure": "high", "Friable": "high", "Comedo": "high", "Umbilicated": "high", "Atrophy": "high",
    "Scar": "high", "Excoriation": "high", "Translucent": "high", "Abscess": "high", "Sclerosis": "high",
    "Burrow": "high", "Salmon": "low", "Poikiloderma": "high", "Do not consider this image": None,
}


def derm7pt_concept_frame(meta: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    names = list(DERM7PT_CONCEPTS)
    out = pd.DataFrame(index=meta.index)
    for name, (_, col, positives) in DERM7PT_CONCEPTS.items():
        vals = meta[col].astype(str).str.strip().str.lower()
        out[name] = vals.isin({p.lower() for p in positives}).astype(float)
    bands = [DERM7PT_CONCEPTS[n][0] for n in names]
    return out, names, bands


def skincon_concepts(df: pd.DataFrame, min_count: int = 50) -> Tuple[List[str], List[str], List[str]]:
    """Pick concepts with >= min_count positives; return names, bands, unrouted names."""
    cands = [c for c in df.columns if c in SKINCON_BANDS and SKINCON_BANDS[c] is not None]
    keep = [c for c in cands if df[c].fillna(0).astype(float).sum() >= min_count]
    bands = [SKINCON_BANDS[c] for c in keep]
    unrouted = [c for c in df.columns if c not in SKINCON_BANDS and c not in {"ImageID", "md5hash"} and not c.startswith("Unnamed")
                and df[c].dtype != object]
    return keep, bands, unrouted
