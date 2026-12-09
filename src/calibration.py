"""Calibration, selective prediction and subgroup fairness metrics.

    fit_temperature      - post-hoc temperature scaling on source validation logits
    ece                  - expected calibration error (equal-width bins)
    selective_scores     - MSP or concept-aware confidence
    risk_coverage, aurc  - selective prediction curve and its area
    subgroup_report      - per-group metrics and worst-group / gap summaries
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    lg = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(min(max(log_t.exp().item(), 0.05), 20.0))


def softmax(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = logits / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def concept_entropy(concept_probs: np.ndarray) -> np.ndarray:
    p = np.clip(concept_probs, 1e-6, 1 - 1e-6)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))  # bits, in [0,1]
    return h.mean(1)


def selective_scores(probs: np.ndarray, concept_probs: Optional[np.ndarray] = None, beta: float = 0.0) -> np.ndarray:
    """s(x) = max_k p_k(x) - beta * mean_j H(c_j(x)). beta=0 gives plain MSP."""
    s = probs.max(1)
    if concept_probs is not None and beta > 0:
        s = s - beta * concept_entropy(concept_probs)
    return s


def risk_coverage(scores: np.ndarray, correct: np.ndarray):
    order = np.argsort(-scores)
    err = 1.0 - correct[order].astype(float)
    n = len(err)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return coverage, risk


def aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    _, risk = risk_coverage(scores, correct)
    return float(risk.mean())


def risk_at_coverage(scores: np.ndarray, correct: np.ndarray, target: float = 0.8) -> float:
    cov, risk = risk_coverage(scores, correct)
    return float(risk[np.searchsorted(cov, target)])


def tune_beta(probs, concept_probs, labels, grid=np.linspace(0, 1, 21)) -> float:
    correct = probs.argmax(1) == labels
    return float(min(grid, key=lambda b: aurc(selective_scores(probs, concept_probs, b), correct)))


def subgroup_report(
    labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, positive_class: Optional[int] = None
) -> Dict[str, Dict[str, float]]:
    """Per-group balanced accuracy, sensitivity (if binary), AUC and ECE, plus gaps."""
    out: Dict[str, Dict[str, float]] = {}
    for g in sorted(np.unique(groups), key=str):
        m = groups == g
        y, p = labels[m], probs[m]
        r = {"n": int(m.sum()), "balanced_accuracy": float(balanced_accuracy_score(y, p.argmax(1))),
             "ece": ece(p, y)}
        if positive_class is not None:
            r["sensitivity"] = float(recall_score(y == positive_class, p.argmax(1) == positive_class, zero_division=0))
            if len(np.unique(y)) == 2:
                r["auc"] = float(roc_auc_score(y == positive_class, p[:, positive_class]))
        out[str(g)] = r
    keys = [k for k in ("balanced_accuracy", "sensitivity", "auc") if all(k in v for v in out.values())]
    summary = {}
    for k in keys:
        vals = [v[k] for v in out.values()]
        summary[f"worst_{k}"] = float(min(vals))
        summary[f"gap_{k}"] = float(max(vals) - min(vals))
    eces = [v["ece"] for v in out.values()]
    summary["gap_ece"] = float(max(eces) - min(eces))
    out["summary"] = summary
    return out
