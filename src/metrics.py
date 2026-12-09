"""Metrics reported in the paper.

Macro-averaged F1 and per-class recall are the headline numbers, not accuracy.
On HAM10000 a model that predicts 'nevus' for everything scores about 67%
accuracy, so accuracy alone hides total failure on the malignant classes.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    classes: Optional[List[str]] = None,
) -> Dict[str, float]:
    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    if y_prob is not None:
        present = np.unique(y_true)
        try:
            if y_prob.shape[1] == 2:
                out["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            elif len(present) == y_prob.shape[1]:
                out["auc_macro_ovr"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
                out["auc_weighted_ovr"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
                )
            else:
                out["auc_macro_ovr"] = float(
                    roc_auc_score(
                        y_true, y_prob[:, present], multi_class="ovr",
                        average="macro", labels=present,
                    )
                )
        except ValueError:
            pass  # a class absent from this split makes AUC undefined

    if classes is not None:
        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)
        per_class_recall = recall_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)
        for i, c in enumerate(classes):
            out[f"f1_{c}"] = float(per_class_f1[i])
            out[f"recall_{c}"] = float(per_class_recall[i])
    return out


def text_report(y_true, y_pred, classes: List[str]) -> str:
    return classification_report(
        y_true, y_pred, labels=range(len(classes)), target_names=classes, zero_division=0, digits=4
    )


def confusion(y_true, y_pred, classes: List[str]) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=range(len(classes)))
