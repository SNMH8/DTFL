"""Evaluation metrics (Section 4.9, Eq. 4.2 - 4.7)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (proba >= threshold).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        out["auc"] = roc_auc_score(y_true, proba) if np.isfinite(proba).all() else float("nan")
    except ValueError:
        out["auc"] = float("nan")
    return out


def detection_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    return {
        "DR": tp / (tp + fn) if (tp + fn) else float("nan"),          # Eq. (4.6)
        "FPR": fp / (fp + tn) if (fp + tn) else float("nan"),         # Eq. (4.7)
        "det_precision": tp / (tp + fp) if (tp + fp) else float("nan"),
    }
