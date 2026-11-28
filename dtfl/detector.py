"""Digital Twin misbehaviour detector (Section 3.4.4 - 3.4.5).

A tree ensemble (Extra Trees by default) classifies each client update from its eight
features (six round statistics + two twin-prediction features); an ablation detector uses
only the six round statistics. The saved package contains the model, feature order and threshold.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score

from .dt_features import BASE_FEATURES, FEATURE_NAMES


def make_classifier(kind: str, n_estimators: int, seed: int = 0):
    cls = ExtraTreesClassifier if kind == "extra_trees" else RandomForestClassifier
    return cls(n_estimators=n_estimators, class_weight="balanced", n_jobs=-1, random_state=seed,
               min_samples_leaf=2)


def choose_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold that maximises F1 on validation data (ties -> higher threshold = fewer FPs)."""
    best_t, best_f = 0.5, -1.0
    for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
        f = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f >= best_f:
            best_t, best_f = float(t), f
    return best_t


class Detector:
    def __init__(self, model, threshold: float, feature_names=FEATURE_NAMES, meta: dict | None = None):
        self.model, self.threshold = model, float(threshold)
        self.feature_names = list(feature_names)
        self.meta = meta or {}

    def predict_proba(self, F: np.ndarray) -> np.ndarray:
        """F has all FEATURE_NAMES columns; the detector uses the columns it was trained on."""
        idx = [FEATURE_NAMES.index(n) for n in self.feature_names]
        return self.model.predict_proba(F[:, idx])[:, 1]

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "threshold": self.threshold,
                     "feature_names": self.feature_names, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        pkg = joblib.load(path)
        if not set(pkg["feature_names"]) <= set(FEATURE_NAMES):
            raise ValueError("Detector feature order does not match the current code - retrain the detector.")
        # one update batch (~20 rows) per round: single-threaded prediction is much faster
        if hasattr(pkg["model"], "n_jobs"):
            pkg["model"].n_jobs = 1
        return cls(pkg["model"], pkg["threshold"], pkg["feature_names"], pkg.get("meta", {}))
