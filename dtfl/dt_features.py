"""Digital Twin update-level features (Section 3.4).

Six round-level statistics compare an update with the other updates of the round. Two
prediction features compare it with the update the client's twin PREDICTED for this round
(TwinPredictor): the twin keeps an exponentially weighted average of the client's previously
accepted updates and blends it with the latest global update. A client whose update departs
from its own expected behaviour (e.g. an intermittent attacker) is thus visible even when the
round statistics look normal.
"""
from __future__ import annotations

import numpy as np

BASE_FEATURES = ["l2_norm", "cosine_similarity", "mean_update", "std_update",
                 "max_abs_update", "median_distance"]
PRED_FEATURES = ["pred_cosine", "pred_error"]
COLL_FEATURES = ["max_peer_cosine", "nn_distance_ratio"]     # collusion: closeness to the nearest other update
FEATURE_NAMES = BASE_FEATURES + PRED_FEATURES + COLL_FEATURES
FEATURE_SETS = {"base6": BASE_FEATURES, "dt8": BASE_FEATURES + PRED_FEATURES, "dt10": FEATURE_NAMES}


def median_reference(deltas: list[np.ndarray]) -> np.ndarray:
    """Eq. (3.4): element-wise median of the round's client updates."""
    return np.median(np.stack(deltas), axis=0)


def update_features(delta: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    l2 = float(np.linalg.norm(delta))                                   # Eq. (3.5)
    cos = float(delta @ ref / (l2 * np.linalg.norm(ref) + eps))          # Eq. (3.6)
    dist = float(np.linalg.norm(delta - ref))                            # Eq. (3.7)
    return np.array([l2, cos, float(delta.mean()), float(delta.std()),
                     float(np.abs(delta).max()), dist], dtype=np.float64)


def prediction_features(delta: np.ndarray, pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Agreement with the twin's prediction: cosine and relative prediction error."""
    n_d, n_p = float(np.linalg.norm(delta)), float(np.linalg.norm(pred))
    cos = float(delta @ pred / (n_d * n_p + eps))
    err = float(np.linalg.norm(delta - pred) / (n_p + eps))
    return np.array([cos, err], dtype=np.float64)


class TwinPredictor:
    """Per-client predictive state of the Digital Twin.

    prediction_k = beta * H_k + (1 - beta) * g      if the client has accepted history H_k
                 = g                                 otherwise
    where H_k is the EWMA (factor `ewma`) of the client's accepted updates and g is the last
    aggregated global update (the median reference of the round before any aggregation).
    """

    def __init__(self, beta: float = 0.5, ewma: float = 0.5):
        self.beta, self.ewma = float(beta), float(ewma)
        self.hist: dict[int, np.ndarray] = {}
        self.global_update: np.ndarray | None = None

    def predict(self, k: int, fallback: np.ndarray) -> np.ndarray:
        g = self.global_update if self.global_update is not None else fallback
        h = self.hist.get(k)
        return g if h is None else self.beta * h + (1 - self.beta) * g

    def observe(self, k: int, delta: np.ndarray, accepted: bool):
        if accepted:
            h = self.hist.get(k)
            d = delta.astype(np.float64)
            self.hist[k] = d if h is None else self.ewma * h + (1 - self.ewma) * d

    def set_global(self, update: np.ndarray | None):
        if update is not None:
            self.global_update = update.astype(np.float64)


def collusion_features(deltas: list[np.ndarray], eps: float = 1e-12) -> np.ndarray:
    """For each update: the highest cosine similarity with any other update of the round, and
    the distance to its nearest other update divided by the round median of these distances.
    Honest updates are never identical; colluding attackers that send the same (or almost the
    same) update have a peer cosine near 1 and a nearest-neighbour distance near 0."""
    D = np.stack(deltas).astype(np.float64)
    n = len(D)
    if n < 2:
        return np.tile([0.0, 1.0], (n, 1))
    norms = np.linalg.norm(D, axis=1) + eps
    C = (D @ D.T) / np.outer(norms, norms)
    np.fill_diagonal(C, -np.inf)
    sq = (D ** 2).sum(axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0))
    np.fill_diagonal(dist, np.inf)
    nn = dist.min(axis=1)
    return np.stack([C.max(axis=1), nn / (np.median(nn) + eps)], axis=1)


def round_features(deltas: list[np.ndarray], clients: list[int] | None = None,
                   twin: TwinPredictor | None = None) -> np.ndarray:
    ref = median_reference(deltas)
    base = np.stack([update_features(d, ref) for d in deltas])
    if twin is None or clients is None:
        pred = np.stack([prediction_features(d, ref) for d in deltas])
    else:
        pred = np.stack([prediction_features(d, twin.predict(k, ref)) for d, k in zip(deltas, clients)])
    return np.hstack([base, pred, collusion_features(deltas)])
