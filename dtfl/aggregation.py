"""Aggregation rules operating on client UPDATE vectors (delta = w_local - w_global).

FedAvg on updates is mathematically identical to Eq. (3.2) on models:
    w_new = w + sum_k n_k/N * delta_k  ==  sum_k n_k/N * w_k
"""
from __future__ import annotations

import numpy as np


def fedavg(deltas: list[np.ndarray], sizes: list[int]) -> np.ndarray:
    w = np.asarray(sizes, dtype=np.float64)
    w = w / w.sum()
    return np.tensordot(w, np.stack(deltas), axes=1).astype(np.float32)


def coordinate_median(deltas: list[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(deltas), axis=0).astype(np.float32)


def trimmed_mean(deltas: list[np.ndarray], trim_ratio: float) -> np.ndarray:
    D = np.sort(np.stack(deltas), axis=0)
    n = len(deltas)
    k = int(np.floor(trim_ratio * n))
    k = min(k, (n - 1) // 2)
    return D[k:n - k].mean(axis=0).astype(np.float32)


def krum(deltas: list[np.ndarray], f: int) -> np.ndarray:
    """Krum (Blanchard et al., 2017): pick the update with the smallest sum of squared
    distances to its n-f-2 nearest neighbours."""
    D = np.stack(deltas).astype(np.float64)
    n = len(D)
    sq = (D ** 2).sum(axis=1)
    dist = np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0.0)
    m = max(1, n - f - 2)
    scores = []
    for i in range(n):
        d = np.delete(dist[i], i)
        scores.append(np.sort(d)[:m].sum())
    return D[int(np.argmin(scores))].astype(np.float32)


def norm_clip(deltas: list[np.ndarray], sizes: list[int]) -> np.ndarray:
    """Norm clipping (Sun et al., 2019): every update is scaled down to at most M, with M the
    median update norm of the round, then averaged with FedAvg."""
    norms = np.array([np.linalg.norm(d) for d in deltas])
    M = float(np.median(norms))
    clipped = [d * min(1.0, M / (nv + 1e-12)) for d, nv in zip(deltas, norms)]
    return fedavg(clipped, sizes)


def norm_filter_mask(deltas: list[np.ndarray], k: float) -> np.ndarray:
    """Norm-threshold filter: block updates whose L2 norm exceeds k times the round median."""
    norms = np.array([np.linalg.norm(d) for d in deltas])
    return norms > k * float(np.median(norms))


def fltrust(deltas: list[np.ndarray], server_delta: np.ndarray):
    """FLTrust (Cao et al., 2021): trust score = ReLU(cos(update, server update)); updates are
    rescaled to the norm of the server update and averaged with the trust scores as weights."""
    g0 = server_delta.astype(np.float64)
    n0 = np.linalg.norm(g0) + 1e-12
    num = np.zeros_like(g0)
    tot = 0.0
    for d in deltas:
        d = d.astype(np.float64)
        nd = np.linalg.norm(d) + 1e-12
        ts = max(0.0, float(d @ g0) / (nd * n0))
        num += ts * d * (n0 / nd)
        tot += ts
    return (num / tot).astype(np.float32) if tot > 0 else None


def _krum_scores(D: np.ndarray, f: int) -> np.ndarray:
    n = len(D)
    sq = (D ** 2).sum(axis=1)
    dist = np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0.0)
    m = max(1, n - f - 2)
    return np.array([np.sort(np.delete(dist[i], i))[:m].sum() for i in range(n)])


def multi_krum(deltas: list[np.ndarray], f: int) -> np.ndarray:
    """Multi-Krum (Blanchard et al., 2017): average the n - f updates with the best Krum scores."""
    D = np.stack(deltas).astype(np.float64)
    m = max(1, len(D) - f)
    sel = np.argsort(_krum_scores(D, f))[:m]
    return D[sel].mean(axis=0).astype(np.float32)


def bulyan(deltas: list[np.ndarray], f: int) -> np.ndarray:
    """Bulyan (El Mhamdi et al., 2018): select theta = n - 2f updates by repeated Krum, then take
    the coordinate-wise mean of the beta = theta - 2f values closest to the coordinate median."""
    D = np.stack(deltas).astype(np.float64)
    n = len(D)
    theta = max(1, n - 2 * f)
    remaining = list(range(n))
    selected = []
    while len(selected) < theta and remaining:
        sc = _krum_scores(D[remaining], f) if len(remaining) > f + 2 else np.zeros(len(remaining))
        selected.append(remaining.pop(int(np.argmin(sc))))
    S = D[selected]
    beta = max(1, len(S) - 2 * f)
    med = np.median(S, axis=0)
    idx = np.argsort(np.abs(S - med), axis=0)[:beta]
    return np.take_along_axis(S, idx, axis=0).mean(axis=0).astype(np.float32)


def foolsgold_weights(history: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """FoolsGold (Fung et al., 2020): clients whose accumulated updates are too similar to
    another client's get a low weight. history: one row per client = sum of its past updates."""
    n = len(history)
    if n < 2:
        return np.ones(n)
    H = history / (np.linalg.norm(history, axis=1, keepdims=True) + 1e-12)
    cs = H @ H.T - np.eye(n)
    v = cs.max(axis=1)
    for i in range(n):                                   # pardoning
        for j in range(n):
            if i != j and v[j] > v[i]:
                cs[i, j] *= v[i] / v[j]
    wv = np.clip(1 - cs.max(axis=1), 0, 1)
    wv = wv / wv.max() if wv.max() > 0 else np.ones(n)
    wv[wv == 1] = 0.99
    wv = np.log(wv / (1 - wv) + eps) + 0.5               # logit, kappa = 1
    wv[np.isinf(wv) | (wv > 1)] = 1
    return np.clip(wv, 0, 1)
