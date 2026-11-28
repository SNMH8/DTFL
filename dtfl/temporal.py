"""Temporal Risk Assessment - offline replay (Section 3.6, Eq. 3.13 - 3.14).

R_k(t) = 0.75 * p_k(t) + 0.25 * H_k(t),   H_k(t) = mean(p_k(t-1), p_k(t-2))

Handling of the first observations (documented, as requested in the thesis note):
  * no previous observation  -> H = p_k(t)            (R reduces to the current probability)
  * one previous observation -> H = p_k(t-1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_risk(probs: list[float], w_current: float = 0.75) -> list[float]:
    out = []
    for i, p in enumerate(probs):
        prev = probs[max(0, i - 2):i]
        h = float(np.mean(prev)) if prev else p
        out.append(w_current * p + (1 - w_current) * h)
    return out


def replay(clients: pd.DataFrame, threshold: float, w_current: float = 0.75) -> pd.DataFrame:
    """clients: rows (run_id, client, round, prob, malicious) recorded by fl_dt/full runs."""
    df = clients.dropna(subset=["prob"]).sort_values(["run_id", "client", "round"]).copy()
    df["risk"] = (df.groupby(["run_id", "client"])["prob"]
                  .transform(lambda s: pd.Series(temporal_risk(s.tolist(), w_current), index=s.index)))
    df["block_prob"] = df["prob"] >= threshold
    df["block_risk"] = df["risk"] >= threshold
    return df
