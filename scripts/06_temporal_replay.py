"""STEP 6 - Temporal Risk Assessment, offline replay (Section 3.6).

Re-uses the detector probabilities recorded by fl_dt runs and compares
blocking on p(t) (current) vs blocking on R(t) = 0.75 p(t) + 0.25 H(t).

    python scripts/06_temporal_replay.py
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse

import pandas as pd

from dtfl.detector import Detector
from dtfl.metrics import detection_metrics
from dtfl.temporal import replay
from dtfl.utils import add_common_args, load_config, log, resolve


def rates(df, col):
    y, b = df["malicious"].astype(bool), df[col].astype(bool)
    return detection_metrics(int((b & y).sum()), int((b & ~y).sum()), int((~b & ~y).sum()), int((~b & y).sum()))


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    out = resolve(cfg["experiment"]["output_dir"])
    thr = Detector.load(resolve(cfg["detector"]["path"])).threshold
    clients = pd.read_csv(out / "clients.csv")
    clients = clients[clients["method"] == "fl_dt"]       # fl_dt: no exclusion -> full histories
    if "grid" in clients.columns:
        clients = clients[clients["grid"] == "main"]
    df = replay(clients, thr)
    rows = []
    for (dist, atk, ratio), g in df.groupby(["distribution", "attack", "ratio"]):
        a, b = rates(g, "block_prob"), rates(g, "block_risk")
        rows.append({"distribution": dist, "attack": atk, "ratio": ratio,
                     "DR_current": a["DR"], "FPR_current": a["FPR"],
                     "DR_temporal": b["DR"], "FPR_temporal": b["FPR"]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "temporal_replay.csv", index=False)
    print(res.round(4).to_string(index=False))
    log(f"Saved {out / 'temporal_replay.csv'}")


if __name__ == "__main__":
    main()
