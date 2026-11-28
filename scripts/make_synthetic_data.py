"""Generate a SMALL synthetic VeReMi-like CSV to test that the pipeline runs end-to-end.

!! For testing only - never report results from this file in the thesis. !!

    python scripts/make_synthetic_data.py            -> data/synthetic_veremi.csv
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse

import numpy as np
import pandas as pd

from dtfl.utils import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", type=int, default=400)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--attacker_frac", type=float, default=0.3)
    ap.add_argument("--out", default="data/synthetic_veremi.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    rows, mid = [], 0
    for v in range(a.vehicles):
        attack = 0
        if rng.random() < a.attacker_frac:
            attack = int(rng.choice([1, 2, 4, 8]))   # const pos, const offset, random pos, random offset
        p = rng.uniform(0, 2000, 2)
        speed = rng.uniform(5, 25)
        ang = rng.uniform(0, 2 * np.pi)
        v_vec = speed * np.array([np.cos(ang), np.sin(ang)])
        offset = rng.uniform(-80, 80, 2)
        const = rng.uniform(0, 2000, 2)
        t0 = rng.uniform(0, 50)
        for s in range(a.steps):
            t = t0 + s * 1.0 + rng.normal(0, 0.02)
            acc = rng.normal(0, 0.3, 2)
            v_vec = v_vec + acc
            if rng.random() < 0.02:
                ang = np.arctan2(v_vec[1], v_vec[0]) + rng.normal(0, 0.6)
                sp = np.linalg.norm(v_vec)
                v_vec = sp * np.array([np.cos(ang), np.sin(ang)])
            p = p + v_vec * 1.0
            claimed = p + rng.normal(0, 3.0, 2)
            if attack == 1:
                claimed = const + rng.normal(0, 3.0, 2)
            elif attack == 2:
                claimed = p + offset * (1 + 0.5 * np.sin(s / 7))
            elif attack == 4:
                claimed = rng.uniform(0, 2000, 2)
            elif attack == 8:
                claimed = p + rng.uniform(-60, 60, 2)
            hed = v_vec / (np.linalg.norm(v_vec) + 1e-9)
            for r in range(rng.integers(1, 3)):          # 1-2 receivers log the same beacon
                rows.append({
                    "type": 3, "rcvTime": t + rng.uniform(0.001, 0.05), "sendTime": t,
                    "sender": v * 6 + 1, "senderPseudo": 10000 + v, "messageID": mid,
                    "class": attack,
                    "posx": claimed[0], "posy": claimed[1], "posz": 0.0,
                    "spdx": v_vec[0] + rng.normal(0, 0.2), "spdy": v_vec[1] + rng.normal(0, 0.2), "spdz": 0.0,
                    "aclx": acc[0], "acly": acc[1], "aclz": 0.0,
                    "hedx": hed[0], "hedy": hed[1], "hedz": 0.0,
                })
            mid += 1
    df = pd.DataFrame(rows)
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}  (malicious rows: {(df['class'] != 0).mean():.1%})")


if __name__ == "__main__":
    main()
