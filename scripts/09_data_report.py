"""Data-construction report (answers to the supervisor's data questions).

Reports, from the converted VeReMi Extension CSV and the preprocessed dataset:
  * simulation runs (scenario folders) per attack type and receiver files read per run
  * how many rows are copies of the same beacon logged by several receivers (duplicates)
  * genuine share: all rows, unique beacons, the stratified sample, the train and the test split
  * the class weight (pos_weight) with and without duplicate copies

    python scripts/09_data_report.py
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import json

import numpy as np
import pandas as pd

from dtfl.data import load_dataset
from dtfl.utils import add_common_args, load_config, log, resolve


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    path = resolve(cfg["data"]["path"])
    head = pd.read_csv(path, nrows=5)
    want = [c for c in ["scenario", "receiver", "sender", "messageID", "attacker_type", "attack_type", "label"]
            if c in head.columns]
    rep = {"file": str(path.name)}
    if {"scenario", "sender", "messageID"} <= set(want):
        df = pd.read_csv(path, usecols=want, low_memory=False)
        lab = "attacker_type" if "attacker_type" in df.columns else ("label" if "label" in df.columns else None)
        y = (df[lab] != 0).astype(int) if lab else None
        key = ["scenario", "sender", "messageID"]
        n_rows = len(df)
        uniq = df.drop_duplicates(subset=key)
        rep |= {
            "rows": int(n_rows),
            "unique_beacons": int(len(uniq)),
            "duplicate_rows": int(n_rows - len(uniq)),
            "duplicate_share": float(1 - len(uniq) / n_rows),
            "mean_receivers_per_beacon": float(n_rows / len(uniq)),
            "scenarios": int(df["scenario"].nunique()),
        }
        if "receiver" in df.columns:
            rpr = df.groupby("scenario")["receiver"].nunique()
            rep |= {"receiver_files_per_run_min": int(rpr.min()), "receiver_files_per_run_max": int(rpr.max())}
        if lab:
            yu = (uniq[lab] != 0).astype(int)
            rep |= {"genuine_share_rows": float(1 - y.mean()), "genuine_share_unique": float(1 - yu.mean()),
                    "pos_weight_rows": float((1 - y.mean()) / y.mean()),
                    "pos_weight_unique": float((1 - yu.mean()) / yu.mean())}
            at = "attack_type" if "attack_type" in df.columns else lab
            runs = df.groupby(at)["scenario"].nunique().sort_index()
            rep["runs_per_attack_type"] = {str(k): int(v) for k, v in runs.items()}
            # duplicates per class: are malicious beacons copied more often than genuine ones?
            cnt = df.groupby(key).size().rename("copies").reset_index().merge(
                uniq[key + [lab]], on=key)
            rep["mean_copies_genuine"] = float(cnt.loc[cnt[lab] == 0, "copies"].mean())
            rep["mean_copies_malicious"] = float(cnt.loc[cnt[lab] != 0, "copies"].mean())
    else:
        log(f"Columns scenario/sender/messageID not found in {path.name}; duplicate analysis skipped.")

    ds = load_dataset(cfg)
    rep |= {"sample_genuine_share": float(1 - np.concatenate([ds.y_train, ds.y_test]).mean()),
            "train_genuine_share": float(1 - ds.y_train.mean()),
            "test_genuine_share": float(1 - ds.y_test.mean()),
            "train_rows": int(len(ds.y_train)), "test_rows": int(len(ds.y_test))}
    out = resolve(cfg["experiment"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for k, v in rep.items():
        log(f"{k}: {v}")
    log(f"Saved -> {out / 'data_report.json'}")


if __name__ == "__main__":
    main()
