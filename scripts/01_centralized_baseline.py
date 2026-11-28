"""STEP 1 - Centralized upper bound (diagnostic). RUN THIS FIRST.

Trains the same MLP WITHOUT federated learning, plus a Random Forest, with and without
temporal features. If these are near 50% accuracy, the problem is the input features,
not the FL defense.

    python scripts/01_centralized_baseline.py
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from dtfl.data import load_dataset
from dtfl.metrics import classification_metrics
from dtfl.model import build_model
from dtfl.utils import add_common_args, deep_copy, load_config, log, resolve, set_seed


PER_TYPE = []


def evaluate(cfg, tag, epochs):
    ds = load_dataset(cfg)
    if "temporal" in tag and ds.info.get("n_temporal", 0) == 0:
        log("Temporal features are NOT available for this file (no sender column) -> skipping that run.")
        return []
    set_seed(0)
    rng = np.random.default_rng(0)
    pos = max(int(ds.y_train.sum()), 1)
    pw = (len(ds.y_train) - pos) / pos if cfg["fl"]["class_weight"] == "balanced" else 1.0
    model = build_model(cfg, ds.X_train.shape[1], 0)
    rows = []
    for ep in range(1, epochs + 1):
        model.train_epochs(ds.X_train, ds.y_train, 1, cfg["fl"]["batch_size"], cfg["fl"]["lr"], pw, rng)
        if ep in (1, 3, 5, 10, 20, epochs):
            m = classification_metrics(ds.y_test, model.predict_proba(ds.X_test))
            log(f"[{tag}] MLP epoch {ep:3d}: acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f}")
            rows.append({"setting": tag, "model": f"MLP (epoch {ep})", **m})
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0, class_weight="balanced")
    n = min(len(ds.X_train), 300_000)
    rf.fit(ds.X_train[:n], ds.y_train[:n])
    m = classification_metrics(ds.y_test, rf.predict_proba(ds.X_test)[:, 1])
    log(f"[{tag}] RandomForest: acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f}")
    rows.append({"setting": tag, "model": "RandomForest", **m})
    imp = sorted(zip(ds.feature_names, rf.feature_importances_), key=lambda x: -x[1])[:15]
    log(f"[{tag}] top features: " + ", ".join(f"{f}={v:.3f}" for f, v in imp))
    majority = max(ds.y_test.mean(), 1 - ds.y_test.mean())
    log(f"[{tag}] majority-class accuracy (chance level) = {majority:.4f}")

    # per attack type: share of messages flagged as malicious (= recall; for benign = FPR)
    if ds.test_types is not None:
        p_mlp = model.predict_proba(ds.X_test) >= 0.5
        p_rf = rf.predict_proba(ds.X_test)[:, 1] >= 0.5
        per = (pd.DataFrame({"attack_type": ds.test_types, "MLP": p_mlp, "RF": p_rf})
               .groupby("attack_type").agg(n=("MLP", "size"), MLP_flagged=("MLP", "mean"),
                                           RF_flagged=("RF", "mean")).sort_values("RF_flagged"))
        print(f"\n[{tag}] Share of test messages flagged as MALICIOUS, per attack type")
        print("  (for attack types this is the detection rate; for the benign type it is the FPR)")
        print(per.round(3).to_string())
        per.insert(0, "setting", tag)
        PER_TYPE.append(per.reset_index())
    return rows


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rows = []
    if not cfg["data"].get("temporal_features", True):
        rows += evaluate(cfg, "raw features", args.epochs)
        out = resolve(cfg["experiment"]["output_dir"]); out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "centralized_baseline.csv", index=False)
        if PER_TYPE:
            pd.concat(PER_TYPE).to_csv(out / "centralized_per_attack_type.csv", index=False)
        return
    c1 = deep_copy(cfg); c1["data"]["temporal_features"] = False
    rows += evaluate(c1, "raw features", args.epochs)
    c2 = deep_copy(cfg); c2["data"]["temporal_features"] = True
    rows += evaluate(c2, "raw + temporal features", args.epochs)
    out = resolve(cfg["experiment"]["output_dir"]) / "centralized_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    if PER_TYPE:
        pd.concat(PER_TYPE).to_csv(out.parent / "centralized_per_attack_type.csv", index=False)
    log(f"Saved {out}")


if __name__ == "__main__":
    main()
