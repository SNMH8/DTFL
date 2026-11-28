"""STEP 3 - Train the Digital Twin detector (Extra Trees / Random Forest).

* Training seeds  = all detector_seeds except the last
* Validation seed = last detector_seed  (used to pick the threshold)
Also reports cross-attack generalisation (train on one attack, test on the other) -
useful for the Discussion chapter.

    python scripts/03_train_detector.py
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import json

import numpy as np
import pandas as pd

from dtfl.detector import Detector, choose_threshold, make_classifier
from dtfl.dt_features import BASE_FEATURES, FEATURE_SETS
from dtfl.metrics import detection_metrics
from dtfl.utils import add_common_args, load_config, log, resolve


def det_report(y, p, thr):
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum())
    tn = int((~yhat & (y == 0)).sum()); fn = int((~yhat & (y == 1)).sum())
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn} | detection_metrics(tp, fp, tn, fn)


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    dc = cfg["detector"]
    FEATURE_NAMES = FEATURE_SETS[dc.get("features", "dt8")]
    data = pd.read_csv(resolve(dc.get("data_path", "models/detector_training_data.csv")))
    seeds = sorted(data["seed"].unique())
    if len(seeds) < 2:
        raise ValueError("Need at least 2 detector_seeds (train + validation).")
    tr, va = data[data["seed"].isin(seeds[:-1])], data[data["seed"] == seeds[-1]]
    log(f"Train: {len(tr)} updates | Validation: {len(va)} updates")

    clf = make_classifier(dc["model"], int(dc["n_estimators"]))
    clf.fit(tr[FEATURE_NAMES].to_numpy(), tr["label"].to_numpy())
    p_va = clf.predict_proba(va[FEATURE_NAMES].to_numpy())[:, 1]
    thr = choose_threshold(va["label"].to_numpy(), p_va) if dc["threshold"] == "auto" else float(dc["threshold"])
    rep = det_report(va["label"].to_numpy(), p_va, thr)
    log(f"Threshold = {thr}   Validation: DR={rep['DR']:.4f}  FPR={rep['FPR']:.4f}")

    # norm-threshold baseline: block updates whose L2 norm exceeds k x the round median; k is
    # tuned on the same validation seed (max F1), so the baseline is tuned as fairly as the DT
    grp = ["seed", "attack", "ratio", "distribution", "round"]
    rel = va["l2_norm"] / va.groupby(grp)["l2_norm"].transform("median")
    best_k, best_f1 = 2.0, -1.0
    for k in np.round(np.arange(1.05, 5.0001, 0.05), 2):
        r = det_report(va["label"].to_numpy(), (rel > k).astype(float).to_numpy(), 0.5)
        f1 = 2 * r["TP"] / max(2 * r["TP"] + r["FP"] + r["FN"], 1)
        if f1 >= best_f1:
            best_k, best_f1 = float(k), f1
    norm_rep = det_report(va["label"].to_numpy(), (rel > best_k).astype(float).to_numpy(), 0.5)
    nf = resolve(dc.get("norm_filter_path", "models/norm_filter.json"))
    nf.parent.mkdir(parents=True, exist_ok=True)
    nf.write_text(json.dumps({"k": best_k, "validation": norm_rep}, indent=2), encoding="utf-8")
    log(f"Norm filter: k = {best_k}  Validation: DR={norm_rep['DR']:.4f}  FPR={norm_rep['FPR']:.4f}")

    per_attack = {}
    for atk, g in va.groupby("attack"):
        per_attack[atk] = det_report(g["label"].to_numpy(),
                                     clf.predict_proba(g[FEATURE_NAMES].to_numpy())[:, 1], thr)
        log(f"  validation [{atk}]: DR={per_attack[atk]['DR']:.4f} FPR={per_attack[atk]['FPR']:.4f}")

    # cross-attack generalisation: train on A, test on B (unseen attack)
    cross = []
    attacks = sorted(data["attack"].unique())
    for a in attacks:
        for b in attacks:
            if a == b:
                continue
            c = make_classifier(dc["model"], int(dc["n_estimators"]))
            ta = tr[tr["attack"] == a]
            c.fit(ta[FEATURE_NAMES].to_numpy(), ta["label"].to_numpy())
            vb = va[va["attack"] == b]
            r = det_report(vb["label"].to_numpy(), c.predict_proba(vb[FEATURE_NAMES].to_numpy())[:, 1], thr)
            cross.append({"train_attack": a, "test_attack": b} | r)
            log(f"  cross-attack train={a} -> test={b}: DR={r['DR']:.4f} FPR={r['FPR']:.4f}")

    imp = dict(zip(FEATURE_NAMES, clf.feature_importances_.round(4).tolist()))
    log(f"Feature importances: {imp}")

    # final model: fit on ALL detector data, keep the validated threshold
    final = make_classifier(dc["model"], int(dc["n_estimators"]))
    final.fit(data[FEATURE_NAMES].to_numpy(), data["label"].to_numpy())
    # ablation detector: the six round statistics only (no twin-prediction features)
    base_rep = None
    if dc.get("base_path"):
        cb = make_classifier(dc["model"], int(dc["n_estimators"]))
        cb.fit(tr[BASE_FEATURES].to_numpy(), tr["label"].to_numpy())
        pb = cb.predict_proba(va[BASE_FEATURES].to_numpy())[:, 1]
        thr_b = choose_threshold(va["label"].to_numpy(), pb) if dc["threshold"] == "auto" else float(dc["threshold"])
        base_rep = det_report(va["label"].to_numpy(), pb, thr_b) | {"threshold": thr_b}
        log(f"Ablation (6 features): threshold = {thr_b}  Validation: DR={base_rep['DR']:.4f}  FPR={base_rep['FPR']:.4f}")
        fb = make_classifier(dc["model"], int(dc["n_estimators"]))
        fb.fit(data[BASE_FEATURES].to_numpy(), data["label"].to_numpy())
        Detector(fb, thr_b, BASE_FEATURES, {"ablation": "base6", "validation": base_rep}).save(resolve(dc["base_path"]))

    meta = {"model": dc["model"], "threshold_source": dc["threshold"], "threshold": thr, "validation": rep,
            "validation_base6": base_rep,
            "validation_per_attack": per_attack, "feature_importances": imp,
            "norm_filter": {"k": best_k, "validation": norm_rep},
            "train_seeds": [int(s) for s in seeds[:-1]], "val_seed": int(seeds[-1]),
            "fl_config": cfg["fl"], "attack_config": cfg["attack"]}
    Detector(final, thr, FEATURE_NAMES, meta).save(resolve(dc["path"]))
    out = resolve(cfg["experiment"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "detector_report.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(cross).to_csv(out / "detector_cross_attack.csv", index=False)
    log(f"Saved detector -> {resolve(dc['path'])} and report -> {out / 'detector_report.json'}")


if __name__ == "__main__":
    main()
