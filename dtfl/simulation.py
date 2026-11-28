"""Federated learning simulation with all defenses (Algorithm 1).

Methods
  fedavg        : plain FedAvg, no defense (FL-only)
  krum          : Krum robust aggregation
  trimmed_mean  : coordinate-wise trimmed mean
  median        : coordinate-wise median
  fl_dt         : FL + Digital Twin detector (block updates, no reputation/ledger)
  fl_dt_adv     : FL + DT whose detector also uses collusion features and was trained on adaptive
                  attacks as well (ALIE, IPM); Min-Max and noisy ALIE stay unseen
  full_adv      : full framework with the fl_dt_adv detector
  fl_dt6        : ablation of fl_dt whose detector uses only the six round statistics
                  (no twin-prediction features)
  full          : FL + DT detector + reputation-based exclusion + hash-linked audit ledger
  full_t        : full framework, improved: blocking on the TEMPORAL risk score
                  R = w*p(t) + (1-w)*mean(p(t-1), p(t-2)) and probation/re-admission of excluded clients
  krum_misf     : Krum with a mis-estimated number of attackers (defense.krum_misestimated_f)
  normthr       : norm-threshold filter: block updates with L2 norm > k * round median (k tuned
                  on the detector-training runs, like the DT threshold)
  normclip      : norm clipping (Sun et al., 2019): clip every update to the round median norm
  fltrust       : FLTrust (Cao et al., 2021) with a small clean server root dataset
  multikrum     : Multi-Krum (Blanchard et al., 2017), f = true number of attackers
  bulyan        : Bulyan (El Mhamdi et al., 2018), f = true number of attackers
  foolsgold     : FoolsGold (Fung et al., 2020): down-weights clients with too similar histories
  collect       : (internal) records labelled update features to TRAIN the detector;
                  aggregates only benign updates so training stays realistic.
"""
from __future__ import annotations

import time

import numpy as np

from . import aggregation as agg
import json

from .attacks import COLLUSIVE_ATTACKS, DATA_ATTACKS, apply_attack, apply_collusive, base_attack, is_onoff, poison_labels
from .data import Dataset, partition
from .detector import Detector
from .dt_features import FEATURE_NAMES, TwinPredictor, round_features
from .ledger import AuditLedger
from .metrics import classification_metrics, detection_metrics
from .model import build_model
from .reputation import ReputationManager
from .utils import Timer, resolve, set_seed

METHODS = ["fedavg", "krum", "krum_misf", "multikrum", "bulyan", "trimmed_mean", "median", "normthr",
           "normclip", "fltrust", "foolsgold",
           "fl_dt6", "fl_dt", "full", "full_t", "fl_dt_adv", "full_adv"]
DT_METHODS = ("fl_dt", "fl_dt6", "fl_dt_adv", "full", "full_t", "full_adv")
GOV_METHODS = ("full", "full_t", "full_adv")


def parse_distribution(dist: str, default_alpha: float) -> tuple[str, float]:
    """'iid' | 'noniid' (config alpha) | 'noniid_a0.1' (explicit alpha)."""
    if dist.startswith("noniid_a"):
        return "noniid", float(dist[len("noniid_a"):])
    return dist, default_alpha


def temporal_score(history: list[float], p: float, w: float) -> float:
    prev = history[-2:]
    h = float(np.mean(prev)) if prev else p
    return w * p + (1 - w) * h


def run_federated(cfg: dict, ds: Dataset, method: str, attack: str, ratio: float, seed: int,
                  distribution: str, detector: Detector | None = None,
                  ledger_path=None, verbose: bool = False) -> dict:
    fl, atk, dfn = cfg["fl"], cfg["attack"], cfg["defense"]
    n = int(fl["n_clients"])
    set_seed(seed)
    rng = np.random.default_rng(seed)

    mode, alpha = parse_distribution(distribution, float(fl["dirichlet_alpha"]))
    parts = partition(ds.y_train, n, mode, alpha, seed)
    n_mal = 0 if attack in (None, "none") else int(round(ratio * n))
    malicious = set(rng.choice(n, n_mal, replace=False).tolist()) if n_mal else set()

    if fl.get("class_weight", "balanced") == "balanced":
        pos = max(int(ds.y_train.sum()), 1)
        pos_weight = float((len(ds.y_train) - pos) / pos)
    else:
        pos_weight = 1.0

    model = build_model(cfg, ds.X_train.shape[1], seed)
    global_w = model.get_params()
    n_params = model.n_params

    uses_detector = method in DT_METHODS
    if uses_detector and detector is None:
        raise ValueError(f"Method '{method}' needs a trained detector (run scripts/03_train_detector.py).")
    thr = detector.threshold if detector is not None else None
    rep = ReputationManager(n, cfg["reputation"], readmission=(method == "full_t")) if method in GOV_METHODS else None
    ledger = AuditLedger() if method in GOV_METHODS else None
    w_t = float(dfn.get("temporal_weight", 0.75))
    optimizer = fl.get("optimizer", "sgd")
    krum_f = n_mal if dfn.get("krum_f", "auto") == "auto" else int(dfn["krum_f"])
    krum_misf = int(dfn.get("krum_misestimated_f", 2))
    filters = uses_detector or method == "normthr"
    norm_k = None
    if method == "normthr":
        nf = resolve(cfg["detector"].get("norm_filter_path", "models/norm_filter.json"))
        norm_k = float(json.load(open(nf))["k"]) if nf.exists() else float(dfn.get("norm_filter_k", 2.0))
    # FLTrust root dataset: a small clean sample held by the server (fixed per seed)
    root_idx = None
    if method == "fltrust":
        root_rng = np.random.default_rng(seed + 12345)
        root_idx = root_rng.choice(len(ds.y_train), int(dfn.get("fltrust_root_size", 100)), replace=False)
        # the server takes about as many local SGD steps as an average client (as in FLTrust), i.e.
        # several passes over its small root dataset
        root_epochs = int(fl["local_epochs"]) * max(1, int(round(np.mean([len(p) for p in parts]) / len(root_idx))))
    # on-off attackers: the attack schedule is drawn once per seed, so it is identical for all methods
    sched = np.random.default_rng(seed + 777).random((int(fl["rounds"]), n)) < float(atk.get("onoff_prob", 0.5))
    norm_ratios = []
    fg_hist: dict[int, np.ndarray] = {}
    twin = TwinPredictor(float(dfn.get("twin_beta", 0.5)), float(dfn.get("twin_ewma", 0.5))) \
        if (uses_detector or method == "collect") else None

    timer = Timer()
    rounds, client_rows, collected = [], [], []
    TP = FP = TN = FN = 0

    for t in range(int(fl["rounds"])):
        r0 = time.perf_counter()
        active = rep.active_clients() if rep else list(range(n))
        probation = rep.probation_clients() if rep else []
        participants = active + probation              # probation clients are inspected, never aggregated
        n_act = len(active)
        attacking = t >= int(atk.get("start_round", 0))

        # ---------------- local training
        deltas, sizes, is_mal = [], [], []
        with timer("local_training"):
            for k in participants:
                model.set_params(global_w)
                idx = parts[k]
                m = k in malicious and attacking and (not is_onoff(attack) or bool(sched[t, k]))
                y_local = ds.y_train[idx]
                if m and attack in DATA_ATTACKS:
                    y_local = poison_labels(y_local, attack)
                model.train_epochs(ds.X_train[idx], y_local, int(fl["local_epochs"]),
                                   int(fl["batch_size"]), float(fl["lr"]), pos_weight, rng, optimizer)
                d = model.get_params() - global_w
                if m:
                    d = apply_attack(d, attack, atk, rng)
                deltas.append(d)
                sizes.append(len(idx))
                is_mal.append(m)
        is_mal = np.array(is_mal, dtype=bool)
        if base_attack(attack) in COLLUSIVE_ATTACKS and is_mal.any():
            mal_idx = np.where(is_mal)[0]
            mal_vecs = apply_collusive(attack, [deltas[i] for i in mal_idx], len(participants), atk, rng)
            for i, v in zip(mal_idx, mal_vecs):
                deltas[i] = v
        if is_mal.any() and (~is_mal).any():           # attack size relative to honest updates
            nrm = np.array([np.linalg.norm(d) for d in deltas])
            norm_ratios.append(float(nrm[is_mal].mean() / (np.median(nrm[~is_mal]) + 1e-12)))
        all_mal = is_mal
        is_mal = all_mal[:n_act]
        if t == 0:
            benign = [d for d, m in zip(deltas, is_mal) if not m]
            if benign and max(float(np.abs(d).max()) for d in benign) == 0.0:
                raise RuntimeError("All client updates are exactly zero - local training did not change "
                                   "the model (check model.set_params / get_params).")

        # ---------------- inspection / aggregation
        probs = np.full(len(participants), np.nan)
        scores = np.full(len(participants), np.nan)
        blocked_all = np.zeros(len(participants), dtype=bool)
        blocked = blocked_all[:n_act]
        feats = None
        act_d, act_s = deltas[:n_act], sizes[:n_act]
        with timer("aggregation"):
            if method == "fedavg":
                update = agg.fedavg(act_d, act_s)
            elif method == "krum":
                update = agg.krum(act_d, krum_f)
            elif method == "krum_misf":
                update = agg.krum(act_d, krum_misf)
            elif method == "normclip":
                update = agg.norm_clip(act_d, act_s)
            elif method == "normthr":
                blocked_all = agg.norm_filter_mask(deltas, norm_k)
                blocked = blocked_all[:n_act]
                keep = np.where(~blocked)[0]
                update = agg.fedavg([deltas[i] for i in keep], [sizes[i] for i in keep]) if len(keep) else None
            elif method == "fltrust":
                model.set_params(global_w)
                model.train_epochs(ds.X_train[root_idx], ds.y_train[root_idx], root_epochs,
                                   int(fl["batch_size"]), float(fl["lr"]), pos_weight, rng, optimizer)
                update = agg.fltrust(act_d, model.get_params() - global_w)
            elif method == "multikrum":
                update = agg.multi_krum(act_d, krum_f)
            elif method == "bulyan":
                update = agg.bulyan(act_d, krum_f)
            elif method == "foolsgold":
                for i, k in enumerate(active):
                    fg_hist[k] = fg_hist.get(k, 0) + act_d[i].astype(np.float64)
                w = agg.foolsgold_weights(np.stack([fg_hist[k] for k in active]))
                # as in FoolsGold, each update is scaled by its weight in [0, 1] (no re-normalisation)
                update = (np.tensordot(w, np.stack(act_d), axes=1) / len(w)).astype(np.float32)
            elif method == "trimmed_mean":
                update = agg.trimmed_mean(act_d, float(dfn["trim_ratio"]))
            elif method == "median":
                update = agg.coordinate_median(act_d)
            elif method == "collect":
                feats = round_features(deltas, participants, twin)
                keep = [i for i in range(len(active)) if not is_mal[i]]
                update = agg.fedavg([deltas[i] for i in keep], [sizes[i] for i in keep]) if keep else None
            elif uses_detector:
                with timer("detection"):
                    feats = round_features(deltas, participants, twin)
                    probs = detector.predict_proba(feats)
                    if method == "full_t":
                        scores = np.array([temporal_score(rep.history(k), float(probs[i]), w_t)
                                           for i, k in enumerate(participants)])
                    else:
                        scores = probs
                    blocked_all = scores >= thr
                    blocked = blocked_all[:n_act]
                keep = np.where(~blocked)[0]
                # if every update is blocked, keep the previous global model (safe fallback)
                update = agg.fedavg([deltas[i] for i in keep], [sizes[i] for i in keep]) if len(keep) else None
            else:
                raise ValueError(f"Unknown method: {method}")
        if update is not None:
            global_w = (global_w + update).astype(np.float32)
        if twin is not None:                       # synchronise the twins with this round
            for i, k in enumerate(participants):
                accepted = (not is_mal[i]) if method == "collect" else (i < n_act and not blocked_all[i])
                twin.observe(k, deltas[i], accepted)
            twin.set_global(update)

        if filters:
            TP += int((blocked & is_mal).sum()); FN += int((~blocked & is_mal).sum())
            FP += int((blocked & ~is_mal).sum()); TN += int((~blocked & ~is_mal).sum())

        # ---------------- reputation + audit ledger
        events, rep_info = [], {}
        if rep:
            for i, k in enumerate(participants):
                if i < n_act:
                    info = rep.update(k, bool(blocked_all[i]), float(probs[i]), t)
                    decision = "block" if blocked_all[i] else "accept"
                else:
                    info = rep.update_probation(k, bool(blocked_all[i]), float(probs[i]), t)
                    decision = "probation_flag" if blocked_all[i] else "probation_clean"
                rep_info[k] = info
                events.append({"round": t, "client": int(k), "decision": decision,
                               "prob": round(float(probs[i]), 6), "score": round(float(scores[i]), 6)} | info)
            with timer("ledger"):
                ledger.add_block(events)
                valid, _ = ledger.validate()

        # ---------------- evaluation of the global model
        model.set_params(global_w)
        cm = classification_metrics(ds.y_test, model.predict_proba(ds.X_test))
        round_time = time.perf_counter() - r0

        row = {"round": t + 1, **cm, "n_active": n_act, "n_probation": len(probation),
               "n_malicious_active": int(is_mal.sum()),
               "n_blocked": int(blocked.sum()), "aggregated": update is not None,
               "round_time_s": round_time,
               "comm_bytes": 2 * len(participants) * n_params * 4}       # down + up, float32
        if ledger:
            row["ledger_valid"] = valid
        rounds.append(row)

        for i, k in enumerate(participants):
            cr = {"round": t + 1, "client": int(k), "malicious": bool(all_mal[i]),
                  "prob": float(probs[i]), "score": float(scores[i]), "blocked": bool(blocked_all[i]),
                  "on_probation": i >= n_act}
            if feats is not None:
                cr |= dict(zip(FEATURE_NAMES, feats[i].tolist()))
            if k in rep_info:
                cr |= rep_info[k]
            client_rows.append(cr)
            if method == "collect":
                collected.append(list(feats[i]) + [int(all_mal[i]), t])

        if verbose:
            print(f"  round {t + 1:3d}  acc={cm['accuracy']:.4f}  f1={cm['f1']:.4f}  "
                  f"blocked={int(blocked.sum())}/{len(active)}")

    # ---------------- summary
    last = rounds[-1]
    summary = {"method": method, "attack": attack if n_mal else "none", "ratio": ratio if n_mal else 0.0,
               "seed": seed, "distribution": distribution, "n_malicious": n_mal, "rounds": len(rounds),
               "final_accuracy": last["accuracy"], "final_precision": last["precision"],
               "final_recall": last["recall"], "final_f1": last["f1"], "final_auc": last["auc"],
               "best_accuracy": max(r["accuracy"] for r in rounds),
               "time_local_training_s": timer.get("local_training"),
               "time_aggregation_s": timer.get("aggregation"),
               "time_detection_s": timer.get("detection"),
               "time_ledger_s": timer.get("ledger"),
               "time_total_s": sum(r["round_time_s"] for r in rounds),
               "comm_bytes_total": sum(r["comm_bytes"] for r in rounds),
               "n_params": n_params, "backend": model.backend,
               "norm_ratio": float(np.mean(norm_ratios)) if norm_ratios else float("nan")}
    if filters:
        summary |= {"TP": TP, "FP": FP, "TN": TN, "FN": FN,
                    "threshold": thr if uses_detector else norm_k} | detection_metrics(TP, FP, TN, FN)
    if rep:
        cl = rep.clients
        exc = {k: r for k, r in cl.items() if r.excluded}
        ever = {k: r for k, r in cl.items() if r.ever_excluded}
        mal_rounds = [ever[k].excluded_round + 1 for k in ever if k in malicious]
        summary |= {
            "excluded_malicious": sum(1 for k in exc if k in malicious),          # excluded at the end
            "excluded_benign": sum(1 for k in exc if k not in malicious),
            "ever_excluded_malicious": sum(1 for k in ever if k in malicious),
            "ever_excluded_benign": sum(1 for k in ever if k not in malicious),
            "readmitted_malicious": sum(cl[k].readmissions > 0 for k in cl if k in malicious),
            "readmitted_benign": sum(cl[k].readmissions > 0 for k in cl if k not in malicious),
            "mean_exclusion_round_malicious": float(np.mean(mal_rounds)) if mal_rounds else float("nan"),
            "ledger_valid": ledger.validate()[0], "ledger_blocks": len(ledger.chain),
            "ledger_bytes": ledger.size_bytes(),
        }
        if ledger_path:
            ledger.save(ledger_path)
    return {"summary": summary, "rounds": rounds, "clients": client_rows,
            "collected": np.array(collected) if collected else None, "malicious": sorted(malicious)}
