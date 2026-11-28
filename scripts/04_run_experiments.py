"""STEP 4 - Run all experiment grids (configs: experiment.grids), in parallel.

Results are appended after every run, so an interrupted run can be resumed: finished runs are skipped.

    python scripts/04_run_experiments.py
    python scripts/04_run_experiments.py --quick          # first seed + first distribution of each grid
    python scripts/04_run_experiments.py --fresh          # delete old results first
    python scripts/04_run_experiments.py --grids main     # only some grids
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import itertools
import json
import shutil
import time

import pandas as pd

from dtfl.runner import run_jobs
from dtfl.simulation import DT_METHODS, GOV_METHODS
from dtfl.utils import add_common_args, load_config, log, resolve


def append_csv(path, rows):
    """Append rows; if new columns appear (different methods log different fields), rewrite with the union."""
    df = pd.DataFrame(rows)
    if path.exists():
        header = pd.read_csv(path, nrows=0).columns.tolist()
        if set(df.columns) - set(header):
            old = pd.read_csv(path, low_memory=False)
            pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
            return
        df = df.reindex(columns=header)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def build_jobs(ex: dict, quick: bool, only: list[str] | None, out) -> list[dict]:
    jobs, seen = [], set()
    for gname, g in ex["grids"].items():
        if only and gname not in only:
            continue
        seeds = g["seeds"][:1] if quick else g["seeds"]
        dists = g["distributions"][:1] if quick else g["distributions"]
        for dist, seed in itertools.product(dists, seeds):
            combos = [("fedavg", "none", 0.0)] if ex.get("include_clean_baseline", True) else []
            combos += [(m, a, r) for a, r, m in itertools.product(g["attacks"], g["ratios"], g["methods"])]
            for method, attack, ratio in combos:
                run_id = f"{dist}_{attack}_{ratio}_{method}_s{seed}"
                if run_id in seen:          # e.g. clean baseline shared by several grids
                    continue
                seen.add(run_id)
                jobs.append(dict(run_id=run_id, grid=gname, method=method, attack=attack, ratio=ratio,
                                 seed=seed, distribution=dist,
                                 ledger_path=str(out / "ledgers" / f"{run_id}.json") if method in GOV_METHODS else None))
    return jobs


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--quick", action="store_true", help="first seed and first distribution of each grid")
    ap.add_argument("--fresh", action="store_true", help="delete previous results")
    ap.add_argument("--grids", nargs="*", default=None, help="run only these grids")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    ex = cfg["experiment"]
    out = resolve(ex["output_dir"])
    if args.fresh:
        for name in ("summary.csv", "rounds.csv", "clients.csv"):
            (out / name).unlink(missing_ok=True)
        shutil.rmtree(out / "ledgers", ignore_errors=True)
    (out / "ledgers").mkdir(parents=True, exist_ok=True)
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    det_path = resolve(cfg["detector"]["path"])
    needs_det = any(m in DT_METHODS for g in ex["grids"].values() for m in g["methods"])
    if needs_det and not det_path.exists():
        raise FileNotFoundError("Detector not found. Run scripts/02 and 03 first.")

    jobs = build_jobs(ex, args.quick, args.grids, out)
    done = set(pd.read_csv(out / "summary.csv")["run_id"]) if (out / "summary.csv").exists() else set()
    todo = [j for j in jobs if j["run_id"] not in done]
    workers = int(ex.get("workers", 1))
    log(f"{len(jobs)} runs in total, {len(todo)} to do, {workers} parallel workers")
    t0, count = time.time(), [0]

    def on_result(res):
        j = res["job"]
        meta = {"run_id": j["run_id"], "grid": j["grid"], "method": j["method"], "attack": j["attack"],
                "ratio": j["ratio"], "seed": j["seed"], "distribution": j["distribution"]}
        s = res["summary"] | {"run_id": j["run_id"], "grid": j["grid"]}
        append_csv(out / "summary.csv", [s])
        append_csv(out / "rounds.csv", [r | meta for r in res["rounds"]])
        if j["method"] in DT_METHODS:
            append_csv(out / "clients.csv", [c | meta for c in res["clients"]])
        count[0] += 1
        el = time.time() - t0
        eta = el / count[0] * (len(todo) - count[0])
        log(f"[{count[0]}/{len(todo)}] {j['run_id']}: acc={s['final_accuracy']:.4f} f1={s['final_f1']:.4f}"
            + (f" DR={s['DR']:.3f} FPR={s['FPR']:.3f}" if "DR" in s else "")
            + (f" excl mal/benign={s['excluded_malicious']}/{s['excluded_benign']}" if "excluded_malicious" in s else "")
            + f"  | remaining ~{eta / 60:.0f} min")

    run_jobs(cfg, todo, str(det_path) if needs_det else None, workers, on_result)
    log(f"All runs finished. Results in {out}")


if __name__ == "__main__":
    main()
