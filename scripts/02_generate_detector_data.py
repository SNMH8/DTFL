"""STEP 2 - Generate labelled update features for training the DT detector.

Uses ONLY experiment.detector_seeds (different from evaluation seeds) and only the
"seen" attacks (experiment.detector_attacks), so the detector never sees updates from the
runs it is evaluated on, nor the unseen attacks.

    python scripts/02_generate_detector_data.py
    python scripts/02_generate_detector_data.py --config configs/large_model.yaml
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import itertools

import pandas as pd

from dtfl.dt_features import FEATURE_NAMES
from dtfl.runner import run_jobs
from dtfl.utils import add_common_args, load_config, log, resolve


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    ex = cfg["experiment"]
    jobs = [dict(method="collect", attack=a, ratio=r, seed=s, distribution=d)
            for s, a, r, d in itertools.product(ex["detector_seeds"], ex["detector_attacks"],
                                                ex["detector_ratios"], ex["detector_distributions"])]
    frames, done = [], [0]

    def on_result(res):
        j = res["job"]
        df = pd.DataFrame(res["collected"], columns=FEATURE_NAMES + ["label", "round"])
        df["job"] = jobs.index(j)
        df["seed"], df["attack"], df["ratio"], df["distribution"] = j["seed"], j["attack"], j["ratio"], j["distribution"]
        frames.append(df)
        done[0] += 1
        log(f"[{done[0]}/{len(jobs)}] collected seed={j['seed']} attack={j['attack']} "
            f"ratio={j['ratio']} dist={j['distribution']}")

    run_jobs(cfg, jobs, None, int(ex.get("workers", 1)), on_result)
    out = resolve(cfg["detector"].get("data_path", "models/detector_training_data.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    # parallel jobs finish in a random order; sorting by job and round makes the training data -
    # and therefore the trained detector and its threshold - identical on every run
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["job", "round"], kind="stable").drop(columns="job").reset_index(drop=True)
    data["label"] = data["label"].astype(int)
    data.to_csv(out, index=False)
    log(f"Saved {len(data)} labelled updates ({int(data['label'].sum())} malicious) -> {out}")


if __name__ == "__main__":
    main()
