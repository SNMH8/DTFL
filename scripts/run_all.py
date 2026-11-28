"""Run the whole pipeline once: main profile, then the larger-model profile, then the thesis tables.

    python scripts/run_all.py                 # everything (resumes if interrupted)
    python scripts/run_all.py --fresh         # delete old experiment results first
    python scripts/run_all.py --retrain-detector   # rebuild the detector even if it already exists
    python scripts/run_all.py --skip-large    # skip the larger-model check
    python scripts/run_all.py --set fl.rounds=5   # extra overrides go to every step
"""
from __future__ import annotations
import subprocess

import yaml
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LARGE = ["--config", "configs/large_model.yaml"]

MAIN_STEPS = ["09_data_report.py", "01_centralized_baseline.py", "02_generate_detector_data.py", "03_train_detector.py",
              "04_run_experiments.py", "05_tamper_test.py", "06_temporal_replay.py", "07_make_tables.py"]
LARGE_STEPS = ["02_generate_detector_data.py", "03_train_detector.py", "04_run_experiments.py",
               "05_tamper_test.py", "07_make_tables.py"]


def detector_exists(config):
    """True if the detector of this profile was already trained (so a resumed run reuses it)."""
    root = HERE.parent
    cfg = yaml.safe_load(open(root / config, encoding="utf-8"))
    path = (cfg.get("detector") or {}).get("path")
    if path is None and "base" in cfg:
        path = yaml.safe_load(open(root / "configs" / cfg["base"], encoding="utf-8"))["detector"]["path"]
    return (root / path).exists()


def run(step, args, t0):
    print(f"\n{'=' * 70}\n>>> {step} {' '.join(args)}   (elapsed {(time.time() - t0) / 60:.0f} min)\n{'=' * 70}",
          flush=True)
    r = subprocess.run([sys.executable, str(HERE / step)] + args)
    if r.returncode != 0:
        sys.exit(f"Step {step} failed (exit code {r.returncode}). Fix the error and run the same command again; "
                 f"finished experiments are kept.")


if __name__ == "__main__":
    argv = sys.argv[1:]
    fresh = "--fresh" in argv
    skip_large = "--skip-large" in argv
    retrain = "--retrain-detector" in argv
    extra = [a for a in argv if a not in ("--fresh", "--skip-large", "--retrain-detector")]
    t0 = time.time()

    def steps(lst, config):
        # the detector is trained once; a resumed run must use the SAME detector for all experiments
        if not retrain and detector_exists(config):
            print(f"Detector for {config} already exists -> reusing it (use --retrain-detector to rebuild).")
            lst = [s_ for s_ in lst if not s_.startswith(("02", "03"))]
        return lst

    ADV = ["--config", "configs/adv_detector.yaml"]
    for step in steps(MAIN_STEPS, "configs/default.yaml"):
        if step.startswith("04"):          # detector of FL+DT_adv (trained once, like the main detector)
            for s_ in steps(["02_generate_detector_data.py", "03_train_detector.py"], "configs/adv_detector.yaml"):
                run(s_, ADV + extra, t0)
        run(step, extra + (["--fresh"] if fresh and step.startswith("04") else []), t0)
    if not skip_large:
        for step in steps(LARGE_STEPS, "configs/large_model.yaml"):
            run(step, LARGE + extra + (["--fresh"] if fresh and step.startswith("04") else []), t0)
    run("08_thesis_assets.py", extra, t0)
    print(f"\nAll steps finished in {(time.time() - t0) / 3600:.1f} h. "
          f"Results are in results/ and results_large/; thesis tables are in results/thesis/.")
