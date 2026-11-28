"""STEP 0 - Inspect your VeReMi file and check which columns are detected.

    python scripts/00_inspect_data.py
    python scripts/00_inspect_data.py --set data.path=data/my_file.csv
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse

import pandas as pd

from dtfl.data import detect_columns, make_binary_label
from dtfl.utils import add_common_args, load_config, resolve


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    path = resolve(cfg["data"]["path"])
    if path.is_dir():
        path = sorted(path.glob("*.csv"))[0]
    df = pd.read_csv(path, nrows=200_000, low_memory=False)
    print(f"File: {path}\nFirst 200k rows shape: {df.shape}\n")
    print("Columns and types:")
    for c in df.columns:
        print(f"  {c:25s} {str(df[c].dtype):10s} unique={df[c].nunique()}")
    info = detect_columns(df, cfg["data"])
    print("\nDetected:")
    for k, v in info.items():
        print(f"  {k:7s}: {v}")
    print(f"\nLabel values ({info['label']}):\n{df[info['label']].value_counts().head(20)}")
    y = make_binary_label(df[info["label"]], cfg["data"]["benign_value"])
    print(f"\nBinary label: benign={(y == 0).sum()}  malicious={(y == 1).sum()}  "
          f"(malicious share {y.mean():.1%})")
    missing = [k for k in ("sender", "time", "pos", "spd") if not info[k]]
    if missing:
        print(f"\n[!] Not detected: {missing}. Temporal features need sender, time and pos "
              f"columns - set data.sender_col / data.time_col in the config if they exist.")
    else:
        print("\n[OK] Temporal features can be computed.")


if __name__ == "__main__":
    main()
