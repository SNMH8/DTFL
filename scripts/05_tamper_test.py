"""STEP 5 - Blockchain integrity (tampering) experiment (Section 5.7).

Loads every saved audit ledger and checks:
  1. the original chain validates
  2. editing a past decision (e.g. restoring a client's reputation) is detected
  3. editing AND re-hashing that block is still detected via the next block's prev_hash
  4. deleting a block is detected

    python scripts/05_tamper_test.py
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import copy
import random

import pandas as pd

from dtfl.ledger import AuditLedger, _hash
from dtfl.utils import add_common_args, load_config, log, resolve


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    out = resolve(cfg["experiment"]["output_dir"])
    files = sorted((out / "ledgers").glob("*.json"))
    if not files:
        raise FileNotFoundError("No ledgers found. Run scripts/04_run_experiments.py with method 'full'.")
    rng = random.Random(0)
    rows = []
    for f in files:
        base = AuditLedger.load(f)
        ok, _ = base.validate()
        # prefer a block that contains a "block" decision (the realistic thing an attacker would hide)
        candidates = [(i, j) for i in range(1, len(base.chain) - 1)
                      for j, e in enumerate(base.chain[i]["events"]) if e.get("decision") == "block"]
        if not candidates:
            candidates = [(i, 0) for i in range(1, len(base.chain) - 1) if base.chain[i]["events"]]
        i, j = rng.choice(candidates)

        t1 = copy.deepcopy(base)
        ev = t1.chain[i]["events"][j]
        ev["decision"] = "accept" if ev.get("decision") == "block" else "block"
        ev["reputation"] = float(ev.get("reputation", 0)) + 50.0          # forged reputation
        ev["excluded"] = False
        d1, at1 = t1.validate()

        t2 = copy.deepcopy(t1); t2.chain[i]["hash"] = _hash(t2.chain[i])
        d2, at2 = t2.validate()

        t3 = copy.deepcopy(base); del t3.chain[i]
        d3, at3 = t3.validate()

        rows.append({"ledger": f.stem, "blocks": len(base.chain), "original_valid": ok,
                     "tampered_block": i,
                     "edit_detected": not d1, "edit_detected_at": at1,
                     "edit_rehash_detected": not d2, "edit_rehash_detected_at": at2,
                     "deletion_detected": not d3, "deletion_detected_at": at3})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tamper_test.csv", index=False)
    log(f"Ledgers tested: {len(df)}")
    log(f"Original chains valid: {df['original_valid'].mean():.0%}")
    log(f"Edit detected: {df['edit_detected'].mean():.0%} | edit+rehash detected: "
        f"{df['edit_rehash_detected'].mean():.0%} | deletion detected: {df['deletion_detected'].mean():.0%}")
    log(f"Saved {out / 'tamper_test.csv'}")


if __name__ == "__main__":
    main()
