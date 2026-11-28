"""Convert VeReMi Extension JSON traces -> one CSV with CORRECT per-message labels.

Why: each trace file belongs to the RECEIVING vehicle, and the "A<k>" in its file name tells
whether THAT vehicle is an attacker. Labelling every message in the file with that flag is
wrong (labels become unrelated to message content). The correct label of a received message
(type 3) is the attacker status of its SENDER.

Label sources (in this order):
  1. traceGroundTruthJSON files: attackerType per messageID (if the field exists)
  2. sender's own trace file name:  traceJSON-<vehicleID>-<moduleID>-A<attackerType>-...

Usage:
    python scripts/convert_veremi_json.py --input "D:/VeReMi_Extension" --out data/veremi_fixed.csv
    python scripts/convert_veremi_json.py --input "D:/VeReMi_Extension" --out data/veremi_fixed.csv --max-files 300

--input can be a folder that contains many scenario folders (searched recursively).
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# F2MD / VeReMi Extension attacker-type codes
ATTACK_NAMES = {0: "Genuine", 1: "ConstPos", 2: "ConstPosOffset", 3: "RandomPos", 4: "RandomPosOffset",
                5: "ConstSpeed", 6: "ConstSpeedOffset", 7: "RandomSpeed", 8: "RandomSpeedOffset",
                9: "EventualStop", 10: "Disruptive", 11: "DataReplay", 12: "DelayedMessages",
                13: "DoS", 14: "DoSRandom", 15: "DoSDisruptive", 16: "GridSybil",
                17: "DataReplaySybil", 18: "DoSRandomSybil", 19: "DoSDisruptiveSybil"}

TRACE_RE = re.compile(r"traceJSON-(\d+)-(\d+)-A(\d+)-")
VEC_FIELDS = ["pos", "pos_noise", "spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise"]
COLUMNS = (["scenario", "receiver", "rcvTime", "sendTime", "sender", "senderPseudo", "messageID"]
           + [f"{f}_{i}" for f in VEC_FIELDS for i in (0, 1)]
           + ["attacker_type", "attack_type", "attack", "label_source"])


def read_records(path: Path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            for r in json.load(f):
                yield r
        else:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+",
                    help="one or more folders with VeReMi Extension JSON files (searched recursively)")
    ap.add_argument("--out", default="data/veremi_fixed.csv")
    ap.add_argument("--max-files", type=int, default=None,
                    help="max RECEIVER trace files per scenario folder (to make a smaller CSV)")
    a = ap.parse_args()
    roots = [Path(x) for x in a.input]
    for r in roots:
        if not r.exists():
            sys.exit(f"Folder not found: {r}")
    traces = sorted(p for r in roots for p in r.rglob("traceJSON-*.json"))
    gts = sorted(p for r in roots for p in r.rglob("traceGroundTruthJSON*.json"))
    if not traces:
        sys.exit(f"No traceJSON-*.json files found under {a.input}")

    def scen_of(p: Path) -> str:
        """Unique simulation id, e.g. 'ConstPos_1416/VeReMi_50400_54000_...' (vehicle ids repeat
        across simulations, so every simulation folder is kept separate)."""
        for r in roots:
            try:
                return f"{r.name}/{p.parent.relative_to(r).as_posix()}".rstrip("/.")
            except ValueError:
                continue
        return p.parent.name
    print(f"Found {len(traces)} trace files, {len(gts)} ground-truth files")

    # ---- 1) attacker status of every vehicle, per scenario folder (from file names)
    vehicle_attack = defaultdict(dict)           # scenario -> vehicleID -> attackerType
    by_scen = defaultdict(list)
    for p in traces:
        m = TRACE_RE.search(p.name)
        if not m:
            continue
        scen = scen_of(p)
        vehicle_attack[scen][int(m.group(1))] = int(m.group(3))
        by_scen[scen].append(p)

    # ---- 2) ground truth per message (if available)
    gt_label = defaultdict(dict)                 # scenario -> messageID -> attackerType
    for g in gts:
        scen = scen_of(g)
        n = 0
        for r in read_records(g):
            if "messageID" in r and "attackerType" in r:
                gt_label[scen][r["messageID"]] = int(r["attackerType"])
                n += 1
        print(f"  ground truth {scen}/{g.name}: {n} labelled messages")

    out = Path(a.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parents[1] / out
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    per_type = Counter()
    with open(out, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(COLUMNS)
        for scen, files in sorted(by_scen.items()):
            files = files[: a.max_files] if a.max_files else files
            print(f"[{scen}] {len(files)} receiver files ...", flush=True)
            for p in files:
                receiver = int(TRACE_RE.search(p.name).group(1))
                for r in read_records(p):
                    if r.get("type") != 3:                 # keep only RECEIVED beacons
                        continue
                    stats["type3"] += 1
                    mid, snd = r.get("messageID"), r.get("sender")
                    if mid in gt_label[scen]:
                        at, src = gt_label[scen][mid], "groundtruth"
                    elif snd in vehicle_attack[scen]:
                        at, src = vehicle_attack[scen][snd], "sender_file"
                    else:
                        stats["unlabelled"] += 1
                        continue
                    stats[src] += 1
                    row = [scen, receiver, r.get("rcvTime"), r.get("sendTime"), snd, r.get("senderPseudo"), mid]
                    for f in VEC_FIELDS:
                        v = r.get(f) or [None, None]
                        row += [v[0], v[1]]
                    name = ATTACK_NAMES.get(at, f"type_{at}")
                    row += [at, name, int(at != 0), src]
                    w.writerow(row)
                    per_type[name] += 1

    print("\n=== Done ===")
    print(f"Output: {out}")
    print(f"Received beacons (type 3): {stats['type3']}")
    print(f"Labelled from ground truth: {stats['groundtruth']} | from sender's file: {stats['sender_file']} "
          f"| dropped (sender unknown): {stats['unlabelled']}")
    total = sum(per_type.values())
    print("\nMessages per class (CHECK: Genuine should be the largest; attacks only from attacker senders):")
    for k, v in per_type.most_common():
        print(f"  {k:22s} {v:10d}  ({v / max(total, 1):.1%})")


if __name__ == "__main__":
    main()
