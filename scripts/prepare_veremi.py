"""Extract all VeReMi Extension zip files automatically (including the zips inside them).

Finds every  <Attack>_<period>.zip  in --src (e.g. ConstPos_1416.zip) and extracts it into
--dest/<Attack>_<period>/, then extracts the inner VeReMi_*.zip simulation archives.
Files whose name contains "(1)", "(2)" ... (browser duplicates) are skipped.

    python scripts/prepare_veremi.py --src "C:/Users/hp/Downloads" --dest "C:/Users/hp/Downloads/VeReMi_all"
"""
from __future__ import annotations
import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path


def extract(zpath: Path, target: Path):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"corrupted member {bad}")
        z.extractall(target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder that contains the downloaded *_1416.zip files")
    ap.add_argument("--dest", required=True, help="output folder, e.g. Downloads/VeReMi_all")
    ap.add_argument("--pattern", default="*_1416.zip", help="which zips to use (default: *_1416.zip)")
    a = ap.parse_args()
    src, dest = Path(a.src), Path(a.dest)
    zips = sorted(p for p in src.glob(a.pattern) if not re.search(r"\(\d+\)", p.name))
    if not zips:
        sys.exit(f"No files matching {a.pattern} in {src}")
    free_gb = shutil.disk_usage(src).free / 1e9
    print(f"Found {len(zips)} attack archives. Free disk space: {free_gb:.1f} GB")
    for p in zips:
        print("  -", p.name)
    if free_gb < 15:
        print("[!] Less than 15 GB free - extraction may run out of space.")

    failed = []
    for i, p in enumerate(zips, 1):
        out = dest / p.stem
        print(f"\n[{i}/{len(zips)}] {p.name}", flush=True)
        try:
            extract(p, out)
            # inner simulation archives (VeReMi_*.zip), possibly nested in a sub-folder
            for inner in sorted(out.rglob("*.zip")):
                with zipfile.ZipFile(inner) as z:
                    tops = {n.split("/")[0] for n in z.namelist() if n.strip("/")}
                    has_own_folder = len(tops) == 1 and any("/" in n for n in z.namelist())
                # if the archive already contains its own top folder, extract next to it
                sim_dir = inner.parent if has_own_folder else inner.with_suffix("")
                print(f"    inner: {inner.name}", flush=True)
                extract(inner, sim_dir)
                inner.unlink()                       # remove the inner zip after a successful extract
            n = len(list(out.rglob("traceJSON-*.json")))
            print(f"    OK  ({n} trace files)")
            if n == 0:
                failed.append((p.name, "no traceJSON files found after extraction"))
        except (zipfile.BadZipFile, OSError) as e:
            print(f"    [ERROR] {e}")
            failed.append((p.name, str(e)))

    print("\n=== Summary ===")
    print(f"Extracted to: {dest}")
    if failed:
        print("[!] Problems (re-download these files):")
        for name, err in failed:
            print(f"    {name}: {err}")
    else:
        print(f"All {len(zips)} archives extracted successfully.")


if __name__ == "__main__":
    main()
