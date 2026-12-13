"""Checksum manifest for the frozen raw weather copy (D-015 rule 7).

The manifest lists every file in data/weather/ with its SHA-256, total rows and
in-window rows (LST DATE < CAP_LST). It is written once from the frozen copy and
committed; afterwards every machine checks its local files against it.

Write (once):  python -m src.weather.manifest --write
Check:         python -m src.weather.manifest
"""
import argparse
import hashlib
import os
import sys
from typing import List

import pandas as pd

WEATHER_DIR = "data/weather"
MANIFEST_PATH = "scripts/weather_manifest.csv"
# D-015 rule 7: keep raw rows with local-standard-time DATE before this instant.
# Must equal CAP_LST in scripts/download_weather.py (tested).
CAP_LST = "2026-09-01T06:00"
COLUMNS = ["file", "sha256", "total_rows", "in_window_rows"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def in_window(dates: pd.Series) -> pd.Series:
    """True for raw rows inside the D-015 window. ``DATE`` is an ISO string in LST."""
    return dates.astype(str) < CAP_LST


def build_manifest(weather_dir: str = WEATHER_DIR) -> pd.DataFrame:
    rows = []
    for name in sorted(os.listdir(weather_dir)):
        if not name.endswith(".parquet"):
            continue
        path = os.path.join(weather_dir, name)
        dates = pd.read_parquet(path, columns=["DATE"])["DATE"]
        rows.append((name, sha256(path), len(dates), int(in_window(dates).sum())))
    return pd.DataFrame(rows, columns=COLUMNS)


def check_manifest(weather_dir: str = WEATHER_DIR, manifest_path: str = MANIFEST_PATH) -> List[str]:
    """Compare local files with the committed manifest. Returns a list of problems (empty = match)."""
    expected = pd.read_csv(manifest_path, dtype={"sha256": str})
    local = {n for n in os.listdir(weather_dir) if n.endswith(".parquet")}
    problems = []
    missing = sorted(set(expected["file"]) - local)
    extra = sorted(local - set(expected["file"]))
    if missing:
        problems.append(f"missing files: {missing}")
    if extra:
        problems.append(f"files not in manifest: {extra}")
    for row in expected.itertuples(index=False):
        path = os.path.join(weather_dir, row.file)
        if row.file in local and sha256(path) != row.sha256:
            problems.append(f"{row.file}: SHA-256 differs from manifest")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the manifest from the local files")
    args = ap.parse_args(argv)
    if args.write:
        m = build_manifest()
        m.to_csv(MANIFEST_PATH, index=False)
        print(f"wrote {MANIFEST_PATH}: {len(m)} files, {m.total_rows.sum():,} rows, "
              f"{m.in_window_rows.sum():,} in window")
        return 0
    problems = check_manifest()
    print("manifest: match" if not problems else "manifest: MISMATCH\n  " + "\n  ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
