"""Tests for the frozen weather copy's manifest (D-015 rule 7)."""
import importlib.util
from pathlib import Path

import pandas as pd

from src.weather import manifest

ROOT = Path(__file__).resolve().parents[1]


def _write(path, dates):
    pd.DataFrame({"DATE": dates, "X": range(len(dates))}).to_parquet(path, index=False)


def test_cap_matches_download_script():
    spec = importlib.util.spec_from_file_location("dw", ROOT / "scripts" / "download_weather.py")
    dw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dw)
    assert dw.CAP_LST == manifest.CAP_LST == "2026-09-01T06:00"


def test_in_window_excludes_cap_instant():
    dates = pd.Series(["2026-09-01T05:59:00", "2026-09-01T06:00:00", "2026-12-01T00:54:00"])
    assert manifest.in_window(dates).tolist() == [True, False, False]


def test_build_and_check_roundtrip(tmp_path):
    _write(tmp_path / "AAA_2026.parquet", ["2026-08-31T23:54:00", "2026-09-01T06:54:00"])
    _write(tmp_path / "AAA_2025.parquet", ["2025-01-01T00:54:00"])
    m = manifest.build_manifest(str(tmp_path))
    assert m["file"].tolist() == ["AAA_2025.parquet", "AAA_2026.parquet"]
    assert m["total_rows"].tolist() == [1, 2]
    assert m["in_window_rows"].tolist() == [1, 1]
    m.to_csv(tmp_path / "manifest.csv", index=False)
    assert manifest.check_manifest(str(tmp_path), str(tmp_path / "manifest.csv")) == []


def test_check_reports_changed_missing_and_extra_files(tmp_path):
    _write(tmp_path / "AAA_2025.parquet", ["2025-01-01T00:54:00"])
    _write(tmp_path / "BBB_2025.parquet", ["2025-01-01T00:54:00"])
    manifest.build_manifest(str(tmp_path)).to_csv(tmp_path / "manifest.csv", index=False)
    _write(tmp_path / "AAA_2025.parquet", ["2025-01-01T00:54:00", "2025-01-01T01:54:00"])
    (tmp_path / "BBB_2025.parquet").unlink()
    _write(tmp_path / "CCC_2025.parquet", ["2025-01-01T00:54:00"])
    (tmp_path / "notes.txt").write_text("ignored: not parquet")
    problems = " ".join(manifest.check_manifest(str(tmp_path), str(tmp_path / "manifest.csv")))
    assert "AAA_2025.parquet: SHA-256 differs" in problems
    assert "missing files: ['BBB_2025.parquet']" in problems
    assert "files not in manifest: ['CCC_2025.parquet']" in problems


def test_committed_manifest_matches_d015_targets():
    m = pd.read_csv(ROOT / manifest.MANIFEST_PATH)
    assert len(m) == 90
    assert m["in_window_rows"].sum() == 1_047_026
    by_year = m.groupby(m["file"].str[-12:-8])["in_window_rows"].sum().to_dict()
    assert by_year == {"2024": 393_165, "2025": 395_433, "2026": 258_428}
