"""Tests for src/build_features.py (Step 2).

Armaan's flight_features lives on his branch; these tests pass a stub with the same
signature and output columns, so they check the assembly, not his features.
"""
import numpy as np
import pandas as pd
import pytest

from src import build_features as B
from src import schemas as S
from src.weather import features as F
from test_weather_features import T0, _hourly

SCHED = [  # (hours after T0, carrier, flight_number, origin, dest)
    (5.0, "AA", 10, "ATL", "ORD"),
    (8.5, "DL", 20, "ORD", "ATL"),
    (8.5, "DL", 21, "ATL", "BOS"),   # BOS has no weather here -> dest not covered
    (20.25, "UA", 30, "ORD", "BOS"),
    (31.0, "AA", 11, "ATL", "ORD"),
    (45.9, "WN", 40, "ORD", "ATL"),
]


def _flights_clean(index=None):
    """A valid flights_clean frame for the flights in SCHED."""
    rows = []
    for i, (h, carrier, number, origin, dest) in enumerate(SCHED):
        dep = T0 + pd.Timedelta(hours=h)
        rows.append({
            "flight_date": dep.tz_localize(None).normalize(), "carrier": carrier, "flight_number": number,
            "origin": origin, "sched_dep_utc": dep, "tail_number": f"N{i}", "dest": dest,
            "origin_tz": "America/New_York", "dest_tz": "America/Chicago",
            "sched_arr_utc": dep + pd.Timedelta(hours=3), "cutoff_ts": dep - pd.Timedelta(hours=2),
            "crs_elapsed_min": 180.0, "distance_mi": 600.0 + i, "distance_group": 3,
            "dep_actual_utc": dep + pd.Timedelta(minutes=10 * i), "arr_actual_utc": dep + pd.Timedelta(hours=3, minutes=10 * i),
            "dep_delay_min": 10.0 * i, "arr_delay_min": 10.0 * i,
            "carrier_delay_min": np.nan, "weather_delay_min": np.nan, "nas_delay_min": np.nan,
            "security_delay_min": np.nan, "late_aircraft_delay_min": np.nan,
            "arr_del15": int(10 * i >= 15),
        })
    df = pd.DataFrame(rows)
    df = pd.DataFrame({c.name: df[c.name].astype(c.dtype) for c in S.FLIGHTS_CLEAN.columns})
    df = df.sort_values(list(S.FLIGHTS_CLEAN.sort_by), kind="mergesort", ignore_index=True)
    if index is not None:
        df.index = index
    return S.validate(df, S.FLIGHTS_CLEAN)


def _flights_all():
    return _flights_clean().drop(columns=["arr_del15"])


def stub_flight_features(flights_clean, flights_all):
    """Same signature and columns as Armaan's flight_features; values come only from scheduled fields."""
    fc = flights_clean
    dep = fc["sched_dep_utc"]
    values = {
        "dest": fc["dest"], "dep_hour_local": dep.dt.hour, "day_of_week": dep.dt.dayofweek + 1,
        "month": dep.dt.month, "is_weekend": dep.dt.dayofweek >= 5, "distance_mi": fc["distance_mi"],
        "distance_group": fc["distance_group"], "crs_elapsed_min": fc["crs_elapsed_min"],
        "origin_sched_deps_hour": 1, "origin_sched_arrs_hour": 0, "prev_leg_status": "no_prev_leg",
        "prev_leg_known_delay_min": np.nan, "sched_turnaround_min": np.nan,
    }
    out = pd.DataFrame(index=fc.index)
    for name in B.FLIGHT_COLUMNS:
        v = values[name]
        out[name] = (v if isinstance(v, pd.Series) else pd.Series(v, index=fc.index)).astype(S.FEATURES.column(name).dtype)
    return out


def _assemble(fc=None, wh=None, fn=stub_flight_features):
    fc = _flights_clean() if fc is None else fc
    return B.assemble(fc, _flights_all(), _hourly() if wh is None else wh, fn)


# --- the column split ------------------------------------------------------

def test_parts_cover_the_features_schema_exactly_once():
    parts = B.BASE_COLUMNS + B.FLIGHT_COLUMNS + B.WEATHER_COLUMNS + B.HOLIDAY_COLUMNS
    assert len(parts) == len(set(parts)) == len(S.FEATURES.names)
    assert set(parts) == set(S.FEATURES.names)
    assert B.FLIGHT_COLUMNS[0] == "dest" and B.FLIGHT_COLUMNS[-1] == "sched_turnaround_min"


# --- assembly --------------------------------------------------------------

def test_output_passes_the_schema_with_one_row_per_flight():
    fc = _flights_clean()
    out = _assemble(fc)
    assert list(out.columns) == S.FEATURES.names
    assert len(out) == len(fc)
    assert isinstance(out.index, pd.RangeIndex)
    pd.testing.assert_frame_equal(out[B.BASE_COLUMNS], fc[B.BASE_COLUMNS].reset_index(drop=True))


def test_each_part_equals_its_function_called_directly():
    fc, wh = _flights_clean(), _hourly()
    out = _assemble(fc, wh)
    pd.testing.assert_frame_equal(out[B.FLIGHT_COLUMNS], stub_flight_features(fc, None).reset_index(drop=True))
    pd.testing.assert_frame_equal(out[B.WEATHER_COLUMNS],
                                  F.weather_features(fc, wh).reset_index(drop=True))
    pd.testing.assert_frame_equal(out[B.HOLIDAY_COLUMNS],
                                  F.holiday_features(fc["flight_date"]).reset_index(drop=True))


def test_non_default_index_is_handled():
    fc = _flights_clean(index=pd.Index([50, 7, 99, 3, 12, 0]))
    out = _assemble(fc)
    pd.testing.assert_frame_equal(out, _assemble())


def test_flight_features_gets_both_frames_and_weather_gets_three_columns(monkeypatch):
    seen = {}

    def recording_flights(fc, fa):
        seen["fc"], seen["fa"] = fc, fa
        return stub_flight_features(fc, fa)

    def recording_weather(flights, wh):
        seen["wx_cols"] = list(flights.columns)
        return F.weather_features(flights, wh)

    monkeypatch.setattr(B, "weather_features", recording_weather)
    fc, fa = _flights_clean(), _flights_all()
    B.assemble(fc, fa, _hourly(), recording_flights)
    assert seen["fc"] is fc and seen["fa"] is fa
    assert seen["wx_cols"] == ["origin", "dest", "cutoff_ts"]


# --- leakage (rule 5): the assembly adds nothing from after the cutoff ------

def test_post_departure_fields_do_not_reach_the_output():
    """Changing actual times, delays and delay causes in flights_clean changes no output column."""
    fc = _flights_clean()
    changed = fc.copy()
    changed["dep_actual_utc"] = changed["dep_actual_utc"] + pd.Timedelta(hours=5)
    changed["arr_actual_utc"] = changed["arr_actual_utc"] + pd.Timedelta(hours=5)
    for c in ("dep_delay_min", "arr_delay_min", "carrier_delay_min", "weather_delay_min",
              "nas_delay_min", "security_delay_min", "late_aircraft_delay_min"):
        changed[c] = 999.0
    pd.testing.assert_frame_equal(_assemble(changed), _assemble(fc))


def test_weather_after_each_cutoff_does_not_reach_that_flight():
    fc, wh = _flights_clean(), _hourly()
    base = _assemble(fc, wh)
    for i, cutoff in enumerate(fc["cutoff_ts"]):
        later = wh.copy()
        after = later["hour_end_utc"] > cutoff
        later.loc[after, "temp_c"] = 99.0
        later.loc[after, "precip_mm"] = 50.0
        later.loc[after, "wx_snow"] = True
        got = _assemble(fc, later)
        pd.testing.assert_series_equal(got.iloc[i], base.iloc[i], check_names=False)


# --- failures --------------------------------------------------------------

def test_rejects_flight_features_in_a_different_row_order():
    def shuffled(fc, fa):
        return stub_flight_features(fc, fa).iloc[::-1]
    with pytest.raises(ValueError, match="flight_features: index or row order"):
        _assemble(fn=shuffled)


def test_rejects_a_post_departure_column_from_flight_features():
    def leaky(fc, fa):
        return stub_flight_features(fc, fa).assign(dep_delay_min=fc["dep_delay_min"])
    with pytest.raises(ValueError, match=r"unexpected columns \['dep_delay_min'\]"):
        _assemble(fn=leaky)


def test_rejects_a_missing_flight_column():
    def short(fc, fa):
        return stub_flight_features(fc, fa).drop(columns="prev_leg_status")
    with pytest.raises(ValueError, match=r"missing columns \['prev_leg_status'\]"):
        _assemble(fn=short)


def test_rejects_a_wrong_dtype_from_flight_features():
    def floaty(fc, fa):
        return stub_flight_features(fc, fa).astype({"origin_sched_deps_hour": "float64"})
    with pytest.raises(S.SchemaError, match="origin_sched_deps_hour: dtype"):
        _assemble(fn=floaty)


def test_rejects_an_invalid_flights_clean():
    fc = _flights_clean().iloc[::-1]
    with pytest.raises(S.SchemaError, match="not sorted"):
        _assemble(fc)


# --- missing report --------------------------------------------------------

def test_missing_report_counts_feature_columns_only():
    out = _assemble()
    report = B.missing_report(out)
    assert report["column"].tolist() == S.FEATURES.by_role("feature")
    assert "arr_del15" not in report["column"].tolist() and "cutoff_ts" not in report["column"].tolist()
    row = report.set_index("column")
    n_uncovered = int((~out["dest_wx_covered"]).sum())
    assert n_uncovered == 2
    assert row.loc["dest_temp_c", "missing"] == n_uncovered + int(out["dest_temp_c"][out["dest_wx_covered"]].isna().sum())
    assert row.loc["prev_leg_known_delay_min", "share_pct"] == 100.0
    assert row.loc["carrier", "missing"] == 0
