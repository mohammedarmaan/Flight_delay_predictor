"""Tests for src/weather/features.py (Step 2, D-019).

Leakage (CLAUDE.md rule 5): every weather feature is checked two ways.
  * Changing every weather_hourly row after a flight's cutoff leaves its features unchanged.
  * A brute-force version that only ever sees rows with hour_end_utc <= cutoff_ts gives the same values.
Holiday features use only the calendar; they get exact-value tests.
"""
import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.weather import features as F

T0 = pd.Timestamp("2024-03-01 00:00", tz="UTC")
AIRPORTS = ("ATL", "ORD")


def _hourly(n_hours=48, airports=AIRPORTS, seed=0):
    """A valid weather_hourly frame: every airport has n_hours consecutive hours of varied values."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in airports:
        for h in range(n_hours):
            rows.append({"airport": a, "hour_end_utc": T0 + pd.Timedelta(hours=h)})
    df = pd.DataFrame(rows)
    n = len(df)
    df["obs_time_utc"] = df["hour_end_utc"] - pd.Timedelta(minutes=7)
    df["temp_c"] = rng.normal(10, 5, n).round(1)
    df["dew_point_c"] = rng.normal(2, 5, n).round(1)
    df["rel_humidity_pct"] = rng.uniform(20, 100, n).round()
    df["wind_speed_ms"] = rng.uniform(0, 15, n).round(1)
    df["wind_gust_ms"] = np.where(rng.random(n) < 0.3, rng.uniform(10, 25, n).round(1), np.nan)
    df["wind_dir_deg"] = np.where(rng.random(n) < 0.1, np.nan, rng.choice(np.arange(10, 361, 10), n).astype(float))
    df["visibility_km"] = rng.uniform(0.5, 16.09, n).round(2)
    df["altimeter_hpa"] = rng.normal(1015, 8, n).round(1)
    df["precip_mm"] = np.where(rng.random(n) < 0.7, 0.0, rng.uniform(0.1, 5, n).round(1))
    for flag in ("wx_rain", "wx_snow", "wx_thunder", "wx_fog", "wx_freezing"):
        df[flag] = pd.array(rng.random(n) < 0.3, dtype="boolean")
    df["wx_intensity"] = pd.array(rng.integers(0, 4, n), dtype="Int8")
    df["wx_filled"] = pd.array([False] * n, dtype="boolean")
    df["wx_missing"] = pd.array([False] * n, dtype="boolean")
    return _schema_order(df)


def _schema_order(df):
    out = pd.DataFrame({c.name: df[c.name].astype(c.dtype) for c in S.WEATHER_HOURLY.columns})
    return out.sort_values(["airport", "hour_end_utc"]).reset_index(drop=True)


def _set_missing(wh, airport, hour_end):
    """Mark one airport-hour as missing the way clean.py does: all values NaN, wx_missing true."""
    wh = wh.copy()
    m = (wh["airport"] == airport) & (wh["hour_end_utc"] == hour_end)
    for name in F.VALUE_COLUMNS:
        wh.loc[m, name] = pd.NA if wh[name].dtype.name in ("boolean", "Int8") else np.nan
    wh.loc[m, "obs_time_utc"] = pd.NaT
    wh.loc[m, "wx_missing"] = True
    return wh


def _flights(rows, index=None):
    df = pd.DataFrame(rows, columns=["origin", "dest", "cutoff_ts"])
    df["cutoff_ts"] = pd.to_datetime(df["cutoff_ts"], utc=True)
    if index is not None:
        df.index = index
    return df


def _cut(hours, minutes=0):
    return T0 + pd.Timedelta(hours=hours, minutes=minutes)


# --- brute force: the reference implementation sees only rows <= cutoff -----

def _brute(wh, airport, cutoff, prefix):
    past = wh[(wh["airport"] == airport) & (wh["hour_end_utc"] <= cutoff)]
    names = F.feature_columns(prefix)
    out = {n: np.nan for n in names}
    if prefix == "dest":
        out["dest_wx_covered"] = airport in set(wh["airport"])
        if not out["dest_wx_covered"]:
            out["dest_wx_missing"] = False
            return out
    if past.empty or past["hour_end_utc"].iloc[-1] != cutoff.floor("h") or bool(past["wx_missing"].iloc[-1]):
        out[f"{prefix}_wx_missing"] = True
        if past.empty or past["hour_end_utc"].iloc[-1] != cutoff.floor("h"):
            return out
    else:
        out[f"{prefix}_wx_missing"] = False
    last = past.iloc[-1]
    for n in F.VALUE_COLUMNS:
        if n == "wind_dir_deg":
            d = last[n]
            out[f"{prefix}_wind_dir_sin"] = np.sin(np.deg2rad(d)) if pd.notna(d) else np.nan
            out[f"{prefix}_wind_dir_cos"] = np.cos(np.deg2rad(d)) if pd.notna(d) else np.nan
        else:
            out[f"{prefix}_{n}"] = last[n]
    last3 = past.tail(3)
    ok = len(last3) == 3 and (last3["hour_end_utc"].diff().dropna() == pd.Timedelta(hours=1)).all()
    p = last3["precip_mm"].astype("float64")
    s = last3["wx_snow"].astype("float64")
    out[f"{prefix}_precip_3h_mm"] = p.sum() if ok and p.notna().all() else np.nan
    out[f"{prefix}_snow_hours_3h"] = s.sum() if ok and s.notna().all() else np.nan
    return out


def _same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def _assert_row_matches(got_row, expected):
    for name, value in expected.items():
        assert _same(got_row[name], value), (name, got_row[name], value)


# --- join rule ---------------------------------------------------------------

def test_uses_the_hour_at_or_before_the_cutoff():
    wh = _hourly()
    fl = _flights([("ATL", "ORD", _cut(10, 40))])
    got = F.weather_features(fl, wh).iloc[0]
    row = wh[(wh["airport"] == "ATL") & (wh["hour_end_utc"] == _cut(10))].iloc[0]
    assert got["origin_temp_c"] == row["temp_c"]
    assert got["origin_visibility_km"] == row["visibility_km"]


def test_cutoff_exactly_on_the_hour_uses_that_hour():
    wh = _hourly()
    fl = _flights([("ATL", "ORD", _cut(10)), ("ATL", "ORD", _cut(10) - pd.Timedelta(seconds=1))])
    got = F.weather_features(fl, wh)
    t10 = wh[(wh["airport"] == "ATL") & (wh["hour_end_utc"] == _cut(10))]["temp_c"].iloc[0]
    t9 = wh[(wh["airport"] == "ATL") & (wh["hour_end_utc"] == _cut(9))]["temp_c"].iloc[0]
    assert got["origin_temp_c"].tolist() == [t10, t9]


# --- leakage -------------------------------------------------------------------

CUTOFFS = [_cut(h, m) for h, m in [(0, 0), (1, 30), (2, 59), (5, 0), (11, 15), (23, 59), (30, 1), (47, 0)]]


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=[str(c) for c in CUTOFFS])
def test_changing_rows_after_the_cutoff_changes_nothing(cutoff):
    wh = _hourly()
    fl = _flights([("ATL", "ORD", cutoff), ("ORD", "ATL", cutoff), ("ATL", "MVY", cutoff)])
    before = F.weather_features(fl, wh)

    future = wh["hour_end_utc"] > cutoff
    changed = _hourly(seed=99)  # different values everywhere ...
    changed.loc[~future] = wh.loc[~future]  # ... but only after the cutoff
    for name in F.VALUE_COLUMNS:
        changed[name] = changed[name].astype(wh[name].dtype)
    changed.loc[future & (changed["airport"] == "ORD"), "wx_missing"] = True
    after = F.weather_features(fl, _schema_order(changed))
    pd.testing.assert_frame_equal(before, after)


def test_matches_brute_force_on_random_flights():
    wh = _hourly(seed=1)
    wh = _set_missing(wh, "ATL", _cut(20))
    wh = _set_missing(wh, "ORD", _cut(5))
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(150):
        cutoff = T0 - pd.Timedelta(hours=2) + pd.Timedelta(minutes=int(rng.integers(0, 52 * 60)))
        o, d = rng.choice(["ATL", "ORD"]), rng.choice(["ATL", "ORD", "MVY"])
        rows.append((o, d, cutoff))
    fl = _flights(rows)
    got = F.weather_features(fl, wh)
    for i, (o, d, cutoff) in enumerate(rows):
        _assert_row_matches(got.iloc[i], _brute(wh, o, cutoff, "origin"))
        _assert_row_matches(got.iloc[i], _brute(wh, d, cutoff, "dest"))


# --- 3h totals -----------------------------------------------------------------

def test_three_hour_totals_sum_the_last_three_hours():
    wh = _hourly()
    m = wh["airport"] == "ATL"
    wh.loc[m, "precip_mm"] = 0.0
    wh.loc[m, "wx_snow"] = False
    for h, p, snow in [(8, 1.0, True), (9, 2.5, False), (10, 0.5, True), (7, 9.9, True)]:
        mm = m & (wh["hour_end_utc"] == _cut(h))
        wh.loc[mm, "precip_mm"] = p
        wh.loc[mm, "wx_snow"] = snow
    got = F.weather_features(_flights([("ATL", "ORD", _cut(10, 30))]), wh).iloc[0]
    assert got["origin_precip_3h_mm"] == pytest.approx(4.0)  # hours 8, 9, 10; hour 7 is outside
    assert got["origin_snow_hours_3h"] == 2


def test_a_missing_hour_makes_the_total_nan_not_zero():
    wh = _hourly()
    wh = _set_missing(wh, "ATL", _cut(9))
    fl = _flights([("ATL", "ORD", _cut(10)), ("ATL", "ORD", _cut(11)), ("ATL", "ORD", _cut(12))])
    got = F.weather_features(fl, wh)
    assert got["origin_precip_3h_mm"].isna().tolist() == [True, True, False]
    assert got["origin_snow_hours_3h"].isna().tolist() == [True, True, False]
    assert not got["origin_wx_missing"].any()  # hours 10-12 themselves are present


def test_precip_nan_alone_makes_the_total_nan():
    wh = _hourly()
    wh.loc[(wh["airport"] == "ATL") & (wh["hour_end_utc"] == _cut(9)), "precip_mm"] = np.nan
    got = F.weather_features(_flights([("ATL", "ORD", _cut(10))]), wh).iloc[0]
    assert pd.isna(got["origin_precip_3h_mm"])
    assert pd.notna(got["origin_snow_hours_3h"])


def test_totals_never_reach_into_another_airport():
    wh = _hourly()  # ATL rows come right before ORD rows in the table
    got = F.weather_features(_flights([("ORD", "ATL", _cut(0)), ("ORD", "ATL", _cut(1)),
                                       ("ORD", "ATL", _cut(2))]), wh)
    assert got["origin_precip_3h_mm"].isna().tolist() == [True, True, False]


# --- missing weather and coverage ----------------------------------------------

def test_missing_hour_sets_wx_missing_and_nan_values():
    wh = _set_missing(_hourly(), "ATL", _cut(10))
    got = F.weather_features(_flights([("ATL", "ORD", _cut(10, 20))]), wh).iloc[0]
    assert got["origin_wx_missing"]
    assert pd.isna(got["origin_temp_c"]) and pd.isna(got["origin_wx_rain"])


def test_cutoff_before_the_first_weather_hour_is_missing():
    wh = _hourly()
    got = F.weather_features(_flights([("ATL", "ORD", T0 - pd.Timedelta(minutes=1))]), wh).iloc[0]
    assert got["origin_wx_missing"] and got["dest_wx_missing"]
    assert pd.isna(got["origin_temp_c"])


def test_uncovered_destination_is_not_counted_as_missing():
    got = F.weather_features(_flights([("ATL", "MVY", _cut(10))]), _hourly()).iloc[0]
    assert not got["dest_wx_covered"]
    assert not got["dest_wx_missing"]
    assert all(pd.isna(got[n]) for n in F.feature_columns("dest") if n not in ("dest_wx_covered", "dest_wx_missing"))


def test_covered_destination_with_a_station_gap_is_missing():
    wh = _set_missing(_hourly(), "ORD", _cut(10))
    got = F.weather_features(_flights([("ATL", "ORD", _cut(10, 5))]), wh).iloc[0]
    assert got["dest_wx_covered"] and got["dest_wx_missing"]
    assert not got["origin_wx_missing"]


def test_destination_weather_is_taken_at_the_cutoff_not_the_arrival():
    wh = _hourly()
    got = F.weather_features(_flights([("ATL", "ORD", _cut(10, 30))]), wh).iloc[0]
    row = wh[(wh["airport"] == "ORD") & (wh["hour_end_utc"] == _cut(10))].iloc[0]
    assert got["dest_temp_c"] == row["temp_c"]


def test_origin_without_weather_fails():
    with pytest.raises(ValueError, match="origins without weather"):
        F.weather_features(_flights([("MVY", "ATL", _cut(10))]), _hourly())


def test_gappy_weather_table_fails():
    wh = _hourly()
    wh = wh[~((wh["airport"] == "ATL") & (wh["hour_end_utc"] == _cut(5)))].reset_index(drop=True)
    with pytest.raises(ValueError, match="consecutive hour"):
        F.weather_features(_flights([("ATL", "ORD", _cut(10))]), wh)


# --- wind direction ------------------------------------------------------------

def test_wind_direction_becomes_sin_and_cos():
    wh = _hourly()
    m = wh["airport"] == "ATL"
    for h, deg in [(1, 90.0), (2, 360.0), (3, np.nan), (4, 180.0)]:
        wh.loc[m & (wh["hour_end_utc"] == _cut(h)), "wind_dir_deg"] = deg
    got = F.weather_features(_flights([("ATL", "ORD", _cut(h)) for h in (1, 2, 3, 4)]), wh)
    assert got["origin_wind_dir_sin"].iloc[0] == pytest.approx(1.0)
    assert got["origin_wind_dir_cos"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert got["origin_wind_dir_sin"].iloc[1] == pytest.approx(0.0, abs=1e-12)  # 360 = north = 0 degrees
    assert got["origin_wind_dir_cos"].iloc[1] == pytest.approx(1.0)
    assert pd.isna(got["origin_wind_dir_sin"].iloc[2]) and pd.isna(got["origin_wind_dir_cos"].iloc[2])
    assert got["origin_wind_dir_cos"].iloc[3] == pytest.approx(-1.0)


# --- interface (D-019 item 7) ----------------------------------------------------

def test_keeps_index_and_row_order_and_reads_only_three_columns():
    wh = _hourly()
    fl = _flights([("ORD", "ATL", _cut(30)), ("ATL", "MVY", _cut(3)), ("ATL", "ORD", _cut(12))],
                  index=pd.Index([907, 3, 55]))
    fl["arr_actual_utc"] = pd.NaT  # extra columns are ignored
    got = F.weather_features(fl, wh)
    assert list(got.index) == [907, 3, 55]
    alone = F.weather_features(fl.iloc[[2]], wh)
    pd.testing.assert_frame_equal(got.loc[[55]], alone)


def test_columns_and_dtypes_match_the_features_schema():
    got = F.weather_features(_flights([("ATL", "ORD", _cut(10))]), _hourly())
    expected = F.feature_columns("origin") + F.feature_columns("dest")
    assert list(got.columns) == expected
    for name in expected:
        assert str(got[name].dtype) == S.FEATURES.column(name).dtype, name


# --- holidays ------------------------------------------------------------------

def _hol(*dates, index=None):
    s = pd.Series(pd.to_datetime(list(dates)), index=index)
    return F.holiday_features(s)


def test_days_to_holiday_is_signed():
    got = _hol("2024-07-03", "2024-07-04", "2024-07-05")["days_to_holiday"].tolist()
    assert got == [1, 0, -1]


def test_tie_goes_to_the_holiday_ahead():
    # New Year's Day 2024-01-01 and MLK Day 2024-01-15 are 14 days apart.
    assert _hol("2024-01-08")["days_to_holiday"].tolist() == [7]


def test_observed_days_are_not_holidays():
    # July 4 2026 is a Saturday; Friday July 3 is only the observed day.
    assert _hol("2026-07-03")["days_to_holiday"].tolist() == [1]


def test_late_august_2026_looks_ahead_to_labor_day():
    assert _hol("2026-08-31")["days_to_holiday"].tolist() == [7]  # Labor Day 2026-09-07


def test_holiday_window_edges():
    dates = ["2024-11-25", "2024-11-26", "2024-12-02", "2024-12-03",   # Thanksgiving 2024-11-28
             "2024-12-19", "2024-12-20", "2025-01-03", "2025-01-04"]
    assert _hol(*dates)["holiday_window"].tolist() == [False, True, True, False, False, True, True, False]


def test_holiday_features_keep_index_order_and_dtypes():
    got = _hol("2025-12-25", "2024-02-01", "2025-12-25", index=pd.Index([9, 2, 5]))
    assert list(got.index) == [9, 2, 5]
    assert got["days_to_holiday"].tolist() == [0, got["days_to_holiday"].iloc[1], 0]
    assert str(got["days_to_holiday"].dtype) == "Int16"
    assert str(got["holiday_window"].dtype) == "boolean"


def test_dates_outside_the_calendar_fail():
    with pytest.raises(ValueError, match="outside the holiday calendar"):
        _hol("2030-01-01")
