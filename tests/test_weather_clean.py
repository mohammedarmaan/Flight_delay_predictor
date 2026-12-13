"""Tests for src/weather/clean.py (D-015 revisions 2 to 4)."""
import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.weather import clean as C

OFFSET = pd.Timedelta(hours=-5)  # ATL standard time


def _raw(rows):
    """Raw LCDv2-like frame. Each row: dict with 'utc' (UTC string) plus any raw columns."""
    out = []
    for r in rows:
        r = dict(r)
        utc = pd.Timestamp(r.pop("utc"))
        row = {c: None for c in C.RAW_COLUMNS}
        row.update(DATE=(utc + OFFSET).strftime("%Y-%m-%dT%H:%M:%S"), REPORT_TYPE="FM-15",
                   HourlyDryBulbTemperature=10.0, HourlyWindSpeed=3.0, HourlyWindDirection="180",
                   HourlyVisibility="16.093", HourlyPrecipitation="0.00")
        row.update(r)
        out.append(row)
    return pd.DataFrame(out)


def _hourly(rows, start, end):
    reports = C.prepare_reports(_raw(rows), OFFSET, {})
    return C.resample_hourly(reports, "ATL", pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))


def _at(hourly, hour_end):
    return hourly.set_index("hour_end_utc").loc[pd.Timestamp(hour_end, tz="UTC")]


# --- time (rule 2) -----------------------------------------------------------

@pytest.mark.parametrize("airport,hours", [("ATL", -5), ("ORD", -6), ("DEN", -7), ("PHX", -7), ("LAX", -8)])
def test_standard_offset_is_january_offset(airport, hours):
    assert C.standard_offset(airport) == pd.Timedelta(hours=hours)


def test_lst_to_utc_ignores_dst():
    """LST has no DST: a July 12:54 LST report at ATL is 17:54 UTC, not 16:54."""
    utc = C.lst_to_utc(pd.Series(["2024-07-04T12:54:00", "2024-01-04T12:54:00"]), OFFSET)
    assert utc.tolist() == [pd.Timestamp("2024-07-04 17:54", tz="UTC"), pd.Timestamp("2024-01-04 17:54", tz="UTC")]


def test_duplicate_timestamps_keep_last_in_file_order():
    stats = {}
    raw = _raw([{"utc": "2024-03-01 10:54", "HourlyDryBulbTemperature": 1.0},
                {"utc": "2024-03-01 10:54", "HourlyDryBulbTemperature": 2.0}])
    reports = C.prepare_reports(raw, OFFSET, stats)
    assert reports["temp_c"].tolist() == [2.0]
    assert stats["duplicate_timestamps_dropped"] == 1


# --- reports and window (rules 1 and 7) --------------------------------------

def test_only_metar_reports_are_kept():
    stats = {}
    raw = _raw([{"utc": "2024-03-01 10:54"}, {"utc": "2024-03-01 11:00", "REPORT_TYPE": "FM-12"},
                {"utc": "2024-03-01 11:20", "REPORT_TYPE": "FM-16 "}, {"utc": "2024-03-02 05:00", "REPORT_TYPE": "SOD  "}])
    reports = C.prepare_reports(raw, OFFSET, stats)
    assert len(reports) == 2
    assert stats["dropped_type_FM-12"] == 1 and stats["dropped_type_SOD"] == 1


def test_rows_after_the_cap_are_dropped():
    stats = {}
    raw = _raw([{"utc": "2024-03-01 10:54"}, {"utc": "2026-09-01 10:54"}, {"utc": "2026-09-01 11:54"}])
    reports = C.prepare_reports(raw, OFFSET, stats)                         # LST 05:54 kept, 06:54 dropped
    assert stats["raw_in_window"] == 2
    assert reports["obs_time_utc"].max() == pd.Timestamp("2026-09-01 10:54", tz="UTC")


def test_routine_minute_needs_2024_25_reports():
    with pytest.raises(ValueError, match="routine minute"):
        C.prepare_reports(_raw([{"utc": "2026-05-01 10:54"}]), OFFSET, {})


# --- values (rules 4 and 5) --------------------------------------------------

def test_parse_numeric_suffixes_and_missing():
    values, counts = C.parse_numeric(pd.Series(["3.6", "4.6s", "*", "", None, "M", "abc", -5.0], dtype=object))
    assert values.tolist()[:2] == [3.6, 4.6] and values.iloc[7] == -5.0
    assert values.iloc[2:7].isna().all()
    assert counts == {"suspect": 1, "star": 1, "unparsed": 1}


def test_visibility_variable_suffix_and_cap():
    values, counts = C.parse_numeric(pd.Series(["4.023V", "9.999Vs", "16.093"]), strip_variable=True)
    assert values.tolist() == [4.023, 9.999, 16.093]
    assert counts["variable"] == 2 and counts["suspect"] == 1
    stats = {}
    reports = C.prepare_reports(_raw([{"utc": "2024-03-01 10:54", "HourlyVisibility": "51.0"}]), OFFSET, stats)
    assert reports["visibility_km"].isna().all() and stats["visibility_km_over_cap"] == 1


def test_wind_direction_vrb_and_calm():
    d, counts = C.parse_wind_direction(pd.Series(["VRB", "320", "320", None]), pd.Series([3.0, 0.0, 3.0, 2.0]))
    assert d.isna().tolist() == [True, True, False, True]
    assert counts["vrb"] == 1 and counts["calm"] == 1


def test_precip_trace_blank_and_suspect():
    has_wx = pd.Series([False, False, False, True, False])
    p, counts = C.parse_precip(pd.Series(["T", "0.25", None, None, "0.51s"]), has_wx)
    assert p.iloc[:3].tolist() == [0.1, 0.25, 0.0]
    assert np.isnan(p.iloc[3]) and p.iloc[4] == 0.51
    assert counts["trace"] == 1 and counts["blank_to_zero"] == 1 and counts["blank_to_nan"] == 1


# --- present weather (rule 6, revision 3) -----------------------------------

@pytest.mark.parametrize("value,expected", [
    # (rain, snow, thunder, fog, freezing, intensity, has_precip)
    ("", (False, False, False, False, False, 0, False)),
    ("-RA:02 |RA |RA", (True, False, False, False, False, 1, True)),          # 6a: part 1 sets intensity
    ("+TSRA:02 BR:1 |TS RA BR |RA", (True, False, True, True, False, 3, True)),
    ("-RA:02 +SN:03 |RA SN |", (True, True, False, False, False, 3, True)),  # highest wins
    ("|RA |", (True, False, False, False, False, 2, True)),                  # 6a: only parts 2-3 -> 2
    ("VCTS |12 |", (False, False, True, False, False, 0, False)),            # 6b: numbers ignored; 6c
    ("VCSH |VCSH |VCSH", (False, False, False, False, False, 0, False)),     # 6c: vicinity showers
    ("VCFG:2 ||FG s", (False, False, False, True, False, 0, False)),         # 6c + 6b: FG from part 3
    ("GS:08 |HAIL |PL", (False, True, False, False, False, 2, True)),        # 6b: HAIL -> GR
    ("TS+HAIL ||", (False, False, True, False, False, 3, True)),             # 6b: mark inside token
    ("-FZ DZ:01 BR:1 |FZDZ |", (True, False, False, True, True, 1, True)),   # 6b: mark carries forward
    ("HZ:7 BLDU:5 |FU 27 |HZ", (False, False, False, True, False, 0, False)),
    ("* |s |", (False, False, False, False, False, 0, False)),
])
def test_present_weather(value, expected):
    assert C.parse_present_weather(value) == expected


def test_blank_present_weather_means_no_weather():
    pw = C.present_weather_frame(pd.Series([None, "  "], dtype=object))
    assert not pw[C.FLAG_COLUMNS].any().any()
    assert pw["wx_intensity"].tolist() == [0, 0]


# --- routine minute (rule 4) -------------------------------------------------

def test_routine_minute_is_most_common_fm15_minute_in_2024_25():
    raw = _raw([{"utc": f"2024-03-01 {h:02d}:54"} for h in range(5)]
               + [{"utc": "2024-03-01 10:20"}, {"utc": "2024-03-01 11:20"}]
               + [{"utc": f"2026-05-01 {h:02d}:10"} for h in range(8)]       # 2026 is ignored
               + [{"utc": f"2024-03-02 {h:02d}:30", "REPORT_TYPE": "FM-16"} for h in range(8)])
    raw["REPORT_TYPE"] = raw["REPORT_TYPE"].astype("string")
    assert C.routine_minute(raw) == 54


# --- hourly resampling (rule 3) and precipitation (rule 4) -------------------

ROUTINE = [{"utc": f"2024-03-01 {h:02d}:54"} for h in range(0, 6)]  # sets the routine minute to :54


def test_one_row_per_hour_and_schema():
    h = _hourly(ROUTINE + [{"utc": "2024-03-01 10:54"}], "2024-03-01 00:00", "2024-03-01 23:00")
    assert len(h) == 24 and h["hour_end_utc"].is_unique
    S.validate(h, S.WEATHER_HOURLY)


def test_reports_after_hour_end_are_never_used():
    rows = ROUTINE + [{"utc": "2024-03-01 10:54", "HourlyDryBulbTemperature": 5.0},
                      {"utc": "2024-03-01 11:00", "HourlyDryBulbTemperature": 6.0, "REPORT_TYPE": "FM-16"},
                      {"utc": "2024-03-01 11:01", "HourlyDryBulbTemperature": 99.0, "REPORT_TYPE": "FM-16"}]
    h = _hourly(rows, "2024-03-01 10:00", "2024-03-01 12:00")
    assert _at(h, "2024-03-01 11:00")["temp_c"] == 6.0          # report exactly at hour_end is used
    assert _at(h, "2024-03-01 11:00")["obs_time_utc"] == pd.Timestamp("2024-03-01 11:00", tz="UTC")
    assert _at(h, "2024-03-01 12:00")["temp_c"] == 99.0


def test_wind_group_keeps_no_gust_and_calm_from_latest_report():
    """Revision 4: speed, gust and direction come from the same (latest) wind report."""
    rows = ROUTINE + [{"utc": "2024-03-01 09:54", "HourlyWindSpeed": 12.0, "HourlyWindGustSpeed": 18.0,
                       "HourlyWindDirection": "270"},
                      {"utc": "2024-03-01 10:54", "HourlyWindSpeed": 0.0, "HourlyWindGustSpeed": None,
                       "HourlyWindDirection": "000"}]
    row = _at(_hourly(rows, "2024-03-01 11:00", "2024-03-01 11:00"), "2024-03-01 11:00")
    assert row["wind_speed_ms"] == 0.0
    assert pd.isna(row["wind_gust_ms"])      # no gust now: not the 18.0 from an hour earlier
    assert pd.isna(row["wind_dir_deg"])      # calm now: not the 270 from an hour earlier


def test_wind_group_skips_reports_without_wind_and_respects_window():
    rows = ROUTINE + [{"utc": "2024-03-01 09:30", "REPORT_TYPE": "FM-16", "HourlyWindSpeed": 9.0,
                       "HourlyWindGustSpeed": 15.0, "HourlyWindDirection": "VRB"},
                      {"utc": "2024-03-01 10:54", "HourlyWindSpeed": None, "HourlyWindDirection": None}]
    h = _hourly(rows, "2024-03-01 11:00", "2024-03-01 13:00")
    row = _at(h, "2024-03-01 11:00")         # latest report has no wind: use the 09:30 wind group
    assert (row["wind_speed_ms"], row["wind_gust_ms"]) == (9.0, 15.0) and pd.isna(row["wind_dir_deg"])
    later = _at(h, "2024-03-01 13:00")       # 09:30 is now more than 3h old
    assert pd.isna(later["wind_speed_ms"]) and pd.isna(later["wind_gust_ms"]) and not later["wx_missing"]


def test_three_hour_window_is_strict_and_filled_flag():
    h = _hourly(ROUTINE + [{"utc": "2024-03-01 08:00", "REPORT_TYPE": "FM-16"}], "2024-03-01 08:00", "2024-03-01 11:00")
    assert not _at(h, "2024-03-01 09:00")["wx_filled"]           # exactly 1h old: not filled
    assert _at(h, "2024-03-01 10:00")["wx_filled"]               # 2h old: filled
    assert not _at(h, "2024-03-01 10:00")["wx_missing"]
    row = _at(h, "2024-03-01 11:00")                             # exactly 3h old: outside the window
    assert row["wx_missing"] and not row["wx_filled"]
    assert pd.isna(row["obs_time_utc"]) and pd.isna(row["temp_c"]) and pd.isna(row["wx_rain"])


def test_latest_non_null_value_per_variable():
    rows = ROUTINE + [{"utc": "2024-03-01 09:54", "HourlyAltimeterSetting": 1010.0},
                      {"utc": "2024-03-01 10:54", "HourlyAltimeterSetting": None, "HourlyDryBulbTemperature": 7.0}]
    row = _at(_hourly(rows, "2024-03-01 11:00", "2024-03-01 11:00"), "2024-03-01 11:00")
    assert row["altimeter_hpa"] == 1010.0 and row["temp_c"] == 7.0
    assert not row["wx_filled"]                                  # latest report is 6 min old


def test_precip_is_never_forward_filled():
    rows = ROUTINE + [{"utc": "2024-03-01 08:54", "HourlyPrecipitation": "2.0", "HourlyPresentWeatherType": "RA:02 |RA |RA"}]
    h = _hourly(rows, "2024-03-01 09:00", "2024-03-01 10:00")
    assert _at(h, "2024-03-01 09:00")["precip_mm"] == 2.0
    later = _at(h, "2024-03-01 10:00")
    assert pd.isna(later["precip_mm"]) and later["wx_filled"] and later["temp_c"] == 10.0


def test_precip_ignores_specials_and_off_minute_reports():
    rows = ROUTINE + [{"utc": "2024-03-01 09:20", "REPORT_TYPE": "FM-16", "HourlyPrecipitation": "1.0"},
                      {"utc": "2024-03-01 10:10", "REPORT_TYPE": "FM-15", "HourlyPrecipitation": "3.0"}]
    h = _hourly(rows, "2024-03-01 10:00", "2024-03-01 11:00")
    assert h["precip_mm"].isna().all()


# --- leakage guard (CLAUDE.md rule 5) ----------------------------------------

def _random_rows(seed, n=300):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2024-03-01 00:00")
    minutes = np.sort(rng.choice(np.arange(0, 48 * 60), size=n, replace=False))
    wx = ["", "-RA:02 |RA |RA", "+SN:03 |SN |SN", "BR:1 |BR |", "TS RA:02 |TS RA |RA"]
    rows = []
    for m in minutes:
        rows.append({"utc": str(t0 + pd.Timedelta(minutes=int(m))),
                     "REPORT_TYPE": "FM-15" if m % 60 == 54 else "FM-16",
                     "HourlyDryBulbTemperature": float(rng.normal(5, 5)),
                     "HourlyAltimeterSetting": None if rng.random() < 0.3 else float(rng.normal(1013, 5)),
                     "HourlyPrecipitation": str(round(float(rng.random()), 2)),
                     "HourlyPresentWeatherType": wx[rng.integers(len(wx))]})
    return rows + [{"utc": f"2024-02-28 {h:02d}:54"} for h in range(24)]  # routine minute :54


def test_leakage_matches_brute_force_from_past_reports_only():
    rows = _random_rows(0)
    reports = C.prepare_reports(_raw(rows), OFFSET, {})
    h = C.resample_hourly(reports, "ATL", pd.Timestamp("2024-03-01 00:00", tz="UTC"),
                          pd.Timestamp("2024-03-03 02:00", tz="UTC"))
    for row in h.itertuples(index=False):
        past = reports[(reports.obs_time_utc <= row.hour_end_utc)
                       & (reports.obs_time_utc > row.hour_end_utc - C.LOOKBACK)]
        if past.empty:
            assert row.wx_missing
            continue
        assert row.obs_time_utc == past.obs_time_utc.max()
        alt = past.altimeter_hpa.dropna()
        assert (pd.isna(row.altimeter_hpa) and alt.empty) or row.altimeter_hpa == alt.iloc[-1]
        assert row.temp_c == past.temp_c.iloc[-1]
        assert bool(row.wx_snow) == bool(past.wx_snow.iloc[-1])


def test_changing_future_reports_never_changes_past_hours():
    """Rule 5: perturb every report after T; rows with hour_end_utc < T must not change."""
    rows = _random_rows(1)
    cut = pd.Timestamp("2024-03-02 06:30")
    changed = [dict(r, HourlyDryBulbTemperature=-40.0, HourlyPrecipitation="9.9",
                    HourlyPresentWeatherType="+TSRA |TS RA |RA")
               if pd.Timestamp(r["utc"]) > cut else r for r in rows]
    start, end = "2024-03-01 00:00", "2024-03-03 02:00"
    a, b = _hourly(rows, start, end), _hourly(changed, start, end)
    past = a["hour_end_utc"] < pd.Timestamp(cut, tz="UTC")
    pd.testing.assert_frame_equal(a[past], b[past])
    assert not a[~past].equals(b[~past])


def test_content_hash_is_deterministic_and_value_sensitive():
    h = _hourly(ROUTINE + [{"utc": "2024-03-01 10:54"}], "2024-03-01 00:00", "2024-03-01 23:00")
    assert C.content_hash(h) == C.content_hash(h.copy())
    changed = h.copy()
    changed.loc[5, "temp_c"] = 11.0
    assert C.content_hash(changed) != C.content_hash(h)
