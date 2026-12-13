"""Clean raw LCDv2 weather into one row per airport-hour (D-015, revisions 2 to 4).

Input:  data/weather/<AIRPORT>_<YEAR>.parquet  (frozen copy, checked against the manifest)
Output: data/clean/weather_hourly.parquet       (schema WEATHER_HOURLY)
Log:    logs/weather_clean_<YYYYmmdd-HHMM>.log

Run from the repo root:  python -m src.weather.clean

Leakage guard (CLAUDE.md rule 5): the row for ``hour_end_utc`` is built only from
reports with ``obs_time_utc <= hour_end_utc``.
"""
import hashlib
import logging
import os
import re
import sys
from datetime import datetime
from functools import lru_cache
from typing import Dict, List, Tuple

import airportsdata
import numpy as np
import pandas as pd

from src import schemas as S
from src.weather import manifest

WEATHER_DIR = manifest.WEATHER_DIR
OUT_PATH = S.WEATHER_HOURLY.path
LOG_DIR = "logs"

# D-015 rule 3: hourly grid, inclusive on both ends.
START_UTC = pd.Timestamp("2024-01-01 00:00", tz="UTC")
END_UTC = pd.Timestamp("2026-09-01 08:00", tz="UTC")
LOOKBACK = pd.Timedelta(hours=3)          # values: (hour_end - 3h, hour_end]
PRECIP_WINDOW = pd.Timedelta(hours=1)     # precipitation: (hour_end - 1h, hour_end]
FILLED_AFTER = pd.Timedelta(hours=1)      # wx_filled: latest report more than 1h old

# D-015 rule 1.
REPORT_TYPES = ("FM-15", "FM-16")
ROUTINE_TYPE = "FM-15"
ROUTINE_YEARS = ("2024", "2025")          # rule 4: routine minute is learned from 2024-25

# D-015 rule 4.
TRACE_MM = 0.1
PRECIP_CODES = frozenset({"RA", "SN", "DZ", "PL", "GS", "GR", "SG", "UP"})
# D-015 rule 5.
VIS_MAX_KM = 16.1
# D-015 rule 6.
RAIN_CODES = frozenset({"RA", "DZ", "SH"})
SNOW_CODES = frozenset({"SN", "SG", "PL", "GS"})
FOG_CODES = frozenset({"FG", "BR", "HZ"})
FLAG_COLUMNS = ["wx_rain", "wx_snow", "wx_thunder", "wx_fog", "wx_freezing"]

# Schema column <- raw LCDv2 column (values cleaned per rule 5).
NUMERIC_SOURCES = {
    "temp_c": "HourlyDryBulbTemperature",
    "dew_point_c": "HourlyDewPointTemperature",
    "rel_humidity_pct": "HourlyRelativeHumidity",
    "wind_speed_ms": "HourlyWindSpeed",
    "wind_gust_ms": "HourlyWindGustSpeed",
    "wind_dir_deg": "HourlyWindDirection",
    "visibility_km": "HourlyVisibility",
    "altimeter_hpa": "HourlyAltimeterSetting",
}
RAW_COLUMNS = ["DATE", "REPORT_TYPE", "HourlyPrecipitation", "HourlyPresentWeatherType"] + list(NUMERIC_SOURCES.values())
# Revision 4: wind speed, gust and direction come together from the latest report with a
# wind speed (gust NaN = no gust; direction NaN = calm or variable, rule 5).
WIND_GROUP = ["wind_speed_ms", "wind_gust_ms", "wind_dir_deg"]
# Every other variable except precipitation: latest non-null value in the 3h lookback (rule 3).
FILLED_COLUMNS = [c for c in NUMERIC_SOURCES if c not in WIND_GROUP] + FLAG_COLUMNS + ["wx_intensity"]

log = logging.getLogger("weather_clean")


# ---------------------------------------------------------------------------
# Time (rule 2)
# ---------------------------------------------------------------------------

def standard_offset(airport: str) -> pd.Timedelta:
    """The station's fixed standard-time UTC offset: its IANA zone's January offset.

    TODO: take the zone from src.utils.airports.airport_tz once D-016's module is on main.
    """
    tz = _airports()[airport]["tz"]
    return pd.Timedelta(pd.Timestamp("2024-01-15 12:00", tz=tz).utcoffset())


@lru_cache(maxsize=1)
def _airports() -> dict:
    return airportsdata.load("IATA")


def lst_to_utc(dates: pd.Series, offset: pd.Timedelta) -> pd.Series:
    """LCDv2 DATE (local standard time, no DST) -> tz-aware UTC."""
    return (pd.to_datetime(dates) - offset).dt.tz_localize("UTC")


# ---------------------------------------------------------------------------
# Values (rules 4 and 5)
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
_MISSING = {"", "*", "M"}


def parse_numeric(raw: pd.Series, strip_variable: bool = False) -> Tuple[pd.Series, Dict[str, int]]:
    """Parse an LCDv2 value column. Strips the ``s`` (suspect) suffix and, for visibility,
    the ``V`` (variable) suffix. ``*``, ``M`` and blanks become NaN. Returns values and counts."""
    s = raw.astype("string").str.strip()
    counts = {"suspect": int(s.str.endswith("s").sum())}
    s = s.str.replace(r"s$", "", regex=True)
    if strip_variable:
        counts["variable"] = int(s.str.endswith("V").sum())
        s = s.str.replace(r"V$", "", regex=True)
    counts["star"] = int((s == "*").sum())
    present = s.notna() & ~s.isin(list(_MISSING))
    numeric = s.where(present).str.fullmatch(_NUMBER.pattern).fillna(False).astype(bool)
    counts["unparsed"] = int((present & ~numeric).sum())
    return pd.to_numeric(s.where(numeric), errors="coerce").astype("float64"), counts


def parse_wind_direction(raw: pd.Series, speed: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    """Rule 5: VRB -> NaN, and NaN when calm (speed 0)."""
    s = raw.astype("string").str.strip()
    vrb = s.eq("VRB").fillna(False).astype(bool)
    values, counts = parse_numeric(s.mask(vrb))
    calm = speed.eq(0) & values.notna()
    counts.update(vrb=int(vrb.sum()), calm=int(calm.sum()))
    return values.mask(calm), counts


def parse_precip(raw: pd.Series, has_precip_weather: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    """Rule 4: ``T`` -> 0.1 mm; blank -> 0.0 unless the report shows precipitation, then NaN."""
    s = raw.astype("string").str.strip()
    s = s.str.replace(r"s$", "", regex=True)
    trace = s.eq("T").fillna(False).astype(bool)
    blank = s.fillna("").eq("").astype(bool)
    has_precip_weather = has_precip_weather.astype(bool)
    values, counts = parse_numeric(s.mask(trace))
    values = values.mask(trace, TRACE_MM)
    blank_zero = blank & ~has_precip_weather
    values = values.mask(blank_zero, 0.0)
    counts.update(trace=int(trace.sum()), blank_to_zero=int(blank_zero.sum()),
                  blank_to_nan=int((blank & has_precip_weather).sum()))
    return values, counts


# ---------------------------------------------------------------------------
# Present weather (rule 6, revision 3)
# ---------------------------------------------------------------------------

_GROUP = re.compile(r"([+-]?)([A-Z]+)")
_INTENSITY = {"-": 1, "": 2, "+": 3}


def _codes(letters: str) -> Tuple[bool, List[str]]:
    """'VCTS' -> (True, ['TS']); '+TSRA' letters 'TSRA' -> (False, ['TS', 'RA']); 'HAIL' -> GR."""
    vicinity = letters.startswith("VC")
    if vicinity:
        letters = letters[2:]
    if letters == "HAIL":
        return vicinity, ["GR"]
    return vicinity, [letters[i:i + 2] for i in range(0, len(letters), 2)]


@lru_cache(maxsize=None)
def parse_present_weather(value: str) -> Tuple[bool, bool, bool, bool, bool, int, bool]:
    """One HourlyPresentWeatherType string -> (rain, snow, thunder, fog, freezing, intensity, has_precip).

    Flags are the union over all three ``|`` parts. Intensity comes from part 1 only (6a);
    precipitation only in parts 2-3 scores 2. Vicinity codes count only for thunder (6c).
    """
    codes, intensity, precip_anywhere = set(), 0, False
    for i, part in enumerate(value.split("|")):
        pending = None  # a mark on a non-precipitation code waits for the next precip code (6b)
        for token in part.split():
            token = token.split(":")[0]
            if token in ("s", "*") or token.isdigit() or not token:
                continue
            for mark, letters in _GROUP.findall(token):
                vicinity, group = _codes(letters)
                if vicinity:
                    if "TS" in group:
                        codes.add("TS")
                    continue
                codes.update(group)
                is_precip = bool(PRECIP_CODES.intersection(group))
                precip_anywhere |= is_precip
                if i != 0:
                    continue
                if is_precip:
                    use = mark if mark else (pending or "")
                    intensity = max(intensity, _INTENSITY[use])
                    pending = None
                elif mark:
                    pending = mark
    if precip_anywhere and intensity == 0:
        intensity = 2
    return (bool(codes & RAIN_CODES), bool(codes & SNOW_CODES), "TS" in codes,
            bool(codes & FOG_CODES), "FZ" in codes, intensity, precip_anywhere)


def present_weather_frame(raw: pd.Series) -> pd.DataFrame:
    """Rule 6 for a whole column. Blank means no weather: flags False, intensity 0."""
    s = raw.astype("string").fillna("").str.strip()
    parsed = pd.DataFrame([parse_present_weather(v) for v in s.tolist()], index=raw.index,
                          columns=FLAG_COLUMNS + ["wx_intensity", "has_precip"])
    return parsed


# ---------------------------------------------------------------------------
# Reports for one airport (rules 1, 2, 4, 5, 6)
# ---------------------------------------------------------------------------

def routine_minute(reports: pd.DataFrame) -> int:
    """Rule 4: the station's most common FM-15 minute in 2024-25 (ties -> smallest)."""
    r = reports[reports["REPORT_TYPE"].eq(ROUTINE_TYPE).astype(bool)
                & reports["DATE"].astype(str).str[:4].isin(ROUTINE_YEARS)]
    counts = r["DATE"].astype(str).str[14:16].astype(int).value_counts()
    if counts.empty:
        raise ValueError("no FM-15 reports in 2024-25: cannot find the routine minute (D-015 rule 4)")
    return int(counts[counts == counts.max()].index.min())


def prepare_reports(raw: pd.DataFrame, offset: pd.Timedelta, stats: Dict[str, int]) -> pd.DataFrame:
    """Raw rows (file order) -> one cleaned METAR report per UTC timestamp."""
    df = raw.loc[manifest.in_window(raw["DATE"]), RAW_COLUMNS].copy()
    stats["raw_in_window"] = len(df)
    df["REPORT_TYPE"] = df["REPORT_TYPE"].astype("string").str.strip()
    keep = df["REPORT_TYPE"].isin(REPORT_TYPES)
    for rt, n in df.loc[~keep, "REPORT_TYPE"].value_counts().sort_index().items():
        stats[f"dropped_type_{rt}"] = int(n)
    df = df[keep]
    stats["metar"] = len(df)

    df["obs_time_utc"] = lst_to_utc(df["DATE"], offset)
    dup = df.duplicated("obs_time_utc", keep="last")
    stats["duplicate_timestamps_dropped"] = int(dup.sum())
    df = df[~dup].sort_values("obs_time_utc", kind="mergesort").reset_index(drop=True)
    stats["reports"] = len(df)

    out = pd.DataFrame({"obs_time_utc": df["obs_time_utc"]})
    for col, src in NUMERIC_SOURCES.items():
        if col == "wind_dir_deg":
            continue
        values, counts = parse_numeric(df[src], strip_variable=(col == "visibility_km"))
        out[col] = values
        for k, v in counts.items():
            stats[f"{col}_{k}"] = v
    out["wind_dir_deg"], counts = parse_wind_direction(df["HourlyWindDirection"], out["wind_speed_ms"])
    for k, v in counts.items():
        stats[f"wind_dir_deg_{k}"] = v
    over = out["visibility_km"] > VIS_MAX_KM
    stats["visibility_km_over_cap"] = int(over.sum())
    out["visibility_km"] = out["visibility_km"].mask(over)

    pw = present_weather_frame(df["HourlyPresentWeatherType"])
    for c in FLAG_COLUMNS:
        out[c] = pw[c]
    out["wx_intensity"] = pw["wx_intensity"].astype("float64")

    out["precip_mm"], counts = parse_precip(df["HourlyPrecipitation"], pw["has_precip"])
    for k, v in counts.items():
        stats[f"precip_{k}"] = v
    minute = routine_minute(df)
    stats["routine_minute"] = minute
    out["is_routine"] = (df["REPORT_TYPE"].eq(ROUTINE_TYPE).astype(bool)
                         & out["obs_time_utc"].dt.minute.eq(minute))
    return out


# ---------------------------------------------------------------------------
# Hourly resampling (rules 3 and 4)
# ---------------------------------------------------------------------------

def _latest_group(grid: pd.DataFrame, obs: pd.DataFrame, key: str, values: List[str],
                  window: pd.Timedelta) -> pd.DataFrame:
    """``values`` from the latest report with non-null ``key`` and
    hour_end - window < obs_time <= hour_end (NaNs in that report are kept), else NaN."""
    o = obs.loc[obs[key].notna(), ["obs_time_utc"] + values]
    m = pd.merge_asof(grid[["hour_end_utc"]], o, left_on="hour_end_utc", right_on="obs_time_utc",
                      direction="backward", allow_exact_matches=True)
    stale = (m["hour_end_utc"] - m["obs_time_utc"]) >= window
    return m[values].mask(stale, axis=0).set_axis(grid.index)


def _latest(grid: pd.DataFrame, obs: pd.DataFrame, value: str, window: pd.Timedelta) -> pd.Series:
    """Latest non-null ``value`` with hour_end - window < obs_time <= hour_end, else NaN."""
    return _latest_group(grid, obs, value, [value], window)[value]


def resample_hourly(reports: pd.DataFrame, airport: str,
                    start: pd.Timestamp = START_UTC, end: pd.Timestamp = END_UTC) -> pd.DataFrame:
    """One row per hour_end_utc in [start, end], built only from reports at or before hour_end."""
    grid = pd.DataFrame({"hour_end_utc": pd.date_range(start, end, freq="h")})
    out = pd.DataFrame({"airport": pd.Series(airport, index=grid.index, dtype="string"),
                        "hour_end_utc": grid["hour_end_utc"]})

    # obs_time_utc = the latest report of any kind in the lookback.
    latest = _latest(grid, reports.assign(_t=reports["obs_time_utc"]), "_t", LOOKBACK)
    out["obs_time_utc"] = pd.to_datetime(latest, utc=True)
    missing = out["obs_time_utc"].isna()

    for col in FILLED_COLUMNS:
        out[col] = _latest(grid, reports, col, LOOKBACK)
    wind = _latest_group(grid, reports, "wind_speed_ms", WIND_GROUP, LOOKBACK)
    for col in WIND_GROUP:
        out[col] = wind[col]
    routine = reports[reports["is_routine"]]
    out["precip_mm"] = _latest(grid, routine, "precip_mm", PRECIP_WINDOW)

    out["wx_filled"] = ~missing & ((out["hour_end_utc"] - out["obs_time_utc"]) > FILLED_AFTER)
    out["wx_missing"] = missing
    return _to_schema(out)


def _to_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in S.WEATHER_HOURLY.columns:
        s = df[c.name]
        if c.dtype == "boolean":
            s = s.astype("float64").astype("boolean") if s.dtype != bool else s.astype("boolean")
        elif c.dtype == "Int8":
            s = s.round().astype("Int8")
        else:
            s = s.astype(c.dtype)
        out[c.name] = s
    return out


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def load_airport(airport: str, weather_dir: str = WEATHER_DIR) -> pd.DataFrame:
    files = sorted(f for f in os.listdir(weather_dir) if f.startswith(f"{airport}_") and f.endswith(".parquet"))
    return pd.concat((pd.read_parquet(os.path.join(weather_dir, f)) for f in files), ignore_index=True)


def airports_in(weather_dir: str = WEATHER_DIR) -> List[str]:
    return sorted({f.split("_")[0] for f in os.listdir(weather_dir) if f.endswith(".parquet")})


def build(weather_dir: str = WEATHER_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (weather_hourly, per-airport stats)."""
    frames, rows = [], []
    for ap in airports_in(weather_dir):
        stats: Dict[str, int] = {"airport": ap}
        offset = standard_offset(ap)
        stats["utc_offset_h"] = int(offset / pd.Timedelta(hours=1))
        reports = prepare_reports(load_airport(ap, weather_dir), offset, stats)
        hourly = resample_hourly(reports, ap)
        stats["hours"] = len(hourly)
        stats["hours_filled"] = int(hourly["wx_filled"].sum())
        stats["hours_missing"] = int(hourly["wx_missing"].sum())
        stats["hours_precip_nan"] = int(hourly["precip_mm"].isna().sum())
        # Revision 4 diagnostics: hours where the latest wind report has no gust (or is calm or
        # variable) although an older report in the lookback had one, so rule 3 alone would fill it.
        grid = hourly[["hour_end_utc"]]
        for col, key in (("wind_gust_ms", "wind_gust_from_older_blocked"),
                         ("wind_dir_deg", "wind_dir_from_older_blocked")):
            older = _latest(grid, reports, col, LOOKBACK)
            stats[key] = int((older.notna() & hourly[col].isna()).sum())
        frames.append(hourly)
        rows.append(stats)
        log.info("%s: %s raw in window, %s reports, %s hours (%s filled, %s missing), routine minute :%02d",
                 ap, stats["raw_in_window"], stats["reports"], stats["hours"], stats["hours_filled"],
                 stats["hours_missing"], stats["routine_minute"])
    out = pd.concat(frames, ignore_index=True).sort_values(list(S.WEATHER_HOURLY.sort_by), kind="mergesort",
                                                           ignore_index=True)
    stats = pd.DataFrame(rows).fillna(0)
    return out, stats


def content_hash(df: pd.DataFrame) -> str:
    """SHA-256 over every value, row by row (not the parquet bytes, which can vary with library versions)."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def _setup_logging() -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"weather_clean_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return path


def main() -> int:
    log_path = _setup_logging()
    problems = manifest.check_manifest()
    if problems:
        log.error("weather files do not match %s:\n  %s", manifest.MANIFEST_PATH, "\n  ".join(problems))
        return 1
    log.info("manifest: match")

    hourly, stats = build()
    S.validate(hourly, S.WEATHER_HOURLY)

    expected_k = int(pd.read_csv(manifest.MANIFEST_PATH)["in_window_rows"].sum())
    k = int(stats["raw_in_window"].sum())
    totals = stats.drop(columns=["airport", "routine_minute", "utc_offset_h"]).sum()
    log.info("per-airport stats:\n%s", stats.to_string(index=False))
    log.info("totals:\n%s", totals.to_string())
    log.info("K reconciliation: %s raw in window (manifest %s) -> %s METAR -> %s reports after %s duplicates",
             k, expected_k, int(totals["metar"]), int(totals["reports"]),
             int(totals["duplicate_timestamps_dropped"]))
    if k != expected_k:
        log.error("K mismatch: %s != %s", k, expected_k)
        return 1
    coverage = (1 - stats["hours_missing"] / stats["hours"]).mul(100).round(2)
    log.info("coverage (%% of hours not missing): min %.2f (%s), median %.2f",
             coverage.min(), stats.loc[coverage.idxmin(), "airport"], coverage.median())
    log.info("wind group (revision 4): %s gust and %s direction hours not filled from older reports",
             int(totals["wind_gust_from_older_blocked"]), int(totals["wind_dir_from_older_blocked"]))
    log.info("content hash (compare across machines): %s", content_hash(hourly))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    hourly.to_parquet(OUT_PATH, index=False)
    log.info("wrote %s: %s rows (%s airports x %s hours); log %s", OUT_PATH, len(hourly),
             hourly["airport"].nunique(), int(stats["hours"].iloc[0]), log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
