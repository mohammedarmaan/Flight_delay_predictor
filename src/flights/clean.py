"""Clean BTS on-time data into flights_all and flights_clean (Step 1).

Rules: D-003 (cutoff), D-004 (exclusions), D-011 (UTC), D-012 (flights_all keeps
cancelled/diverted), D-014 (schemas, key collision), D-016 (flights cleaning rules).

Run from the repo root:  python -m src.flights.clean
Reads   data/clean/ontime_*.parquet  (the trimmed BTS downloads)
Writes  data/clean/flights_all.parquet, data/clean/flights_clean.parquet
Logs    logs/flights_clean_<YYYYmmdd-HHMM>.log
"""
from __future__ import annotations

import glob
import logging
import os
import time
from typing import Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src import schemas as S
from src.utils.airports import TOP30, canonical_code, tz_map

log = logging.getLogger("flights_clean")

RAW_GLOB = "data/clean/ontime_*.parquet"
RAW_COLUMNS = [
    "FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance", "DistanceGroup",
    "DepTime", "ArrTime", "DepDelay", "ArrDelay", "ArrDel15", "Cancelled", "Diverted",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]
MAX_VALID_ELAPSED_MIN = 900  # D-016 rule 3: CRSElapsedTime <= 0 or > 900 min is treated as invalid
DAY = pd.Timedelta(days=1)
UTC_DTYPE = pd.api.types.pandas_dtype(S.UTC)


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def _hhmm_to_minutes(hhmm: pd.Series) -> pd.Series:
    """BTS hhmm (e.g. 645, 2400) -> minutes after local midnight. 2400 -> 1440 (D-011)."""
    v = hhmm.astype("int64")
    return (v // 100) * 60 + v % 100


def _localize(naive: pd.Series, tz: pd.Series,
              target: Optional[pd.Series] = None) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Local wall-clock times -> UTC, one IANA zone per row (D-011, D-016 rule 3).

    * A time that occurs twice (fall-back hour) takes the first occurrence, unless
      ``target`` is given and the second occurrence is closer to it.
    * A time that doesn't exist (spring-forward gap) moves forward to the first valid time.

    Returns (utc, ambiguous_mask, nonexistent_mask), all aligned to ``naive.index``.
    """
    out = pd.Series(pd.NaT, index=naive.index, dtype=UTC_DTYPE)
    amb = pd.Series(False, index=naive.index)
    gap = pd.Series(False, index=naive.index)
    for zone, idx in tz.groupby(tz, sort=True).groups.items():
        v = naive.loc[idx]
        u = v.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        bad = u.isna() & v.notna()
        if bad.any():
            sub = v[bad]
            first = sub.dt.tz_localize(zone, ambiguous=True, nonexistent="shift_forward")
            second = sub.dt.tz_localize(zone, ambiguous=False, nonexistent="shift_forward")
            is_amb = first != second
            chosen = first
            if target is not None:
                t = target.loc[sub.index]
                use_second = is_amb & t.notna() & ((second - t).abs() < (first - t).abs())
                chosen = first.where(~use_second, second)
            u = u.copy()
            u[bad] = chosen
            amb.loc[sub.index] = is_amb.to_numpy(dtype=bool)
            gap.loc[sub.index] = (~is_amb).to_numpy(dtype=bool)
        out.loc[idx] = u.dt.tz_convert("UTC")
    return out, amb, gap


def _to_local_naive(utc: pd.Series, tz: pd.Series) -> pd.Series:
    """UTC timestamps -> naive local wall-clock times, one IANA zone per row."""
    out = pd.Series(pd.NaT, index=utc.index, dtype="datetime64[ns]")
    for zone, idx in tz.groupby(tz, sort=True).groups.items():
        out.loc[idx] = utc.loc[idx].dt.tz_convert(zone).dt.tz_localize(None)
    return out


# ---------------------------------------------------------------------------
# flights_all
# ---------------------------------------------------------------------------

def build_flights_all(raw: pd.DataFrame, tz_of: Mapping[str, str]) -> pd.DataFrame:
    """Raw BTS rows -> validated ``flights_all`` (all airports, incl. cancelled and diverted)."""
    df = raw.reset_index(drop=True)
    n_raw = len(df)

    # D-017: a row with no flight number can't be keyed (flight_number is in the primary key).
    no_fn = df["Flight_Number_Reporting_Airline"].isna()
    for _, r in df[no_fn].iterrows():
        log.info("  dropped (no flight number, D-017): %s %s %s->%s CRSDep %s tail %s",
                 r["FlightDate"], r["Reporting_Airline"], r["Origin"], r["Dest"],
                 r["CRSDepTime"], r["Tail_Number"])
    df = df[~no_fn].reset_index(drop=True)

    # D-016 rule 2: one code per airport (DJT -> PBI).
    origin = df["Origin"].map(canonical_code)
    dest = df["Dest"].map(canonical_code)
    n_alias = int((origin != df["Origin"]).sum() + (dest != df["Dest"]).sum())

    missing = sorted((set(origin) | set(dest)) - set(tz_of))
    if missing:
        raise KeyError(f"no timezone for airports {missing}")
    origin_tz = origin.map(tz_of)
    dest_tz = dest.map(tz_of)

    flight_date = pd.to_datetime(df["FlightDate"])

    # D-016 rule 3: scheduled times. Days are added to the local calendar date, then converted.
    dep_naive = flight_date + pd.to_timedelta(_hhmm_to_minutes(df["CRSDepTime"]), unit="min")
    sched_dep, dep_amb, dep_gap = _localize(dep_naive, origin_tz)

    e = df["CRSElapsedTime"].astype("float64")
    valid_e = e.where((e > 0) & (e <= MAX_VALID_ELAPSED_MIN))
    target = sched_dep + pd.to_timedelta(valid_e, unit="min")

    arr_naive = flight_date + pd.to_timedelta(_hhmm_to_minutes(df["CRSArrTime"]), unit="min")
    sched_arr, arr_amb, arr_gap = _localize(arr_naive, dest_tz, target)

    roll = sched_arr <= sched_dep
    if roll.any():
        arr_naive = arr_naive.where(~roll, arr_naive + DAY)
        u, a, g = _localize(arr_naive[roll], dest_tz[roll], target[roll])
        sched_arr.loc[roll] = u
        arr_amb.loc[roll] = a.to_numpy(dtype=bool)
        arr_gap.loc[roll] = g.to_numpy(dtype=bool)

    # Date line: move one local day earlier only if that is still after departure and
    # closer to departure + a valid CRSElapsedTime. Only rows ~24h too late can qualify.
    cand = valid_e.notna() & ((sched_arr - target) > pd.Timedelta(hours=11))
    n_dateline = 0
    if cand.any():
        back_naive = arr_naive[cand] - DAY
        back, b_amb, b_gap = _localize(back_naive, dest_tz[cand], target[cand])
        better = (back > sched_dep[cand]) & ((back - target[cand]).abs() < (sched_arr[cand] - target[cand]).abs())
        idx = better[better].index
        n_dateline = len(idx)
        sched_arr.loc[idx] = back[idx]
        arr_amb.loc[idx] = b_amb[idx].to_numpy(dtype=bool)
        arr_gap.loc[idx] = b_gap[idx].to_numpy(dtype=bool)

    not_after = int((sched_arr <= sched_dep).sum())
    if not_after:
        raise ValueError(f"{not_after} rows have sched_arr_utc <= sched_dep_utc")

    dur = (sched_arr - sched_dep).dt.total_seconds() / 60
    n_dur_mismatch = int(((dur - valid_e).abs() > 60).sum())
    n_bad_elapsed = int((e.notna() & valid_e.isna()).sum())

    # D-016 rule 4: actual times = scheduled + delay (the delay places them on the right day).
    dep_actual = sched_dep + pd.to_timedelta(df["DepDelay"], unit="min")
    arr_actual = sched_arr + pd.to_timedelta(df["ArrDelay"], unit="min")
    has_dep = df["DepTime"].notna() & df["DepDelay"].notna()
    dep_off = ((_hhmm_to_minutes(df.loc[has_dep, "DepTime"]) - _hhmm_to_minutes(df.loc[has_dep, "CRSDepTime"])
                - df.loc[has_dep, "DepDelay"]) % 1440 != 0)
    has_arr = df["ArrTime"].notna() & df["ArrDelay"].notna()
    arr_off = ((_hhmm_to_minutes(df.loc[has_arr, "ArrTime"]) - _hhmm_to_minutes(df.loc[has_arr, "CRSArrTime"])
                - df.loc[has_arr, "ArrDelay"]) % 1440 != 0)

    tail = df["Tail_Number"].astype("string").str.strip()
    tail = tail.where(tail != "", pd.NA)

    out = pd.DataFrame({
        "flight_date": flight_date,
        "carrier": df["Reporting_Airline"].astype("string"),
        "flight_number": df["Flight_Number_Reporting_Airline"].astype("Int32"),
        "origin": origin.astype("string"),
        "sched_dep_utc": sched_dep,
        "tail_number": tail,
        "dest": dest.astype("string"),
        "origin_tz": origin_tz.astype("string"),
        "dest_tz": dest_tz.astype("string"),
        "sched_arr_utc": sched_arr,
        "cutoff_ts": sched_dep - pd.Timedelta(hours=2),  # D-003
        "crs_elapsed_min": valid_e,
        "distance_mi": df["Distance"].astype("float64"),
        "distance_group": df["DistanceGroup"].astype("Int8"),
        "dep_actual_utc": dep_actual,
        "arr_actual_utc": arr_actual,
        "dep_delay_min": df["DepDelay"].astype("float64"),
        "arr_delay_min": df["ArrDelay"].astype("float64"),
        "carrier_delay_min": df["CarrierDelay"].astype("float64"),
        "weather_delay_min": df["WeatherDelay"].astype("float64"),
        "nas_delay_min": df["NASDelay"].astype("float64"),
        "security_delay_min": df["SecurityDelay"].astype("float64"),
        "late_aircraft_delay_min": df["LateAircraftDelay"].astype("float64"),
        "cancelled": df["Cancelled"].astype("float64").eq(1).astype("boolean"),
        "diverted": df["Diverted"].astype("float64").eq(1).astype("boolean"),
        "arr_del15": df["ArrDel15"].astype("float64").round().astype("Int8"),
    })

    # D-014 / D-016 rule 5: exact-key duplicates, keep the first after sorting by key then dest.
    key = list(S.FLIGHT_KEY)
    out = out.sort_values(key + ["dest"], kind="mergesort")
    dup = out.duplicated(subset=key, keep="first")
    out = out[~dup]

    # D-021 check 1: converting the UTC times back to local time gives the raw schedule.
    # Departure: the raw local date and CRSDepTime (2400 = 00:00 next day). Arrival: the
    # raw CRSArrTime clock time (its date is not in the raw data). Counted on kept rows.
    kept = out.index
    dep_local = _to_local_naive(sched_dep[kept], origin_tz[kept])
    arr_local = _to_local_naive(sched_arr[kept], dest_tz[kept])
    rt_dep_bad = dep_local != dep_naive[kept]
    arr_clock = (arr_local - arr_local.dt.normalize()).dt.total_seconds() // 60
    rt_arr_bad = arr_clock != _hhmm_to_minutes(df.loc[kept, "CRSArrTime"]) % 1440

    out = out.sort_values(list(S.FLIGHTS_ALL.sort_by), kind="mergesort").reset_index(drop=True)
    out = out[S.FLIGHTS_ALL.names]

    log.info("flights_all: %d raw rows -> %d rows", n_raw, len(out))
    log.info("  rows with no flight number dropped (D-017): %d", int(no_fn.sum()))
    log.info("  airport codes remapped (DJT -> PBI): %d", n_alias)
    log.info("  scheduled arrivals moved to the next local day: %d", int(roll.sum()))
    log.info("  scheduled arrivals moved one day earlier (date line): %d", n_dateline)
    log.info("  fall-back (ambiguous) local times: %d departures, %d arrivals", int(dep_amb.sum()), int(arr_amb.sum()))
    log.info("  spring-forward (nonexistent) local times: %d departures, %d arrivals", int(dep_gap.sum()), int(arr_gap.sum()))
    log.info("  CRSElapsedTime <= 0 or > %d min, set to NaN: %d", MAX_VALID_ELAPSED_MIN, n_bad_elapsed)
    log.info("  scheduled duration differs from CRSElapsedTime by > 60 min: %d", n_dur_mismatch)
    log.info("  DepTime inconsistent with CRSDepTime + DepDelay: %d", int(dep_off.sum()))
    log.info("  ArrTime inconsistent with CRSArrTime + ArrDelay: %d", int(arr_off.sum()))
    log.info("  exact-key duplicates dropped: %d", int(dup.sum()))
    log.info("  D-021 check 1, local round trip: %d rows, departures differ %d, arrivals differ %d",
             len(out), int(rt_dep_bad.sum()), int(rt_arr_bad.sum()))
    return S.validate(out, S.FLIGHTS_ALL)


# ---------------------------------------------------------------------------
# flights_clean
# ---------------------------------------------------------------------------

def build_flights_clean(flights_all: pd.DataFrame, top30: Iterable[str] = TOP30) -> pd.DataFrame:
    """``flights_all`` -> validated ``flights_clean`` (D-004, D-016 rule 5)."""
    fa = flights_all
    top = fa["origin"].isin(list(top30))
    n_top = int(top.sum())
    fa = fa[top]
    gone = fa["cancelled"] | fa["diverted"]
    n_cancel = int(fa["cancelled"].sum())
    n_divert = int(fa["diverted"].sum())
    fa = fa[~gone]
    null_target = fa["arr_del15"].isna()
    fa = fa[~null_target]

    out = fa[S.FLIGHTS_CLEAN.names].reset_index(drop=True)
    log.info("flights_clean: %d top-30 flights -> %d rows", n_top, len(out))
    log.info("  cancelled dropped: %d, diverted dropped: %d (rows that are both count once: %d)",
             n_cancel, n_divert, int(gone.sum()))
    log.info("  null ArrDel15 dropped: %d", int(null_target.sum()))

    # D-021 check 2: scheduled block time (UTC arrival - UTC departure) vs BTS CRSElapsedTime.
    has_e = out["crs_elapsed_min"].notna()
    block = (out.loc[has_e, "sched_arr_utc"] - out.loc[has_e, "sched_dep_utc"]).dt.total_seconds() / 60
    diff = block - out.loc[has_e, "crs_elapsed_min"]
    log.info("  D-021 check 2, block time vs CRSElapsedTime: %d rows compared, equal %d, differ %d "
             "(exactly +-60 min: %d)", int(has_e.sum()), int((diff == 0).sum()), int((diff != 0).sum()),
             int((diff.abs() == 60).sum()))
    return S.validate(out, S.FLIGHTS_CLEAN)


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

def _setup_logging() -> str:
    os.makedirs("logs", exist_ok=True)
    path = f"logs/flights_clean_{time.strftime('%Y%m%d-%H%M')}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(path), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)
    return path


def main() -> None:
    log_path = _setup_logging()
    files = sorted(glob.glob(RAW_GLOB))
    log.info("reading %d files: %s ... %s", len(files), files[0], files[-1])
    raw = pd.concat([pd.read_parquet(f, columns=RAW_COLUMNS) for f in files], ignore_index=True)

    codes = set(raw["Origin"].map(canonical_code)) | set(raw["Dest"].map(canonical_code))
    fa = build_flights_all(raw, tz_map(codes))
    del raw
    fa.to_parquet(S.FLIGHTS_ALL.path, index=False)
    log.info("wrote %s (%d rows)", S.FLIGHTS_ALL.path, len(fa))

    fc = build_flights_clean(fa, TOP30)
    fc.to_parquet(S.FLIGHTS_CLEAN.path, index=False)
    log.info("wrote %s (%d rows)", S.FLIGHTS_CLEAN.path, len(fc))
    log.info("log: %s", log_path)


if __name__ == "__main__":
    main()
