"""Flight features for Step 2 (D-012, D-020).

``flight_features(flights_clean, flights_all)`` returns the flight block of ``FEATURES``
(``dest`` through ``sched_turnaround_min``) with ``flights_clean``'s index and row order.
``src/build_features.py`` calls it and reads only ``FLIGHTS_ALL_COLUMNS`` from ``flights_all``.

Leakage guard (CLAUDE.md rule 5):
* Congestion counts use scheduled times only, never actual times or cancellation status.
* The previous leg's actual times count only if they are <= this flight's ``cutoff_ts``.
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd

from src import schemas as S

log = logging.getLogger("flight_features")

# Columns read from flights_all (D-012 lookup and D-020 congestion).
FLIGHTS_ALL_COLUMNS: List[str] = [
    "flight_date", "carrier", "flight_number", "origin", "sched_dep_utc",
    "tail_number", "dest", "sched_arr_utc", "dep_actual_utc", "arr_actual_utc",
]

# The flight block of FEATURES, in schema order.
_names = S.FEATURES.names
FLIGHT_FEATURE_COLUMNS: List[str] = _names[_names.index("dest"): _names.index("sched_turnaround_min") + 1]

PREV_LEG_WINDOW = pd.Timedelta(hours=12)  # D-012: previous sched_arr >= this sched_dep - 12h
LATE_MIN = 15.0                           # D-012: 15 minutes or more is late

_NS_PER_MIN = 60 * 10**9
_NS_PER_HOUR = 3600 * 10**9


def _ns(ts: pd.Series) -> np.ndarray:
    """UTC timestamps as int64 nanoseconds; NaT becomes the int64 minimum."""
    return ts.to_numpy(dtype="datetime64[ns]").view("int64") if ts.dt.tz is None else \
        ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").view("int64")


# ---------------------------------------------------------------------------
# Schedule and route
# ---------------------------------------------------------------------------

def _local_hour(utc: pd.Series, tz: pd.Series) -> pd.Series:
    out = pd.Series(np.zeros(len(utc), dtype="int64"), index=utc.index)
    for zone, idx in utc.groupby(tz, sort=True).groups.items():
        out.loc[idx] = utc.loc[idx].dt.tz_convert(zone).dt.hour.to_numpy()
    return out


def _check_whole_hour_offsets(utc: pd.Series, tz: pd.Series) -> None:
    """D-020 item 4 counts by UTC hour, which equals the local clock hour only for whole-hour offsets."""
    for zone, idx in utc.groupby(tz, sort=True).groups.items():
        local = utc.loc[idx].dt.tz_convert(zone)
        if (local.dt.minute != utc.loc[idx].dt.minute).any():
            raise ValueError(f"{zone} has a non-whole-hour UTC offset; congestion hours would be wrong")


def _schedule_route(fc: pd.DataFrame) -> pd.DataFrame:
    date = fc["flight_date"]
    dow = date.dt.dayofweek + 1  # 1 = Monday ... 7 = Sunday
    return pd.DataFrame({
        "dest": fc["dest"],
        "dep_hour_local": _local_hour(fc["sched_dep_utc"], fc["origin_tz"]),
        "day_of_week": dow,
        "month": date.dt.month,
        "is_weekend": dow >= 6,
        "distance_mi": fc["distance_mi"],
        "distance_group": fc["distance_group"],
        "crs_elapsed_min": fc["crs_elapsed_min"],
    }, index=fc.index)


# ---------------------------------------------------------------------------
# Integer codes (strings are slow at 18.8M rows)
# ---------------------------------------------------------------------------

def _categories(*series: pd.Series) -> pd.Index:
    vals = [np.asarray(s.dropna().unique(), dtype=object) for s in series]
    return pd.Index(np.unique(np.concatenate(vals).astype(str)))


def _codes(s: pd.Series, categories: pd.Index) -> np.ndarray:
    """Position of each value in ``categories``; -1 for null or unknown."""
    return pd.Categorical(s, categories=categories).codes.astype("int64")


# ---------------------------------------------------------------------------
# Congestion (D-020 item 4)
# ---------------------------------------------------------------------------

def _hour_counts(airport_codes: np.ndarray, ns: np.ndarray, n_airports: int) -> pd.Series:
    key = (ns // _NS_PER_HOUR) * n_airports + airport_codes
    return pd.Series(key).value_counts(sort=False)


def _congestion(fc: pd.DataFrame, fa: pd.DataFrame) -> pd.DataFrame:
    _check_whole_hour_offsets(fc["sched_dep_utc"], fc["origin_tz"])
    airports = _categories(fa["origin"], fa["dest"], fc["origin"])
    n = len(airports)
    deps = _hour_counts(_codes(fa["origin"], airports), _ns(fa["sched_dep_utc"]), n)
    arrs = _hour_counts(_codes(fa["dest"], airports), _ns(fa["sched_arr_utc"]), n)
    key = (_ns(fc["sched_dep_utc"]) // _NS_PER_HOUR) * n + _codes(fc["origin"], airports)
    return pd.DataFrame({
        "origin_sched_deps_hour": deps.reindex(key, fill_value=0).to_numpy(),
        "origin_sched_arrs_hour": arrs.reindex(key, fill_value=0).to_numpy(),
    }, index=fc.index)


# ---------------------------------------------------------------------------
# Previous leg (D-012, D-020 items 2 and 3)
# ---------------------------------------------------------------------------

def _previous_leg_rows(fa: pd.DataFrame) -> np.ndarray:
    """For every row of ``fa``, the row number in ``fa`` of its previous leg, or -1.

    Among the legs of the same tail with the latest ``sched_dep_utc`` strictly before
    this one's, take the one whose ``dest`` equals this ``origin``; ties go to the
    latest ``sched_arr_utc``, then the lowest ``carrier`` and ``flight_number``
    (D-020 item 3). If none of those legs ends at this origin, or the tail is null: -1.
    The 12h window is applied by the caller.
    """
    tail = pd.factorize(fa["tail_number"], sort=True)[0]          # null -> -1
    carrier = pd.factorize(fa["carrier"], sort=True)[0]
    dep = _ns(fa["sched_dep_utc"])
    arr = _ns(fa["sched_arr_utc"])
    fn = fa["flight_number"].to_numpy(dtype="int64")
    airports = _categories(fa["origin"], fa["dest"])
    n = len(airports)
    origin_code = _codes(fa["origin"], airports)
    dest_code = _codes(fa["dest"], airports)

    idx = np.flatnonzero(tail >= 0)
    order = idx[np.lexsort((fn[idx], carrier[idx], -arr[idx], dep[idx], tail[idx]))]  # last key is primary
    t, d = tail[order], dep[order]

    new_block = np.ones(len(order), dtype=bool)
    new_block[1:] = (t[1:] != t[:-1]) | (d[1:] != d[:-1])
    block = np.cumsum(new_block) - 1
    block_tail = t[new_block]

    # First row per (block, dest) in sorted order is the best candidate under the tie-break.
    cand_key = block * n + dest_code[order]
    first = ~pd.Series(cand_key).duplicated().to_numpy()
    cand = pd.Series(order[first], index=cand_key[first])

    prev_block = block - 1
    ok = prev_block >= 0
    ok[ok] = block_tail[prev_block[ok]] == t[ok]
    found = cand.reindex(prev_block * n + origin_code[order]).to_numpy()
    ok &= ~np.isnan(found)

    prev = np.full(len(fa), -1, dtype="int64")
    prev[order[ok]] = found[ok].astype("int64")
    return prev


def _row_in_flights_all(fc: pd.DataFrame, fa: pd.DataFrame) -> np.ndarray:
    """Row number in ``fa`` of each ``fc`` row, matched on the flight key."""
    carriers = _categories(fa["carrier"], fc["carrier"])
    airports = _categories(fa["origin"], fc["origin"])

    def keys(df):
        return pd.DataFrame({
            "d": df["flight_date"].to_numpy(dtype="datetime64[ns]").view("int64"),
            "c": _codes(df["carrier"], carriers),
            "f": df["flight_number"].to_numpy(dtype="int64"),
            "o": _codes(df["origin"], airports),
            "s": _ns(df["sched_dep_utc"]),
        })

    left = keys(fc)
    right = keys(fa)
    right["row"] = np.arange(len(fa), dtype="int64")
    m = left.merge(right, on=["d", "c", "f", "o", "s"], how="left", validate="one_to_one")
    if m["row"].isna().any():
        raise ValueError(f"{int(m['row'].isna().sum())} flights_clean rows are not in flights_all")
    return m["row"].to_numpy(dtype="int64")


def _prev_leg(fc: pd.DataFrame, fa: pd.DataFrame) -> pd.DataFrame:
    prev = _previous_leg_rows(fa)[_row_in_flights_all(fc, fa)]
    has = prev >= 0
    take = np.where(has, prev, 0)

    dep = _ns(fc["sched_dep_utc"])
    cut = _ns(fc["cutoff_ts"])
    p_dep = _ns(fa["sched_dep_utc"])[take]
    p_arr = _ns(fa["sched_arr_utc"])[take]
    a_dep = _ns(fa["dep_actual_utc"])[take]
    a_arr = _ns(fa["arr_actual_utc"])[take]
    has &= p_arr >= dep - PREV_LEG_WINDOW.value  # D-012 12h window

    nat = np.iinfo("int64").min
    arrived = has & (a_arr != nat) & (a_arr <= cut)
    departed = has & ~arrived & (a_dep != nat) & (a_dep <= cut)
    arr_delay = (a_arr - p_arr) / _NS_PER_MIN
    dep_delay = (a_dep - p_dep) / _NS_PER_MIN
    overdue = np.maximum(0, cut - p_dep) / _NS_PER_MIN

    status = np.select(
        [~has, arrived & (arr_delay < LATE_MIN), arrived,
         departed & (dep_delay >= LATE_MIN), departed],
        ["no_prev_leg", "arrived_on_time", "arrived_late", "in_air_dep_late", "in_air_dep_on_time"],
        default="not_departed",
    )
    known = np.select([~has, arrived, departed], [np.nan, arr_delay, dep_delay], default=overdue)
    turnaround = np.where(has, (dep - p_arr) / _NS_PER_MIN, np.nan)
    return pd.DataFrame({
        "prev_leg_status": status,
        "prev_leg_known_delay_min": known,
        "sched_turnaround_min": turnaround,
    }, index=fc.index)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def flight_features(flights_clean: pd.DataFrame, flights_all: pd.DataFrame) -> pd.DataFrame:
    """The flight block of FEATURES, with ``flights_clean``'s index, row order and schema dtypes."""
    fa = flights_all[FLIGHTS_ALL_COLUMNS]
    out = pd.concat([
        _schedule_route(flights_clean),
        _congestion(flights_clean, fa),
        _prev_leg(flights_clean, fa),
    ], axis=1)
    out = pd.DataFrame(
        {c: out[c].astype(S.FEATURES.column(c).dtype) for c in FLIGHT_FEATURE_COLUMNS},
        index=flights_clean.index,
    )
    shares = out["prev_leg_status"].value_counts(normalize=True).mul(100).round(2)
    log.info("flight_features: %d rows; prev_leg_status %%: %s", len(out), shares.to_dict())
    return out
