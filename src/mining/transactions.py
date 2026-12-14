"""Build ``data/mining/transactions.parquet`` (Step 3, D-022).

One transaction per delayed flight (``arr_del15`` = 1) in ``flights_clean``, all
periods, with the columns of ``src.schemas.TRANSACTIONS``:

* ``items``: sorted list of antecedent items
  - ``Carrier=``, ``Origin=``, ``Season=``, ``DepHour=``, ``Dist=`` (always present);
  - origin weather at the scheduled departure: ``Wx=Snow``, ``Wx=Rain``, ``Wx=Thunder``,
    ``Wx=LowVis``, ``Wind=High``;
  - destination weather at the scheduled arrival (top-30 destinations only): the same
    five as ``DestWx=...`` and ``DestWind=High``;
  - previous leg at the cutoff (``prev_leg_status`` from ``features.parquet``):
    ``PrevLeg=Late`` and ``PrevLeg=NotDeparted``.
* ``cause``: ``Cause=<delay-cause column with the most minutes>``; ties go to the first
  in BTS column order; ``Cause=Unknown`` when every cause column is null or 0.
* ``severity``: ``Severity=15-60`` / ``60-180`` / ``180+``; an edge value goes to the
  higher band.

Weather items describe what happened at the scheduled times. They are never model
inputs, so the cutoff rule for features does not apply (D-022 item 5). The weather
join is ``weather_features`` (D-019) with the timestamp swapped, so the hour join and
missing-data rules are the same as for the features. A missing gust means "no gust";
a missing weather hour or an uncovered destination adds no weather items.

Run from the repo root: ``.venv/bin/python -m src.mining.transactions``
"""
from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src import schemas as S
from src.weather.features import weather_features

log = logging.getLogger("transactions")
LOG_DIR = "logs"

# --- consequents (D-022 items 2 and 3) --------------------------------------
CAUSE_COLUMNS = ("carrier_delay_min", "weather_delay_min", "nas_delay_min",
                 "security_delay_min", "late_aircraft_delay_min")       # BTS column order = tie order
CAUSE_LABELS = ("Carrier", "Weather", "NAS", "Security", "LateAircraft")
CAUSE_UNKNOWN = "Cause=Unknown"
SEVERITY_EDGES = (15.0, 60.0, 180.0)
SEVERITY_LABELS = ("Severity=15-60", "Severity=60-180", "Severity=180+")

# --- schedule and route bins (D-022 item 4) ---------------------------------
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
DEP_HOUR_BINS = ((5, 11, "Morning"), (12, 16, "Afternoon"), (17, 21, "Evening"))  # else Night (22-04)
DIST_EDGES = (500.0, 1500.0)                                               # Short < 500 <= Medium < 1500 <= Long

# --- weather thresholds (D-022 item 5) --------------------------------------
LOWVIS_KM = 4.8          # visibility < 4.8 km (under 3 miles; 3 mi is stored as 4.828)
WIND_HIGH_MS = 10.3      # sustained >= 20 kt (stored as 10.3)
GUST_HIGH_MS = 15.4      # gust >= 30 kt (stored as 15.4)
WX_FLAGS = (("wx_snow", "Snow"), ("wx_rain", "Rain"), ("wx_thunder", "Thunder"))

# --- previous leg at the cutoff (D-022 item 6, D-012) ------------------------
PREV_LEG_ITEMS = {"arrived_late": "PrevLeg=Late", "in_air_dep_late": "PrevLeg=Late",
                  "not_departed": "PrevLeg=NotDeparted"}

# --- periods (D-005 / D-023); mining uses train only (D-022 item 7) ---------
PERIODS = (("train", "2024-01-01", "2025-12-31"),
           ("validation", "2026-01-01", "2026-04-30"),
           ("test", "2026-05-01", "2026-08-31"))

FLIGHTS_CLEAN_COLUMNS = list(S.FLIGHT_KEY) + ["sched_arr_utc", "arr_delay_min", "arr_del15"] + list(CAUSE_COLUMNS)
FEATURES_COLUMNS = list(S.FLIGHT_KEY) + ["dest", "dep_hour_local", "distance_mi", "prev_leg_status"]


# ---------------------------------------------------------------------------
# Consequents
# ---------------------------------------------------------------------------

def dominant_cause(causes: pd.DataFrame) -> Tuple[pd.Series, Dict[str, pd.Series]]:
    """``Cause=`` label per row of the five cause columns (in ``CAUSE_COLUMNS`` order).

    Returns the labels and masks ``tie`` (two or more causes share the most minutes,
    most > 0), ``unknown_null`` (all five null) and ``unknown_zero`` (none positive,
    not all null).
    """
    m = causes[list(CAUSE_COLUMNS)].to_numpy(dtype="float64", na_value=np.nan)
    all_null = np.isnan(m).all(axis=1)
    filled = np.nan_to_num(m, nan=0.0)
    top = filled.max(axis=1)
    unknown = all_null | (top <= 0)
    first = filled.argmax(axis=1)                       # first maximum = BTS column order
    tie = ~unknown & ((filled == top[:, None]).sum(axis=1) > 1)
    labels = np.array([f"Cause={c}" for c in CAUSE_LABELS], dtype=object)[first]
    labels[unknown] = CAUSE_UNKNOWN
    index = causes.index
    masks = {"tie": pd.Series(tie, index=index), "unknown_null": pd.Series(all_null, index=index),
             "unknown_zero": pd.Series(unknown & ~all_null, index=index)}
    return pd.Series(labels, index=index, dtype="string"), masks


def severity(arr_delay_min: pd.Series) -> pd.Series:
    """``Severity=`` band; an edge value goes to the higher band. Delays under 15 min are rejected."""
    d = arr_delay_min.to_numpy(dtype="float64", na_value=np.nan)
    if np.isnan(d).any() or (d < SEVERITY_EDGES[0]).any():
        raise ValueError("severity: every delayed flight needs arr_delay_min >= 15")
    band = np.searchsorted(np.array(SEVERITY_EDGES[1:]), d, side="right")
    return pd.Series(np.array(SEVERITY_LABELS, dtype=object)[band], index=arr_delay_min.index, dtype="string")


# ---------------------------------------------------------------------------
# Antecedent items
# ---------------------------------------------------------------------------

def season_item(flight_date: pd.Series) -> np.ndarray:
    """Meteorological season of the local ``flight_date`` (the same as D-023's groups)."""
    return ("Season=" + flight_date.dt.month.map(SEASONS)).to_numpy(dtype=object)


def dep_hour_item(dep_hour_local: pd.Series) -> np.ndarray:
    h = dep_hour_local.to_numpy(dtype="int64")
    out = np.full(len(h), "DepHour=Night", dtype=object)
    for lo, hi, name in DEP_HOUR_BINS:
        out[(h >= lo) & (h <= hi)] = f"DepHour={name}"
    return out


def dist_item(distance_mi: pd.Series) -> np.ndarray:
    d = distance_mi.to_numpy(dtype="float64")
    band = np.searchsorted(np.array(DIST_EDGES), d, side="right")
    return np.array(["Dist=Short", "Dist=Medium", "Dist=Long"], dtype=object)[band]


def _flag(values: pd.Series) -> np.ndarray:
    """Nullable boolean -> numpy bool, missing = False."""
    return values.fillna(False).to_numpy(dtype=bool)


def _weather_item_columns(block: pd.DataFrame, prefix: str, wx: str, wind: str) -> List[np.ndarray]:
    """One object column per weather item: the item where it holds, else None."""
    cols = []
    for flag, name in WX_FLAGS:
        cols.append(np.where(_flag(block[f"{prefix}_{flag}"]), f"{wx}={name}", None))
    vis = block[f"{prefix}_visibility_km"].to_numpy(dtype="float64", na_value=np.nan)
    cols.append(np.where(vis < LOWVIS_KM, f"{wx}=LowVis", None))                 # NaN < x is False
    speed = block[f"{prefix}_wind_speed_ms"].to_numpy(dtype="float64", na_value=np.nan)
    gust = block[f"{prefix}_wind_gust_ms"].to_numpy(dtype="float64", na_value=np.nan)
    cols.append(np.where((speed >= WIND_HIGH_MS) | (gust >= GUST_HIGH_MS), f"{wind}=High", None))  # NaN gust = no gust
    return cols


def weather_items(flights: pd.DataFrame, weather_hourly: pd.DataFrame) -> Tuple[List[np.ndarray], Dict[str, int]]:
    """Weather item columns for ``flights`` (``origin``, ``dest``, ``sched_dep_utc``, ``sched_arr_utc``).

    Origin weather from the hour at or before the scheduled departure, destination
    weather from the hour at or before the scheduled arrival.
    """
    base = flights[["origin", "dest"]]
    at_dep = weather_features(base.assign(cutoff_ts=flights["sched_dep_utc"]), weather_hourly)
    at_arr = weather_features(base.assign(cutoff_ts=flights["sched_arr_utc"]), weather_hourly)
    cols = _weather_item_columns(at_dep, "origin", "Wx", "Wind")
    covered = at_arr["dest_wx_covered"].to_numpy(dtype=bool)
    for c in _weather_item_columns(at_arr, "dest", "DestWx", "DestWind"):
        c[~covered] = None                               # uncovered destinations have all-NaN values anyway
        cols.append(c)
    counts = {"origin_wx_missing": int(at_dep["origin_wx_missing"].sum()),
              "dest_not_covered": int((~covered).sum()),
              "dest_wx_missing": int(at_arr["dest_wx_missing"].sum())}
    return cols, counts


def prev_leg_item(prev_leg_status: pd.Series) -> np.ndarray:
    out = prev_leg_status.astype("object").map(PREV_LEG_ITEMS).to_numpy(dtype=object)
    out[pd.isna(out)] = None
    return out


def _join(columns: List[np.ndarray]) -> List[List[str]]:
    """Per row: the non-None items, sorted."""
    return [sorted(x for x in row if x is not None) for row in zip(*columns)]


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _check_aligned(flights_clean: pd.DataFrame, features: pd.DataFrame) -> None:
    if len(flights_clean) != len(features):
        raise ValueError(f"features has {len(features)} rows, flights_clean {len(flights_clean)}")
    for c in S.FLIGHT_KEY:
        if not np.array_equal(flights_clean[c].to_numpy(), features[c].to_numpy()):
            raise ValueError(f"features and flights_clean differ in key column {c} (row order or rows)")


def build_transactions(flights_clean: pd.DataFrame, features: pd.DataFrame,
                       weather_hourly: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """``TRANSACTIONS`` frame and the counts to log.

    ``flights_clean`` needs ``FLIGHTS_CLEAN_COLUMNS`` and ``features`` needs
    ``FEATURES_COLUMNS``, one row per ``flights_clean`` row in the same order.
    """
    _check_aligned(flights_clean, features)
    delayed = flights_clean["arr_del15"].astype("int64").to_numpy() == 1
    fc = flights_clean.loc[delayed].reset_index(drop=True)
    ft = features.loc[delayed].reset_index(drop=True)

    cause, masks = dominant_cause(fc)
    item_columns = [
        ("Carrier=" + ft["carrier"].astype("object")).to_numpy(dtype=object),
        ("Origin=" + ft["origin"].astype("object")).to_numpy(dtype=object),
        season_item(ft["flight_date"]),
        dep_hour_item(ft["dep_hour_local"]),
        dist_item(ft["distance_mi"]),
    ]
    wx_cols, wx_counts = weather_items(
        pd.DataFrame({"origin": ft["origin"], "dest": ft["dest"],
                      "sched_dep_utc": fc["sched_dep_utc"], "sched_arr_utc": fc["sched_arr_utc"]}),
        weather_hourly)
    item_columns += wx_cols
    item_columns.append(prev_leg_item(ft["prev_leg_status"]))

    out = fc[list(S.FLIGHT_KEY)].copy()
    out["items"] = pd.Series(_join(item_columns), dtype=object)
    out["cause"] = cause
    out["severity"] = severity(fc["arr_delay_min"])
    out = S.validate(out, S.TRANSACTIONS)

    stats = {"flights": int(len(flights_clean)), "delayed": int(delayed.sum()), "transactions": int(len(out)),
             "ties": int(masks["tie"].sum()), "unknown_null": int(masks["unknown_null"].sum()),
             "unknown_zero": int(masks["unknown_zero"].sum()), **wx_counts}
    return out, stats


# ---------------------------------------------------------------------------
# Summaries for the log
# ---------------------------------------------------------------------------

def period(flight_date: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=flight_date.index, dtype="string")
    for name, start, end in PERIODS:
        out[(flight_date >= pd.Timestamp(start)) & (flight_date <= pd.Timestamp(end))] = name
    return out


def item_distribution(tx: pd.DataFrame) -> pd.DataFrame:
    """Share (%) of transactions in each period that contain each item, consequents included."""
    per = period(tx["flight_date"])
    names = [p[0] for p in PERIODS]
    rows: Dict[str, Counter] = {}
    for name in names:
        m = (per == name).to_numpy()
        c: Counter = Counter()
        for items in tx["items"].to_numpy()[m]:
            c.update(items)
        c.update(tx["cause"].to_numpy()[m])
        c.update(tx["severity"].to_numpy()[m])
        rows[name] = c
    sizes = {n: int((per == n).sum()) for n in names}
    all_items = sorted(set().union(*rows.values()))
    out = pd.DataFrame({"item": all_items})
    for n in names:
        out[n] = [round(rows[n][i] / max(sizes[n], 1) * 100, 3) for i in all_items]
    return out


def transactions_hash(tx: pd.DataFrame) -> str:
    """``content_hash`` with ``items`` as one string per row (lists are not hashable)."""
    from src.weather.clean import content_hash
    return content_hash(tx.assign(items=tx["items"].map("|".join)))


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

def _setup_logging() -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"transactions_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return path


def main() -> int:
    log_path = _setup_logging()
    fc = pd.read_parquet(S.FLIGHTS_CLEAN.path, columns=FLIGHTS_CLEAN_COLUMNS)
    ft = pd.read_parquet(S.FEATURES.path, columns=FEATURES_COLUMNS)
    wh = pd.read_parquet(S.WEATHER_HOURLY.path)
    log.info("inputs: flights_clean %s rows, features %s rows, weather_hourly %s rows", len(fc), len(ft), len(wh))

    tx, stats = build_transactions(fc, ft, wh)
    del fc, ft, wh
    log.info("counts: %s", stats)
    if stats["transactions"] != stats["delayed"]:
        log.error("transactions %s != delayed flights %s", stats["transactions"], stats["delayed"])
        return 1
    per = period(tx["flight_date"])
    log.info("transactions by period: %s", per.value_counts().reindex([p[0] for p in PERIODS]).to_dict())
    log.info("Cause=Unknown: %s (all null %s, all zero %s); ties broken in BTS order: %s",
             stats["unknown_null"] + stats["unknown_zero"], stats["unknown_null"], stats["unknown_zero"], stats["ties"])
    log.info("items per transaction: mean %.2f, min %s, max %s", tx["items"].map(len).mean(),
             tx["items"].map(len).min(), tx["items"].map(len).max())
    log.info("item and consequent shares (%% of transactions in each period):\n%s",
             item_distribution(tx).to_string(index=False))
    log.info("content hash (compare across machines): %s", transactions_hash(tx))

    os.makedirs(os.path.dirname(S.TRANSACTIONS.path), exist_ok=True)
    tx.to_parquet(S.TRANSACTIONS.path, index=False)
    log.info("wrote %s: %s rows; log %s", S.TRANSACTIONS.path, len(tx), log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
