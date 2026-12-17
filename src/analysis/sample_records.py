"""Sample records for the report's Input Data section (D-029 item 5).

Three delayed flights from the training period are picked with seed 6220 and followed
through the data: their ``flights_clean`` rows, the origin weather hour at their cutoff
(``weather_hourly``), their ``features`` rows (flight features, then weather and holiday
features), and their ``transactions`` rows. Three highlight rules from ``rules.parquet``
are picked with the same seed. Delayed flights are used so that the same flights appear
in the transactions (one transaction per delayed flight, D-022).

Tables have at most 8 columns and are printed transposed (one column per record), and
long values are wrapped, so no line is longer than 100 characters. Only the training
period is read (test months never), and the output is the log only:
``logs/sample_records_<YYYYmmdd-HHMM>.log``.

Run from the repo root: ``.venv/bin/python -m src.analysis.sample_records``
"""
from __future__ import annotations

import argparse
import logging
import sys
import textwrap
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src import schemas as S
from src.analysis import common as C

log = logging.getLogger("sample_records")

TRAIN_START, TRAIN_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")
N_RECORDS = 3
MAX_COLS = 8
MAX_WIDTH = 100
FLIGHT_COLS = ["flight_date", "carrier", "flight_number", "origin", "dest", "sched_dep_utc", "cutoff_ts", "arr_del15"]
WEATHER_COLS = ["airport", "hour_end_utc", "temp_c", "wind_speed_ms", "visibility_km", "precip_mm", "wx_rain",
                "wx_thunder"]
FEATURE_FLIGHT_COLS = ["carrier", "origin", "dest", "dep_hour_local", "prev_leg_status", "prev_leg_known_delay_min",
                       "sched_turnaround_min", "origin_sched_deps_hour"]
FEATURE_WEATHER_COLS = ["origin_temp_c", "origin_wind_speed_ms", "origin_visibility_km", "origin_precip_3h_mm",
                        "origin_wx_rain", "dest_wx_covered", "days_to_holiday", "holiday_window"]
TX_COLS = ["flight_date", "carrier", "flight_number", "origin", "items", "cause", "severity"]
RULE_COLS = ["rule", "support", "confidence", "lift", "leverage", "conviction"]


def _train_filter():
    return (ds.field("flight_date") >= TRAIN_START) & (ds.field("flight_date") <= TRAIN_END)


def pick_flights(flights_path: str, seed: int = C.SEED, k: int = N_RECORDS) -> pd.DataFrame:
    """``k`` delayed training flights, in key order, picked by one seeded draw."""
    t = ds.dataset(flights_path).to_table(columns=FLIGHT_COLS, filter=_train_filter()).to_pandas()
    t = t[t["arr_del15"].astype("int64") == 1].sort_values(list(S.FLIGHT_KEY), kind="mergesort").reset_index(drop=True)
    pos = np.sort(np.random.default_rng(seed).choice(len(t), size=k, replace=False))
    return t.iloc[pos].reset_index(drop=True)


def rows_for(path: str, keys: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Rows of a keyed training-period file for the picked flights, in the picked order."""
    cols = list(dict.fromkeys([*S.FLIGHT_KEY, *columns]))
    t = ds.dataset(path).to_table(columns=cols, filter=_train_filter()).to_pandas()
    out = keys[list(S.FLIGHT_KEY)].merge(t, on=list(S.FLIGHT_KEY), how="left", validate="one_to_one")
    return out[list(columns)]


def weather_rows(path: str, flights: pd.DataFrame) -> pd.DataFrame:
    """The origin's weather hour at or before each flight's cutoff (the hour the features use)."""
    t = ds.dataset(path).to_table(columns=WEATHER_COLS,
                                  filter=ds.field("hour_end_utc") <= flights["cutoff_ts"].max()).to_pandas()
    out = []
    for o, c in zip(flights["origin"], flights["cutoff_ts"]):
        w = t[(t["airport"] == o) & (t["hour_end_utc"] <= c)]
        out.append(w.sort_values("hour_end_utc").iloc[-1])
    return pd.DataFrame(out).reset_index(drop=True)[WEATHER_COLS]


def _fmt(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        return ", ".join(map(str, v))
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M %Z").strip() if v.tzinfo else v.strftime("%Y-%m-%d")
    return str(v)


def transposed(df: pd.DataFrame, width: int = MAX_WIDTH) -> str:
    """One line block per column, one column per record; values wrapped to fit ``width``."""
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"at most {MAX_COLS} columns per table")
    name_w = max(len(c) for c in df.columns) + 2
    rec_w = max(12, (width - name_w) // max(len(df), 1) - 2)
    lines = [" " * name_w + "".join(f"record {i + 1}".ljust(rec_w + 2) for i in range(len(df)))]
    for c in df.columns:
        cells = [textwrap.wrap(_fmt(v), rec_w) or [""] for v in df[c]]
        for j in range(max(len(x) for x in cells)):
            head = c.ljust(name_w) if j == 0 else " " * name_w
            lines.append((head + "".join((x[j] if j < len(x) else "").ljust(rec_w + 2) for x in cells)).rstrip())
    out = "\n".join(lines)
    assert max(len(l) for l in out.splitlines()) <= width, "line too long"
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--flights", default=S.FLIGHTS_CLEAN.path)
    ap.add_argument("--weather", default=S.WEATHER_HOURLY.path)
    ap.add_argument("--features", default=S.FEATURES.path)
    ap.add_argument("--transactions", default=S.TRANSACTIONS.path)
    ap.add_argument("--rules", default=S.RULES.path)
    args = ap.parse_args(argv)
    log_path = C.setup_logging("sample_records", [log])

    fl = pick_flights(args.flights)
    log.info("flights_clean: %d delayed training flights picked with seed %d\n%s", len(fl), C.SEED, transposed(fl))
    log.info("weather_hourly: the origin hour at or before each cutoff\n%s", transposed(weather_rows(args.weather, fl)))
    log.info("features (flight features)\n%s", transposed(rows_for(args.features, fl, FEATURE_FLIGHT_COLS)))
    log.info("features (weather and holiday features at the cutoff)\n%s",
             transposed(rows_for(args.features, fl, FEATURE_WEATHER_COLS)))
    log.info("transactions (antecedent items, cause, severity)\n%s", transposed(rows_for(args.transactions, fl, TX_COLS)))
    rules = pd.read_parquet(args.rules)
    h = rules[rules["highlight"].astype(bool)].sort_values(["consequent", "rule"], kind="mergesort").reset_index(drop=True)
    pick = np.sort(np.random.default_rng(C.SEED).choice(len(h), size=N_RECORDS, replace=False))
    log.info("rules.parquet: %d highlight rules picked with seed %d\n%s", N_RECORDS, C.SEED,
             transposed(h.iloc[pick][RULE_COLS].reset_index(drop=True)))
    log.info("log %s", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
