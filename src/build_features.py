"""Assemble ``data/features/features.parquet`` (Step 2; D-019, D-020).

One row per ``flights_clean`` row, in the same order, with the columns of
``src.schemas.FEATURES``. The parts:

* key columns, ``cutoff_ts`` and ``arr_del15``, copied from ``flights_clean``;
* ``flight_features(flights_clean, flights_all)`` (Armaan, ``src/flights/features.py``):
  ``dest`` through ``sched_turnaround_min``;
* ``weather_features(flights, weather_hourly)`` (Achintya, ``src/weather/features.py``):
  the origin and destination weather blocks;
* ``holiday_features(flight_date)`` (Achintya): ``days_to_holiday``, ``holiday_window``.

Each part must come back with ``flights_clean``'s index and row order and exactly
its own columns; anything else fails before the parts are joined. The result is
validated against ``FEATURES`` (which also rejects every never-feature column),
the share of missing values per column is logged, and a content hash is logged
for the cross-machine comparison.

Run from the repo root: ``python -m src.build_features``
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Callable, List

import pandas as pd

from src import schemas as S
from src.weather.clean import content_hash
from src.weather.features import feature_columns, holiday_features, weather_features

log = logging.getLogger("build_features")
LOG_DIR = "logs"

FlightFeatureFn = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


def _span(first: str, last: str) -> List[str]:
    names = S.FEATURES.names
    return names[names.index(first): names.index(last) + 1]


BASE_COLUMNS = list(S.FLIGHT_KEY) + ["cutoff_ts", "arr_del15"]
FLIGHT_COLUMNS = _span("dest", "sched_turnaround_min")
WEATHER_COLUMNS = feature_columns("origin") + feature_columns("dest")
HOLIDAY_COLUMNS = ["days_to_holiday", "holiday_window"]
WEATHER_INPUT_COLUMNS = ["origin", "dest", "cutoff_ts"]  # D-019 item 7


def _check_part(name: str, part: pd.DataFrame, expected: List[str], index: pd.Index) -> pd.DataFrame:
    """``part`` has ``flights_clean``'s index in the same order and exactly the ``expected`` columns."""
    if not part.index.equals(index):
        raise ValueError(f"{name}: index or row order differs from flights_clean")
    missing = [c for c in expected if c not in part.columns]
    extra = [c for c in part.columns if c not in expected]
    if missing or extra:
        raise ValueError(f"{name}: missing columns {missing}, unexpected columns {extra}")
    return part[expected]


def assemble(flights_clean: pd.DataFrame, flights_all: pd.DataFrame, weather_hourly: pd.DataFrame,
             flight_features: FlightFeatureFn) -> pd.DataFrame:
    """Build the ``FEATURES`` frame. ``flight_features`` is passed in so tests can use a stub."""
    S.validate(flights_clean, S.FLIGHTS_CLEAN)
    index = flights_clean.index
    parts = [
        _check_part("flights_clean", flights_clean[BASE_COLUMNS], BASE_COLUMNS, index),
        _check_part("flight_features", flight_features(flights_clean, flights_all), FLIGHT_COLUMNS, index),
        _check_part("weather_features", weather_features(flights_clean[WEATHER_INPUT_COLUMNS], weather_hourly),
                    WEATHER_COLUMNS, index),
        _check_part("holiday_features", holiday_features(flights_clean["flight_date"]), HOLIDAY_COLUMNS, index),
    ]
    out = pd.concat(parts, axis=1)[S.FEATURES.names].reset_index(drop=True)
    return S.validate(out, S.FEATURES)


def missing_report(features: pd.DataFrame) -> pd.DataFrame:
    """Missing values per model-input column (Step 2 done-criterion), in schema order."""
    cols = S.FEATURES.by_role("feature")
    n = features[cols].isna().sum()
    return pd.DataFrame({"column": cols, "missing": n.to_numpy(),
                         "share_pct": (n / max(len(features), 1) * 100).round(3).to_numpy()})


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

def _setup_logging() -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"build_features_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers = (logging.FileHandler(path), logging.StreamHandler(sys.stdout))
    for h in handlers:
        h.setFormatter(fmt)
    for logger in (log, logging.getLogger("flight_features")):  # also capture Armaan's prev_leg_status shares
        logger.setLevel(logging.INFO)
        for h in handlers:
            logger.addHandler(h)
    return path


def main() -> int:
    from src.flights.features import FLIGHTS_ALL_COLUMNS, flight_features  # Armaan's module (D-020)

    log_path = _setup_logging()
    flights_clean = pd.read_parquet(S.FLIGHTS_CLEAN.path)
    flights_all = pd.read_parquet(S.FLIGHTS_ALL.path, columns=FLIGHTS_ALL_COLUMNS)
    weather_hourly = pd.read_parquet(S.WEATHER_HOURLY.path)
    log.info("inputs: flights_clean %s rows, flights_all %s rows (%s columns), weather_hourly %s rows",
             len(flights_clean), len(flights_all), len(FLIGHTS_ALL_COLUMNS), len(weather_hourly))

    features = assemble(flights_clean, flights_all, weather_hourly, flight_features)
    del flights_all, weather_hourly
    if len(features) != len(flights_clean):
        log.error("row count %s != flights_clean %s", len(features), len(flights_clean))
        return 1

    report = missing_report(features)
    log.info("missing values per feature (%s columns):\n%s", len(report), report.to_string(index=False))
    log.info("arr_del15 rate: %.4f", features["arr_del15"].astype("float64").mean())
    log.info("content hash (compare across machines): %s", content_hash(features))

    os.makedirs(os.path.dirname(S.FEATURES.path), exist_ok=True)
    features.to_parquet(S.FEATURES.path, index=False)
    log.info("wrote %s: %s rows x %s columns; log %s", S.FEATURES.path, len(features),
             features.shape[1], log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
