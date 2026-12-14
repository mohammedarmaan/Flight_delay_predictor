"""Baselines (Step 3; D-006, D-012, D-023 item 2).

* ``always_on_time``: predicts 0 for every flight.
* ``prev_leg_late`` (D-012): 1 when ``prev_leg_status`` is ``arrived_late`` or
  ``in_air_dep_late``; 0 otherwise, including ``not_departed`` and ``no_prev_leg``.
* ``prev_leg_late_or_not_departed``: also 1 for ``not_departed``. Logged for
  information only; it is not an official baseline.

Baselines have no threshold: the 0/1 prediction is also the score, so it is
evaluated at threshold 0.5 (any value in (0, 1] gives the same predictions).

Run from the repo root: ``python -m src.model.baselines``
Reads  data/features/features.parquet (train and validation rows only)
Logs   logs/baselines_<YYYYmmdd-HHMM>.log  (no data files are written)
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Callable, Dict

import numpy as np
import pandas as pd

from src.model.evaluate import metrics, per_group_report
from src.model.split import load_splits

log = logging.getLogger("baselines")
LOG_DIR = "logs"

LATE = ("arrived_late", "in_air_dep_late")             # D-012 "previous leg late"
LATE_OR_NOT_DEPARTED = LATE + ("not_departed",)
BINARY_THRESHOLD = 0.5
COLUMNS = ["arr_del15", "prev_leg_status", "carrier", "origin", "dep_hour_local", "month"]
GROUPS = ("carrier", "origin", "dep_hour_local", "season")


def always_on_time(df: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(df), dtype="int8")


def prev_leg_late(df: pd.DataFrame) -> np.ndarray:
    return df["prev_leg_status"].isin(LATE).to_numpy(dtype="int8")


def prev_leg_late_or_not_departed(df: pd.DataFrame) -> np.ndarray:
    return df["prev_leg_status"].isin(LATE_OR_NOT_DEPARTED).to_numpy(dtype="int8")


BASELINES: Dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "always_on_time": always_on_time,
    "prev_leg_late": prev_leg_late,
}
VARIANTS: Dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "prev_leg_late_or_not_departed (information only)": prev_leg_late_or_not_departed,
}


def score_baselines(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (baseline, split) with the D-023 metrics."""
    rows = []
    for name, fn in {**BASELINES, **VARIANTS}.items():
        for split, df in splits.items():
            m = metrics(df["arr_del15"], fn(df), BINARY_THRESHOLD)
            rows.append({"baseline": name, "split": split, **m})
    return pd.DataFrame(rows)


def _setup_logging() -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"baselines_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for logger in (log, logging.getLogger("evaluate")):
        logger.setLevel(logging.INFO)
        for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return path


def main() -> int:
    log_path = _setup_logging()
    splits = load_splits(COLUMNS)                                  # train and validation only
    log.info("rows: %s", {k: len(v) for k, v in splits.items()})
    table = score_baselines(splits)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        log.info("baseline scores (threshold %.1f on the 0/1 prediction):\n%s",
                 BINARY_THRESHOLD, table.to_string(index=False))
        val = splits["validation"].assign(score=prev_leg_late(splits["validation"]))
        for g in GROUPS:
            log.info("prev_leg_late on validation by %s:\n%s", g,
                     per_group_report(val, g, BINARY_THRESHOLD).to_string(index=False))
    log.info("log: %s", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
