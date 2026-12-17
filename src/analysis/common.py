"""Shared helpers for the Step 5 analysis scripts (D-028).

* **Input checks** (D-028 item 1): the test predictions must have the content hash in
  Armaan's test log, the final bundle the validation score hash and features sha in the
  train logs, and ``features.parquet`` the byte sha256 stored in the bundle.
* **Weather condition at the cutoff** (item 3): one label per flight by priority, with
  D-022's thresholds so the groups line up with the mining items.
* **Test rows joined to features** on the flight key, for group columns and SHAP inputs.
  Joining reads test feature rows; it never scores them (item 2).
* Logging to ``logs/<name>_<YYYYmmdd-HHMM>.log`` and the Okabe-Ito palette (item 6).
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src import schemas as S
from src.mining.transactions import GUST_HIGH_MS, LOWVIS_KM, WIND_HIGH_MS
from src.model.train import file_sha256, load_bundle
from src.weather.clean import content_hash

SEED = 6220
LOG_DIR = "logs"
FIG_DIR = os.path.join("reports", "figures")
MODELS_DIR = "models"
FINAL_BUNDLE = os.path.join(MODELS_DIR, "final_model.joblib")
TEST_START = pd.Timestamp("2026-05-01")
VAL_START, VAL_END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-30")
TARGET = "arr_del15"

# From Armaan's logs (logs/test_20261216-1853.log, logs/train_20261216-0136.log); the
# same values on Achintya's rerun (D-024 item 8, test_log 2026-12-16).
EXPECTED_PREDICTIONS_HASH = "cc7c67dbe0397378c872fa3aa126a09009f6aa511ca17d66b4815b4464c58453"
EXPECTED_VAL_SCORE_HASH = "3d3142c3623507536c5e81efead675291d656a89c2ac6edac9580331e7a5310f"
EXPECTED_FEATURES_SHA = "ea9dd4fb0fc54dd8b190b08c8b0c7c70ccd97d1356430585423ce21809c9a9de"

# Okabe-Ito, colour-blind safe (D-027 item 7, D-028 item 6).
OKABE_ITO = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000",
             "grey": "#999999"}
MODEL_COLOURS = {"logreg": OKABE_ITO["sky"], "tree": OKABE_ITO["green"], "forest": OKABE_ITO["purple"],
                 "lgbm": OKABE_ITO["blue"], "prev_leg_late": OKABE_ITO["orange"],
                 "always_on_time": OKABE_ITO["grey"]}
MODEL_LABELS = {"logreg": "Logistic regression", "tree": "Decision tree", "forest": "Random forest",
                "lgbm": "LightGBM (final)", "prev_leg_late": "Prev-leg-late baseline",
                "always_on_time": "Always on time"}
SPLIT_COLOURS = {"validation": OKABE_ITO["sky"], "test": OKABE_ITO["blue"]}

WEATHER_PRIORITY = ("missing", "thunder", "snow", "rain", "low_vis", "high_wind", "none")
DEST_WEATHER_PRIORITY = ("not_covered",) + WEATHER_PRIORITY


class InputError(RuntimeError):
    """An input file is not the one the analysis was approved for (D-028 item 1)."""


# --- logging ----------------------------------------------------------------------------


def setup_logging(name: str, loggers: Iterable[logging.Logger], log_dir: str = LOG_DIR) -> str:
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{name}_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for logger in loggers:
        logger.setLevel(logging.INFO)
        logger.handlers = [h for h in logger.handlers if not isinstance(h, (logging.FileHandler, logging.StreamHandler))]
        for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return path


def table(df: pd.DataFrame, digits: int = 4) -> str:
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 500,
                           "display.float_format", f"{{:.{digits}f}}".format):
        return df.to_string(index=False)


# --- weather condition (D-028 item 3) ---------------------------------------------------


def _flag(s: pd.Series) -> np.ndarray:
    return s.fillna(False).to_numpy(dtype=bool)


def _num(s: pd.Series) -> np.ndarray:
    return s.to_numpy(dtype="float64", na_value=np.nan)


def weather_condition(df: pd.DataFrame, prefix: str) -> pd.Series:
    """One label per flight from the weather at the cutoff (the values the model saw).

    Priority: ``missing``, ``thunder``, ``snow``, ``rain``, ``low_vis`` (visibility < 4.8 km),
    ``high_wind`` (sustained >= 10.3 m/s or gust >= 15.4 m/s; a missing gust is no gust),
    else ``none``. Destination only: ``not_covered`` first, when ``dest_wx_covered`` is false.
    """
    if prefix not in ("origin", "dest"):
        raise ValueError("prefix must be 'origin' or 'dest'")
    p = prefix
    conds = []
    if p == "dest":
        conds.append(("not_covered", ~_flag(df["dest_wx_covered"])))
    with np.errstate(invalid="ignore"):
        conds += [
            ("missing", _flag(df[f"{p}_wx_missing"])),
            ("thunder", _flag(df[f"{p}_wx_thunder"])),
            ("snow", _flag(df[f"{p}_wx_snow"])),
            ("rain", _flag(df[f"{p}_wx_rain"])),
            ("low_vis", _num(df[f"{p}_visibility_km"]) < LOWVIS_KM),
            ("high_wind", (_num(df[f"{p}_wind_speed_ms"]) >= WIND_HIGH_MS)
             | (_num(df[f"{p}_wind_gust_ms"]) >= GUST_HIGH_MS)),
        ]
    labels = np.select([c for _, c in conds], [n for n, _ in conds], default="none")
    return pd.Series(labels, index=df.index, dtype="string")


# --- inputs (D-028 item 1) --------------------------------------------------------------


def check_predictions(pred: pd.DataFrame, expected_hash: str = EXPECTED_PREDICTIONS_HASH) -> str:
    """Validate against ``TEST_PREDICTIONS`` and compare the content hash with Armaan's log."""
    S.validate(pred, S.TEST_PREDICTIONS)
    h = content_hash(pred)
    if h != expected_hash:
        raise InputError(f"test predictions content hash {h[:12]}... differs from the one in Armaan's test log "
                         f"({expected_hash[:12]}...): not the file from the single test run")
    if pred["flight_date"].min() < TEST_START:
        raise InputError("test predictions contain rows before the test period")
    return h


def check_bundle(bundle: Dict[str, Any], features_path: str, expected_val_hash: str = EXPECTED_VAL_SCORE_HASH,
                 expected_features_sha: str = EXPECTED_FEATURES_SHA) -> str:
    """The final bundle must match the train logs, and ``features.parquet`` the bundle."""
    if not bundle.get("final"):
        raise InputError("the bundle is not a final model (no 'final' flag)")
    if bundle["val_score_hash"] != expected_val_hash:
        raise InputError(f"bundle validation score hash {bundle['val_score_hash'][:12]}... differs from the "
                         f"train logs ({expected_val_hash[:12]}...)")
    if bundle["features_file_sha256"] != expected_features_sha:
        raise InputError("bundle features sha differs from the train logs")
    sha = file_sha256(features_path)
    if sha != bundle["features_file_sha256"]:
        raise InputError(f"{features_path} (sha256 {sha[:12]}...) is not the file the model was trained on")
    return sha


def load_checked_inputs(pred_path: str, bundle_path: str, features_path: str,
                        expected: Optional[Dict[str, str]] = None) -> tuple:
    """(predictions, bundle) after every D-028 item 1 check; raises ``InputError`` otherwise."""
    e = {"predictions": EXPECTED_PREDICTIONS_HASH, "val_score": EXPECTED_VAL_SCORE_HASH,
         "features": EXPECTED_FEATURES_SHA, **(expected or {})}
    pred = pd.read_parquet(pred_path)
    check_predictions(pred, e["predictions"])
    bundle = load_bundle(bundle_path)
    check_bundle(bundle, features_path, e["val_score"], e["features"])
    return pred, bundle


def read_features(features_path: str, columns: Sequence[str], start: pd.Timestamp,
                  end: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Rows of ``features.parquet`` with ``start <= flight_date (<= end)``, in file order."""
    cols = list(dict.fromkeys([*S.FLIGHT_KEY, *columns]))
    f = ds.field("flight_date") >= start
    if end is not None:
        f = f & (ds.field("flight_date") <= end)
    return ds.dataset(features_path).to_table(columns=cols, filter=f).to_pandas()


def join_test_features(pred: pd.DataFrame, features_path: str, columns: Sequence[str]) -> pd.DataFrame:
    """``pred`` (row order kept) with ``columns`` from the test rows of ``features.parquet``.

    Every prediction must match exactly one feature row, and the labels must agree.
    """
    key = list(S.FLIGHT_KEY)
    cols = [c for c in dict.fromkeys(columns) if c not in pred.columns or c == TARGET]
    feats = read_features(features_path, cols, TEST_START)
    if feats.duplicated(key).any():
        raise InputError("features.parquet has a duplicate flight key in the test rows")
    feats = feats.rename(columns={TARGET: "_target_features"}) if TARGET in feats.columns else feats
    out = pred.merge(feats, on=key, how="left", validate="one_to_one", indicator=True)
    missing = int((out["_merge"] != "both").sum())
    if missing or len(out) != len(pred):
        raise InputError(f"{missing} test predictions have no row in features.parquet")
    if "_target_features" in out.columns:
        if not (out["_target_features"].astype("int64") == out[TARGET].astype("int64")).all():
            raise InputError("labels differ between test_predictions and features.parquet")
        out = out.drop(columns="_target_features")
    return out.drop(columns="_merge")


def guard_not_test(df: pd.DataFrame) -> None:
    """Raise if any row is in the test period (D-028 item 2: test is never rescored)."""
    if len(df) and pd.to_datetime(df["flight_date"]).max() >= TEST_START:
        raise InputError("refusing to score test rows: test scores come from test_predictions.parquet only")


def bundle_paths(models_dir: str = MODELS_DIR) -> Dict[str, str]:
    return {m: os.path.join(models_dir, f"{m}.joblib") for m in ("logreg", "tree", "forest")}


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def save(fig, out_dir: str, name: str, log: logging.Logger) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    log.info("figure: %s", path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path
