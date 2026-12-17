"""The single test-set run (Step 4; D-005, D-023, D-024 item 6).

Scores the frozen final model (``models/final_model.joblib``, threshold included) and
both baselines on test, writes per-group reports, and saves the predictions so Step 5
never scores the test set again. This is the only module that loads test rows.

It refuses to run if the predictions file already exists, or if ``features.parquet``
is not the file the model was trained on.

Run from the repo root, once: ``python -m src.model.test_run``
Reads   models/final_model.joblib, data/features/features.parquet (with test rows)
Writes  data/features/test_predictions.parquet  (schema TEST_PREDICTIONS)
Logs    logs/test_<YYYYmmdd-HHMM>.log
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src import schemas as S
from src.model import baselines as B
from src.model import prep as P
from src.model.evaluate import TARGET, metrics, per_group_report
from src.model.split import load_splits
from src.model.train import file_sha256, load_bundle, score_bundle

log = logging.getLogger("test_run")
GROUPS = ("carrier", "origin", "dep_hour_local", "season")
SEASON_NOTE = ("Test covers May-Aug 2026 only, so it has spring (May) and summer (Jun-Aug) and no winter or fall "
               "(D-023 item 5).")


def predictions_frame(test: pd.DataFrame, score: np.ndarray, threshold: float) -> pd.DataFrame:
    """The ``TEST_PREDICTIONS`` frame: key, target, score, prediction and the baseline prediction."""
    out = test[list(S.FLIGHT_KEY)].copy()
    out[TARGET] = test[TARGET].astype("Int8")
    out["score"] = np.asarray(score, dtype="float64")
    out["pred"] = pd.array((out["score"].to_numpy() >= threshold).astype("int8"), dtype="Int8")
    out["pred_prev_leg_late"] = pd.array(B.prev_leg_late(test), dtype="Int8")
    out = out.sort_values(list(S.TEST_PREDICTIONS.sort_by), kind="mergesort").reset_index(drop=True)
    return S.validate(out[S.TEST_PREDICTIONS.names], S.TEST_PREDICTIONS)


def check_bundle(bundle: Dict[str, Any], features_path: str) -> None:
    if not bundle.get("final"):
        raise RuntimeError("the bundle is not a final model (no 'final' flag)")
    if bundle["feature_columns"] != P.FEATURE_COLUMNS:
        raise RuntimeError("the bundle's feature list differs from FEATURES")
    sha = file_sha256(features_path)
    if sha != bundle["features_file_sha256"]:
        raise RuntimeError(f"{features_path} (sha256 {sha[:12]}...) is not the file the model was trained on "
                           f"({bundle['features_file_sha256'][:12]}...)")


def _setup_logging() -> str:
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"test_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for logger in (log, logging.getLogger("evaluate")):
        logger.setLevel(logging.INFO)
        for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.path.join("models", "final_model.joblib"))
    ap.add_argument("--features", default=S.FEATURES.path)
    ap.add_argument("--out", default=S.TEST_PREDICTIONS.path)
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        print(f"{args.out} exists: the test set has already been scored once. Not running again.", file=sys.stderr)
        return 1
    log_path = _setup_logging()
    bundle = load_bundle(args.model)
    check_bundle(bundle, args.features)
    t = bundle["threshold"]
    log.info("final model %s (%s), frozen threshold %.6f (from the bundle), validation score hash %s",
             bundle["model"], bundle["params"], t, bundle["val_score_hash"])

    cols = list(dict.fromkeys(list(S.FLIGHT_KEY) + P.FEATURE_COLUMNS + [TARGET]))
    test = load_splits(cols, include_test=True, path=args.features)["test"]
    log.info("test rows: %d", len(test))
    score = score_bundle(bundle, test)

    rows = [{"model": f"final ({bundle['model']})", **metrics(test[TARGET], score, t)}]
    for name, fn in B.BASELINES.items():
        rows.append({"model": name, **metrics(test[TARGET], fn(test), B.BINARY_THRESHOLD)})
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        log.info("test scores (the honest estimate; validation chose the model and threshold):\n%s",
                 pd.DataFrame(rows).to_string(index=False))
        final_m = rows[0]
        beats = all(final_m["f1"] > r["f1"] and final_m["pr_auc"] > r["pr_auc"] for r in rows[1:])
        log.info("final model beats both baselines on test (F1 and PR-AUC): %s", "YES" if beats else "NO")
        scored = test.assign(score=score)
        for g in GROUPS:
            if g == "season":
                log.info(SEASON_NOTE)
            log.info("final model on test by %s:\n%s", g, per_group_report(scored, g, t).to_string(index=False))

    pred = predictions_frame(test, score, t)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pred.to_parquet(args.out, index=False)
    from src.weather.clean import content_hash
    log.info("wrote %s: %d rows; content hash %s", args.out, len(pred), content_hash(pred))
    log.info("log: %s", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
