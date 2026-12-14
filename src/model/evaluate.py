"""Metrics, threshold choice, per-group reports and learning curves (Step 3; D-006, D-023).

* The positive class is ``arr_del15 = 1``. A flight is predicted delayed when its
  score is ``>= threshold``.
* PR-AUC is scikit-learn's ``average_precision_score`` (step-wise, not trapezoidal),
  ROC-AUC is ``roc_auc_score``. Both are NaN when only one class is present.
* F1 is computed at the threshold, and is 0 when nothing is predicted delayed.
* The threshold maximises F1 on validation over the candidates from
  ``precision_recall_curve``; on a tie the highest threshold wins (D-023 item 4).
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

log = logging.getLogger("evaluate")

TARGET = "arr_del15"
SCORE = "score"
SEED = 6220
LEARNING_CURVE_FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)
METRICS = ("f1", "pr_auc", "roc_auc")

# Meteorological seasons from the local flight month (D-023 item 5; the same as D-022's Season=).
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}


def _arrays(y, score):
    y = np.asarray(y, dtype="int64")
    s = np.asarray(score, dtype="float64")
    if y.shape != s.shape:
        raise ValueError(f"y has shape {y.shape}, score {s.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must be 0/1")
    if np.isnan(s).any():
        raise ValueError("score has NaN")
    return y, s


def metrics(y, score, threshold: float) -> Dict[str, float]:
    """n, delay rate, share predicted delayed, F1 at ``threshold``, PR-AUC and ROC-AUC."""
    y, s = _arrays(y, score)
    pred = (s >= threshold).astype("int64")
    two_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "delay_rate": float(y.mean()) if len(y) else float("nan"),
        "pred_rate": float(pred.mean()) if len(y) else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, s)) if two_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if two_classes else float("nan"),
    }


def choose_threshold(y, score) -> float:
    """The threshold with the highest F1; on a tie, the highest such threshold."""
    y, s = _arrays(y, score)
    if y.sum() == 0:
        raise ValueError("choose_threshold needs at least one positive")
    precision, recall, thresholds = precision_recall_curve(y, s)
    p, r = precision[:-1], recall[:-1]               # the last point (recall 0) has no threshold
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())
    return float(thresholds[best].max())


def season(month: pd.Series) -> pd.Series:
    return month.astype("int64").map(SEASONS).astype("string")


def per_group_report(df: pd.DataFrame, group_col: str, threshold: float, min_n: int = 1000,
                     y_col: str = TARGET, score_col: str = SCORE) -> pd.DataFrame:
    """One row per group with at least ``min_n`` flights: n, delay rate, F1, PR-AUC, ROC-AUC.

    ``group_col`` may be ``"season"``; it is derived from ``month`` if ``df`` has no such
    column. Groups below ``min_n`` are dropped and logged. Rows are sorted by group.
    """
    if group_col == "season" and "season" not in df.columns:
        df = df.assign(season=season(df["month"]))
    rows = []
    small = []
    for g, part in df.groupby(group_col, sort=True, observed=True):
        if len(part) < min_n:
            small.append((g.item() if isinstance(g, np.generic) else g, len(part)))
            continue
        m = metrics(part[y_col], part[score_col], threshold)
        rows.append({group_col: g, "n": m["n"], "delay_rate": m["delay_rate"],
                     "f1": m["f1"], "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"]})
    if small:
        log.info("per_group_report(%s): %d groups under min_n=%d dropped (%d flights): %s",
                 group_col, len(small), min_n, sum(n for _, n in small), small)
    return pd.DataFrame(rows, columns=[group_col, "n", "delay_rate", "f1", "pr_auc", "roc_auc"])


ScoreFn = Callable[[pd.DataFrame], np.ndarray]
FitFn = Callable[[pd.DataFrame], ScoreFn]


def nested_subsamples(n: int, fractions: Sequence[float] = LEARNING_CURVE_FRACTIONS,
                      seed: int = SEED) -> Dict[float, np.ndarray]:
    """Row positions for each fraction; each larger sample contains every smaller one.

    One fixed permutation of ``range(n)``; fraction ``f`` takes its first ``ceil(f * n)``
    positions, returned sorted so the frame keeps its time order.
    """
    if any(not 0 < f <= 1 for f in fractions):
        raise ValueError("fractions must be in (0, 1]")
    perm = np.random.default_rng(seed).permutation(n)
    return {f: np.sort(perm[: int(np.ceil(f * n))]) for f in sorted(fractions)}


def learning_curve(train: pd.DataFrame, validation: pd.DataFrame, fit: FitFn,
                   fractions: Sequence[float] = LEARNING_CURVE_FRACTIONS, seed: int = SEED,
                   y_col: str = TARGET) -> pd.DataFrame:
    """Train on nested random subsamples of ``train`` and score each on itself and on validation.

    ``fit(train_subsample)`` returns a function that maps a frame to scores. For each
    fraction the threshold is chosen on validation (D-023 item 4) and applied to both.
    """
    rows = []
    for f, pos in nested_subsamples(len(train), fractions, seed).items():
        sub = train.iloc[pos]
        score_fn = fit(sub)
        s_tr = np.asarray(score_fn(sub), dtype="float64")
        s_va = np.asarray(score_fn(validation), dtype="float64")
        t = choose_threshold(validation[y_col], s_va)
        m_tr = metrics(sub[y_col], s_tr, t)
        m_va = metrics(validation[y_col], s_va, t)
        row = {"fraction": f, "n_train": len(sub), "threshold": t}
        row.update({f"train_{k}": m_tr[k] for k in METRICS})
        row.update({f"val_{k}": m_va[k] for k in METRICS})
        rows.append(row)
        log.info("learning curve %.2f (%d rows): %s", f, len(sub),
                 {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    return pd.DataFrame(rows)
