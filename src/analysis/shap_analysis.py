"""SHAP analysis of the final LightGBM model on test rows (D-028 rev 1, items 2, 4, 5).

* LightGBM's built-in TreeSHAP (``Booster.predict(..., pred_contrib=True)``) at the bundle's
  best iteration and the fixed thread count: 56 feature contributions plus a bias per row,
  in log-odds. The script asserts sigmoid(sum) equals the **saved** test score (to 1e-9)
  for every row it explains, so it explains the saved predictions and makes no new ones.
  No metric, threshold or choice is computed from these values.
* Rows: a random sample of 50,000 test rows (seed 6220) plus the 40 inspected flights
  picked by ``model_analysis.select_inspection``.
* Global importance = mean |contribution| on the 50,000 rows; stability = overlap of the
  top 10 from two disjoint halves (25,000 each); the model's gain importance is logged
  next to it.
* The 40 flights: key, score, prediction, label, ``prev_leg_status``, weather condition
  and the top 5 contributions.
* Figures M7 (summary, beeswarm style) and M8 (dependence for the top 4 features).

Run from the repo root: ``.venv/bin/python -m src.analysis.shap_analysis``
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src import schemas as S
from src.analysis import common as C
from src.analysis import model_analysis as MA
from src.model import prep as P
from src.model.train import LGBM_THREADS, feature_importance

log = logging.getLogger("shap_analysis")

N_SAMPLE = 50_000
TOP_GLOBAL = 15
TOP_DEPENDENCE = 4
TOP_PER_FLIGHT = 5
SCORE_TOL = 1e-9


class ShapCheckError(RuntimeError):
    """Contributions do not reproduce the saved scores: refuse to use them."""


def contributions(booster: Any, X: np.ndarray, num_iteration: Optional[int]) -> np.ndarray:
    """(n, features + 1) TreeSHAP contributions in log-odds; the last column is the bias."""
    return np.asarray(booster.predict(X, pred_contrib=True, num_iteration=num_iteration,
                                      num_threads=LGBM_THREADS), dtype="float64")


def check_against_scores(contrib: np.ndarray, saved_score: np.ndarray, tol: float = SCORE_TOL) -> float:
    """Largest |sigmoid(sum of contributions) - saved score|; raises if above ``tol``."""
    p = 1.0 / (1.0 + np.exp(-contrib.sum(axis=1)))
    diff = float(np.max(np.abs(p - np.asarray(saved_score, dtype="float64")))) if len(p) else 0.0
    if not diff <= tol:
        raise ShapCheckError(f"sigmoid(sum of contributions) differs from the saved score by {diff:.3g} "
                             f"(tolerance {tol:g}): these are not the saved predictions")
    return diff


def sample_positions(n: int, k: int, seed: int = C.SEED) -> np.ndarray:
    """``k`` distinct row positions out of ``n``, sorted (all rows if ``k >= n``)."""
    if k >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def global_importance(contrib: np.ndarray, names: List[str]) -> pd.Series:
    """Mean |contribution| per feature (bias excluded), largest first; ties by name."""
    v = np.abs(contrib[:, :len(names)]).mean(axis=0)
    s = pd.Series(v, index=names, name="mean_abs_shap")
    return s.iloc[np.lexsort((s.index.to_numpy(), -s.to_numpy()))]


def top10_overlap(contrib: np.ndarray, names: List[str], seed: int = C.SEED) -> Dict[str, Any]:
    """Top 10 from two disjoint random halves of the rows, and their overlap."""
    n = len(contrib)
    perm = np.random.default_rng([seed, 1]).permutation(n)
    a, b = perm[: n // 2], perm[n // 2: 2 * (n // 2)]
    ta = global_importance(contrib[a], names).index[:10].tolist()
    tb = global_importance(contrib[b], names).index[:10].tolist()
    return {"half_a": ta, "half_b": tb, "overlap": len(set(ta) & set(tb))}


def _value_text(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return "NA"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3g}"
    return str(v)


def flight_reasons(contrib: np.ndarray, raw: pd.DataFrame, names: List[str], k: int = TOP_PER_FLIGHT) -> List[str]:
    """For each row, its ``k`` largest |contributions| as 'feature=value (+0.123)'."""
    out = []
    for i in range(len(contrib)):
        c = contrib[i, :len(names)]
        idx = np.lexsort((np.array(names), -np.abs(c)))[:k]
        out.append("; ".join(f"{names[j]}={_value_text(raw.iloc[i][names[j]])} ({c[j]:+.3f})" for j in idx))
    return out


# --- figures ----------------------------------------------------------------------------


def _colour_values(x: np.ndarray) -> np.ndarray:
    """Within-feature rank in [0, 1] (NaN stays NaN), for the beeswarm colour."""
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    if ok.sum() > 1:
        r = pd.Series(x[ok]).rank(method="average").to_numpy()
        out[ok] = (r - 1) / (ok.sum() - 1)
    elif ok.sum() == 1:
        out[ok] = 0.5
    return out


def fig_summary(contrib: np.ndarray, X: np.ndarray, imp: pd.Series, out_dir: str, seed: int = C.SEED) -> str:
    plt = C.plt_setup()
    names = list(P.FEATURE_COLUMNS)
    top = imp.index[:TOP_GLOBAL].tolist()
    fig, ax = plt.subplots(figsize=(8, 7))
    rng = np.random.default_rng([seed, 2])
    sc = None
    for row, f in enumerate(reversed(top)):
        j = names.index(f)
        c, col = contrib[:, j], _colour_values(X[:, j].astype("float64"))
        yj = row + rng.uniform(-0.3, 0.3, len(c))
        nan = np.isnan(col)
        ax.scatter(c[nan], yj[nan], s=1, color=C.OKABE_ITO["grey"], alpha=0.3, rasterized=True)
        sc = ax.scatter(c[~nan], yj[~nan], s=1, c=col[~nan], cmap="cividis", vmin=0, vmax=1, alpha=0.4,
                        rasterized=True)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{f} ({imp[f]:.3f})" for f in reversed(top)], fontsize=7)
    ax.set_xlabel("SHAP contribution to the log-odds of a 15+ min arrival delay")
    ax.set_title(f"Final model on {len(contrib):,} test flights: top {len(top)} features by mean |SHAP|")
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax, fraction=0.03)
        cb.set_label("feature value (rank within feature; grey = missing; categories by code)")
    return C.save(fig, out_dir, "model_m7_shap_summary.png", log)


def fig_dependence(contrib: np.ndarray, X: np.ndarray, imp: pd.Series, categories: Dict[str, List[str]],
                   out_dir: str) -> str:
    plt = C.plt_setup()
    names = list(P.FEATURE_COLUMNS)
    top = imp.index[:TOP_DEPENDENCE].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, f in zip(axes.flat, top):
        j = names.index(f)
        x, c = X[:, j].astype("float64"), contrib[:, j]
        nan = np.isnan(x)
        if f in categories:
            cats = categories[f]
            codes = x[~nan].astype(int)
            present = sorted(set(codes), key=lambda k: -np.sum(codes == k))[:12]
            data = [c[~nan][codes == k] for k in present]
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(present) + 1))
            ax.set_xticklabels([cats[k] for k in present], rotation=30, ha="right", fontsize=7)
        else:
            ax.scatter(x[~nan], c[~nan], s=1, alpha=0.2, color=C.OKABE_ITO["blue"], rasterized=True)
            lo, hi = np.nanpercentile(x, [0.5, 99.5]) if (~nan).any() else (0, 1)
            if hi > lo:
                ax.set_xlim(lo, hi)
            ax.set_xlabel(f"{f} (middle 99%; {int(nan.sum()):,} missing not shown)")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(f, fontsize=9)
        ax.set_ylabel("SHAP contribution (log-odds)")
    fig.suptitle(f"SHAP dependence for the top {len(top)} features (test sample)")
    return C.save(fig, out_dir, "model_m8_shap_dependence.png", log)


# --- main -------------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", default=S.TEST_PREDICTIONS.path)
    ap.add_argument("--model", default=C.FINAL_BUNDLE)
    ap.add_argument("--features", default=S.FEATURES.path)
    ap.add_argument("--out-dir", default=C.FIG_DIR)
    ap.add_argument("--n-sample", type=int, default=N_SAMPLE)
    ap.add_argument("--expect-predictions-hash", default=C.EXPECTED_PREDICTIONS_HASH)
    ap.add_argument("--expect-val-hash", default=C.EXPECTED_VAL_SCORE_HASH)
    ap.add_argument("--expect-features-sha", default=C.EXPECTED_FEATURES_SHA)
    args = ap.parse_args(argv)
    t0 = time.time()
    log_path = C.setup_logging("shap_analysis", [log])

    pred, bundle = C.load_checked_inputs(args.predictions, args.model, args.features, {
        "predictions": args.expect_predictions_hash, "val_score": args.expect_val_hash,
        "features": args.expect_features_sha})
    if bundle["model"] != "lgbm":
        raise C.InputError("shap_analysis expects the final LightGBM bundle")
    t = float(bundle["threshold"])
    pred = pred.sort_values(list(S.TEST_PREDICTIONS.sort_by), kind="mergesort").reset_index(drop=True)
    inspect = MA.select_inspection(pred, t)
    sample = sample_positions(len(pred), args.n_sample)
    key = list(S.FLIGHT_KEY)
    inspect_pos = pred.reset_index().merge(inspect[key + ["stratum"]], on=key)["index"].to_numpy()
    uniq = np.unique(np.r_[sample, inspect_pos])                  # each row explained once
    at = {p: i for i, p in enumerate(uniq)}
    log.info("inputs checked; explaining %d sampled test rows (seed %d) + %d inspected flights (%d distinct rows)",
             len(sample), C.SEED, len(inspect_pos), len(uniq))

    cols = list(dict.fromkeys(P.FEATURE_COLUMNS + MA.GROUP_INPUTS))
    data = MA.add_group_columns(C.join_test_features(pred.iloc[uniq].reset_index(drop=True), args.features, cols))
    X = P.to_matrix(data, bundle["categories"])
    names = list(P.FEATURE_COLUMNS)
    t1 = time.time()
    contrib = contributions(bundle["estimator"], X, bundle.get("best_iteration"))
    diff = check_against_scores(contrib, data["score"].to_numpy())
    log.info("TreeSHAP for %d rows in %.1f s; max |sigmoid(sum) - saved score| = %.3g (tolerance %g); bias %.4f",
             len(contrib), time.time() - t1, diff, SCORE_TOL, float(contrib[0, -1]))

    si = np.array([at[p] for p in sample])
    ii = np.array([at[p] for p in inspect_pos])
    n_s = len(si)
    cs, Xs = contrib[si], X[si]
    imp = global_importance(cs, names)
    gain = feature_importance(bundle)
    both = pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.to_numpy(), "shap_rank": np.arange(1, len(imp) + 1)})
    both["gain_share"] = both["feature"].map(gain)
    both["gain_rank"] = both["feature"].map(pd.Series(np.arange(1, len(gain) + 1), index=gain.index))
    log.info("global importance on %d test rows (mean |SHAP|, log-odds) next to the model's gain importance:\n%s",
             n_s, C.table(both))
    ov = top10_overlap(cs, names)
    log.info("stability: top 10 from two disjoint halves (%d rows each) overlap in %d of 10\nhalf A: %s\nhalf B: %s",
             n_s // 2, ov["overlap"], ov["half_a"], ov["half_b"])
    differ = both[(both["shap_rank"] <= 10) != (both["gain_rank"] <= 10)]["feature"].tolist()
    log.info("features in one top 10 but not the other (SHAP vs gain): %s (the report uses SHAP, D-028 item 4)", differ)

    ci = contrib[ii]
    di = data.iloc[ii].reset_index(drop=True).merge(inspect[key + ["stratum"]], on=key, how="left")
    di["top5_shap"] = flight_reasons(ci, di, names)
    di["order"] = di["stratum"].map({s: i for i, (s, _) in enumerate(MA.INSPECT_STRATA)})
    di = di.sort_values(["order", "score"], kind="mergesort")
    show = ["stratum", *key, C.TARGET, "score", "pred", "prev_leg_status", "origin_wx", "dest_wx", "top5_shap"]
    with pd.option_context("display.max_colwidth", 400):
        log.info("the 40 inspected flights with their top %d SHAP contributions (D-028 item 5):\n%s",
                 TOP_PER_FLIGHT, C.table(di[show]))

    fig_summary(cs, Xs, imp, args.out_dir)
    fig_dependence(cs, Xs, imp, bundle["categories"], args.out_dir)
    log.info("done in %.1f min; log %s", (time.time() - t0) / 60, log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
