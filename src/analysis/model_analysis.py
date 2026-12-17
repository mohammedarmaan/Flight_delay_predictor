"""Step 5 model analysis on the final model's saved test predictions (D-028 rev 1).

* **Inputs are checked first** (item 1): ``test_predictions.parquet`` must have the content
  hash in Armaan's test log; the final bundle the validation score hash and features sha in
  the train logs; ``features.parquet`` the sha stored in the bundle.
* **Test scores are never recomputed** (item 2): every test number comes from the saved
  ``score`` / ``pred`` / ``pred_prev_leg_late`` at the bundle's frozen threshold. The model
  scores validation rows only (for the validation curves), and those scores must reproduce
  the bundle's validation score hash.
* **Per-group test report** (item 3): Armaan's ``per_group_report`` (``min_n`` 1,000) by
  carrier, origin, hour, season, ``prev_leg_status`` and origin and destination weather
  condition, plus the share predicted delayed, the previous-leg baseline's F1, and bootstrap
  95% intervals (1,000 resamples within each group, seed 6220) for F1, PR-AUC and ROC-AUC.
  Groups are sorted and compared by ROC-AUC; PR-AUC is shown next to the group's delay rate.
* **The 40 inspected flights** (item 5) are picked by rule; ``shap_analysis`` explains them.
* **Figures** M1-M6 and M9 (item 6) in ``reports/figures/model_*.png``; every number behind
  them goes to ``logs/model_analysis_<YYYYmmdd-HHMM>.log`` (item 7).

The bootstrap uses exact resampling (a multinomial count per row, i.e. rows drawn with
replacement) and computes the metrics from counts on rows sorted once by score, which
gives the same values as scikit-learn on the resampled rows (checked in the tests).

Run from the repo root: ``.venv/bin/python -m src.analysis.model_analysis``
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src import schemas as S
from src.analysis import common as C
from src.model import baselines as B
from src.model import prep as P
from src.model.evaluate import choose_threshold, metrics, per_group_report, season
from src.model.train import load_bundle, score_bundle, score_hash

log = logging.getLogger("model_analysis")

N_BOOT = 1000
MIN_N = 1000
GROUPINGS = ("carrier", "origin", "dep_hour_local", "season", "prev_leg_status", "origin_wx", "dest_wx")
GROUP_LABELS = {"carrier": "Carrier", "origin": "Origin airport", "dep_hour_local": "Scheduled departure hour (local)",
                "season": "Season", "prev_leg_status": "Previous leg at the cutoff",
                "origin_wx": "Origin weather at the cutoff", "dest_wx": "Destination weather at the cutoff"}
SEASON_NOTE = "Test covers May-Aug 2026 only: spring (May) and summer (Jun-Aug), no winter or fall (D-023 item 5)."
CLOCK_ORDER = ("dep_hour_local",)                                  # M6 panels shown in clock order (D-028 rev 2)
INSPECT_STRATA = (("TP random", 10), ("TN random", 10), ("FP most confident", 5), ("FN most confident", 5),
                  ("FP random", 5), ("FN random", 5))
WEATHER_INPUTS = [f"{p}_{c}" for p in ("origin", "dest") for c in
                  ("wx_missing", "wx_thunder", "wx_snow", "wx_rain", "visibility_km", "wind_speed_ms", "wind_gust_ms")]
GROUP_INPUTS = ["carrier", "origin", "dep_hour_local", "month", "prev_leg_status", "dest_wx_covered"] + WEATHER_INPUTS


# --- metrics from counts (exact bootstrap) ----------------------------------------------


class SortedScores:
    """Rows sorted once by descending score, with the tie blocks and the threshold cut."""

    def __init__(self, y: np.ndarray, score: np.ndarray, threshold: float):
        y = np.asarray(y, dtype="int64")
        s = np.asarray(score, dtype="float64")
        order = np.argsort(-s, kind="mergesort")
        self.order = order                                  # row i of the sorted arrays = input row order[i]
        self.y = y[order].astype("float64")
        self.s = s[order]
        self.n = len(s)
        # last row of each block of equal scores (scores descending)
        self.last = np.r_[np.flatnonzero(np.diff(self.s) != 0), self.n - 1] if self.n else np.zeros(0, int)
        self.k = int(np.sum(self.s >= threshold))          # rows predicted delayed

    def metrics(self, w: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
        """(F1, PR-AUC, ROC-AUC) with row weights ``w`` (counts); ``None`` means all 1."""
        w = np.ones(self.n) if w is None else np.asarray(w, dtype="float64")
        wy = w * self.y
        ctp, cfp = np.cumsum(wy), np.cumsum(w - wy)
        pos, neg = ctp[-1], cfp[-1]
        tp_k = ctp[self.k - 1] if self.k else 0.0
        fp_k = cfp[self.k - 1] if self.k else 0.0
        denom_f1 = tp_k + fp_k + pos
        f1 = float(2 * tp_k / denom_f1) if denom_f1 > 0 else 0.0
        if pos == 0 or neg == 0:
            return f1, float("nan"), float("nan")
        tp, fp = ctp[self.last], cfp[self.last]
        d = tp + fp
        prec = np.divide(tp, d, out=np.zeros_like(tp), where=d > 0)
        rec = tp / pos
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        tpr, fpr = np.r_[0.0, rec], np.r_[0.0, fp / neg]
        roc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        return f1, ap, roc


def bootstrap(y: np.ndarray, score: np.ndarray, threshold: float, n_boot: int,
              rng: np.random.Generator) -> Dict[str, Tuple[float, float]]:
    """Percentile 95% intervals of F1, PR-AUC and ROC-AUC over ``n_boot`` resamples of the rows."""
    srt = SortedScores(y, score, threshold)
    vals = np.empty((n_boot, 3))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, srt.n, srt.n), minlength=srt.n)
        vals[b] = srt.metrics(w)
    out = {}
    for j, name in enumerate(("f1", "pr_auc", "roc_auc")):
        v = vals[:, j][~np.isnan(vals[:, j])]
        out[name] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    return out


# --- per-group report (item 3) ----------------------------------------------------------


def add_group_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Season from the local month, and origin and destination weather condition."""
    return df.assign(season=season(df["month"]), origin_wx=C.weather_condition(df, "origin"),
                     dest_wx=C.weather_condition(df, "dest"))


def _f1_binary(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = np.asarray(y, dtype="int64"), np.asarray(pred, dtype="int64")
    tp = int(((y == 1) & (pred == 1)).sum())
    d = 2 * tp + int(((y == 0) & (pred == 1)).sum()) + int(((y == 1) & (pred == 0)).sum())
    return 2 * tp / d if d else 0.0


def group_report(df: pd.DataFrame, group_col: str, threshold: float, n_boot: int = N_BOOT,
                 seed: int = C.SEED, min_n: int = MIN_N) -> pd.DataFrame:
    """One row per group with at least ``min_n`` flights, sorted by ROC-AUC (highest first).

    Point estimates come from ``per_group_report``; intervals from ``bootstrap`` with a
    generator seeded by (seed, grouping, group position), so each group is reproducible.
    """
    base = per_group_report(df, group_col, threshold, min_n=min_n)
    gid = GROUPINGS.index(group_col) if group_col in GROUPINGS else len(GROUPINGS)
    rows = []
    for i, g in enumerate(base[group_col].tolist()):
        part = df[df[group_col] == g]
        y, s = part[C.TARGET].to_numpy(dtype="int64"), part["score"].to_numpy(dtype="float64")
        ci = bootstrap(y, s, threshold, n_boot, np.random.default_rng([seed, gid, i]))
        b = base.iloc[i]
        rows.append({"group": str(g), "n": int(b["n"]), "delay_rate": float(b["delay_rate"]),
                     "pred_rate": float((s >= threshold).mean()),
                     "roc_auc": float(b["roc_auc"]), "roc_lo": ci["roc_auc"][0], "roc_hi": ci["roc_auc"][1],
                     "pr_auc": float(b["pr_auc"]), "pr_lo": ci["pr_auc"][0], "pr_hi": ci["pr_auc"][1],
                     "f1": float(b["f1"]), "f1_lo": ci["f1"][0], "f1_hi": ci["f1"][1],
                     "baseline_f1": _f1_binary(y, part["pred_prev_leg_late"].to_numpy(dtype="int64"))})
    out = pd.DataFrame(rows, columns=["group", "n", "delay_rate", "pred_rate", "roc_auc", "roc_lo", "roc_hi",
                                      "pr_auc", "pr_lo", "pr_hi", "f1", "f1_lo", "f1_hi", "baseline_f1"])
    out = out.sort_values(["roc_auc", "group"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    out.insert(0, "grouping", group_col)
    return out


def overall_report(df: pd.DataFrame, threshold: float, n_boot: int = N_BOOT, seed: int = C.SEED) -> pd.DataFrame:
    """Whole test set: final model with intervals, and both baselines (point values)."""
    y, s = df[C.TARGET].to_numpy(dtype="int64"), df["score"].to_numpy(dtype="float64")
    m = metrics(y, s, threshold)
    ci = bootstrap(y, s, threshold, n_boot, np.random.default_rng([seed, 99]))
    rows = [{"model": "lgbm", **{k: m[k] for k in ("n", "delay_rate", "pred_rate", "f1", "pr_auc", "roc_auc")},
             "f1_ci": ci["f1"], "pr_auc_ci": ci["pr_auc"], "roc_auc_ci": ci["roc_auc"]}]
    for name, pred in (("prev_leg_late", df["pred_prev_leg_late"].to_numpy(dtype="float64")),
                       ("always_on_time", np.zeros(len(df)))):
        mb = metrics(y, pred, B.BINARY_THRESHOLD)
        rows.append({"model": name, **{k: mb[k] for k in ("n", "delay_rate", "pred_rate", "f1", "pr_auc", "roc_auc")}})
    return pd.DataFrame(rows)


# --- the 40 inspected flights (item 5) --------------------------------------------------


def select_inspection(pred: pd.DataFrame, threshold: float, seed: int = C.SEED) -> pd.DataFrame:
    """20 correct and 20 incorrect test predictions, picked by rule.

    Correct: 10 random TP, 10 random TN. Incorrect: the 5 most confident FP (highest score
    among on-time flights), the 5 most confident FN (lowest score among delayed flights),
    then 5 random FP and 5 random FN from the rest. Ties in score are broken by the file's
    sort order (the schema's sort key), and the random draws use one generator seeded once.
    """
    df = pred.sort_values(list(S.TEST_PREDICTIONS.sort_by), kind="mergesort").reset_index(drop=True)
    y = df[C.TARGET].to_numpy(dtype="int64")
    p = (df["score"].to_numpy() >= threshold).astype("int64")
    if not np.array_equal(p, df["pred"].to_numpy(dtype="int64")):
        raise C.InputError("saved pred differs from score >= the bundle's threshold")
    pos = {"TP": np.flatnonzero((y == 1) & (p == 1)), "TN": np.flatnonzero((y == 0) & (p == 0)),
           "FP": np.flatnonzero((y == 0) & (p == 1)), "FN": np.flatnonzero((y == 1) & (p == 0))}
    s = df["score"].to_numpy()
    fp_conf = pos["FP"][np.argsort(-s[pos["FP"]], kind="mergesort")][:5]
    fn_conf = pos["FN"][np.argsort(s[pos["FN"]], kind="mergesort")][:5]
    rng = np.random.default_rng(seed)
    picks = {"FP most confident": fp_conf, "FN most confident": fn_conf}
    for name, k in INSPECT_STRATA:
        if name in picks:
            continue
        kind = name.split()[0]
        pool = np.setdiff1d(pos[kind], picks.get(f"{kind} most confident", np.zeros(0, int)))
        if len(pool) < k:
            raise ValueError(f"only {len(pool)} {kind} rows for {name}")
        picks[name] = np.sort(rng.choice(pool, size=k, replace=False))
    parts = [df.iloc[picks[name]].assign(stratum=name) for name, _ in INSPECT_STRATA]
    return pd.concat(parts, ignore_index=True)


# --- validation scores (for the validation curves only) ---------------------------------


def validation_scores(bundle: Dict[str, Any], features_path: str) -> pd.DataFrame:
    """Validation rows with the final model's score; must reproduce the bundle's hash."""
    cols = list(dict.fromkeys(P.FEATURE_COLUMNS + [C.TARGET, "prev_leg_status"]))
    va = C.read_features(features_path, cols, C.VAL_START, C.VAL_END)
    C.guard_not_test(va)
    s = score_bundle(bundle, va)
    h = score_hash(s)
    if h != bundle["val_score_hash"]:
        raise C.InputError(f"validation scores hash {h[:12]}... differs from the bundle's "
                           f"({bundle['val_score_hash'][:12]}...)")
    return pd.DataFrame({C.TARGET: va[C.TARGET].to_numpy(dtype="int64"), "score": s,
                         "pred_prev_leg_late": B.prev_leg_late(va).astype("int64")})


# --- figures (item 6) -------------------------------------------------------------------


def _thin(*arrays: np.ndarray, k: int = 3000) -> List[np.ndarray]:
    n = len(arrays[0])
    if n <= k:
        return list(arrays)
    idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
    return [a[idx] for a in arrays]


def _binary_point(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp, fp = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 1)).sum())
    fn, tn = int(((y == 1) & (pred == 0)).sum()), int(((y == 0) & (pred == 0)).sum())
    return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def fig_pr_roc(splits: Dict[str, pd.DataFrame], threshold: float, out_dir: str) -> List[str]:
    plt = C.plt_setup()
    paths = []
    for kind in ("pr", "roc"):
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, d in splits.items():
            y, s = d[C.TARGET].to_numpy(), d["score"].to_numpy()
            col = C.SPLIT_COLOURS[name]
            m = metrics(y, s, threshold)
            bp = _binary_point(y, d["pred_prev_leg_late"].to_numpy())
            if kind == "pr":
                p, r, _ = precision_recall_curve(y, s)
                r, p = _thin(r, p)
                ax.plot(r, p, color=col, label=f"LightGBM, {name} (PR-AUC {m['pr_auc']:.3f})")
                ax.axhline(m["delay_rate"], color=col, ls=":", lw=1,
                           label=f"Always on time, {name} (= delay rate {m['delay_rate']:.3f})")
                ax.plot(bp["recall"], bp["precision"], "D", color=C.MODEL_COLOURS["prev_leg_late"],
                        mec=col, mew=1.5, ms=7, label=f"Prev-leg-late baseline, {name}")
            else:
                fpr, tpr, _ = roc_curve(y, s)
                fpr, tpr = _thin(fpr, tpr)
                ax.plot(fpr, tpr, color=col, label=f"LightGBM, {name} (ROC-AUC {m['roc_auc']:.3f})")
                ax.plot(bp["fpr"], bp["recall"], "D", color=C.MODEL_COLOURS["prev_leg_late"], mec=col, mew=1.5,
                        ms=7, label=f"Prev-leg-late baseline, {name}")
        if kind == "pr":
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall: validation and test")
            name = "model_m1_pr_curves.png"
        else:
            ax.plot([0, 1], [0, 1], color=C.MODEL_COLOURS["always_on_time"], ls=":", lw=1, label="Random / always on time")
            ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
            ax.set_title("ROC: validation and test"); name = "model_m2_roc_curves.png"
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.legend(fontsize=7, loc="best")
        paths.append(C.save(fig, out_dir, name, log))
    return paths


def f1_curve(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    d = p + r
    return t, np.divide(2 * p * r, d, out=np.zeros_like(d), where=d > 0)


def fig_f1_threshold(splits: Dict[str, pd.DataFrame], threshold: float, test_opt: float, out_dir: str) -> str:
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, d in splits.items():
        t, f1 = f1_curve(d[C.TARGET].to_numpy(), d["score"].to_numpy())
        t, f1 = _thin(t, f1)
        ax.plot(t, f1, color=C.SPLIT_COLOURS[name], label=f"LightGBM, {name}")
    ax.axvline(threshold, color=C.OKABE_ITO["black"], lw=1.2, label=f"Frozen threshold {threshold:.4f} (from validation)")
    ax.axvline(test_opt, color=C.OKABE_ITO["vermillion"], lw=1, ls="--",
               label=f"Test-optimal {test_opt:.4f} (information only, not used)")
    ax.set_xlabel("Decision threshold on the score"); ax.set_ylabel("F1"); ax.set_xlim(0, 1)
    ax.set_title("F1 vs. threshold"); ax.legend(fontsize=7)
    return C.save(fig, out_dir, "model_m3_f1_threshold.png", log)


def calibration_bins(y: np.ndarray, s: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins by score rank (ties split by row order): mean score vs. observed rate."""
    order = np.argsort(s, kind="mergesort")
    b = np.empty(len(s), dtype=int)
    b[order] = np.arange(len(s)) * bins // len(s)
    df = pd.DataFrame({"bin": b, "score": s, "y": y})
    return df.groupby("bin").agg(n=("y", "size"), mean_score=("score", "mean"), observed=("y", "mean")).reset_index()


def fig_calibration(test: pd.DataFrame, out_dir: str) -> Tuple[str, pd.DataFrame, float]:
    plt = C.plt_setup()
    y, s = test[C.TARGET].to_numpy(dtype="int64"), test["score"].to_numpy()
    cal = calibration_bins(y, s)
    brier = float(np.mean((s - y) ** 2))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color=C.MODEL_COLOURS["always_on_time"], ls=":", lw=1, label="Perfect calibration")
    ax.plot(cal["mean_score"], cal["observed"], "o-", color=C.SPLIT_COLOURS["test"], label="LightGBM, test")
    ax.set_xlabel("Mean score in bin"); ax.set_ylabel("Observed delay rate in bin")
    ax.set_title(f"Calibration on test (10 equal-count bins), Brier {brier:.4f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7)
    return C.save(fig, out_dir, "model_m4_calibration.png", log), cal, brier


def score_table(bundles: Dict[str, Dict[str, Any]], final: Dict[str, Any], overall: pd.DataFrame) -> pd.DataFrame:
    """Train / validation for every model from the bundles; test for the final model and baselines."""
    rows = []
    for m in ("logreg", "tree", "forest", "lgbm"):
        b = final if m == "lgbm" else bundles[m]
        for split, src in (("train", b["train_metrics"]), ("validation", b["val_metrics"])):
            pre = "train_" if split == "train" else "val_"
            rows.append({"model": m, "split": split, "f1": src[pre + "f1"], "pr_auc": src[pre + "pr_auc"],
                         "roc_auc": src[pre + "roc_auc"]})
    for name, m in final.get("baselines_validation", {}).items():
        rows.append({"model": name, "split": "validation", "f1": m["f1"], "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"]})
    for _, r in overall.iterrows():
        rows.append({"model": r["model"], "split": "test", "f1": r["f1"], "pr_auc": r["pr_auc"], "roc_auc": r["roc_auc"]})
    return pd.DataFrame(rows)


def fig_scores(scores: pd.DataFrame, delay_rates: Dict[str, float], out_dir: str) -> str:
    plt = C.plt_setup()
    models = ["logreg", "tree", "forest", "lgbm", "prev_leg_late", "always_on_time"]
    splits = ["train", "validation", "test"]
    style = {"train": dict(alpha=0.45, hatch="///"), "validation": dict(alpha=0.75, hatch=""),
             "test": dict(alpha=1.0, hatch="")}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    width = 0.26
    for ax, (metric, title) in zip(axes, (("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("f1", "F1 at the frozen threshold"))):
        for j, split in enumerate(splits):
            for i, m in enumerate(models):
                v = scores[(scores["model"] == m) & (scores["split"] == split)][metric]
                if v.empty:
                    continue
                x = i + (j - 1) * width
                ax.bar(x, float(v.iloc[0]), width, color=C.MODEL_COLOURS[m], edgecolor="black", lw=0.4, **style[split])
                ax.text(x, float(v.iloc[0]) + 0.01, f"{float(v.iloc[0]):.3f}", ha="center", va="bottom", fontsize=5.5,
                        rotation=90)
        if metric == "pr_auc":
            for split, ls in (("validation", "--"), ("test", ":")):
                ax.axhline(delay_rates[split], color="black", lw=0.8, ls=ls,
                           label=f"Delay rate, {split} ({delay_rates[split]:.3f})")
            ax.legend(fontsize=7, loc="upper left")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([C.MODEL_LABELS[m] for m in models], rotation=30, ha="right", fontsize=7)
        ax.set_ylim(0, 1.08); ax.set_title(title)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=(0.45, 0.45, 0.45, style[s]["alpha"]), edgecolor="black", hatch=style[s]["hatch"], label=s)
               for s in splits]
    axes[2].legend(handles=handles, title="split (shade)", fontsize=7, loc="upper right")
    fig.suptitle("Scores by model and split. Train: scored on a random 1M-row sample of the training rows (D-024); "
                 "test: only the final model and the baselines (single test run)", fontsize=9)
    return C.save(fig, out_dir, "model_m5_scores.png", log)


def fig_groups(reports: Dict[str, pd.DataFrame], out_dir: str) -> str:
    plt = C.plt_setup()
    order = ["carrier", "origin", "dep_hour_local", "season", "prev_leg_status", "origin_wx", "dest_wx"]
    heights = {g: max(len(reports[g]), 2) for g in order}
    fig = plt.figure(figsize=(19, 17))
    gs = fig.add_gridspec(2, 4, height_ratios=[max(heights[g] for g in order[:3]), max(heights[g] for g in order[3:])],
                          wspace=0.75, hspace=0.12, top=0.95, bottom=0.04, left=0.07, right=0.98)
    slots = [gs[0, 0], gs[0, 1], gs[0, 2], gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3]]
    for g, slot in zip(order, slots):
        r = reports[g]
        if g in CLOCK_ORDER:                                         # D-028 rev 2: hours in clock order
            r = r.assign(_k=r["group"].astype(int)).sort_values("_k").drop(columns="_k")
        r = r.iloc[::-1].reset_index(drop=True)                      # first row at the top
        ax = fig.add_subplot(slot)
        yy = np.arange(len(r))
        ax.errorbar(r["roc_auc"], yy + 0.2, xerr=[r["roc_auc"] - r["roc_lo"], r["roc_hi"] - r["roc_auc"]], fmt="o",
                    color=C.OKABE_ITO["blue"], ms=4, capsize=2, label="ROC-AUC")
        ax.errorbar(r["f1"], yy, xerr=[r["f1"] - r["f1_lo"], r["f1_hi"] - r["f1"]], fmt="s",
                    color=C.OKABE_ITO["green"], ms=3.5, capsize=2, label="F1")
        ax.hlines(yy - 0.2, r["delay_rate"], r["pr_auc"], color=C.OKABE_ITO["orange"], lw=1.2)
        ax.plot(r["delay_rate"], yy - 0.2, "|", color=C.OKABE_ITO["black"], ms=7, label="Delay rate (always on time)")
        ax.errorbar(r["pr_auc"], yy - 0.2, xerr=[r["pr_auc"] - r["pr_lo"], r["pr_hi"] - r["pr_auc"]], fmt="D",
                    color=C.OKABE_ITO["orange"], ms=3.5, capsize=2, label="PR-AUC (line from the delay rate)")
        ax.set_yticks(yy); ax.set_yticklabels([f"{a} (n={n:,})" for a, n in zip(r["group"], r["n"])], fontsize=6.5)
        ax.set_xlim(0, 1); ax.set_title(GROUP_LABELS[g], fontsize=9)
        handles, labels = ax.get_legend_handles_labels()
    lax = fig.add_subplot(gs[0, 3])                                  # the empty slot holds the legend (D-028 rev 2)
    lax.axis("off")
    lax.legend(handles, labels, loc="center", fontsize=9, frameon=False,
               title="95% bootstrap intervals;\ngroups under 1,000 flights dropped")
    fig.suptitle("Final model on test by group: sorted by ROC-AUC (hours in clock order)", y=0.985)
    return C.save(fig, out_dir, "model_m6_groups.png", log)


def fig_confusion(test: pd.DataFrame, threshold: float, out_dir: str) -> Tuple[str, Dict[str, Dict[str, int]]]:
    plt = C.plt_setup()
    y = test[C.TARGET].to_numpy(dtype="int64")
    cms = {"lgbm": _binary_point(y, test["pred"].to_numpy(dtype="int64")),
           "prev_leg_late": _binary_point(y, test["pred_prev_leg_late"].to_numpy(dtype="int64"))}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (m, c) in zip(axes, cms.items()):
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        row = mat / mat.sum(axis=1, keepdims=True)
        ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}\n({row[i, j]:.1%} of row)", ha="center", va="center", fontsize=8,
                        color="white" if row[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["predicted on time", "predicted delayed"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["on time", "delayed (15+ min)"])
        ax.grid(False)
        sub = f"threshold {threshold:.4f}" if m == "lgbm" else "late if previous leg late"
        ax.set_title(f"{C.MODEL_LABELS[m]} ({sub})", fontsize=9)
    fig.suptitle("Confusion matrices on test")
    return C.save(fig, out_dir, "model_m9_confusion.png", log), cms


# --- main -------------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", default=S.TEST_PREDICTIONS.path)
    ap.add_argument("--model", default=C.FINAL_BUNDLE)
    ap.add_argument("--models-dir", default=C.MODELS_DIR)
    ap.add_argument("--features", default=S.FEATURES.path)
    ap.add_argument("--out-dir", default=C.FIG_DIR)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--min-n", type=int, default=MIN_N)
    ap.add_argument("--expect-predictions-hash", default=C.EXPECTED_PREDICTIONS_HASH)
    ap.add_argument("--expect-val-hash", default=C.EXPECTED_VAL_SCORE_HASH)
    ap.add_argument("--expect-features-sha", default=C.EXPECTED_FEATURES_SHA)
    args = ap.parse_args(argv)
    t0 = time.time()
    log_path = C.setup_logging("model_analysis", [log, logging.getLogger("evaluate")])

    pred, bundle = C.load_checked_inputs(args.predictions, args.model, args.features, {
        "predictions": args.expect_predictions_hash, "val_score": args.expect_val_hash,
        "features": args.expect_features_sha})
    t = float(bundle["threshold"])
    log.info("inputs checked: test_predictions %d rows (hash %s), final bundle %s %s, threshold %.6f, "
             "validation score hash %s, features sha %s", len(pred), args.expect_predictions_hash, bundle["model"],
             bundle["params"], t, bundle["val_score_hash"], bundle["features_file_sha256"])

    test = add_group_columns(C.join_test_features(pred, args.features, GROUP_INPUTS))
    if not np.array_equal((test["score"].to_numpy() >= t).astype(int), test["pred"].to_numpy(dtype=int)):
        raise C.InputError("saved pred differs from score >= the bundle's threshold")
    log.info("joined %d test rows to features (one-to-one, labels equal)", len(test))

    overall = overall_report(test, t, args.n_boot)
    log.info("overall test scores (from the saved predictions; final model with 95%% bootstrap intervals, "
             "%d resamples):\n%s", args.n_boot, C.table(overall))

    reports = {}
    for g in GROUPINGS:
        if g == "season":
            log.info(SEASON_NOTE)
        reports[g] = group_report(test, g, t, args.n_boot, min_n=args.min_n)
        log.info("final model on test by %s (sorted by ROC-AUC; PR-AUC next to the delay rate):\n%s", g,
                 C.table(reports[g]))
    for g in ("origin_wx", "dest_wx"):
        log.info("%s label counts (all test rows): %s", g, test[g].value_counts().sort_index().to_dict())

    inspect = select_inspection(pred, t)
    log.info("40 inspected flights (picked by rule, D-028 item 5; SHAP reasons in the shap_analysis log):\n%s",
             C.table(inspect[["stratum", *S.FLIGHT_KEY, C.TARGET, "score", "pred"]]))

    va = validation_scores(bundle, args.features)
    log.info("validation rows %d scored with the final bundle; hash matches the bundle (%s)", len(va),
             bundle["val_score_hash"][:12])
    splits = {"validation": va, "test": test[[C.TARGET, "score", "pred_prev_leg_late"]]}
    for name, d in splits.items():
        m = metrics(d[C.TARGET], d["score"], t)
        bp = _binary_point(d[C.TARGET].to_numpy(), d["pred_prev_leg_late"].to_numpy())
        log.info("%s: delay rate %.4f, final F1 %.4f / PR-AUC %.4f / ROC-AUC %.4f; prev-leg-late precision %.4f, "
                 "recall %.4f, FPR %.4f", name, m["delay_rate"], m["f1"], m["pr_auc"], m["roc_auc"],
                 bp["precision"], bp["recall"], bp["fpr"])

    paths = fig_pr_roc(splits, t, args.out_dir)
    test_opt = choose_threshold(test[C.TARGET], test["score"])
    f1_opt = metrics(test[C.TARGET], test["score"], test_opt)["f1"]
    log.info("F1 at the frozen threshold %.6f: validation %.4f, test %.4f. Test-optimal threshold %.6f gives test F1 "
             "%.4f (information only, not used; D-028 item 6)", t, metrics(va[C.TARGET], va["score"], t)["f1"],
             overall.loc[0, "f1"], test_opt, f1_opt)
    paths.append(fig_f1_threshold(splits, t, test_opt, args.out_dir))
    p, cal, brier = fig_calibration(test, args.out_dir)
    paths.append(p)
    va_brier = float(np.mean((va["score"].to_numpy() - va[C.TARGET].to_numpy()) ** 2))
    log.info("calibration on test (10 equal-count bins), Brier %.4f (validation %.4f):\n%s", brier, va_brier, C.table(cal))

    bundles = {m: load_bundle(path) for m, path in C.bundle_paths(args.models_dir).items()}
    scores = score_table(bundles, bundle, overall)
    log.info("scores by model and split (train/validation from the bundles; test from the saved predictions):\n%s",
             C.table(scores))
    rates = {"validation": float(va[C.TARGET].mean()), "test": float(test[C.TARGET].astype(int).mean())}
    paths.append(fig_scores(scores, rates, args.out_dir))
    paths.append(fig_groups(reports, args.out_dir))
    p, cms = fig_confusion(test, t, args.out_dir)
    paths.append(p)
    log.info("confusion matrices on test: %s", cms)
    log.info("done in %.1f min; %d figures; log %s", (time.time() - t0) / 60, len(paths), log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
