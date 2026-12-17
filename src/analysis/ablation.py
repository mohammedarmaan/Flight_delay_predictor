"""Validation-only ablation of the final LightGBM's tail-linked previous-leg features (D-030).

Three refits on all training rows with the final settings (``lgbm_params(255, 3000)``;
early stopping on validation PR-AUC, at most 3,000 rounds, patience 100, as in D-024):

* **A** control, all 56 features: must reproduce the bundle's validation score hash, which
  proves this mirror of ``train.fit_model``'s LightGBM branch matches Armaan's training;
* **B** without ``sched_turnaround_min``;
* **C** without ``prev_leg_status``, ``prev_leg_known_delay_min`` and ``sched_turnaround_min``;
* **A'** all features with another seed (6221): the fitting noise from LightGBM's 80% feature
  and bagging sampling, which the paired bootstrap does not cover (Armaan's approval note 1).

Measured on validation only: PR-AUC, ROC-AUC, F1 at each refit's own validation threshold
(and at the frozen 0.2731), paired bootstrap 95% intervals of B - A and C - A (the same
1,000 resamples of validation rows for every model, seed 6220), and ROC-AUC by hour and by
``prev_leg_status``. No refit becomes the final model and none is scored on test; the test
rows are never read. Output: ``logs/ablation_<YYYYmmdd-HHMM>.log`` and
``reports/figures/model_m10_ablation.png``. No model file is saved.

Run from the repo root: ``.venv/bin/python -m src.analysis.ablation``
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src import schemas as S
from src.analysis import common as C
from src.analysis.model_analysis import SortedScores
from src.model import prep as P
from src.model.evaluate import choose_threshold, metrics, per_group_report
from src.model.split import load_splits
from src.model.train import Settings, lgbm_params, load_bundle, score_hash

log = logging.getLogger("ablation")

TAIL_LINKED = ("prev_leg_status", "prev_leg_known_delay_min", "sched_turnaround_min")
VARIANTS: Dict[str, Tuple[str, ...]] = {"A": (), "B": ("sched_turnaround_min",), "C": TAIL_LINKED}
VARIANT_LABELS = {"A": "A: all 56 features (control)", "A2": "A': all 56 features, seed 6221 (noise check)",
                  "B": "B: without sched_turnaround_min", "C": "C: without the 3 tail-linked features"}
NOISE_SEED = 6221             # Armaan's D-030 approval note 1: fitting noise from feature/bagging sampling
N_BOOT = 1000
DECISION_MARGIN = 0.01        # D-030 item 3: B may lose at most this much validation PR-AUC


def feature_subset(drop: Sequence[str]) -> Tuple[List[int], List[str], List[int]]:
    """Kept column positions in ``P.FEATURE_COLUMNS``, their names, and the categorical
    positions *within the kept columns* (the string columns that remain)."""
    unknown = set(drop) - set(P.FEATURE_COLUMNS)
    if unknown:
        raise ValueError(f"not feature columns: {sorted(unknown)}")
    keep = [i for i, c in enumerate(P.FEATURE_COLUMNS) if c not in drop]
    names = [P.FEATURE_COLUMNS[i] for i in keep]
    cats = [names.index(P.FEATURE_COLUMNS[i]) for i in P.STRING_IDX if P.FEATURE_COLUMNS[i] not in drop]
    return keep, names, cats


def fit_lgbm(X: np.ndarray, y: np.ndarray, Xva: np.ndarray, yva: np.ndarray, names: List[str], cat_idx: List[int],
             cfg: Settings, num_leaves: int = 255, min_child_samples: int = 3000,
             seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
    """``train.fit_model``'s LightGBM branch with a chosen feature list (same calls, same order).

    ``seed`` replaces the D-024 seed only for the noise check (A'); ``None`` keeps it.
    """
    import lightgbm as lgb
    params = lgbm_params(num_leaves, min_child_samples)
    if seed is not None:
        params = {**params, "seed": seed}
    dtrain = lgb.Dataset(X, y, feature_name=names, categorical_feature=cat_idx, free_raw_data=True)
    dval = lgb.Dataset(Xva, yva, reference=dtrain)
    evals: Dict[str, Any] = {}
    booster = lgb.train(params, dtrain, num_boost_round=cfg.lgbm_max_rounds,
                        valid_sets=[dval], valid_names=["validation"],
                        callbacks=[lgb.early_stopping(cfg.lgbm_patience, verbose=False), lgb.record_evaluation(evals)])
    curve = [float(v) for v in evals["validation"]["average_precision"]]
    return booster, {"best_iteration": int(booster.best_iteration), "rounds": len(curve)}


def predict(booster: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(booster.predict(X, num_iteration=booster.best_iteration), dtype="float64")


def paired_bootstrap(y: np.ndarray, scores: Dict[str, np.ndarray], thresholds: Dict[str, float], n_boot: int,
                     seed: int = C.SEED, ref: str = "A") -> pd.DataFrame:
    """95% intervals of each model's (F1, PR-AUC, ROC-AUC) and of its difference to ``ref``.

    Every resample draws validation rows with replacement once and applies the same row
    counts to every model (paired), so the differences are not inflated by resampling noise.
    """
    sorted_ = {k: SortedScores(y, s, thresholds[k]) for k, s in scores.items()}
    n = len(y)
    rng = np.random.default_rng([seed, 30])
    vals = {k: np.empty((n_boot, 3)) for k in scores}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        for k, srt in sorted_.items():
            vals[k][b] = srt.metrics(w[srt.order])
    rows = []
    names = ("f1", "pr_auc", "roc_auc")
    for k, srt in sorted_.items():
        point = srt.metrics()
        for j, m in enumerate(names):
            lo, hi = np.percentile(vals[k][:, j], [2.5, 97.5])
            d = vals[k][:, j] - vals[ref][:, j]
            dpoint = point[j] - sorted_[ref].metrics()[j]
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            rows.append({"model": k, "metric": m, "value": point[j], "lo": lo, "hi": hi,
                         f"diff_vs_{ref}": dpoint, "diff_lo": dlo, "diff_hi": dhi})
    return pd.DataFrame(rows)


def verdict(boot: pd.DataFrame, margin: float = DECISION_MARGIN) -> str:
    """D-030 item 3, fixed before the run."""
    d = float(boot[(boot["model"] == "B") & (boot["metric"] == "pr_auc")]["diff_vs_A"].iloc[0])
    noise = boot[(boot["model"] == "A2") & (boot["metric"] == "pr_auc")]["diff_vs_A"]
    if len(noise):
        log.info("fitting noise (A' - A, another seed, all features): validation PR-AUC %+.4f; B - A is %.1f times "
                 "that", float(noise.iloc[0]), abs(d / float(noise.iloc[0])) if float(noise.iloc[0]) else float("inf"))
    if -d <= margin:
        return (f"B loses {-d:.4f} validation PR-AUC (<= {margin}): the headline stays, with the tail-number caveat "
                "as a limitation and B's numbers as support (D-030 item 3)")
    return (f"B loses {-d:.4f} validation PR-AUC (> {margin}): the report says the model's lead partly rests on a "
            "feature that may carry post-cutoff information, and gives B's validation numbers next to the final "
            "model's (D-030 item 3)")


def load_train_validation(features_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train and validation rows (test filtered out while reading), as ``train.load_data`` does."""
    cols = list(dict.fromkeys(P.FEATURE_COLUMNS + [C.TARGET]))
    splits = load_splits(cols, include_test=False, path=features_path)
    tr, va = splits["train"], splits["validation"]
    C.guard_not_test(tr)
    C.guard_not_test(va)
    return tr, va


def fig_ablation(boot: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    colours = {"A": C.OKABE_ITO["blue"], "A2": C.OKABE_ITO["sky"], "B": C.OKABE_ITO["orange"],
               "C": C.OKABE_ITO["vermillion"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (m, title) in zip(axes, (("pr_auc", "Validation PR-AUC"), ("roc_auc", "Validation ROC-AUC"))):
        d = boot[boot["metric"] == m].reset_index(drop=True)
        for i, r in d.iterrows():
            ax.errorbar(r["value"], i, xerr=[[r["value"] - r["lo"]], [r["hi"] - r["value"]]], fmt="o", capsize=3,
                        color=colours[r["model"]])
        labels = [VARIANT_LABELS[r["model"]] + ("" if r["model"] == "A" else
                  f"\nΔ vs A {r['diff_vs_A']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}]") for _, r in d.iterrows()]
        ax.set_yticks(range(len(d))); ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_ylim(-0.6, len(d) - 0.4); ax.invert_yaxis(); ax.set_title(title)
        lo, hi = d["lo"].min(), d["hi"].max()
        ax.set_xlim(lo - (hi - lo) * 0.25, hi + (hi - lo) * 0.25)
    fig.suptitle("Ablation of the tail-linked previous-leg features (validation only; paired 95% bootstrap intervals)",
                 fontsize=9)
    fig.tight_layout()
    return C.save(fig, out_dir, "model_m10_ablation.png", log)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=C.FINAL_BUNDLE)
    ap.add_argument("--features", default=S.FEATURES.path)
    ap.add_argument("--log-dir", default=C.LOG_DIR)
    ap.add_argument("--out-dir", default=C.FIG_DIR)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--max-rounds", type=int, default=None, help="tests only")
    ap.add_argument("--patience", type=int, default=None, help="tests only")
    ap.add_argument("--expect-val-hash", default=C.EXPECTED_VAL_SCORE_HASH)
    ap.add_argument("--expect-features-sha", default=C.EXPECTED_FEATURES_SHA)
    args = ap.parse_args(argv)
    t0 = time.time()
    log_path = C.setup_logging("ablation", [log, logging.getLogger("evaluate")], args.log_dir)
    cfg = Settings()
    if args.max_rounds:
        cfg = Settings(lgbm_max_rounds=args.max_rounds, lgbm_patience=args.patience or cfg.lgbm_patience)

    bundle = load_bundle(args.model)
    C.check_bundle(bundle, args.features, args.expect_val_hash, args.expect_features_sha)
    tr, va = load_train_validation(args.features)
    cats = P.fit_categories(tr)
    if cats != bundle["categories"]:
        raise C.InputError("training categories differ from the bundle's")
    X, y = P.to_matrix(tr, cats), tr[C.TARGET].to_numpy(dtype="int64")
    Xva, yva = P.to_matrix(va, cats), va[C.TARGET].to_numpy(dtype="int64")
    log.info("D-030 ablation: train %d rows, validation %d rows (test not read); final settings %s; "
             "max rounds %d, patience %d", len(X), len(Xva), bundle["params"], cfg.lgbm_max_rounds, cfg.lgbm_patience)
    del tr

    scores, thresholds, fits = {}, {}, []
    runs = [(k, drop, None) for k, drop in VARIANTS.items()] + [("A2", (), NOISE_SEED)]
    for k, drop, seed in runs:
        keep, names, cat_idx = feature_subset(drop)
        t1 = time.time()
        Xk = X if len(keep) == X.shape[1] else X[:, keep]
        booster, extra = fit_lgbm(Xk, y, Xva[:, keep], yva, names, cat_idx, cfg,
                                  bundle["params"]["num_leaves"], bundle["params"]["min_child_samples"], seed)
        del Xk
        s = predict(booster, Xva[:, keep])
        h = score_hash(s)
        thresholds[k] = choose_threshold(yva, s)
        scores[k] = s
        m = metrics(yva, s, thresholds[k])
        fits.append({"model": k, "features": len(names), "dropped": ", ".join(drop) or "-", "seed": seed or 6220,
                     "best_iteration": extra["best_iteration"], "rounds": extra["rounds"],
                     "threshold": thresholds[k], "f1": m["f1"], "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                     "f1_at_frozen": metrics(yva, s, float(bundle["threshold"]))["f1"],
                     "val_score_hash": h, "fit_min": round((time.time() - t1) / 60, 1)})
        log.info("%s: %d features, best round %d of %d, validation PR-AUC %.4f, ROC-AUC %.4f, F1 %.4f at its "
                 "threshold %.4f (F1 %.4f at the frozen %.4f), hash %s, %.1f min", VARIANT_LABELS[k], len(names),
                 extra["best_iteration"], extra["rounds"], m["pr_auc"], m["roc_auc"], m["f1"], thresholds[k],
                 fits[-1]["f1_at_frozen"], float(bundle["threshold"]), h[:12], fits[-1]["fit_min"])
        if k == "A":
            if h != bundle["val_score_hash"]:
                raise C.InputError(f"control A's validation scores (hash {h[:12]}...) do not reproduce the bundle "
                                   f"({bundle['val_score_hash'][:12]}...): the mirror differs from fit_model")
            log.info("control A reproduces the final bundle's validation score hash: the mirror equals fit_model")
        del booster

    log.info("refits:\n%s", C.table(pd.DataFrame(fits)))
    boot = paired_bootstrap(yva, scores, thresholds, args.n_boot)
    log.info("paired bootstrap (%d resamples of %d validation rows, seed %d):\n%s", args.n_boot, len(yva), C.SEED,
             C.table(boot))
    log.info("verdict: %s", verdict(boot))

    frame = va[["dep_hour_local", "prev_leg_status"]].reset_index(drop=True).assign(**{C.TARGET: yva})
    for g in ("dep_hour_local", "prev_leg_status"):
        parts = []
        for k in ("A", "B", "C"):
            r = per_group_report(frame.assign(score=scores[k]), g, thresholds[k])
            parts.append(r[[g, "n", "delay_rate", "roc_auc"]].rename(columns={"roc_auc": f"roc_{k}"}))
        t = parts[0].merge(parts[1][[g, "roc_B"]], on=g).merge(parts[2][[g, "roc_C"]], on=g)
        t["B_minus_A"], t["C_minus_A"] = t["roc_B"] - t["roc_A"], t["roc_C"] - t["roc_A"]
        log.info("validation ROC-AUC by %s:\n%s", g, C.table(t))
    fig_ablation(boot, args.out_dir)
    log.info("done in %.1f min; log %s", (time.time() - t0) / 60, log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
