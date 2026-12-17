"""Train, tune and choose the final model (Step 4; D-024).

Four models are tuned on validation PR-AUC over small grids (D-024 item 3):

* logistic regression on a fixed 1M-row training subsample (raised to 3M if its size
  learning curve still gains more than 0.005 PR-AUC from 50% to 100%);
* a decision tree and LightGBM on all training rows;
* a random forest on a fixed 3M-row subsample.

Subsamples are the first rows of the D-023 permutation (seed 6220), so the 1M is inside
the 3M. If a model's best setting is on an edge of its grid, the grid is extended once
in that direction. The final model has the best validation PR-AUC; within 0.002 the
simpler model wins (logistic regression < tree < forest < LightGBM). Its threshold is
chosen on validation (D-023) and frozen, and it must beat both baselines on validation
F1 and PR-AUC.

The test set is never read here: only ``src.model.test_run`` loads it.

Run from the repo root: ``python -m src.model.train [--smoke]``
Reads   data/features/features.parquet (train and validation rows only)
Writes  models/<model>.joblib (each tuned model) and models/final_model.joblib
        reports/figures/train_*.png
Logs    logs/train_<YYYYmmdd-HHMM>.log
``--smoke`` runs the whole pipeline on 100k training and 50k validation rows with fewer
trees, and writes its models and figures under logs/ instead.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src import schemas as S
from src.model import baselines as B
from src.model import prep as P
from src.model.evaluate import (LEARNING_CURVE_FRACTIONS, SEED, TARGET, choose_threshold, metrics,
                                nested_subsamples)
from src.model.split import load_splits

log = logging.getLogger("train")

MODELS = ("logreg", "tree", "forest", "lgbm")           # also the simplicity order (D-024 item 4)
TIE_MARGIN = 0.002
TRAIN_SCORE_CAP = 1_000_000                             # train scores on at most 1M seen rows
GAP_FLAG = 0.05                                         # train-validation PR-AUC gap to explain
LR_ROWS, LR_ROWS_RAISED, LR_RAISE_GAIN = 1_000_000, 3_000_000, 0.005
FOREST_ROWS = 3_000_000
FOREST_TREES = 300
LGBM_THREADS = 8
LGBM_MAX_ROUNDS, LGBM_PATIENCE = 3000, 100

GRIDS: Dict[str, Dict[str, list]] = {                   # values in increasing order
    "logreg": {"C": [0.01, 0.1, 1, 10]},
    "tree": {"max_depth": [6, 8, 10, 12, 14, 16, 20], "min_samples_leaf": [100, 1000]},
    "forest": {"max_features": ["sqrt", 0.3], "min_samples_leaf": [20, 50, 200]},
    "lgbm": {"num_leaves": [63, 127, 255], "min_child_samples": [100, 1000]},
}
# One step past each edge, (below the first value, above the last) (D-024 item 3).
# For the forest, "sqrt" of 56 features is 7 (0.125), so 0.08 is the step below it.
EXTEND: Dict[str, Dict[str, Tuple[Any, Any]]] = {
    "logreg": {"C": (0.001, 100)},
    "tree": {"max_depth": (4, 24), "min_samples_leaf": (30, 3000)},
    "forest": {"max_features": (0.08, 0.5), "min_samples_leaf": (10, 500)},
    "lgbm": {"num_leaves": (31, 511), "min_child_samples": (30, 3000)},
}


# --- grid logic (pure; tested on toy scores) -----------------------------------------


def grid_settings(grid: Dict[str, list]) -> List[Dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def best_result(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Highest ``val_pr_auc``; on a tie the earlier setting (grid order) wins."""
    best = results[0]
    for r in results[1:]:
        if r["val_pr_auc"] > best["val_pr_auc"]:
            best = r
    return best


def edge_extension(best: Dict[str, Any], grid: Dict[str, list],
                   extend: Dict[str, Tuple[Any, Any]]) -> List[Dict[str, Any]]:
    """Settings one step past each grid edge that ``best`` sits on (the other values kept)."""
    out = []
    for p, values in grid.items():
        if len(values) < 2:
            continue
        if best[p] == values[0]:
            out.append({**best, p: extend[p][0]})
        elif best[p] == values[-1]:
            out.append({**best, p: extend[p][1]})
    return out


def choose_final(val_pr_auc: Dict[str, float], margin: float = TIE_MARGIN,
                 order: Sequence[str] = MODELS) -> str:
    """Best validation PR-AUC; any model within ``margin`` of it that is simpler wins."""
    top = max(val_pr_auc.values())
    close = [m for m in order if m in val_pr_auc and top - val_pr_auc[m] <= margin + 1e-12]
    return close[0]


def subsample(perm: np.ndarray, k: int) -> np.ndarray:
    """The first ``k`` positions of the D-023 permutation, sorted (nested across ``k``)."""
    return np.sort(perm[: min(k, len(perm))])


def eval_positions(pos: np.ndarray, cap: int = TRAIN_SCORE_CAP, seed: int = SEED) -> np.ndarray:
    """At most ``cap`` of the training positions a model saw, for its train scores."""
    if len(pos) <= cap:
        return pos
    return pos[np.sort(np.random.default_rng(seed).permutation(len(pos))[:cap])]


def score_hash(score: np.ndarray) -> str:
    """Content hash of a score vector (cross-machine check, D-024 item 8)."""
    from src.weather.clean import content_hash
    return content_hash(pd.DataFrame({"score": np.asarray(score, dtype="float64")}))


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# --- fitting --------------------------------------------------------------------------


@dataclass
class Settings:
    forest_trees: int = FOREST_TREES
    lgbm_max_rounds: int = LGBM_MAX_ROUNDS
    lgbm_patience: int = LGBM_PATIENCE
    lr_max_iter: int = 1000


def lgbm_params(num_leaves: int, min_child_samples: int) -> Dict[str, Any]:
    """LightGBM settings (D-024 item 3), deterministic for a fixed thread count."""
    return {
        "objective": "binary", "learning_rate": 0.05, "num_leaves": num_leaves,
        "min_child_samples": min_child_samples, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "seed": SEED, "deterministic": True, "force_col_wise": True,
        "num_threads": LGBM_THREADS, "metric": "average_precision", "verbose": -1,
    }


def fit_model(model: str, params: Dict[str, Any], X: np.ndarray, y: np.ndarray,
              Xva: np.ndarray, yva: np.ndarray, cfg: Settings) -> Tuple[Any, Dict[str, Any]]:
    """Fit one setting. Returns the estimator and extras (LightGBM: rounds and curve)."""
    if model == "logreg":
        est = P.logreg_pipeline(C=params["C"], max_iter=cfg.lr_max_iter)
        est.fit(X, y)
        return est, {"n_iter": int(est[-1].n_iter_[0])}
    if model == "tree":
        from sklearn.tree import DecisionTreeClassifier
        est = DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                     random_state=SEED)
        return est.fit(X, y), {"leaves": int(est.get_n_leaves())}
    if model == "forest":
        from sklearn.ensemble import RandomForestClassifier
        est = RandomForestClassifier(n_estimators=cfg.forest_trees, max_features=params["max_features"],
                                     min_samples_leaf=params["min_samples_leaf"], n_jobs=-1, random_state=SEED)
        return est.fit(X, y), {}
    if model == "lgbm":
        import lightgbm as lgb
        dtrain = lgb.Dataset(X, y, feature_name=P.FEATURE_COLUMNS, categorical_feature=P.STRING_IDX,
                             free_raw_data=True)
        dval = lgb.Dataset(Xva, yva, reference=dtrain)
        evals: Dict[str, Any] = {}
        booster = lgb.train(lgbm_params(params["num_leaves"], params["min_child_samples"]), dtrain,
                            num_boost_round=cfg.lgbm_max_rounds, valid_sets=[dval], valid_names=["validation"],
                            callbacks=[lgb.early_stopping(cfg.lgbm_patience, verbose=False),
                                       lgb.record_evaluation(evals)])
        curve = [float(v) for v in evals["validation"]["average_precision"]]
        return booster, {"best_iteration": int(booster.best_iteration), "rounds": len(curve), "val_ap_curve": curve}
    raise ValueError(f"unknown model {model!r}")


FOREST_PREDICT_CHUNK = 50_000


def forest_predict(est: Any, X: np.ndarray, chunk: int = FOREST_PREDICT_CHUNK) -> np.ndarray:
    """Mean of the trees' class-1 probabilities, summed in tree order (bit-for-bit repeatable).

    scikit-learn's ``predict_proba`` with ``n_jobs`` adds the trees in whatever order the
    threads finish, so its last bits vary between runs and the score hash would too.
    Here the parallelism is over row chunks, and each chunk adds the trees in order.
    """
    from joblib import Parallel, delayed
    X = np.asarray(X, dtype="float32")

    def one(lo: int) -> np.ndarray:
        part = X[lo: lo + chunk]
        acc = np.zeros(len(part), dtype="float64")
        for tree in est.estimators_:
            acc += tree.predict_proba(part, check_input=False)[:, 1]
        return acc / len(est.estimators_)

    parts = Parallel(n_jobs=-1, prefer="threads")(delayed(one)(lo) for lo in range(0, len(X), chunk))
    return np.concatenate(parts) if parts else np.zeros(0)


def predict(model: str, est: Any, X: np.ndarray) -> np.ndarray:
    if model == "lgbm":
        return np.asarray(est.predict(X, num_iteration=est.best_iteration), dtype="float64")
    if model == "forest":
        return forest_predict(est, X)
    return np.asarray(est.predict_proba(X)[:, 1], dtype="float64")


def score_bundle(bundle: Dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Scores of a saved bundle on a features frame (used by the test run)."""
    return predict(bundle["model"], bundle["estimator"], P.to_matrix(df, bundle["categories"]))


# --- one model: grid, extension, size curve -------------------------------------------


@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray


def _rows(X: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return X if len(pos) == len(X) else X[pos]


def evaluate_fit(model: str, est: Any, data: Data, pos: np.ndarray) -> Dict[str, Any]:
    """Train (at most 1M seen rows) and validation metrics at the validation threshold."""
    s_va = predict(model, est, data.Xva)
    t = choose_threshold(data.yva, s_va)
    ev = eval_positions(pos)
    s_tr = predict(model, est, _rows(data.X, ev))
    m_tr, m_va = metrics(data.y[ev], s_tr, t), metrics(data.yva, s_va, t)
    out = {"threshold": t, "val_score": s_va}
    out.update({f"train_{k}": m_tr[k] for k in ("f1", "pr_auc", "roc_auc")})
    out.update({f"val_{k}": m_va[k] for k in ("f1", "pr_auc", "roc_auc")})
    return out


def _fmt(params: Dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def tune(model: str, data: Data, pos: np.ndarray, cfg: Settings) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run the grid (plus one edge extension). Returns every result and the best fit."""
    X, y = _rows(data.X, pos), data.y[pos]
    results: List[Dict[str, Any]] = []
    fits: Dict[int, Any] = {}

    def run(settings: List[Dict[str, Any]], stage: str) -> None:
        for params in settings:
            t0 = time.time()
            est, extra = fit_model(model, params, X, y, data.Xva, data.yva, cfg)
            secs = time.time() - t0
            ev = evaluate_fit(model, est, data, pos)
            r = {"model": model, "stage": stage, "params": params, "n_train": len(pos), "fit_s": round(secs, 1),
                 **{k: v for k, v in extra.items() if k != "val_ap_curve"}, **ev}
            r["val_ap_curve"] = extra.get("val_ap_curve")
            results.append(r)
            # keep only the current best estimator in memory (forests can be several GB)
            if best_result(results) is r:
                fits.clear()
                fits[id(r)] = est
                for other in results[:-1]:                # validation scores: the best fit's only
                    other["val_score"] = None
            else:
                r["val_score"] = None
            del est
            log.info("%s [%s] %s: fit %.0fs, train PR-AUC %.4f, val PR-AUC %.4f, val ROC-AUC %.4f, val F1 %.4f%s",
                     model, stage, _fmt(params), secs, r["train_pr_auc"], r["val_pr_auc"], r["val_roc_auc"],
                     r["val_f1"], f", best round {r['best_iteration']} of {r['rounds']}" if model == "lgbm" else "")

    run(grid_settings(GRIDS[model]), "grid")
    ext = [s for s in edge_extension(best_result(results)["params"], GRIDS[model], EXTEND[model])
           if s not in [r["params"] for r in results]]
    if ext:
        log.info("%s: best setting is on a grid edge, extending once: %s", model, [_fmt(s) for s in ext])
        run(ext, "edge extension")
    best = best_result(results)
    log.info("%s: best %s (val PR-AUC %.4f)", model, _fmt(best["params"]), best["val_pr_auc"])
    return results, {"result": best, "estimator": fits[id(best)]}


def size_curve(model: str, data: Data, pos: np.ndarray, best: Dict[str, Any], cfg: Settings,
               fractions: Sequence[float] = LEARNING_CURVE_FRACTIONS) -> pd.DataFrame:
    """D-023 learning curve on nested subsamples of the model's training rows (tuned settings).

    The 100% point is the tuned fit itself.
    """
    rows = []
    for f, sub in nested_subsamples(len(pos), fractions, SEED).items():
        p = pos[sub]
        if len(p) == len(pos):
            r = best["result"]
        else:
            est, _ = fit_model(model, best["result"]["params"], _rows(data.X, p), data.y[p], data.Xva, data.yva, cfg)
            r = evaluate_fit(model, est, data, p)
            del est
        row = {"model": model, "fraction": f, "n_train": len(p), "threshold": r["threshold"],
               **{k: r[k] for k in ("train_f1", "train_pr_auc", "train_roc_auc", "val_f1", "val_pr_auc", "val_roc_auc")}}
        rows.append(row)
        log.info("%s size curve %.2f (%d rows): train PR-AUC %.4f, val PR-AUC %.4f", model, f, len(p),
                 row["train_pr_auc"], row["val_pr_auc"])
    return pd.DataFrame(rows)


# --- outputs --------------------------------------------------------------------------


def make_bundle(model: str, best: Dict[str, Any], categories: P.Categories, features_sha: str,
                n_train: int) -> Dict[str, Any]:
    import lightgbm
    import sklearn
    r = best["result"]
    return {
        "model": model, "params": dict(r["params"]), "estimator": best["estimator"],
        "categories": categories, "feature_columns": list(P.FEATURE_COLUMNS), "threshold": float(r["threshold"]),
        "n_train": int(n_train), "best_iteration": r.get("best_iteration"),
        "val_metrics": {k: float(r[k]) for k in ("val_f1", "val_pr_auc", "val_roc_auc")},
        "train_metrics": {k: float(r[k]) for k in ("train_f1", "train_pr_auc", "train_roc_auc")},
        "val_score_hash": score_hash(r["val_score"]), "features_file_sha256": features_sha,
        "versions": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def save_bundle(bundle: Dict[str, Any], path: str) -> None:
    import joblib
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_bundle(path: str) -> Dict[str, Any]:
    import joblib
    return joblib.load(path)


def make_figures(results: List[Dict[str, Any]], curves: pd.DataFrame, final: Dict[str, Any], out_dir: str) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    res = pd.DataFrame([{k: v for k, v in r.items() if k not in ("val_score", "val_ap_curve")} for r in results])
    present = [m for m in MODELS if m in set(res["model"])]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, m in zip(axes.flat, present):
        c = curves[curves["model"] == m]
        ax.plot(c["n_train"], c["train_pr_auc"], "o-", label="train")
        ax.plot(c["n_train"], c["val_pr_auc"], "o-", label="validation")
        ax.set_xscale("log"); ax.set_title(f"{m}: size learning curve"); ax.set_xlabel("training rows")
        ax.set_ylabel("PR-AUC"); ax.legend()
    fig.tight_layout(); paths.append(os.path.join(out_dir, "train_size_curves.png")); fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    x_param = {"logreg": ("C", None), "tree": ("max_depth", "min_samples_leaf"),
               "forest": ("min_samples_leaf", "max_features"), "lgbm": ("num_leaves", "min_child_samples")}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, m in zip(axes.flat, present):
        r = res[res["model"] == m]
        xp, gp = x_param[m]
        groups = [(None, r)] if gp is None else list(r.groupby(r["params"].map(lambda p: str(p[gp]))))
        for g, part in groups:
            part = part.assign(x=part["params"].map(lambda p: p[xp])).sort_values("x")
            lab = "" if g is None else f" ({gp}={g})"
            ax.plot(part["x"], part["train_pr_auc"], "o--", label=f"train{lab}")
            ax.plot(part["x"], part["val_pr_auc"], "o-", label=f"validation{lab}")
        if m == "logreg":
            ax.set_xscale("log")
        ax.set_title(f"{m}: complexity curve"); ax.set_xlabel(xp); ax.set_ylabel("PR-AUC"); ax.legend(fontsize=7)
    fig.tight_layout(); paths.append(os.path.join(out_dir, "train_complexity_curves.png")); fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    lg = [r for r in results if r["model"] == "lgbm" and r.get("val_ap_curve")]
    if lg:
        fig, ax = plt.subplots(figsize=(8, 5))
        for r in lg:
            ax.plot(range(1, len(r["val_ap_curve"]) + 1), r["val_ap_curve"], label=_fmt(r["params"]))
        ax.set_title("LightGBM: validation PR-AUC per boosting round"); ax.set_xlabel("round")
        ax.set_ylabel("validation PR-AUC (LightGBM average_precision)"); ax.legend(fontsize=7)
        fig.tight_layout(); paths.append(os.path.join(out_dir, "train_lgbm_rounds.png")); fig.savefig(paths[-1], dpi=150)
        plt.close(fig)

    imp = feature_importance(final)
    if imp is not None:
        top = imp.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top.index, top.values)
        ax.set_title(f"Final model ({final['model']}): feature importance ({imp.name})")
        fig.tight_layout(); paths.append(os.path.join(out_dir, "train_final_importance.png")); fig.savefig(paths[-1], dpi=150)
        plt.close(fig)
    return paths


def feature_importance(bundle: Dict[str, Any]) -> Optional[pd.Series]:
    """LightGBM gain or tree impurity importance, normalised to sum 1; None for logistic regression."""
    m, est = bundle["model"], bundle["estimator"]
    if m == "lgbm":
        v, name = est.feature_importance(importance_type="gain"), "gain"
    elif m in ("tree", "forest"):
        v, name = est.feature_importances_, "impurity"
    else:
        return None
    s = pd.Series(np.asarray(v, dtype="float64"), index=bundle["feature_columns"], name=name)
    return (s / s.sum()).sort_values(ascending=False)


# --- main -----------------------------------------------------------------------------


def load_data(smoke: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train and validation rows (never test), with the features, target and baseline input."""
    splits = load_splits(P.FEATURE_COLUMNS + [TARGET])
    tr, va = splits["train"], splits["validation"]
    if smoke:
        tr = tr.iloc[nested_subsamples(len(tr), [100_000 / len(tr)], SEED)[100_000 / len(tr)]].reset_index(drop=True)
        va = va.iloc[nested_subsamples(len(va), [50_000 / len(va)], SEED)[50_000 / len(va)]].reset_index(drop=True)
    return tr, va


def _setup_logging(log_dir: str, name: str = "train") -> str:
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{name}_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for logger in (log, logging.getLogger("evaluate")):
        logger.setLevel(logging.INFO)
        for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return path


def _table(df: pd.DataFrame) -> str:
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        return df.to_string(index=False)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="small end-to-end run; outputs under logs/")
    args = ap.parse_args(argv)
    stamp = f"{datetime.now():%Y%m%d-%H%M}"
    model_dir, fig_dir = ("models", os.path.join("reports", "figures"))
    cfg = Settings()
    if args.smoke:
        model_dir = fig_dir = os.path.join("logs", f"train_smoke_{stamp}")
        cfg = Settings(forest_trees=20, lgbm_max_rounds=300, lgbm_patience=20, lr_max_iter=300)
    log_path = _setup_logging("logs", "train_smoke" if args.smoke else "train")
    t_start = time.time()
    log.info("D-024 training run%s; LightGBM num_threads=%d, deterministic", " (SMOKE)" if args.smoke else "", LGBM_THREADS)

    features_sha = file_sha256(S.FEATURES.path)
    log.info("features file sha256 (bytes): %s", features_sha)
    tr, va = load_data(args.smoke)
    log.info("rows: train %d, validation %d (test not read)", len(tr), len(va))
    categories = P.fit_categories(tr)
    log.info("training categories: %s", {c: len(v) for c, v in categories.items()})
    base = {name: metrics(va[TARGET], fn(va), B.BINARY_THRESHOLD) for name, fn in B.BASELINES.items()}
    log.info("baselines on validation: %s", {k: {m: round(v[m], 4) for m in ("f1", "pr_auc")} for k, v in base.items()})
    data = Data(P.to_matrix(tr, categories), tr[TARGET].to_numpy(dtype="int64"),
                P.to_matrix(va, categories), va[TARGET].to_numpy(dtype="int64"))
    log.info("matrices: train %s (%.1f GB, %.1f%% missing), validation %s", data.X.shape, data.X.nbytes / 1e9,
             100 * float(np.isnan(data.X).mean()), data.Xva.shape)
    del tr, va

    perm = np.random.default_rng(SEED).permutation(len(data.X))      # the D-023 permutation
    rows_for = {"logreg": LR_ROWS, "tree": len(data.X), "forest": FOREST_ROWS, "lgbm": len(data.X)}
    all_results: List[Dict[str, Any]] = []
    curves = []
    tuned: Dict[str, Dict[str, Any]] = {}
    for model in MODELS:
        pos = subsample(perm, rows_for[model])
        log.info("=== %s: %d training rows ===", model, len(pos))
        results, best = tune(model, data, pos, cfg)
        curve = size_curve(model, data, pos, best, cfg)
        if model == "logreg":
            gain = float(curve["val_pr_auc"].iloc[-1] - curve.loc[curve["fraction"] == 0.5, "val_pr_auc"].iloc[0])
            log.info("logreg: size-curve gain from 50%% to 100%% = %.4f (raise to 3M if > %.3f)", gain, LR_RAISE_GAIN)
            if gain > LR_RAISE_GAIN and len(perm) > len(pos):
                log.info("logreg: raising the subsample to %d rows (D-024 item 2)", LR_ROWS_RAISED)
                all_results.extend(results)
                pos = subsample(perm, LR_ROWS_RAISED)
                results, best = tune(model, data, pos, cfg)
                curve = size_curve(model, data, pos, best, cfg)
        all_results.extend(results)
        curves.append(curve)
        bundle = make_bundle(model, best, categories, features_sha, len(pos))
        tuned[model] = bundle
        save_bundle(bundle, os.path.join(model_dir, f"{model}.joblib"))
        log.info("%s: saved %s; validation score hash %s", model, os.path.join(model_dir, f"{model}.joblib"),
                 bundle["val_score_hash"])
        del best

    res = pd.DataFrame([{**{k: v for k, v in r.items() if k not in ("val_score", "val_ap_curve", "params")},
                         "params": _fmt(r["params"])} for r in all_results])
    log.info("all fits:\n%s", _table(res))
    curves_df = pd.concat(curves, ignore_index=True)
    log.info("size learning curves:\n%s", _table(curves_df))

    tv = pd.DataFrame([{"model": m, "params": _fmt(b["params"]), "n_train": b["n_train"], "threshold": b["threshold"],
                        **b["train_metrics"], **b["val_metrics"],
                        "pr_auc_gap": b["train_metrics"]["train_pr_auc"] - b["val_metrics"]["val_pr_auc"],
                        "val_score_hash": b["val_score_hash"][:16]} for m, b in tuned.items()])
    log.info("train vs. validation (tuned models; train on at most 1M seen rows):\n%s", _table(tv))
    for _, r in tv[tv["pr_auc_gap"] > GAP_FLAG].iterrows():
        log.info("GAP > %.2f: %s train-validation PR-AUC gap %.4f (explain in the report with the curves)",
                 GAP_FLAG, r["model"], r["pr_auc_gap"])
    log.info("validation score hashes (compare across machines, D-024 item 8): %s",
             {m: b["val_score_hash"] for m, b in tuned.items()})

    final_name = choose_final({m: b["val_metrics"]["val_pr_auc"] for m, b in tuned.items()})
    final = tuned[final_name]
    log.info("final model: %s (%s), val PR-AUC %.4f, frozen threshold %.6f", final_name, _fmt(final["params"]),
             final["val_metrics"]["val_pr_auc"], final["threshold"])
    beats = all(final["val_metrics"]["val_f1"] > b["f1"] and final["val_metrics"]["val_pr_auc"] > b["pr_auc"]
                for b in base.values())
    if not beats:
        log.error("the final model does not beat both baselines on validation F1 and PR-AUC: D-024 is reopened; "
                  "final_model.joblib not written")
        return 1
    final = {**final, "final": True, "baselines_validation": base}
    save_bundle(final, os.path.join(model_dir, "final_model.joblib"))
    log.info("saved %s", os.path.join(model_dir, "final_model.joblib"))
    for p in make_figures(all_results, curves_df, final, fig_dir):
        log.info("figure: %s", p)
    log.info("done in %.1f min; log %s", (time.time() - t_start) / 60, log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
