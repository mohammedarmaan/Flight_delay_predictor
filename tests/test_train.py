"""Tests for src/model/prep.py, train.py and test_run.py (Step 4; D-024 item 10)."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.model import prep as P
from src.model import test_run as TR
from src.model import train as T
from src.model.evaluate import nested_subsamples

SRC = Path(__file__).resolve().parents[1] / "src"


def fake_features(n: int, start: str = "2024-01-01", seed: int = 0) -> pd.DataFrame:
    """A small frame with every FEATURES column and dtype; the target depends on prev_leg_status."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in S.FEATURES.columns:
        if c.name == "flight_date":
            v = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) % 20, unit="D")
        elif c.name == "sched_dep_utc":
            v = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(np.arange(n), unit="min")
        elif c.name == "cutoff_ts":
            v = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(np.arange(n), unit="min") - pd.Timedelta("2h")
        elif c.name == "flight_number":
            v = np.arange(n) + 1
        elif c.name == "prev_leg_status":
            v = rng.choice(S.PREV_LEG_STATUSES, n)
        elif c.dtype == "string":
            v = rng.choice(["AA", "BB", "CC", "DD"], n)
        elif c.name == "dep_hour_local":
            v = rng.integers(0, 24, n)
        elif c.name == "month":
            v = rng.integers(1, 13, n)
        elif c.name == "day_of_week":
            v = rng.integers(1, 8, n)
        elif c.dtype.startswith("Int"):
            v = rng.integers(0, 50, n)
        elif c.dtype == "boolean":
            v = pd.array(rng.random(n) < 0.3, dtype="boolean")
            if c.nullable:
                v[rng.random(n) < 0.1] = pd.NA
        else:
            v = rng.normal(size=n)
            if c.nullable:
                v[rng.random(n) < 0.1] = np.nan
        out[c.name] = v
    df = pd.DataFrame(out)
    late = pd.Series(out["prev_leg_status"]).isin(["arrived_late", "in_air_dep_late", "not_departed"]).to_numpy()
    df["arr_del15"] = (rng.random(n) < np.where(late, 0.7, 0.15)).astype(int)
    for c in S.FEATURES.columns:
        df[c.name] = df[c.name].astype(c.dtype)
    return df[S.FEATURES.names]


# --- features (item 1) ------------------------------------------------------------------


def test_feature_list_is_the_56_feature_columns_and_nothing_else():
    assert P.FEATURE_COLUMNS == S.FEATURES.feature_columns
    assert len(P.FEATURE_COLUMNS) == 56
    forbidden = set(S.NEVER_FEATURE_COLUMNS) | set(S.FEATURES.by_role("key", "meta", "target"))
    assert not forbidden & set(P.FEATURE_COLUMNS)
    assert sorted(P.ONEHOT_IDX + P.NUMERIC_IDX) == list(range(56))


def test_categories_come_from_training_rows_and_unseen_ones_become_nan():
    tr = fake_features(50)
    cats = P.fit_categories(tr)
    assert cats["carrier"] == ["AA", "BB", "CC", "DD"]
    va = fake_features(5, seed=1)
    va["carrier"] = pd.array(["AA", "ZZ", "DD", "BB", "ZZ"], dtype="string")
    X = P.to_matrix(va, cats)
    col = X[:, P.FEATURE_COLUMNS.index("carrier")]
    assert col[0] == 0 and col[2] == 3 and col[3] == 1
    assert np.isnan(col[1]) and np.isnan(col[4])


def test_matrix_keeps_missing_values_as_nan_and_booleans_as_0_1():
    df = fake_features(200)
    X = P.to_matrix(df, P.fit_categories(df))
    assert X.dtype == np.float32 and X.shape == (200, 56)
    b = "holiday_window"
    assert set(np.unique(X[:, P.FEATURE_COLUMNS.index(b)])) <= {0.0, 1.0}
    nullable = [c.name for c in S.FEATURES.columns if c.role == "feature" and c.nullable]
    j = P.FEATURE_COLUMNS.index(nullable[0])
    assert np.array_equal(np.isnan(X[:, j]), df[nullable[0]].isna().to_numpy())


def test_logreg_imputes_with_training_medians_and_adds_missing_flags():
    tr = fake_features(400)
    cats = P.fit_categories(tr)
    X = P.to_matrix(tr, cats)
    pipe = P.logreg_pipeline(C=1.0, max_iter=200).fit(X, tr["arr_del15"].to_numpy())
    imputer = pipe[0].named_transformers_["numeric"][0]
    np.testing.assert_allclose(imputer.statistics_, np.nanmedian(X[:, P.NUMERIC_IDX], axis=0), rtol=1e-6)
    with_missing = [i for i, j in enumerate(P.NUMERIC_IDX) if np.isnan(X[:, j]).any()]
    assert list(imputer.indicator_.features_) == with_missing and with_missing
    assert pipe[-1].class_weight == "balanced"
    # an unseen category (NaN code) and a missing number at validation time don't fail
    va = fake_features(3, seed=2)
    va["origin"] = pd.array(["QQ", "AA", "BB"], dtype="string")
    s = pipe.predict_proba(P.to_matrix(va, cats))[:, 1]
    assert s.shape == (3,) and np.isfinite(s).all()


# --- training rows (item 2) ---------------------------------------------------------------


def test_subsample_is_the_fixed_nested_d023_one():
    perm = np.random.default_rng(6220).permutation(1000)
    small, big = T.subsample(perm, 100), T.subsample(perm, 300)
    assert set(small) <= set(big) and len(big) == 300
    assert np.array_equal(small, T.subsample(np.random.default_rng(6220).permutation(1000), 100))
    assert np.array_equal(big, nested_subsamples(1000, [0.3], 6220)[0.3])
    assert np.array_equal(T.subsample(perm, 5000), np.arange(1000))


def test_train_scores_use_at_most_the_cap_of_seen_rows():
    pos = np.arange(10, 60)
    assert np.array_equal(T.eval_positions(pos, cap=100), pos)
    ev = T.eval_positions(pos, cap=20)
    assert len(ev) == 20 and set(ev) <= set(pos) and np.all(np.diff(ev) > 0)


# --- grid and final-model rule (items 3, 4) -----------------------------------------------------


def test_grids_match_d024():
    assert len(T.grid_settings(T.GRIDS["logreg"])) == 4
    assert len(T.grid_settings(T.GRIDS["tree"])) == 14
    assert len(T.grid_settings(T.GRIDS["forest"])) == 6
    assert len(T.grid_settings(T.GRIDS["lgbm"])) == 6
    p = T.lgbm_params(127, 100)
    assert p["deterministic"] is True and p["force_col_wise"] is True
    assert p["num_threads"] == 8 and p["seed"] == 6220


def test_best_result_prefers_the_earlier_setting_on_a_tie():
    rs = [{"params": {"a": 1}, "val_pr_auc": 0.5}, {"params": {"a": 2}, "val_pr_auc": 0.6},
          {"params": {"a": 3}, "val_pr_auc": 0.6}]
    assert T.best_result(rs)["params"] == {"a": 2}


@pytest.mark.parametrize("best, expected", [
    ({"a": 2, "b": 20}, []),                                          # interior
    ({"a": 1, "b": 20}, [{"a": 0, "b": 20}]),                         # low edge of a
    ({"a": 3, "b": 30}, [{"a": 4, "b": 30}, {"a": 3, "b": 40}]),      # high edges of both
])
def test_edge_extension(best, expected):
    grid = {"a": [1, 2, 3], "b": [10, 20, 30]}
    assert T.edge_extension(best, grid, {"a": (0, 4), "b": (0, 40)}) == expected


def test_tune_extends_once_on_a_toy_scorer(monkeypatch):
    """C on the high edge -> one extension to 100; the new edge is not extended again."""
    monkeypatch.setattr(T, "fit_model", lambda model, params, *a: (params["C"], {}))
    monkeypatch.setattr(T, "evaluate_fit", lambda model, est, data, pos: {
        "threshold": 0.5, "val_score": np.zeros(1), "val_pr_auc": np.log10(est) / 10 + 0.5,
        **{k: 0.0 for k in ("train_f1", "train_pr_auc", "train_roc_auc", "val_f1", "val_roc_auc")}})
    data = T.Data(np.zeros((4, 1)), np.zeros(4), np.zeros((2, 1)), np.zeros(2))
    results, best = T.tune("logreg", data, np.arange(4), T.Settings())
    assert [r["params"]["C"] for r in results] == [0.01, 0.1, 1, 10, 100]
    assert [r["stage"] for r in results][-1] == "edge extension"
    assert best["result"]["params"] == {"C": 100} and best["estimator"] == 100


@pytest.mark.parametrize("scores, expected", [
    ({"logreg": 0.53, "tree": 0.60, "forest": 0.62, "lgbm": 0.65}, "lgbm"),
    ({"logreg": 0.53, "tree": 0.60, "forest": 0.649, "lgbm": 0.65}, "forest"),   # within 0.002
    ({"logreg": 0.53, "tree": 0.60, "forest": 0.648, "lgbm": 0.65}, "forest"),   # exactly 0.002
    ({"logreg": 0.53, "tree": 0.60, "forest": 0.6479, "lgbm": 0.65}, "lgbm"),
    ({"logreg": 0.65, "tree": 0.65, "forest": 0.65, "lgbm": 0.65}, "logreg"),
])
def test_final_model_rule_prefers_the_simpler_model_within_0_002(scores, expected):
    assert T.choose_final(scores) == expected


# --- the test set stays out of train.py (item 6) ------------------------------------------------


def test_train_never_asks_for_test_rows(monkeypatch):
    calls = []

    def fake_load(columns=None, include_test=False, path=None):
        calls.append(include_test)
        return {"train": fake_features(30), "validation": fake_features(10, "2026-01-01")}

    monkeypatch.setattr(T, "load_splits", fake_load)
    T.load_data()
    assert calls == [False]


def test_only_test_run_passes_include_test_true():
    hits = [p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
            if re.search(r"load_splits\([^)]*include_test\s*=\s*True", p.read_text())]
    assert hits == ["model/test_run.py"]


# --- determinism (item 3, rule 7) --------------------------------------------------------------


@pytest.mark.parametrize("model, params", [
    ("logreg", {"C": 1.0}),
    ("tree", {"max_depth": 4, "min_samples_leaf": 5}),
    ("forest", {"max_features": "sqrt", "min_samples_leaf": 5}),
    ("lgbm", {"num_leaves": 7, "min_child_samples": 5}),
])
def test_same_seed_same_scores(model, params):
    tr, va = fake_features(600), fake_features(200, "2026-01-01", seed=3)
    cats = P.fit_categories(tr)
    X, y = P.to_matrix(tr, cats), tr["arr_del15"].to_numpy()
    Xva, yva = P.to_matrix(va, cats), va["arr_del15"].to_numpy()
    cfg = T.Settings(forest_trees=5, lgbm_max_rounds=30, lgbm_patience=10, lr_max_iter=200)
    s1 = T.predict(model, T.fit_model(model, params, X, y, Xva, yva, cfg)[0], Xva)
    s2 = T.predict(model, T.fit_model(model, params, X, y, Xva, yva, cfg)[0], Xva)
    assert T.score_hash(s1) == T.score_hash(s2)
    assert np.isfinite(s1).all() and len(np.unique(s1)) > 1


def test_forest_predict_is_repeatable_and_matches_sklearn():
    tr, va = fake_features(600), fake_features(300, "2026-01-01", seed=3)
    cats = P.fit_categories(tr)
    X, y, Xva = P.to_matrix(tr, cats), tr["arr_del15"].to_numpy(), P.to_matrix(va, cats)
    est, _ = T.fit_model("forest", {"max_features": "sqrt", "min_samples_leaf": 5}, X, y, Xva, None,
                         T.Settings(forest_trees=40))
    runs = [T.forest_predict(est, Xva, chunk=64) for _ in range(5)]
    assert all(np.array_equal(runs[0], r) for r in runs)
    np.testing.assert_allclose(runs[0], est.predict_proba(Xva)[:, 1], rtol=0, atol=1e-12)


# --- predictions, bundle and the test run (items 6, 7) ---------------------------------------


def test_predictions_frame_passes_the_schema_and_uses_the_threshold():
    test = fake_features(50, "2026-05-01").sample(frac=1, random_state=0)      # shuffled
    score = np.linspace(0, 1, 50)
    out = TR.predictions_frame(test, score, 0.4)
    assert list(out.columns) == S.TEST_PREDICTIONS.names
    expect = pd.Series(score, index=test.index)
    merged = out.merge(test.assign(expect=expect)[list(S.FLIGHT_KEY) + ["expect", "prev_leg_status"]],
                       on=list(S.FLIGHT_KEY))
    assert np.array_equal(merged["score"], merged["expect"])
    assert np.array_equal(merged["pred"].to_numpy(dtype=int), (merged["score"] >= 0.4).astype(int).to_numpy())
    late = merged["prev_leg_status"].isin(["arrived_late", "in_air_dep_late"]).astype(int)
    assert np.array_equal(merged["pred_prev_leg_late"].to_numpy(dtype=int), late.to_numpy())


def _final_bundle(features_path, threshold):
    tr = fake_features(400)
    cats = P.fit_categories(tr)
    from sklearn.tree import DecisionTreeClassifier
    est = DecisionTreeClassifier(max_depth=3, random_state=6220).fit(P.to_matrix(tr, cats), tr["arr_del15"])
    return {"model": "tree", "params": {"max_depth": 3}, "estimator": est, "categories": cats,
            "feature_columns": list(P.FEATURE_COLUMNS), "threshold": threshold, "final": True,
            "val_score_hash": "x", "features_file_sha256": T.file_sha256(features_path)}


def test_bundle_round_trip_and_the_test_run_uses_its_threshold(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    feats = pd.concat([fake_features(40), fake_features(60, "2026-05-01", seed=5)], ignore_index=True)
    fpath, mpath, opath = tmp_path / "features.parquet", tmp_path / "final.joblib", tmp_path / "pred.parquet"
    feats.to_parquet(fpath, index=False)
    bundle = _final_bundle(str(fpath), threshold=0.37)
    T.save_bundle(bundle, str(mpath))
    loaded = T.load_bundle(str(mpath))
    assert loaded["threshold"] == 0.37 and loaded["categories"] == bundle["categories"]

    args = ["--model", str(mpath), "--features", str(fpath), "--out", str(opath)]
    assert TR.main(args) == 0
    out = pd.read_parquet(opath)
    assert len(out) == 60 and out["flight_date"].min() >= pd.Timestamp("2026-05-01")
    assert np.array_equal(out["pred"].to_numpy(dtype=int), (out["score"] >= 0.37).astype(int).to_numpy())
    test = feats[feats["flight_date"] >= "2026-05-01"]
    expected = T.score_bundle(loaded, test)
    assert np.allclose(np.sort(out["score"]), np.sort(expected))
    logs = list(tmp_path.glob("logs/test_*.log"))
    assert logs and "beats both baselines on test (F1 and PR-AUC):" in logs[0].read_text()

    assert TR.main(args) == 1                             # never a second time


def test_test_run_refuses_a_different_features_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fpath, mpath = tmp_path / "features.parquet", tmp_path / "final.joblib"
    fake_features(40, "2026-05-01").to_parquet(fpath, index=False)
    bundle = _final_bundle(str(fpath), threshold=0.5)
    bundle["features_file_sha256"] = "0" * 64
    T.save_bundle(bundle, str(mpath))
    with pytest.raises(RuntimeError, match="not the file the model was trained on"):
        TR.main(["--model", str(mpath), "--features", str(fpath), "--out", str(tmp_path / "p.parquet")])
    assert not os.path.exists(tmp_path / "p.parquet")
