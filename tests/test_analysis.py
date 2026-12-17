"""Tests for src/analysis/ (Step 5 model analysis and SHAP; D-028 rev 1 item 8)."""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src import schemas as S
from src.analysis import common as C
from src.analysis import model_analysis as MA
from src.analysis import shap_analysis as SA
from src.model import prep as P
from src.model import test_run as TR
from src.model import train as T
from src.model.evaluate import choose_threshold, metrics
from src.weather.clean import content_hash
from tests.test_train import fake_features


# --- weather condition (item 3) ---------------------------------------------------------


def _wx_rows(**cols):
    n = len(next(iter(cols.values())))
    base = {}
    for p in ("origin", "dest"):
        for f in ("wx_missing", "wx_thunder", "wx_snow", "wx_rain"):
            base[f"{p}_{f}"] = pd.array([False] * n, dtype="boolean")
        base[f"{p}_visibility_km"] = [16.0] * n
        base[f"{p}_wind_speed_ms"] = [3.0] * n
        base[f"{p}_wind_gust_ms"] = [np.nan] * n
    base["dest_wx_covered"] = pd.array([True] * n, dtype="boolean")
    base.update(cols)
    return pd.DataFrame(base)


def test_weather_condition_priority_and_thresholds():
    b = lambda *v: pd.array(list(v), dtype="boolean")
    df = _wx_rows(
        origin_wx_missing=b(True, False, False, False, False, False, False, False, False),
        origin_wx_thunder=b(True, True, False, False, False, False, False, False, False),
        origin_wx_snow=b(False, True, True, False, False, False, False, False, False),
        origin_wx_rain=b(False, True, True, True, False, False, False, False, pd.NA),
        origin_visibility_km=[1.0, 1.0, 1.0, 1.0, 4.79, 4.8, 16.0, 16.0, 16.0],
        origin_wind_speed_ms=[20, 20, 20, 20, 20, 10.3, 10.29, 3.0, 3.0],
        origin_wind_gust_ms=[np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 15.4, np.nan, np.nan],
    )
    got = C.weather_condition(df, "origin").tolist()
    assert got == ["missing", "thunder", "snow", "rain", "low_vis", "high_wind", "high_wind", "none", "none"]


def test_destination_not_covered_comes_first():
    df = _wx_rows(dest_wx_covered=pd.array([False, True], dtype="boolean"),
                  dest_wx_missing=pd.array([True, True], dtype="boolean"))
    assert C.weather_condition(df, "dest").tolist() == ["not_covered", "missing"]
    assert C.weather_condition(df, "origin").tolist() == ["none", "none"]


def test_weather_thresholds_are_the_mining_ones():
    from src.mining import transactions as TX
    assert (C.LOWVIS_KM, C.WIND_HIGH_MS, C.GUST_HIGH_MS) == (TX.LOWVIS_KM, TX.WIND_HIGH_MS, TX.GUST_HIGH_MS)


# --- metrics from counts and the bootstrap (items 2, 3) ---------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_counted_metrics_equal_scikit_learn_with_and_without_weights(seed):
    rng = np.random.default_rng(seed)
    n = 300
    y = (rng.random(n) < 0.3).astype(int)
    s = np.round(rng.random(n) * 0.5 + 0.4 * y, 2)                 # rounding makes ties
    srt = MA.SortedScores(y, s, 0.45)
    f1, ap, roc = srt.metrics()
    m = metrics(y, s, 0.45)
    assert f1 == pytest.approx(m["f1"]) and ap == pytest.approx(m["pr_auc"]) and roc == pytest.approx(m["roc_auc"])
    # a resample: counts per row in sorted order = repeating those rows
    w = np.bincount(rng.integers(0, n, n), minlength=n)
    f1w, apw, rocw = srt.metrics(w)
    order = np.argsort(-s, kind="mergesort")
    yr, sr = np.repeat(y[order], w), np.repeat(s[order], w)
    assert apw == pytest.approx(average_precision_score(yr, sr))
    assert rocw == pytest.approx(roc_auc_score(yr, sr))
    assert f1w == pytest.approx(f1_score(yr, (sr >= 0.45).astype(int), zero_division=0))


def test_counted_metrics_one_class_give_nan_like_metrics():
    srt = MA.SortedScores(np.zeros(5, int), np.linspace(0, 1, 5), 0.5)
    f1, ap, roc = srt.metrics()
    assert f1 == 0.0 and np.isnan(ap) and np.isnan(roc)


def test_bootstrap_is_reproducible_and_contains_the_point_estimate():
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < 0.25).astype(int)
    s = np.clip(rng.normal(0.3 + 0.3 * y, 0.2), 0, 1)
    a = MA.bootstrap(y, s, 0.4, 200, np.random.default_rng([6220, 0, 0]))
    b = MA.bootstrap(y, s, 0.4, 200, np.random.default_rng([6220, 0, 0]))
    assert a == b
    m = metrics(y, s, 0.4)
    for k in ("f1", "pr_auc", "roc_auc"):
        lo, hi = a[k]
        assert lo < m[k] < hi and hi - lo < 0.2


# --- per-group report (item 3) ----------------------------------------------------------


def _scored(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B", "C", "D"], n, p=[0.4, 0.3, 0.29, 0.01])
    noise = {"A": 0.1, "B": 0.3, "C": 0.6, "D": 0.3}
    y = (rng.random(n) < np.where(g == "C", 0.4, 0.2)).astype(int)
    s = np.clip(0.3 + 0.3 * y + rng.normal(0, [noise[k] for k in g]), 0, 1)
    return pd.DataFrame({"carrier": pd.array(g, dtype="string"), C.TARGET: pd.array(y, dtype="Int8"), "score": s,
                         "pred_prev_leg_late": pd.array((rng.random(n) < 0.2).astype(int), dtype="Int8")})


def test_group_report_sorted_by_roc_auc_without_a_ratio_column():
    df = _scored()
    r = MA.group_report(df, "carrier", 0.45, n_boot=50, min_n=100)
    assert list(r["group"]) == ["A", "B", "C"]                       # D (30 rows) dropped; A has the least noise
    assert (np.diff(r["roc_auc"].to_numpy()) <= 0).all()
    assert not [c for c in r.columns if "ratio" in c or "norm" in c or "/" in c]
    for _, row in r.iterrows():
        part = df[df["carrier"] == row["group"]]
        m = metrics(part[C.TARGET], part["score"], 0.45)
        assert row["roc_auc"] == pytest.approx(m["roc_auc"]) and row["pr_auc"] == pytest.approx(m["pr_auc"])
        assert row["delay_rate"] == pytest.approx(m["delay_rate"])
        assert row["roc_lo"] <= row["roc_auc"] <= row["roc_hi"]
    again = MA.group_report(df, "carrier", 0.45, n_boot=50, min_n=100)
    pd.testing.assert_frame_equal(r, again)


def test_overall_report_equals_metrics_on_the_saved_scores():
    df = _scored()
    o = MA.overall_report(df, 0.45, n_boot=20)
    m = metrics(df[C.TARGET], df["score"], 0.45)
    assert o.loc[0, "f1"] == m["f1"] and o.loc[0, "pr_auc"] == m["pr_auc"] and o.loc[0, "roc_auc"] == m["roc_auc"]
    assert o.loc[2, "pr_auc"] == pytest.approx(m["delay_rate"])        # always on time


# --- inputs and the join (items 1, 2) ---------------------------------------------------


def _pred_frame(feats, score, t):
    test = feats[feats["flight_date"] >= C.TEST_START].reset_index(drop=True)
    return TR.predictions_frame(test, score, t)


def test_prediction_hash_check_refuses_a_changed_file():
    feats = fake_features(50, "2026-05-01")
    pred = _pred_frame(feats, np.linspace(0, 1, 50), 0.5)
    h = content_hash(pred)
    assert C.check_predictions(pred, h) == h
    bad = pred.copy()
    bad.loc[3, "score"] = 0.123
    with pytest.raises(C.InputError, match="content hash"):
        C.check_predictions(bad, h)


def test_bundle_check_refuses_wrong_hashes_and_a_different_features_file(tmp_path):
    f = tmp_path / "features.parquet"
    fake_features(20).to_parquet(f, index=False)
    sha = T.file_sha256(str(f))
    bundle = {"final": True, "val_score_hash": "v" * 64, "features_file_sha256": sha}
    assert C.check_bundle(bundle, str(f), "v" * 64, sha) == sha
    with pytest.raises(C.InputError, match="validation score hash"):
        C.check_bundle(bundle, str(f), "w" * 64, sha)
    with pytest.raises(C.InputError, match="not a final model"):
        C.check_bundle({**bundle, "final": False}, str(f), "v" * 64, sha)
    fake_features(21).to_parquet(f, index=False)
    with pytest.raises(C.InputError, match="not the file the model was trained on"):
        C.check_bundle(bundle, str(f), "v" * 64, sha)


def test_join_keeps_rows_and_key_and_refuses_missing_or_relabelled_rows(tmp_path):
    feats = pd.concat([fake_features(30), fake_features(40, "2026-05-01", seed=4)], ignore_index=True)
    f = tmp_path / "features.parquet"
    feats.to_parquet(f, index=False)
    pred = _pred_frame(feats, np.linspace(0, 1, 40), 0.5)
    out = C.join_test_features(pred, str(f), ["origin", "dest_wx_covered", C.TARGET])
    assert len(out) == len(pred) and not out.duplicated(list(S.FLIGHT_KEY)).any()
    pd.testing.assert_frame_equal(out[pred.columns], pred)
    extra = pred.copy()
    extra.loc[0, "flight_number"] = 99999
    with pytest.raises(C.InputError, match="no row in features"):
        C.join_test_features(extra, str(f), ["origin"])
    relabel = pred.copy()
    relabel[C.TARGET] = pd.array(1 - relabel[C.TARGET].astype(int), dtype="Int8")
    with pytest.raises(C.InputError, match="labels differ"):
        C.join_test_features(relabel, str(f), [C.TARGET])


def test_no_test_row_is_scored_outside_shap(tmp_path, monkeypatch):
    with pytest.raises(C.InputError, match="refusing to score test rows"):
        C.guard_not_test(fake_features(5, "2026-05-01"))
    C.guard_not_test(fake_features(5, "2026-04-26"))
    feats = pd.concat([fake_features(30, "2026-01-01"), fake_features(30, "2026-05-01", seed=2)], ignore_index=True)
    f = tmp_path / "features.parquet"
    feats.to_parquet(f, index=False)
    seen = []
    monkeypatch.setattr(MA, "score_bundle", lambda b, df: seen.append(df["flight_date"].max()) or np.zeros(len(df)))
    monkeypatch.setattr(MA, "score_hash", lambda s: "h")
    MA.validation_scores({"val_score_hash": "h"}, str(f))
    assert seen and max(seen) < C.TEST_START


# --- the 40 inspected flights (item 5) --------------------------------------------------


def _many_preds(n=2000, seed=0, t=0.5):
    feats = fake_features(n, "2026-05-01", seed=seed)
    rng = np.random.default_rng(seed)
    y = feats[C.TARGET].to_numpy(dtype=int)
    score = np.clip(0.35 + 0.3 * y + rng.normal(0, 0.2, n), 0, 1)
    return _pred_frame(feats, score, t)


def test_inspection_picks_20_correct_and_20_incorrect_by_rule():
    pred = _many_preds()
    sel = MA.select_inspection(pred, 0.5)
    assert sel["stratum"].value_counts().to_dict() == dict(MA.INSPECT_STRATA)
    assert not sel.duplicated(list(S.FLIGHT_KEY)).any()
    y, p = sel[C.TARGET].astype(int), sel["pred"].astype(int)
    kind = sel["stratum"].str.split().str[0]
    assert ((kind == "TP") == ((y == 1) & (p == 1))).all() and ((kind == "FN") == ((y == 1) & (p == 0))).all()
    fp = pred[(pred[C.TARGET] == 0) & (pred["pred"] == 1)]["score"].sort_values(ascending=False)
    fn = pred[(pred[C.TARGET] == 1) & (pred["pred"] == 0)]["score"].sort_values()
    assert np.allclose(np.sort(sel[sel["stratum"] == "FP most confident"]["score"])[::-1], fp.iloc[:5])
    assert np.allclose(np.sort(sel[sel["stratum"] == "FN most confident"]["score"]), fn.iloc[:5])
    shuffled = pred.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(MA.select_inspection(shuffled, 0.5), sel)


def test_inspection_refuses_predictions_that_disagree_with_the_threshold():
    pred = _many_preds()
    with pytest.raises(C.InputError, match="threshold"):
        MA.select_inspection(pred, 0.6)


# --- SHAP (items 2, 4) ------------------------------------------------------------------


def _tiny_lgbm(train):
    cats = P.fit_categories(train)
    X = P.to_matrix(train, cats)
    params = {**T.lgbm_params(15, 20), "num_threads": 2}
    booster = lgb.train(params, lgb.Dataset(X, train[C.TARGET].astype(int)), num_boost_round=15)
    return booster, cats


def test_shap_contributions_sum_to_the_score_and_a_mismatch_is_refused():
    train = fake_features(800)
    booster, cats = _tiny_lgbm(train)
    X = P.to_matrix(fake_features(100, "2026-05-01", seed=7), cats)
    score = booster.predict(X)
    c = SA.contributions(booster, X, None)
    assert c.shape == (100, 57)
    assert SA.check_against_scores(c, score) < 1e-12
    bad = score.copy()
    bad[5] += 1e-6
    with pytest.raises(SA.ShapCheckError):
        SA.check_against_scores(c, bad)


def test_global_importance_halves_and_reasons():
    names = ["a", "b", "c"]
    rng = np.random.default_rng(0)
    contrib = np.c_[rng.normal(0, 3, 400), rng.normal(0, 1, 400), rng.normal(0, 0.1, 400), np.zeros(400)]
    imp = SA.global_importance(contrib, names)
    assert list(imp.index) == ["a", "b", "c"]
    ov = SA.top10_overlap(contrib, names)
    assert ov["overlap"] == 3 and ov == SA.top10_overlap(contrib, names)
    raw = pd.DataFrame({"a": [1.0], "b": [np.nan], "c": ["x"]})
    r = SA.flight_reasons(np.array([[0.1, -0.5, 0.2, 9.0]]), raw, names, k=2)
    assert r == ["b=NA (-0.500); c=x (+0.200)"]
    assert np.array_equal(SA.sample_positions(10, 4), SA.sample_positions(10, 4))
    assert len(set(SA.sample_positions(100, 40))) == 40


# --- end to end on a tiny model ---------------------------------------------------------


def test_end_to_end_on_a_tiny_lgbm(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train = fake_features(1500, "2024-01-01", seed=1)
    val = fake_features(800, "2026-01-01", seed=2)
    test = fake_features(2500, "2026-05-01", seed=3)
    feats = pd.concat([train, val, test], ignore_index=True)
    fpath = tmp_path / "features.parquet"
    feats.to_parquet(fpath, index=False)
    booster, cats = _tiny_lgbm(train)
    bundle = {"model": "lgbm", "params": {"num_leaves": 15}, "estimator": booster, "categories": cats,
              "feature_columns": list(P.FEATURE_COLUMNS), "final": True, "best_iteration": None,
              "features_file_sha256": T.file_sha256(str(fpath))}
    s_va = T.score_bundle(bundle, val)
    bundle["threshold"] = choose_threshold(val[C.TARGET].astype(int), s_va)
    bundle["val_score_hash"] = T.score_hash(s_va)
    mv = metrics(val[C.TARGET], s_va, bundle["threshold"])
    bundle["val_metrics"] = {f"val_{k}": mv[k] for k in ("f1", "pr_auc", "roc_auc")}
    bundle["train_metrics"] = {f"train_{k}": mv[k] for k in ("f1", "pr_auc", "roc_auc")}
    bundle["baselines_validation"] = {"always_on_time": {"f1": 0.0, "pr_auc": mv["delay_rate"], "roc_auc": 0.5}}
    os.makedirs("models")
    T.save_bundle(bundle, "models/final_model.joblib")
    for m in ("logreg", "tree", "forest"):
        T.save_bundle({"val_metrics": bundle["val_metrics"], "train_metrics": bundle["train_metrics"]}, f"models/{m}.joblib")
    ppath = tmp_path / "pred.parquet"
    assert TR.main(["--model", "models/final_model.joblib", "--features", str(fpath), "--out", str(ppath)]) == 0
    pred = pd.read_parquet(ppath)
    common = ["--predictions", str(ppath), "--model", "models/final_model.joblib", "--features", str(fpath),
              "--out-dir", "figs", "--expect-predictions-hash", content_hash(pred),
              "--expect-val-hash", bundle["val_score_hash"], "--expect-features-sha", bundle["features_file_sha256"]]
    assert MA.main(common + ["--models-dir", "models", "--n-boot", "20", "--min-n", "20"]) == 0
    assert SA.main(common + ["--n-sample", "300"]) == 0
    figs = sorted(os.listdir("figs"))
    assert figs == ["model_m1_pr_curves.png", "model_m2_roc_curves.png", "model_m3_f1_threshold.png",
                    "model_m4_calibration.png", "model_m5_scores.png", "model_m6_groups.png",
                    "model_m7_shap_summary.png", "model_m8_shap_dependence.png", "model_m9_confusion.png"]
    logs = {p.name.split("_2")[0]: p.read_text() for p in (tmp_path / "logs").glob("*.log")}
    assert "final model on test by dest_wx" in logs["model_analysis"]
    assert "max |sigmoid(sum) - saved score|" in logs["shap_analysis"]
    assert "the 40 inspected flights" in logs["shap_analysis"]
    # a wrong expected hash stops the run before anything is computed
    with pytest.raises(C.InputError):
        MA.main(common[:-6] + ["--expect-predictions-hash", "0" * 64, "--expect-val-hash", bundle["val_score_hash"],
                                "--expect-features-sha", bundle["features_file_sha256"], "--models-dir", "models"])
