"""Tests for src/analysis/ablation.py (D-030 item 5)."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import ablation as AB
from src.analysis import common as C
from src.model import prep as P
from src.model import train as T
from tests.test_train import fake_features


def test_feature_subset_keeps_categorical_positions_right():
    keep, names, cats = AB.feature_subset(AB.TAIL_LINKED)
    assert len(names) == 53 and not set(AB.TAIL_LINKED) & set(names)
    assert [names[i] for i in cats] == [c for c in P.STRING_COLUMNS if c != "prev_leg_status"]
    keep, names, cats = AB.feature_subset(())
    assert names == P.FEATURE_COLUMNS and cats == P.STRING_IDX and keep == list(range(56))
    keep, names, cats = AB.feature_subset(("sched_turnaround_min",))
    assert [names[i] for i in cats] == P.STRING_COLUMNS
    with pytest.raises(ValueError, match="not feature columns"):
        AB.feature_subset(("arr_delay_min",))


def test_mirror_equals_fit_model_with_all_features():
    tr, va = fake_features(1500, seed=1), fake_features(600, "2026-01-01", seed=2)
    cats = P.fit_categories(tr)
    X, y = P.to_matrix(tr, cats), tr["arr_del15"].to_numpy(dtype="int64")
    Xva, yva = P.to_matrix(va, cats), va["arr_del15"].to_numpy(dtype="int64")
    cfg = T.Settings(lgbm_max_rounds=40, lgbm_patience=10)
    params = {"num_leaves": 15, "min_child_samples": 20}
    ref, extra_ref = T.fit_model("lgbm", params, X, y, Xva, yva, cfg)
    keep, names, cat_idx = AB.feature_subset(())
    mine, extra = AB.fit_lgbm(X, y, Xva[:, keep], yva, names, cat_idx, cfg, 15, 20)
    assert extra["best_iteration"] == extra_ref["best_iteration"]
    assert np.array_equal(AB.predict(mine, Xva[:, keep]), T.predict("lgbm", ref, Xva))
    # a subset fit runs and uses only the kept features
    keep, names, cat_idx = AB.feature_subset(AB.TAIL_LINKED)
    sub, _ = AB.fit_lgbm(X[:, keep], y, Xva[:, keep], yva, names, cat_idx, cfg, 15, 20)
    assert sub.feature_name() == names


def test_paired_bootstrap_is_reproducible_and_contains_the_point_difference():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.25).astype(int)
    a = np.clip(rng.normal(0.3 + 0.35 * y, 0.2), 0, 1)
    b = np.clip(a + rng.normal(0, 0.05, 3000), 0, 1)
    scores, thr = {"A": a, "B": b, "C": a}, {"A": 0.4, "B": 0.4, "C": 0.4}
    x = AB.paired_bootstrap(y, scores, thr, 200)
    pd.testing.assert_frame_equal(x, AB.paired_bootstrap(y, scores, thr, 200))
    for _, r in x.iterrows():
        assert r["lo"] <= r["value"] <= r["hi"]
        assert r["diff_lo"] <= r["diff_vs_A"] <= r["diff_hi"]
    same = x[x["model"] == "C"]                                     # identical to A: difference exactly 0
    assert (same["diff_vs_A"] == 0).all() and (same["diff_lo"] == 0).all() and (same["diff_hi"] == 0).all()
    pr = x[(x["metric"] == "pr_auc")].set_index("model")["value"]
    assert pr["A"] == pytest.approx(T.metrics(y, a, 0.4)["pr_auc"])


def test_verdict_uses_the_fixed_margin():
    boot = pd.DataFrame({"model": ["B"], "metric": ["pr_auc"], "diff_vs_A": [-0.009]})
    assert "headline stays" in AB.verdict(boot)
    boot["diff_vs_A"] = -0.011
    assert "partly rests" in AB.verdict(boot)


def test_no_test_row_is_read(tmp_path):
    feats = pd.concat([fake_features(30, "2024-02-01"), fake_features(20, "2026-01-05", seed=1),
                       fake_features(25, "2026-05-01", seed=2)], ignore_index=True)
    p = tmp_path / "features.parquet"
    feats.to_parquet(p, index=False)
    tr, va = AB.load_train_validation(str(p))
    assert len(tr) == 30 and len(va) == 20
    assert max(tr["flight_date"].max(), va["flight_date"].max()) < C.TEST_START


def test_end_to_end_control_must_reproduce_the_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tr = fake_features(1500, "2024-01-01", seed=1)
    va = fake_features(600, "2026-01-01", seed=2)
    fpath = tmp_path / "features.parquet"
    pd.concat([tr, va, fake_features(50, "2026-05-01", seed=3)], ignore_index=True).to_parquet(fpath, index=False)
    cats = P.fit_categories(tr)
    cfg = T.Settings(lgbm_max_rounds=30, lgbm_patience=10)
    X, y = P.to_matrix(tr, cats), tr["arr_del15"].to_numpy(dtype="int64")
    Xva, yva = P.to_matrix(va, cats), va["arr_del15"].to_numpy(dtype="int64")
    booster, _ = T.fit_model("lgbm", {"num_leaves": 15, "min_child_samples": 20}, X, y, Xva, yva, cfg)
    s = T.predict("lgbm", booster, Xva)
    bundle = {"model": "lgbm", "final": True, "estimator": booster, "categories": cats, "threshold": 0.3,
              "params": {"num_leaves": 15, "min_child_samples": 20}, "val_score_hash": T.score_hash(s),
              "features_file_sha256": T.file_sha256(str(fpath))}
    T.save_bundle(bundle, "m/final.joblib")
    args = ["--model", "m/final.joblib", "--features", str(fpath), "--log-dir", "logs", "--out-dir", "figs",
            "--n-boot", "20", "--max-rounds", "30", "--patience", "10",
            "--expect-val-hash", bundle["val_score_hash"], "--expect-features-sha", bundle["features_file_sha256"]]
    assert AB.main(args) == 0
    text = next((tmp_path / "logs").glob("ablation_*.log")).read_text()
    assert "control A reproduces the final bundle" in text and "verdict:" in text
    assert (tmp_path / "figs" / "model_m10_ablation.png").exists()
    T.save_bundle({**bundle, "val_score_hash": "0" * 64}, "m/bad.joblib")
    bad = args[:]
    bad[1], bad[bad.index("--expect-val-hash") + 1] = "m/bad.joblib", "0" * 64
    with pytest.raises(C.InputError, match="control A"):
        AB.main(bad)


def test_noise_check_seed_changes_the_fit_and_none_keeps_d024():
    tr, va = fake_features(1500, seed=1), fake_features(600, "2026-01-01", seed=2)
    cats = P.fit_categories(tr)
    X, y = P.to_matrix(tr, cats), tr["arr_del15"].to_numpy(dtype="int64")
    Xva, yva = P.to_matrix(va, cats), va["arr_del15"].to_numpy(dtype="int64")
    cfg = T.Settings(lgbm_max_rounds=30, lgbm_patience=30)
    _, names, cat_idx = AB.feature_subset(())
    a, _ = AB.fit_lgbm(X, y, Xva, yva, names, cat_idx, cfg, 15, 20)
    a_same, _ = AB.fit_lgbm(X, y, Xva, yva, names, cat_idx, cfg, 15, 20, seed=None)
    a2, _ = AB.fit_lgbm(X, y, Xva, yva, names, cat_idx, cfg, 15, 20, seed=AB.NOISE_SEED)
    assert np.array_equal(AB.predict(a, Xva), AB.predict(a_same, Xva))
    assert not np.array_equal(AB.predict(a, Xva), AB.predict(a2, Xva))
