"""Tests for src/model/ (Step 3; D-005, D-006, D-012, D-023).

Every expected metric below is computed by hand in the comments, not by scikit-learn.
"""
import logging

import numpy as np
import pandas as pd
import pytest

from src.model import baselines as B
from src.model import evaluate as E
from src.model import split as SP

# --- split (D-005, D-023 item 1) ---------------------------------------------------


@pytest.mark.parametrize("day, expected", [
    ("2024-01-01", "train"), ("2025-12-31", "train"),
    ("2026-01-01", "validation"), ("2026-04-30", "validation"),
    ("2026-05-01", "test"), ("2026-08-31", "test"),
])
def test_split_bounds_are_inclusive_with_no_gap(day, expected):
    assert SP.split_labels(pd.Series(pd.to_datetime([day]))).iloc[0] == expected


@pytest.mark.parametrize("day", ["2023-12-31", "2026-09-01"])
def test_date_outside_every_split_fails(day):
    with pytest.raises(ValueError, match="outside every split"):
        SP.split_labels(pd.Series(pd.to_datetime([day])))


def _features_file(tmp_path):
    days = pd.to_datetime(["2024-01-01", "2025-12-31", "2026-01-01", "2026-04-30",
                           "2026-05-01", "2026-08-31"])
    df = pd.DataFrame({"flight_date": days, "arr_del15": pd.array([0, 1, 0, 1, 1, 0], dtype="Int8"),
                       "x": range(6)})
    path = tmp_path / "features.parquet"
    df.to_parquet(path, index=False)
    return str(path)


def test_load_splits_leaves_out_test_by_default(tmp_path):
    out = SP.load_splits(["arr_del15"], path=_features_file(tmp_path))
    assert set(out) == {"train", "validation"}
    assert out["train"]["flight_date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2025-12-31"]
    assert out["validation"]["flight_date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-01-01", "2026-04-30"]
    assert list(out["train"].columns) == ["flight_date", "arr_del15"]


def test_load_splits_reads_test_only_when_asked(tmp_path):
    out = SP.load_splits(path=_features_file(tmp_path), include_test=True)
    assert [len(out[k]) for k in ("train", "validation", "test")] == [2, 2, 2]
    assert out["test"]["x"].tolist() == [4, 5]


# --- metrics on a tiny hand-checked example (D-006, D-023 item 3) ------------------
# y = [0, 0, 1, 1], score = [0.1, 0.4, 0.35, 0.8]
# Ranked by score: 0.8 (pos), 0.4 (neg), 0.35 (pos), 0.1 (neg).
# ROC-AUC: of the 4 (pos, neg) pairs, 3 rank the positive higher -> 3/4 = 0.75.
# PR-AUC (average precision): positives found at ranks 1 and 3 -> (1/1 + 2/3) / 2 = 5/6.
# Threshold 0.35 predicts [0, 1, 1, 1]: TP 2, FP 1, FN 0 -> P 2/3, R 1, F1 0.8.

Y = [0, 0, 1, 1]
S = [0.1, 0.4, 0.35, 0.8]


def test_metrics_match_hand_computation():
    m = E.metrics(Y, S, 0.35)
    assert m["n"] == 4
    assert m["delay_rate"] == 0.5
    assert m["pred_rate"] == 0.75
    assert m["f1"] == pytest.approx(0.8)
    assert m["pr_auc"] == pytest.approx(5 / 6)
    assert m["roc_auc"] == pytest.approx(0.75)


def test_prediction_is_score_at_or_above_threshold():
    # threshold 0.4 predicts [0, 1, 0, 1]: TP 1, FP 1, FN 1 -> P 1/2, R 1/2, F1 0.5
    assert E.metrics(Y, S, 0.4)["f1"] == pytest.approx(0.5)


def test_f1_is_zero_when_nothing_is_predicted_delayed():
    assert E.metrics(Y, S, 0.9)["f1"] == 0.0


def test_aucs_are_nan_with_one_class():
    m = E.metrics([1, 1], [0.2, 0.7], 0.5)
    assert np.isnan(m["pr_auc"]) and np.isnan(m["roc_auc"])
    assert m["f1"] == pytest.approx(2 / 3)        # threshold 0.5: TP 1, FN 1 -> P 1, R 1/2


def test_constant_score_gives_base_rate_pr_auc_and_half_roc_auc():
    m = E.metrics(Y, [0, 0, 0, 0], 0.5)
    assert m["pr_auc"] == pytest.approx(0.5) and m["roc_auc"] == pytest.approx(0.5) and m["f1"] == 0.0


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        E.metrics([0, 2], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        E.metrics([0, 1], [0.1, np.nan], 0.5)
    with pytest.raises(ValueError):
        E.metrics([0, 1], [0.1], 0.5)


# --- threshold (D-023 item 4) -------------------------------------------------------
# Hand F1 per threshold for Y, S: 0.8 -> 2/3, 0.4 -> 1/2, 0.35 -> 4/5, 0.1 -> 2/3.

def test_threshold_maximises_f1():
    assert E.choose_threshold(Y, S) == 0.35


def test_threshold_tie_goes_to_highest():
    # y = [1, 0, 0, 1], score = [0.9, 0.7, 0.5, 0.3]
    # 0.9: P 1, R 1/2 -> 2/3;  0.7: P 1/2, R 1/2 -> 1/2;  0.5: P 1/3, R 1/2 -> 2/5;  0.3: P 1/2, R 1 -> 2/3.
    assert E.choose_threshold([1, 0, 0, 1], [0.9, 0.7, 0.5, 0.3]) == 0.9


def test_threshold_needs_a_positive():
    with pytest.raises(ValueError):
        E.choose_threshold([0, 0], [0.1, 0.2])


# --- per-group report (D-023 item 5) --------------------------------------------------

def _group_frame():
    # group "a" is the hand example above; group "b" is all on time; group "c" has 1 flight.
    return pd.DataFrame({
        "g": ["b", "a", "a", "b", "a", "a", "c"],
        "arr_del15": [0, 0, 0, 0, 1, 1, 1],
        "score": [0.9, 0.1, 0.4, 0.2, 0.35, 0.8, 0.5],
    })


def test_per_group_report_rows_and_values(caplog):
    caplog.set_level(logging.INFO, logger="evaluate")
    rep = E.per_group_report(_group_frame(), "g", threshold=0.35, min_n=2)
    assert rep["g"].tolist() == ["a", "b"]                       # sorted; "c" dropped (n 1 < 2)
    a = rep.iloc[0]
    assert (a["n"], a["delay_rate"]) == (4, 0.5)
    assert a["f1"] == pytest.approx(0.8)
    assert a["pr_auc"] == pytest.approx(5 / 6)
    assert a["roc_auc"] == pytest.approx(0.75)
    b = rep.iloc[1]
    assert b["f1"] == 0.0 and np.isnan(b["pr_auc"]) and np.isnan(b["roc_auc"])
    assert "1 groups under min_n=2 dropped (1 flights)" in caplog.text


@pytest.mark.parametrize("month, expected", [
    (12, "winter"), (1, "winter"), (2, "winter"), (3, "spring"), (5, "spring"),
    (6, "summer"), (8, "summer"), (9, "fall"), (11, "fall"),
])
def test_season_is_meteorological(month, expected):
    assert E.season(pd.Series([month], dtype="Int8")).iloc[0] == expected


def test_per_group_report_derives_season_from_month():
    df = pd.DataFrame({"month": pd.array([1, 2, 7, 7], dtype="Int8"),
                       "arr_del15": [0, 1, 0, 1], "score": [0.2, 0.9, 0.1, 0.6]})
    rep = E.per_group_report(df, "season", threshold=0.5, min_n=1)
    assert rep["season"].tolist() == ["summer", "winter"]
    assert rep["f1"].tolist() == [1.0, 1.0]


# --- learning curve (D-023 item 6) ------------------------------------------------------

def test_subsamples_are_nested_sorted_and_seeded():
    a = E.nested_subsamples(1000)
    assert [len(a[f]) for f in E.LEARNING_CURVE_FRACTIONS] == [50, 100, 250, 500, 1000]
    fr = sorted(a)
    for small, big in zip(fr, fr[1:]):
        assert set(a[small]) <= set(a[big])
    assert all((np.diff(v) > 0).all() for v in a.values())
    b = E.nested_subsamples(1000)
    assert all((a[f] == b[f]).all() for f in a)
    c = E.nested_subsamples(1000, seed=1)
    assert not (a[0.05] == c[0.05]).all()


def test_learning_curve_rows_and_train_scoring():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    train = pd.DataFrame({"x": x, "arr_del15": (x + rng.normal(scale=0.5, size=400) > 0).astype(int)})
    xv = rng.normal(size=200)
    val = pd.DataFrame({"x": xv, "arr_del15": (xv > 0).astype(int)})
    seen = []

    def fit(sub):
        seen.append(len(sub))
        return lambda df: df["x"].to_numpy()          # a fixed "model": score = x

    lc = E.learning_curve(train, val, fit, fractions=(0.25, 1.0))
    assert seen == [100, 400]
    assert lc["n_train"].tolist() == [100, 400]
    assert list(lc.columns) == ["fraction", "n_train", "threshold",
                                "train_f1", "train_pr_auc", "train_roc_auc",
                                "val_f1", "val_pr_auc", "val_roc_auc"]
    assert (lc["val_roc_auc"] == 1.0).all()           # validation labels are exactly x > 0
    assert (lc["threshold"] == lc["threshold"].iloc[0]).all()


# --- baselines (D-012, D-023 item 2) --------------------------------------------------------

STATUSES = ["arrived_on_time", "arrived_late", "in_air_dep_late",
            "in_air_dep_on_time", "not_departed", "no_prev_leg"]


def test_always_on_time_predicts_zero():
    df = pd.DataFrame({"prev_leg_status": STATUSES})
    assert B.always_on_time(df).tolist() == [0] * 6


def test_prev_leg_late_follows_d012():
    df = pd.DataFrame({"prev_leg_status": pd.array(STATUSES, dtype="string")})
    assert B.prev_leg_late(df).tolist() == [0, 1, 1, 0, 0, 0]
    assert B.prev_leg_late_or_not_departed(df).tolist() == [0, 1, 1, 0, 1, 0]


def test_variant_is_not_an_official_baseline():
    assert set(B.BASELINES) == {"always_on_time", "prev_leg_late"}


def test_score_baselines_hand_example():
    # y:      1             1              0                0
    # status: arrived_late  not_departed   in_air_dep_late  no_prev_leg
    # prev_leg_late predicts [1, 0, 1, 0]: TP 1, FP 1, FN 1 -> F1 1/2
    # variant predicts       [1, 1, 1, 0]: TP 2, FP 1, FN 0 -> F1 4/5
    df = pd.DataFrame({"arr_del15": pd.array([1, 1, 0, 0], dtype="Int8"),
                       "prev_leg_status": pd.array(["arrived_late", "not_departed",
                                                    "in_air_dep_late", "no_prev_leg"], dtype="string")})
    t = B.score_baselines({"validation": df}).set_index("baseline")
    assert t.loc["always_on_time", "f1"] == 0.0
    assert t.loc["always_on_time", "pr_auc"] == pytest.approx(0.5)
    assert t.loc["always_on_time", "roc_auc"] == pytest.approx(0.5)
    assert t.loc["prev_leg_late", "f1"] == pytest.approx(0.5)
    assert t.loc["prev_leg_late", "roc_auc"] == pytest.approx(0.5)   # TPR 1/2, FPR 1/2
    v = [k for k in t.index if k.startswith("prev_leg_late_or_not_departed")][0]
    assert t.loc[v, "f1"] == pytest.approx(0.8)
