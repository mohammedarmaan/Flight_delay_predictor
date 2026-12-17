"""Tests for src/analysis/mining_figures.py (D-027 item 8) and sample_records.py (D-029 item 5)."""
import os
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.analysis import mining_figures as MF
from src.analysis import sample_records as SR
from src.mining import rules as R


def _rules(rows):
    """A small rules-like frame: (antecedent, consequent, confidence, lift, status)."""
    df = pd.DataFrame(rows, columns=["antecedent", "consequent", "confidence", "lift", "status"])
    df["rule"] = [R.rule_text(a, c) for a, c in zip(df["antecedent"], df["consequent"])]
    return df


def test_funnel_counts_equal_the_status_counts():
    st = ["kept"] * 3 + ["dropped_parent"] * 5 + ["dropped_lift"] * 7 + ["dropped_confidence"]
    f = MF.funnel(pd.DataFrame({"status": st}))
    assert f["rules"].tolist() == [16, 15, 8, 3]


def test_best_parent_confidence_includes_the_base_rate():
    c = "Cause=NAS"
    r = _rules([(["A=1"], c, 0.30, 1.5, "kept"),            # base rate 0.2
                (["B=1"], c, 0.25, 1.25, "kept"),
                (["A=1", "B=1"], c, 0.32, 1.6, "dropped_parent"),
                (["C=1"], c, 0.10, 0.5, "dropped_lift")])
    bp = MF.best_parent_confidence(r)
    assert bp.tolist() == pytest.approx([0.2, 0.2, 0.30, 0.2])


def test_base_rates_must_agree_within_a_consequent():
    r = _rules([(["A=1"], "Cause=NAS", 0.3, 1.5, "kept"), (["B=1"], "Cause=NAS", 0.3, 1.0, "kept")])
    with pytest.raises(ValueError, match="base rate"):
        MF.base_rates(r)


def test_monthly_lift_formula_and_the_gap_rule():
    assert MF.lift_from_counts(30, 100, 200, 1000) == pytest.approx((30 / 100) / (200 / 1000))
    assert np.isnan(MF.lift_from_counts(30, 99, 200, 1000))
    assert np.isnan(MF.lift_from_counts(0, 100, 0, 1000))
    tx = pd.DataFrame({
        "flight_date": pd.to_datetime(["2024-01-05"] * 4 + ["2024-02-03"] * 2),
        "items": [["A=1"], ["A=1"], ["B=1"], ["B=1"], ["A=1"], ["B=1"]],
        "cause": ["Cause=NAS", "Cause=Carrier", "Cause=NAS", "Cause=Carrier", "Cause=NAS", "Cause=NAS"],
        "severity": ["Severity=15-60"] * 6})
    rules = _rules([(["A=1"], "Cause=NAS", 0.5, 1.0, "kept")])
    ml = MF.monthly_lift(tx, rules, gap_min=2)
    jan = ml[ml["month"] == "2024-01"].iloc[0]
    assert (jan["n"], jan["n_ante"], jan["n_rule"], jan["n_cons"]) == (4, 2, 1, 2)
    assert jan["lift"] == pytest.approx((1 / 2) / (2 / 4))
    assert np.isnan(ml[ml["month"] == "2024-02"]["lift"].iloc[0])        # only 1 transaction with A=1


def test_bootstrap_lift_is_reproducible_and_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    db = {}
    for _ in range(4000):
        a = rng.random() < 0.3
        c = rng.random() < (0.6 if a else 0.3)
        t = tuple(sorted((["A=1"] if a else ["B=1"]) + (["Cause=NAS"] if c else ["Cause=Carrier"])))
        db[t] = db.get(t, 0) + 1
    rules = _rules([(["A=1"], "Cause=NAS", 0.0, 0.0, "kept")])
    x = MF.bootstrap_lift(db, rules, n_boot=300, seed=6220)
    y = MF.bootstrap_lift(db, rules, n_boot=300, seed=6220)
    pd.testing.assert_frame_equal(x, y)
    n = sum(db.values())
    na = sum(w for t, w in db.items() if "A=1" in t)
    nr = sum(w for t, w in db.items() if {"A=1", "Cause=NAS"} <= set(t))
    nc = sum(w for t, w in db.items() if "Cause=NAS" in t)
    assert x["lift"].iloc[0] == pytest.approx((nr / na) / (nc / n))
    assert x["lo"].iloc[0] < x["lift"].iloc[0] < x["hi"].iloc[0]


def test_family_table_counts_each_family_once_per_rule():
    r = _rules([(["Wx=Rain", "Wind=High"], "Cause=Weather", 0.2, 2.0, "kept"),
                (["Carrier=OO", "DestWx=Snow"], "Cause=Weather", 0.2, 3.0, "kept"),
                (["Carrier=AA"], "Cause=Weather", 0.2, 5.0, "dropped_parent")])
    cnt, best = MF.family_table(r)
    assert cnt.loc["Cause=Weather", "Origin weather"] == 1                # Wx= and Wind= are one family
    assert cnt.loc["Cause=Weather", "Carrier"] == 1 and best.loc["Cause=Weather", "Carrier"] == 3.0
    assert cnt.loc["Cause=Weather", "Dest weather"] == 1
    assert cnt.to_numpy().sum() == 3
    with pytest.raises(ValueError, match="unknown item family"):
        MF.family("Foo=1")


def test_transactions_are_read_without_test_months(tmp_path):
    df = pd.DataFrame({"flight_date": pd.to_datetime(["2025-12-31", "2026-04-30", "2026-05-01", "2026-08-31"]),
                       "x": [1, 2, 3, 4]})
    p = tmp_path / "tx.parquet"
    df.to_parquet(p, index=False)
    out = MF.read_transactions(str(p))
    assert out["x"].tolist() == [1, 2] and out["flight_date"].max() <= MF.MINING_END


def test_mine_rules_settings_are_optional_and_default_to_d025():
    import inspect
    sig = inspect.signature(R.mine_rules)
    assert sig.parameters["min_support"].default == Fraction(5, 1000)
    assert sig.parameters["parent_margin"].default == Fraction(11, 10)
    assert MF.CHOSEN == (R.MIN_SUPPORT, R.PARENT_MARGIN)
    assert MF.CHOSEN[0] in MF.SUPPORT_GRID and MF.CHOSEN[1] in MF.MARGIN_GRID


@pytest.mark.skipif(not os.path.exists(S.TRANSACTIONS.path) or not os.path.exists(S.RULES.path),
                    reason="needs data/mining/")
def test_the_d025_cell_reproduces_rules_parquet():
    tx = MF.read_transactions()
    sens = MF.sensitivity(tx, supports=[R.MIN_SUPPORT], margins=[R.PARENT_MARGIN])
    row = sens.iloc[0]
    assert (row["kept"], row["checkable"], row["stable"]) == (148, 134, 120)
    assert row["hash"] == R.rules_hash(pd.read_parquet(S.RULES.path))


# --- sample_records -----------------------------------------------------------------------


def test_transposed_tables_fit_100_characters_and_refuse_wide_tables():
    df = pd.DataFrame({"items": [["Carrier=OO", "DepHour=Afternoon", "Dist=Medium", "Origin=ORD",
                                  "PrevLeg=NotDeparted", "Season=Winter"]] * 3,
                       "when": [pd.Timestamp("2024-02-22 18:55", tz="UTC")] * 3, "x": [1.23456, np.nan, 3]})
    out = SR.transposed(df)
    assert max(len(line) for line in out.splitlines()) <= 100
    assert "2024-02-22 18:55 UTC" in out and "NA" in out and "1.235" in out
    with pytest.raises(ValueError, match="at most 8"):
        SR.transposed(pd.DataFrame({f"c{i}": [1] for i in range(9)}))


def test_pick_flights_is_deterministic_and_training_period_only(tmp_path):
    from tests.test_train import fake_features
    f = pd.concat([fake_features(60, "2024-03-01"), fake_features(60, "2026-05-01", seed=1)], ignore_index=True)
    f["dest"] = f["dest"].astype("string")
    p = tmp_path / "fc.parquet"
    f.to_parquet(p, index=False)
    a, b = SR.pick_flights(str(p)), SR.pick_flights(str(p))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 3 and (a["arr_del15"].astype(int) == 1).all()
    assert a["flight_date"].max() <= SR.TRAIN_END
