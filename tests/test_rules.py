"""Tests for src/mining/rules.py (Step 4, D-025 item 11)."""
import itertools

import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.mining import rules as R

C = "Cause=NAS"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_rows(n, seed, n_items=10):
    """Transactions shaped like ours: some antecedent items, one cause, one severity."""
    rng = np.random.default_rng(seed)
    items = [f"I{k}" for k in range(n_items)]
    probs = np.linspace(0.6, 0.05, n_items)
    causes = ["Cause=Carrier", "Cause=NAS", "Cause=Weather", "Cause=Unknown"]
    sevs = ["Severity=15-60", "Severity=60-180", "Severity=180+"]
    rows = []
    for _ in range(n):
        t = [i for i, p in zip(items, probs) if rng.random() < p]
        t.append(causes[rng.choice(4, p=[0.45, 0.35, 0.15, 0.05])])
        t.append(sevs[rng.choice(3, p=[0.6, 0.3, 0.1])])
        rows.append(tuple(sorted(t)))
    return rows


def _filter_frame(rules, sup, n):
    """Rows for apply_filters from (antecedent, consequent) pairs and a count table."""
    out = []
    for a, c in rules:
        a = sorted(a)
        out.append((R.rule_text(a, c), a, c, sup[frozenset(a) | {c}], sup[frozenset(a)], sup[frozenset([c])]))
    return pd.DataFrame(out, columns=["rule", "antecedent", "consequent", "n_rule", "n_ante", "n_cons"])


def _one(rules, sup, n):
    return R.apply_filters(_filter_frame(rules, sup, n), sup, n).iloc[0]


def _db(n, a, r, k, ante=("A",), cons=C):
    """Counted database with n rows: antecedent in a, rule in r, consequent in k."""
    assert r <= a and r <= k and a + k - r <= n
    db = {tuple(sorted(ante + (cons,))): r}
    if a - r:
        db[tuple(sorted(ante))] = a - r
    if k - r:
        db[(cons,)] = k - r
    if n - a - k + r:
        db[("Z",)] = n - a - k + r
    return db


def _kept(rules):
    """A kept-rules frame for stability()."""
    return pd.DataFrame({"rule": [R.rule_text(a, c) for a, c in rules], "antecedent": [sorted(a) for a, _ in rules],
                         "consequent": [c for _, c in rules], "status": "kept"})


def _stable(db25, db26, ante=("A",), cons=C):
    r = R.stability(_kept([(ante, cons)]), {"janapr_2425": db25, "janapr_2026": db26})
    return r.iloc[0]


def _tx(seed=0, n_train=3000, n_2026=600, n_test=400):
    """A small transactions frame across train, Jan-Apr 2026 and the test months."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(np.concatenate([
        rng.choice(pd.date_range("2024-01-01", "2025-12-31").to_numpy(), n_train),
        rng.choice(pd.date_range("2026-01-01", "2026-04-30").to_numpy(), n_2026),
        rng.choice(pd.date_range("2026-05-01", "2026-08-31").to_numpy(), n_test)]))
    rows = _random_rows(len(dates), seed + 1)
    items = [[x for x in r if not R.is_consequent(x)] for r in rows]
    cause = [next(x for x in r if x.startswith("Cause=")) for r in rows]
    sev = [next(x for x in r if x.startswith("Severity=")) for r in rows]
    # Season item so that some antecedents never occur in Jan-Apr.
    for it, d in zip(items, dates):
        it.append("Season=Summer" if d.month in (6, 7, 8) else "Season=Other")
        it.sort()
    return pd.DataFrame({"flight_date": dates, "items": items, "cause": pd.array(cause, dtype="string"),
                         "severity": pd.array(sev, dtype="string")})


# ---------------------------------------------------------------------------
# Thresholds and periods
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n, expected", [(2_054_055, 10_271), (1000, 5), (1001, 6), (200, 1), (1, 1)])
def test_min_count_is_exact_ceiling(n, expected):
    assert R.min_count(n) == expected
    assert expected / n >= 0.005 and (expected - 1) / n < 0.005


def test_period_masks_bounds():
    d = pd.Series(pd.to_datetime(["2023-12-31", "2024-01-01", "2024-04-30", "2024-05-01", "2025-12-31",
                                  "2026-01-01", "2026-04-30", "2026-05-01", "2026-08-31"]))
    m = R.period_masks(d)
    assert m["train"].tolist() == [False, True, True, True, True, False, False, False, False]
    assert m["janapr_2425"].tolist() == [False, True, True, False, False, False, False, False, False]
    assert m["janapr_2026"].tolist() == [False, False, False, False, False, True, True, False, False]


def test_rule_text():
    assert R.rule_text(["Wx=Snow", "Carrier=AA"], C) == "Carrier=AA, Wx=Snow -> Cause=NAS"
    assert R.rule_text([], C) == "{} -> Cause=NAS"


# ---------------------------------------------------------------------------
# FP-Growth (counted) against mlxtend
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("min_cnt", [3, 12, 40])
def test_fpgrowth_counted_matches_mlxtend(seed, min_cnt):
    rows = _random_rows(400, seed)
    got = R.fpgrowth_counted(R.counted(rows), min_cnt)
    assert got == R.fpgrowth_mlxtend(rows, min_cnt)
    assert len(got) > 20


def test_fpgrowth_counted_matches_mlxtend_without_consequent_limit():
    rows = _random_rows(300, 7)
    assert R.fpgrowth_counted(R.counted(rows), 5, max_cons=99) == R.fpgrowth_mlxtend(rows, 5, max_cons=99)


def test_counted_equals_one_row_each():
    """Merging identical transactions with their counts changes nothing."""
    rows = _random_rows(200, 3)
    db = R.counted(rows)
    assert len(db) < len(rows)
    assert R.fpgrowth_counted(db, 6) == R.fpgrowth_mlxtend(rows, 6)
    doubled = R.fpgrowth_counted({t: 2 * w for t, w in db.items()}, 12)
    assert doubled == R.fpgrowth_mlxtend(rows + rows, 12)


def test_fpgrowth_has_no_length_limit():
    t = tuple(sorted([f"I{k}" for k in range(9)] + ["Cause=NAS", "Severity=180+"]))
    got = R.fpgrowth_counted({t: 30}, 30)
    # Every subset of the 11 items, except those holding both consequent items.
    assert len(got) == 2 ** 11 - 1 - 2 ** 9
    assert frozenset(t) - {"Severity=180+"} in got
    assert max(map(len, got)) == 10
    assert set(got.values()) == {30}


def test_fpgrowth_output_is_closed_under_subsets():
    got = R.fpgrowth_counted(R.counted(_random_rows(300, 4)), 8)
    for s, cnt in got.items():
        for k in range(1, len(s)):
            for sub in itertools.combinations(s, k):
                assert got[frozenset(sub)] >= cnt


def test_fpgrowth_respects_min_count():
    got = R.fpgrowth_counted(R.counted(_random_rows(300, 5)), 25)
    assert min(got.values()) >= 25


def test_fpgrowth_at_most_one_consequent_item():
    got = R.fpgrowth_counted(R.counted(_random_rows(300, 6)), 4)
    assert max(sum(map(R.is_consequent, s)) for s in got) == 1


# ---------------------------------------------------------------------------
# Rule shape
# ---------------------------------------------------------------------------

def test_candidate_rules_shape():
    rows = _random_rows(400, 8)
    sup = R.fpgrowth_counted(R.counted(rows), 4)
    r = R.candidate_rules(sup, len(rows))
    assert len(r) > 0
    assert r["consequent"].map(R.is_consequent).all()
    assert not r["antecedent"].map(lambda a: any(map(R.is_consequent, a))).any()
    assert (r["antecedent"].map(len) >= 1).all()
    assert r["antecedent"].map(lambda a: a == sorted(a)).all()
    assert r["rule"].is_unique
    # Cause=Unknown is frequent here (5% of rows) but never a consequent.
    assert sup[frozenset(["Cause=Unknown"])] >= 4
    assert "Cause=Unknown" not in set(r["consequent"])
    expected = sum(1 for s in sup if len(s) >= 2 and sum(map(R.is_consequent, s)) == 1 and "Cause=Unknown" not in s)
    assert len(r) == expected


def test_candidate_rule_counts():
    sup = {frozenset(["A"]): 40, frozenset([C]): 50, frozenset(["A", C]): 30}
    r = R.candidate_rules(sup, 100).iloc[0]
    assert (r["rule"], r["n_rule"], r["n_ante"], r["n_cons"]) == ("A -> Cause=NAS", 30, 40, 50)


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def test_measures_hand_checked():
    m = R.measures([3], [4], [5], 10)
    assert m["support"][0] == pytest.approx(0.3)
    assert m["confidence"][0] == pytest.approx(0.75)
    assert m["lift"][0] == pytest.approx(1.5)
    assert m["leverage"][0] == pytest.approx(0.3 - 0.4 * 0.5)
    assert m["conviction"][0] == pytest.approx((1 - 0.5) / (1 - 0.75))
    assert m["antecedent_support"][0] == pytest.approx(0.4)


def test_conviction_is_infinite_at_confidence_one():
    m = R.measures([4, 3], [4, 4], [5, 5], 10)
    assert np.isinf(m["conviction"][0]) and m["conviction"][0] > 0
    assert np.isfinite(m["conviction"][1])


# ---------------------------------------------------------------------------
# Filters (confidence, lift, parent margin)
# ---------------------------------------------------------------------------

def test_min_confidence_edge():
    n = 100_000
    sup = {frozenset(["A"]): 10_000, frozenset([C]): 100, frozenset(["A", C]): 300}   # conf exactly 0.03
    assert _one([(["A"], C)], sup, n)["status"] != "dropped_confidence"
    sup[frozenset(["A", C])] = 299                                                     # 0.0299
    assert _one([(["A"], C)], sup, n)["status"] == "dropped_confidence"


def test_lift_must_exceed_one():
    n = 1000
    sup = {frozenset(["A"]): 100, frozenset([C]): 400, frozenset(["A", C]): 40}       # lift exactly 1
    row = _one([(["A"], C)], sup, n)
    assert row["status"] == "dropped_lift" and pd.isna(row["beaten_by"])


def test_parent_margin_edge_against_base_rate():
    n = 1000
    sup = {frozenset(["A"]): 100, frozenset([C]): 100, frozenset(["A", C]): 11}       # 0.11 = 1.10 x 0.10
    assert _one([(["A"], C)], sup, n)["status"] == "kept"
    sup = {frozenset(["A"]): 1000 - 1, frozenset([C]): 100, frozenset(["A", C]): 109} # 0.1091 < 0.11, lift > 1
    row = _one([(["A"], C)], sup, n)
    assert row["status"] == "dropped_parent" and row["beaten_by"] == "{} -> Cause=NAS"


def test_parent_margin_edge_against_parent_rule():
    n = 10_000
    sup = {frozenset(["A"]): 1000, frozenset(["B"]): 5000, frozenset(["A", "B"]): 500,
           frozenset([C]): 1000, frozenset(["A", C]): 200, frozenset(["B", C]): 500,
           frozenset(["A", "B", C]): 110}                                             # 0.22 = 1.10 x 0.20 (A)
    assert _one([(["A", "B"], C)], sup, n)["status"] == "kept"
    sup[frozenset(["A", "B", C])] = 109
    row = _one([(["A", "B"], C)], sup, n)
    assert row["status"] == "dropped_parent" and row["beaten_by"] == "A -> Cause=NAS"


def test_beaten_by_a_two_level_up_parent():
    """A, B, D -> C passes its direct parents (pairs) but not the single item A."""
    n = 100_000
    sup = {frozenset([C]): 10_000}
    for s, (na, nr) in {("A",): (1000, 500), ("B",): (20_000, 2000), ("D",): (20_000, 2000),
                        ("A", "B"): (900, 300), ("A", "D"): (900, 300), ("B", "D"): (5000, 600),
                        ("A", "B", "D"): (800, 420)}.items():
        sup[frozenset(s)] = na
        sup[frozenset(s) | {C}] = nr
    # Confidence 0.525: beats every pair (0.333, 0.333, 0.12), B, D and the base rate, but not A (0.5 x 1.1 = 0.55).
    row = _one([(["A", "B", "D"], C)], sup, n)
    assert row["status"] == "dropped_parent" and row["beaten_by"] == "A -> Cause=NAS"


def test_beaten_by_is_the_strongest_failing_parent():
    n = 10_000
    sup = {frozenset([C]): 1000, frozenset(["A"]): 1000, frozenset(["A", C]): 400,
           frozenset(["B"]): 1000, frozenset(["B", C]): 450,
           frozenset(["A", "B"]): 500, frozenset(["A", "B", C]): 240}                 # 0.48 < 1.1 x 0.40 and x 0.45
    assert _one([(["A", "B"], C)], sup, n)["beaten_by"] == "B -> Cause=NAS"


def test_filters_run_in_order():
    """A rule failing confidence is reported as dropped_confidence even if it fails the rest too."""
    n = 100_000
    sup = {frozenset(["A"]): 10_000, frozenset([C]): 50_000, frozenset(["A", C]): 100}
    assert _one([(["A"], C)], sup, n)["status"] == "dropped_confidence"


# ---------------------------------------------------------------------------
# Ranks and highlights
# ---------------------------------------------------------------------------

def _ranked(values, cons=None, status=None):
    k = len(values)
    r = pd.DataFrame({"rule": [f"R{i}" for i in range(k)], "consequent": cons or [C] * k,
                      "status": status or ["kept"] * k})
    for m in S.RULE_MEASURES:
        r[m] = values
    return R.add_ranks(r)


def test_ranks_highest_first_with_ties_by_rule_text():
    r = _ranked([0.2, 0.5, 0.5, 0.1])
    assert r["rank_lift"].tolist() == [3, 1, 2, 4]
    assert str(r["rank_lift"].dtype) == "Int32"


def test_ranks_within_consequent_and_kept_only():
    r = _ranked([0.2, 0.5, 0.9, 0.1], cons=[C, C, "Cause=Weather", "Cause=Weather"],
                status=["kept", "kept", "kept", "dropped_parent"])
    assert r["rank_support"].tolist()[:3] == [2, 1, 1]
    assert pd.isna(r["rank_support"].iloc[3])


def test_conviction_infinity_ranks_first():
    r = pd.DataFrame({"rule": ["R0", "R1"], "consequent": [C, C], "status": "kept"})
    for m in S.RULE_MEASURES:
        r[m] = [2.0, np.inf]
    assert R.add_ranks(r)["rank_conviction"].tolist() == [2, 1]


def test_highlights_two_best_mean_rank_per_consequent_stable_only():
    r = pd.DataFrame({"rule": ["R0", "R1", "R2", "R3", "R4", "R5"],
                      "consequent": [C, C, C, C, "Cause=Weather", "Cause=Weather"],
                      "status": ["kept", "kept", "kept", "kept", "kept", "dropped_parent"],
                      "stable": pd.array([True, True, False, True, pd.NA, pd.NA], dtype="boolean"),
                      "lift": [1.5, 1.4, 3.0, 1.2, 2.0, 2.0]})
    ranks = {"R0": 2, "R1": 1, "R2": 1, "R3": 3, "R4": 1, "R5": 1}
    for m in S.RULE_MEASURES:
        r[f"rank_{m}"] = pd.array([ranks[x] for x in r["rule"]], dtype="Int32")
    h = R.add_highlights(r)
    # R2 is unstable, R4 is not checkable, R5 is not kept.
    assert h.loc[h["highlight"], "rule"].tolist() == ["R0", "R1"]
    assert str(h["highlight"].dtype) == "boolean"


def test_highlight_ties_by_lift_then_rule():
    r = pd.DataFrame({"rule": ["R0", "R1", "R2"], "consequent": [C] * 3, "status": "kept",
                      "stable": pd.array([True] * 3, dtype="boolean"), "lift": [1.5, 2.0, 2.0]})
    for m in S.RULE_MEASURES:
        r[f"rank_{m}"] = pd.array([1, 1, 1], dtype="Int32")
    assert R.add_highlights(r, per_consequent=2).loc[lambda x: x["highlight"], "rule"].tolist() == ["R1", "R2"]


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------

def test_stability_values():
    row = _stable(_db(100, 20, 10, 40), _db(200, 40, 22, 60))
    assert row["support_janapr_2425"] == pytest.approx(0.10)
    assert row["confidence_janapr_2425"] == pytest.approx(0.50)
    assert row["lift_janapr_2425"] == pytest.approx(0.5 / 0.4)
    assert row["support_janapr_2026"] == pytest.approx(0.11)
    assert row["confidence_janapr_2026"] == pytest.approx(0.55)
    assert row["lift_janapr_2026"] == pytest.approx(0.55 / 0.3)
    assert row["stable"] == True  # noqa: E712  (diff exactly 0.05, ratio 1.1)


@pytest.mark.parametrize("r26, a26, expected", [(20, 40, True), (21, 42, False), (5, 10, True), (4, 8, False)])
def test_stability_support_ratio_edges(r26, a26, expected):
    """Ratio 2 and 0.5 are stable; 2.1 and 0.4 are not (confidence 0.5 in both periods)."""
    assert _stable(_db(100, 20, 10, 30), _db(100, a26, r26, 30))["stable"] == expected


def test_stability_confidence_change_edge():
    assert _stable(_db(100, 20, 10, 30), _db(100, 20, 11, 30))["stable"] == True    # noqa: E712  0.55 vs 0.50
    assert _stable(_db(100, 20, 10, 30), _db(1000, 200, 111, 300))["stable"] == False  # noqa: E712  0.555


def test_stability_needs_lift_above_one_in_2026():
    assert _stable(_db(100, 20, 10, 30), _db(100, 20, 10, 50))["stable"] == False   # noqa: E712  lift exactly 1


def test_stability_rule_with_no_janapr_rows():
    db25 = _db(100, 20, 10, 30)
    db26 = {(C,): 30, ("Z",): 70}                                                    # antecedent never occurs
    row = _stable(db25, db26)
    assert pd.isna(row["stable"])
    assert np.isnan(row["confidence_janapr_2026"]) and np.isnan(row["support_janapr_2026"])
    assert row["confidence_janapr_2425"] == pytest.approx(0.5)


def test_stability_only_for_kept_rules():
    r = _kept([(("A",), C)]).assign(status="dropped_parent")
    out = R.stability(r, {"janapr_2425": _db(100, 20, 10, 30), "janapr_2026": _db(100, 20, 10, 30)})
    assert pd.isna(out["stable"].iloc[0]) and np.isnan(out["lift_janapr_2026"].iloc[0])


def test_count_itemsets():
    db = {("A", "B", C): 3, ("A",): 2, ("B", C): 5}
    got = R.count_itemsets(db, [frozenset(["A"]), frozenset([C]), frozenset(["A", C]), frozenset(["Q"])])
    assert got == {frozenset(["A"]): 5, frozenset([C]): 8, frozenset(["A", C]): 3, frozenset(["Q"]): 0}


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mined():
    tx = _tx()
    r, stats = R.mine_rules(tx)
    return tx, r, stats


def test_mine_rules_output_matches_schema(mined):
    _, r, _ = mined
    S.validate(r, S.RULES)
    assert set(r["status"]) <= set(S.RULE_STATUSES)
    assert (r["status"] == "kept").sum() > 0


def test_mine_rules_uses_training_data_only(mined):
    tx, _, stats = mined
    n = int(R.period_masks(tx["flight_date"])["train"].sum())
    assert stats["train"] == n and stats["min_count"] == R.min_count(n)


def test_mine_rules_ignores_test_months(mined):
    tx, r, _ = mined
    t2 = tx.copy()
    test = (t2["flight_date"] >= "2026-05-01").to_numpy()
    t2.loc[test, "cause"] = "Cause=Weather"
    t2.loc[test, "items"] = pd.Series([["Carrier=ZZ"]] * int(test.sum()), index=t2.index[test])
    assert R.rules_hash(R.mine_rules(t2)[0]) == R.rules_hash(r)


def test_mine_rules_deterministic_and_order_free(mined):
    tx, r, _ = mined
    shuffled = tx.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert R.rules_hash(R.mine_rules(shuffled)[0]) == R.rules_hash(r)


def test_mine_rules_status_matches_measures(mined):
    _, r, _ = mined
    kept = r[r["status"] == "kept"]
    assert (kept["confidence"] >= 0.03).all() and (kept["lift"] > 1).all()
    assert kept["beaten_by"].isna().all()
    assert r.loc[r["status"] == "dropped_parent", "beaten_by"].notna().all()
    assert kept[[f"rank_{m}" for m in S.RULE_MEASURES]].notna().all().all()
    assert r.loc[r["status"] != "kept", "stable"].isna().all()
    assert (r.loc[r["highlight"].astype(bool), "status"] == "kept").all()
    assert r.loc[r["highlight"].astype(bool), "stable"].astype(bool).all()


def test_mine_rules_kept_rules_beat_every_parent(mined):
    """Recheck the margin from the stored measures (independent of the integer check)."""
    _, r, stats = mined
    sup, n = stats["_sup"], stats["train"]
    for a, c, cf in r.loc[r["status"] == "kept", ["antecedent", "consequent", "confidence"]].itertuples(index=False):
        for k in range(len(a)):
            for sub in itertools.combinations(a, k):
                pc = sup[frozenset([c])] / n if not sub else sup[frozenset(sub) | {c}] / sup[frozenset(sub)]
                assert cf >= 1.1 * pc - 1e-12


def test_summer_only_rule_is_not_checkable(mined):
    _, r, _ = mined
    summer = r[(r["status"] == "kept") & r["antecedent"].map(lambda a: "Season=Summer" in a)]
    assert summer["stable"].isna().all()
