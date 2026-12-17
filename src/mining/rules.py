"""Mine delay rules from ``data/mining/transactions.parquet`` (Step 4, D-025).

* **Data:** all training transactions (2024-25), never a sample (D-025 item 1).
* **FP-Growth, counted once per distinct transaction** (item 2): the same algorithm and
  output as one row per transaction; checked against ``mlxtend.fpgrowth`` in the tests
  and, with ``--check-mlxtend``, on all training data (about 2+ hours).
* **Rules** (item 3): exactly one ``Cause=`` or ``Severity=`` consequent, one or more
  antecedent items, no length limit; ``Cause=Unknown`` is never a consequent.
* **Filters, in order** (items 4-6): minimum support 0.5% (defines the candidates), then
  minimum confidence 0.03, lift > 1, and a +10% confidence margin over every more general
  rule with the same consequent (every proper subset of the antecedent, including the empty
  one, i.e. the base rate). Every comparison is made on integer counts, so edge cases are
  exact.
* **Measures and ranks** (item 7), **stability** on Jan-Apr 2026 against Jan-Apr 2024-25
  (item 8), **highlights** (item 9), output per ``src.schemas.RULES`` (item 10).

Run from the repo root: ``.venv/bin/python -m src.mining.rules [--check-mlxtend]``
"""
from __future__ import annotations

import argparse
import itertools
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import schemas as S
from src.mining.transactions import CAUSE_UNKNOWN, PERIODS

log = logging.getLogger("rules")
LOG_DIR = "logs"

# --- D-025 settings ----------------------------------------------------------
MIN_SUPPORT = Fraction(5, 1000)        # item 4: 0.5% of training transactions
MIN_CONFIDENCE = Fraction(3, 100)      # item 5: 0.03
PARENT_MARGIN = Fraction(11, 10)       # item 6b: confidence >= 1.10 x every parent's
STABLE_CONF_DIFF = Fraction(5, 100)    # item 8: |confidence change| <= 0.05
STABLE_SUPPORT_RATIO = (Fraction(1, 2), Fraction(2))   # item 8: support ratio in [0.5, 2]
HIGHLIGHTS_PER_CONSEQUENT = 2          # item 9
CONSEQUENT_PREFIXES = ("Cause=", "Severity=")
JANAPR = (1, 2, 3, 4)

Itemset = FrozenSet[str]
Db = Dict[Tuple[str, ...], int]


def is_consequent(item: str) -> bool:
    return item.startswith(CONSEQUENT_PREFIXES)


def min_count(n: int, fraction: Fraction = MIN_SUPPORT) -> int:
    """Smallest count with count / n >= fraction (exact)."""
    return -(-n * fraction.numerator // fraction.denominator)


def rule_text(antecedent: Iterable[str], consequent: str) -> str:
    a = sorted(antecedent)
    return f"{', '.join(a) if a else '{}'} -> {consequent}"


# ---------------------------------------------------------------------------
# Transactions -> counted database
# ---------------------------------------------------------------------------

def full_items(tx: pd.DataFrame) -> List[Tuple[str, ...]]:
    """Each transaction's antecedent items plus its cause and severity, sorted."""
    return [tuple(sorted(list(i) + [c, s])) for i, c, s in zip(tx["items"], tx["cause"], tx["severity"])]


def counted(rows: Iterable[Tuple[str, ...]]) -> Db:
    """{distinct transaction: number of times it occurs}, in first-seen order."""
    db: Db = defaultdict(int)
    for r in rows:
        db[r] += 1
    return dict(db)


def period_masks(flight_date: pd.Series) -> Dict[str, np.ndarray]:
    """Training (mining) data and the two stability periods (D-025 items 1 and 8)."""
    bounds = {name: (pd.Timestamp(a), pd.Timestamp(b)) for name, a, b in PERIODS}
    train = ((flight_date >= bounds["train"][0]) & (flight_date <= bounds["train"][1])).to_numpy()
    val = ((flight_date >= bounds["validation"][0]) & (flight_date <= bounds["validation"][1])).to_numpy()
    janapr = flight_date.dt.month.isin(JANAPR).to_numpy()
    return {"train": train, "janapr_2425": train & janapr, "janapr_2026": val & janapr}


# ---------------------------------------------------------------------------
# FP-Growth over counted transactions (D-025 item 2)
# ---------------------------------------------------------------------------

def fpgrowth_counted(db: Db, min_cnt: int, is_cons: Callable[[str], bool] = is_consequent,
                     max_cons: int = 1) -> Dict[Itemset, int]:
    """Every itemset with count >= ``min_cnt`` and at most ``max_cons`` consequent items.

    FP-Growth by pattern growth on conditional pattern bases. A base is a dict
    {prefix path (items in global frequency order): total count}, which merges identical
    paths the way an FP-tree's shared prefixes do; the input transactions are already
    merged with their counts. Itemsets with more than ``max_cons`` consequent items are not
    grown (no rule can use them); every subset of a returned itemset is also returned.
    """
    counts: Dict[str, int] = defaultdict(int)
    for t, w in db.items():
        for i in t:
            counts[i] += w
    freq = {i: c for i, c in counts.items() if c >= min_cnt}
    rank = {i: r for r, i in enumerate(sorted(freq, key=lambda i: (-freq[i], i)))}
    base: Dict[Tuple[str, ...], int] = defaultdict(int)
    for t, w in db.items():
        path = tuple(sorted((i for i in set(t) if i in rank), key=rank.__getitem__))
        if path:
            base[path] += w
    out: Dict[Itemset, int] = {}

    def grow(base: Dict[Tuple[str, ...], int], suffix: Tuple[str, ...], n_cons: int) -> None:
        c: Dict[str, int] = defaultdict(int)
        for path, w in base.items():
            for i in path:
                c[i] += w
        for i in sorted(c, key=rank.__getitem__):
            ci = c[i]
            if ci < min_cnt:
                continue
            k = n_cons + bool(is_cons(i))
            if k > max_cons:
                continue
            new = suffix + (i,)
            out[frozenset(new)] = ci
            cond: Dict[Tuple[str, ...], int] = defaultdict(int)
            for path, w in base.items():
                try:
                    p = path.index(i)
                except ValueError:
                    continue
                if p:
                    pre = tuple(x for x in path[:p] if c[x] >= min_cnt)
                    if pre:
                        cond[pre] += w
            if cond:
                grow(cond, new, k)

    grow(dict(base), (), 0)
    return out


def fpgrowth_mlxtend(rows: List[Tuple[str, ...]], min_cnt: int,
                     is_cons: Callable[[str], bool] = is_consequent, max_cons: int = 1) -> Dict[Itemset, int]:
    """Reference: ``mlxtend.fpgrowth`` on one row per transaction, same output format."""
    from mlxtend.frequent_patterns import fpgrowth
    n = len(rows)
    vocab = sorted({x for r in rows for x in r})
    col = {v: k for k, v in enumerate(vocab)}
    m = np.zeros((n, len(vocab)), dtype=bool)
    for k, r in enumerate(rows):
        m[k, [col[x] for x in r]] = True
    fi = fpgrowth(pd.DataFrame(m, columns=vocab), min_support=min_cnt / n, use_colnames=True)
    return {frozenset(s): int(round(v * n)) for s, v in zip(fi["itemsets"], fi["support"])
            if sum(map(is_cons, s)) <= max_cons}


# ---------------------------------------------------------------------------
# Rules, filters and measures (D-025 items 3-7)
# ---------------------------------------------------------------------------

def candidate_rules(sup: Dict[Itemset, int], n: int) -> pd.DataFrame:
    """One row per frequent itemset with exactly one consequent and >= 1 antecedent item."""
    rows = []
    for s, cnt in sup.items():
        cons = [x for x in s if is_consequent(x)]
        if len(cons) != 1 or len(s) < 2 or cons[0] == CAUSE_UNKNOWN:
            continue
        c = cons[0]
        a = s - {c}
        rows.append((rule_text(a, c), sorted(a), c, cnt, sup[a], sup[frozenset([c])]))
    r = pd.DataFrame(rows, columns=["rule", "antecedent", "consequent", "n_rule", "n_ante", "n_cons"])
    return r.sort_values(["consequent", "rule"], kind="mergesort").reset_index(drop=True)


def _parent_failure(ante: List[str], cons: str, n_rule: int, n_ante: int,
                    sup: Dict[Itemset, int], n: int, margin: Fraction = PARENT_MARGIN) -> Optional[str]:
    """The parent rule this rule fails to beat by the margin (highest parent confidence), or None.

    Parents are every proper subset of the antecedent, including the empty one, whose
    confidence is the consequent's base rate. ``rule conf >= 1.10 x parent conf`` is checked
    as ``10 * n_rule * n_parent >= 11 * n_parent_rule * n_ante`` (exact).
    """
    worst = None
    for k in range(len(ante)):
        for sub in itertools.combinations(ante, k):
            sub_s = frozenset(sub)
            n_p = sup[sub_s] if sub else n
            n_pc = sup[sub_s | {cons}]
            if margin.denominator * n_rule * n_p < margin.numerator * n_pc * n_ante:
                key = (Fraction(n_pc, n_p), rule_text(sub, cons))
                if worst is None or key[0] > worst[0] or (key[0] == worst[0] and key[1] < worst[1]):
                    worst = key
    return None if worst is None else worst[1]


def apply_filters(r: pd.DataFrame, sup: Dict[Itemset, int], n: int,
                  parent_margin: Fraction = PARENT_MARGIN) -> pd.DataFrame:
    """Status (first filter failed) and ``beaten_by``, in D-025 order: confidence, lift, parent.

    ``parent_margin`` is only changed by the D-027 sensitivity grid; the default is D-025's.
    """
    status, beaten = [], []
    for ante, c, nr, na, nc in zip(r["antecedent"], r["consequent"], r["n_rule"], r["n_ante"], r["n_cons"]):
        if MIN_CONFIDENCE.denominator * nr < MIN_CONFIDENCE.numerator * na:
            status.append("dropped_confidence"); beaten.append(None)
        elif not nr * n > nc * na:
            status.append("dropped_lift"); beaten.append(None)
        else:
            parent = _parent_failure(ante, c, nr, na, sup, n, parent_margin)
            status.append("kept" if parent is None else "dropped_parent"); beaten.append(parent)
    return r.assign(status=status, beaten_by=pd.array(beaten, dtype="string"))


def measures(n_rule, n_ante, n_cons, n: int) -> Dict[str, np.ndarray]:
    """Support, confidence, lift, leverage and conviction from counts (arrays)."""
    n_rule, n_ante, n_cons = (np.asarray(x, dtype=float) for x in (n_rule, n_ante, n_cons))
    sup, sa, sc = n_rule / n, n_ante / n, n_cons / n
    conf = n_rule / n_ante
    with np.errstate(divide="ignore"):
        conviction = np.where(conf >= 1.0, np.inf, (1.0 - sc) / (1.0 - np.minimum(conf, 1.0)))
    return {"support": sup, "confidence": conf, "lift": conf / sc, "leverage": sup - sa * sc,
            "conviction": conviction, "antecedent_support": sa}


def add_ranks(r: pd.DataFrame) -> pd.DataFrame:
    """Kept rules: rank 1 = highest value of each measure within the consequent; ties by rule text."""
    r = r.copy()
    kept = r["status"] == "kept"
    for m in S.RULE_MEASURES:
        col = pd.Series(pd.NA, index=r.index, dtype="Int32")
        k = r[kept].sort_values(["consequent", "rule"], kind="mergesort")
        k = k.sort_values(["consequent", m], ascending=[True, False], kind="mergesort")
        col[k.index] = k.groupby("consequent").cumcount().to_numpy() + 1
        r[f"rank_{m}"] = col
    return r


# ---------------------------------------------------------------------------
# Stability and highlights (D-025 items 8 and 9)
# ---------------------------------------------------------------------------

def count_itemsets(db: Db, itemsets: Iterable[Itemset]) -> Dict[Itemset, int]:
    """Exact count of each itemset in a counted database."""
    itemsets = list(dict.fromkeys(itemsets))
    out = {s: 0 for s in itemsets}
    for t, w in db.items():
        ts = set(t)
        for s in itemsets:
            if s <= ts:
                out[s] += w
    return out


def stability(r: pd.DataFrame, dbs: Dict[str, Db]) -> pd.DataFrame:
    """Support, confidence and lift of each kept rule in each stability period, and ``stable``.

    ``stable`` = lift > 1 on Jan-Apr 2026, |confidence change| <= 0.05 and support ratio
    in [0.5, 2] against Jan-Apr 2024-25, compared exactly on counts. Null when the
    antecedent has no rows in either period (e.g. it needs a summer or fall item).
    """
    r = r.copy()
    kept = (r["status"] == "kept").to_numpy()
    ks = r.index[kept]
    need = []
    for a, c in zip(r.loc[ks, "antecedent"], r.loc[ks, "consequent"]):
        need += [frozenset(a), frozenset(a) | {c}, frozenset([c])]
    counts = {}
    for p in S.RULE_PERIODS:
        db = dbs[p]
        nn = sum(db.values())
        cnt = count_itemsets(db, need)
        counts[p] = (nn, cnt)
        for m in ("support", "confidence", "lift"):
            r[f"{m}_{p}"] = np.nan
        for i, a, c in zip(ks, r.loc[ks, "antecedent"], r.loc[ks, "consequent"]):
            na, nr, nc = cnt[frozenset(a)], cnt[frozenset(a) | {c}], cnt[frozenset([c])]
            if na == 0 or nn == 0:
                continue
            r.at[i, f"support_{p}"] = nr / nn
            r.at[i, f"confidence_{p}"] = nr / na
            r.at[i, f"lift_{p}"] = (nr / na) / (nc / nn) if nc else np.nan
    stable = pd.Series(pd.NA, index=r.index, dtype="boolean")
    (n25, c25), (n26, c26) = counts["janapr_2425"], counts["janapr_2026"]
    lo, hi = STABLE_SUPPORT_RATIO
    for i, a, c in zip(ks, r.loc[ks, "antecedent"], r.loc[ks, "consequent"]):
        a_s, ac = frozenset(a), frozenset(a) | {c}
        a25, r25, a26, r26, k26 = c25[a_s], c25[ac], c26[a_s], c26[ac], c26[frozenset([c])]
        if a25 == 0 or a26 == 0:
            continue
        lift_ok = r26 * n26 > k26 * a26
        conf_ok = abs(Fraction(r26, a26) - Fraction(r25, a25)) <= STABLE_CONF_DIFF
        if r25 == 0:
            ratio_ok = False
        else:
            ratio = Fraction(r26 * n25, n26 * r25)
            ratio_ok = lo <= ratio <= hi
        stable[i] = bool(lift_ok and conf_ok and ratio_ok)
    r["stable"] = stable
    return r


def add_highlights(r: pd.DataFrame, per_consequent: int = HIGHLIGHTS_PER_CONSEQUENT) -> pd.DataFrame:
    """Per consequent, the kept and stable rules with the best mean rank over the five measures.

    Ties by lift (higher first), then rule text.
    """
    r = r.copy()
    ok = (r["status"] == "kept") & r["stable"].fillna(False).astype(bool)
    k = r[ok].assign(_mean=r.loc[ok, [f"rank_{m}" for m in S.RULE_MEASURES]].astype(float).mean(axis=1))
    k = k.sort_values(["consequent", "_mean", "lift", "rule"], ascending=[True, True, False, True], kind="mergesort")
    pick = k.groupby("consequent").head(per_consequent).index
    r["highlight"] = pd.array(r.index.isin(pick), dtype="boolean")
    return r


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def mine_rules(tx: pd.DataFrame, min_support: Fraction = MIN_SUPPORT,
               parent_margin: Fraction = PARENT_MARGIN) -> Tuple[pd.DataFrame, Dict]:
    """Transactions -> (``RULES`` frame, stats for the log).

    ``min_support`` and ``parent_margin`` are only changed by the D-027 sensitivity grid;
    the defaults are D-025's, so ``rules.parquet`` is unchanged.
    """
    masks = period_masks(tx["flight_date"])
    rows = full_items(tx)
    dbs = {p: counted(r for r, m in zip(rows, masks[p]) if m) for p in ("train",) + S.RULE_PERIODS}
    n = int(masks["train"].sum())
    mc = min_count(n, min_support)
    t0 = time.time()
    sup = fpgrowth_counted(dbs["train"], mc)
    secs = time.time() - t0
    r = candidate_rules(sup, n)
    r = apply_filters(r, sup, n, parent_margin)
    ms = measures(r["n_rule"], r["n_ante"], r["n_cons"], n)
    for k, v in ms.items():
        r[k] = v
    r = add_ranks(r)
    r = stability(r, dbs)
    r = add_highlights(r)
    stats = {"train": n, "distinct": len(dbs["train"]), "min_count": mc, "itemsets": len(sup), "fp_seconds": secs,
             "periods": {p: sum(dbs[p].values()) for p in S.RULE_PERIODS},
             "base_rates": {next(iter(s)): c / n for s, c in sup.items() if len(s) == 1 and is_consequent(next(iter(s)))}}
    out = r[S.RULES.names].copy()
    out["rule"] = out["rule"].astype("string")
    out["consequent"] = out["consequent"].astype("string")
    out["status"] = out["status"].astype("string")
    out = out.sort_values(["consequent", "rule"], kind="mergesort").reset_index(drop=True)
    return S.validate(out, S.RULES), {**stats, "_sup": sup, "_dbs": dbs, "_rows_train": [x for x, m in zip(rows, masks["train"]) if m]}


def rules_hash(r: pd.DataFrame) -> str:
    from src.weather.clean import content_hash
    return content_hash(r.assign(antecedent=r["antecedent"].map("|".join)))


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

def _setup_logging() -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"rules_{datetime.now():%Y%m%d-%H%M}.log")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return path


def _table(df: pd.DataFrame, cols: List[str]) -> str:
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        return df[cols].round(4).to_string(index=False)


def report(r: pd.DataFrame, stats: Dict) -> None:
    """Everything D-025 asks for in the log."""
    log.info("training transactions %s (%s distinct); Jan-Apr 2024-25 %s; Jan-Apr 2026 %s",
             stats["train"], stats["distinct"], stats["periods"]["janapr_2425"], stats["periods"]["janapr_2026"])
    log.info("consequent base rates (train): %s", {k: round(v, 4) for k, v in sorted(stats["base_rates"].items())})
    log.info("FP-Growth (counted): min support 0.5%% = %s transactions; %s itemsets (<= 1 consequent item) in %.1f s",
             stats["min_count"], stats["itemsets"], stats["fp_seconds"])
    st = r["status"].value_counts()
    n_cand = len(r)
    left = n_cand
    log.info("filters (D-025 items 4-6):")
    log.info("  candidate rules (min support): %s", n_cand)
    for s, label in (("dropped_confidence", "min confidence 0.03"), ("dropped_lift", "lift > 1"),
                     ("dropped_parent", "parent margin +10%")):
        d = int(st.get(s, 0))
        left -= d
        log.info("  %-22s dropped %5s, left %5s", label, d, left)
    k = r[r["status"] == "kept"]
    log.info("kept %s | by consequent %s | antecedent sizes %s", len(k), k["consequent"].value_counts().to_dict(),
             k["antecedent"].map(len).value_counts().sort_index().to_dict())
    for m in S.RULE_MEASURES:
        top = k.sort_values("rule", kind="mergesort").sort_values(m, ascending=False, kind="mergesort").head(10)
        log.info("top 10 kept rules by %s:\n%s", m, _table(top, ["rule", "support", "confidence", "lift", "leverage", "conviction"]))
    chk = k[k["stable"].notna()]
    log.info("stability (D-025 item 8): %s kept, %s checkable, %s not (antecedent has no Jan-Apr rows)",
             len(k), len(chk), len(k) - len(chk))
    log.info("  lift > 1: Jan-Apr 2026 %.3f, Jan-Apr 2024-25 %.3f",
             (chk["lift_janapr_2026"] > 1).mean(), (chk["lift_janapr_2425"] > 1).mean())
    d = (chk["confidence_janapr_2026"] - chk["confidence_janapr_2425"]).abs()
    d_all = (chk["confidence_janapr_2026"] - chk["confidence"]).abs()
    log.info("  |confidence change| vs Jan-Apr 2024-25: median %.4f, p90 %.4f; vs all of 2024-25: median %.4f, p90 %.4f",
             d.median(), d.quantile(0.9), d_all.median(), d_all.quantile(0.9))
    ratio = chk["support_janapr_2026"] / chk["support_janapr_2425"]
    ratio_all = chk["support_janapr_2026"] / chk["support"]
    log.info("  support ratio Jan-Apr 2026 / Jan-Apr 2024-25: median %.3f, p10 %.3f, p90 %.3f, min %.3f, max %.3f",
             ratio.median(), ratio.quantile(0.1), ratio.quantile(0.9), ratio.min(), ratio.max())
    log.info("  support ratio Jan-Apr 2026 / all of 2024-25: median %.3f, p10 %.3f, p90 %.3f",
             ratio_all.median(), ratio_all.quantile(0.1), ratio_all.quantile(0.9))
    log.info("  stable: %s of %s checkable; by consequent %s", int(chk["stable"].sum()), len(chk),
             chk[chk["stable"].astype(bool)]["consequent"].value_counts().to_dict())
    # Armaan's D-025 note: an absolute 0.05 is loose for rare consequents, so show the relative change too.
    rare = chk[chk["consequent"].isin(["Cause=Weather", "Severity=180+"])].assign(
        conf_change=lambda x: x["confidence_janapr_2026"] - x["confidence_janapr_2425"],
        rel_change=lambda x: (x["confidence_janapr_2026"] - x["confidence_janapr_2425"]) / x["confidence_janapr_2425"])
    log.info("relative confidence change, Jan-Apr 2026 vs Jan-Apr 2024-25, for Cause=Weather and Severity=180+ rules:\n%s",
             _table(rare.sort_values(["consequent", "rule"]),
                    ["rule", "confidence_janapr_2425", "confidence_janapr_2026", "conf_change", "rel_change", "stable"]))
    h = r[r["highlight"]]
    log.info("highlights (%s):\n%s", len(h), _table(h, ["rule", "support", "confidence", "lift", "leverage", "conviction",
                                                        "lift_janapr_2026", "confidence_janapr_2026"]))


def check_mlxtend(stats: Dict) -> bool:
    """D-025 item 2: compare with ``mlxtend.fpgrowth`` on all training data (about 2+ hours)."""
    log.info("--check-mlxtend: running mlxtend.fpgrowth on all %s training transactions", stats["train"])
    t0 = time.time()
    ref = fpgrowth_mlxtend(stats["_rows_train"], stats["min_count"])
    same = ref == stats["_sup"]
    log.info("mlxtend: %s itemsets (<= 1 consequent item) in %.0f s; identical itemsets and counts: %s",
             len(ref), time.time() - t0, same)
    return same


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-mlxtend", action="store_true", help="also compare with mlxtend on all training data (2+ hours)")
    args = ap.parse_args(argv)
    log_path = _setup_logging()
    tx = pd.read_parquet(S.TRANSACTIONS.path, columns=["flight_date", "items", "cause", "severity"])
    log.info("input: %s, %s transactions", S.TRANSACTIONS.path, len(tx))
    r, stats = mine_rules(tx)
    del tx
    report(r, stats)
    if args.check_mlxtend and not check_mlxtend(stats):
        log.error("counted FP-Growth does not match mlxtend; nothing written")
        return 1
    log.info("content hash (compare across machines): %s", rules_hash(r))
    os.makedirs(os.path.dirname(S.RULES.path), exist_ok=True)
    r.to_parquet(S.RULES.path, index=False)
    log.info("wrote %s: %s rows (%s kept, %s highlights); log %s", S.RULES.path, len(r),
             int((r["status"] == "kept").sum()), int(r["highlight"].sum()), log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
