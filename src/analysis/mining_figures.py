"""Figures for the pattern-mining section (D-027; placement per D-029 item 4).

Inputs: ``data/mining/rules.parquet`` and the transactions of the training months and
Jan-Apr 2026 only; test months (May-Aug 2026) are filtered out while reading and never
used (D-022 item 7, D-025).

* F1 pruning funnel; F2 support vs. lift; F3 rule vs. best-parent confidence.
* F4 sensitivity grid: minimum support 0.2 / 0.5 / 1% x parent margin +5 / +10 / +20%
  (9 runs of ``mine_rules``; the D-025 cell must reproduce ``rules.parquet``).
* F5 stability scatter (Jan-Apr 2024-25 vs. Jan-Apr 2026, +-0.05 band).
* F6 monthly lift of the 14 highlights, Jan 2024 - Apr 2026; a month with fewer than
  100 transactions containing the antecedent is a gap.
* F7 bootstrap 95% intervals on the highlights' lift: 1,000 multinomial resamples of the
  training transactions over the distinct transactions and their counts, seed 6220.
* F8 heatmap of kept rules: consequent x antecedent item family (count, highest lift).
* F9 the highlight table as a figure.

Every number behind the figures goes to ``logs/mining_figures_<YYYYmmdd-HHMM>.log``.

Run from the repo root: ``.venv/bin/python -m src.analysis.mining_figures``
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src import schemas as S
from src.analysis import common as C
from src.mining import rules as R

log = logging.getLogger("mining_figures")

MINING_END = pd.Timestamp("2026-04-30")          # last day read: no test month
SUPPORT_GRID = (Fraction(2, 1000), Fraction(5, 1000), Fraction(10, 1000))
MARGIN_GRID = (Fraction(105, 100), Fraction(110, 100), Fraction(120, 100))
CHOSEN = (R.MIN_SUPPORT, R.PARENT_MARGIN)
GAP_MIN = 100
N_BOOT = 1000
STATUS_ORDER = ("kept", "dropped_parent", "dropped_lift", "dropped_confidence")
STATUS_COLOURS = {"kept": C.OKABE_ITO["blue"], "dropped_parent": C.OKABE_ITO["orange"],
                  "dropped_lift": C.OKABE_ITO["grey"], "dropped_confidence": C.OKABE_ITO["vermillion"]}
CONSEQUENTS = ("Cause=Carrier", "Cause=LateAircraft", "Cause=NAS", "Cause=Weather",
               "Severity=15-60", "Severity=60-180", "Severity=180+")
CONS_COLOURS = dict(zip(CONSEQUENTS, (C.OKABE_ITO["vermillion"], C.OKABE_ITO["orange"], C.OKABE_ITO["sky"],
                                      C.OKABE_ITO["green"], C.OKABE_ITO["black"], C.OKABE_ITO["blue"],
                                      C.OKABE_ITO["purple"])))
FAMILIES = (("Carrier", ("Carrier",)), ("Origin", ("Origin",)), ("Season", ("Season",)), ("DepHour", ("DepHour",)),
            ("Dist", ("Dist",)), ("Origin weather", ("Wx", "Wind")), ("Dest weather", ("DestWx", "DestWind")),
            ("PrevLeg", ("PrevLeg",)))
LABELLED = ("Wx=Thunder -> Cause=Weather", "Wx=Rain -> Cause=Weather", "Carrier=OO -> Severity=180+")


# --- inputs -----------------------------------------------------------------------------


def read_transactions(path: str = S.TRANSACTIONS.path) -> pd.DataFrame:
    """Transactions up to Apr 30, 2026 (training months and Jan-Apr 2026); test months never read."""
    t = ds.dataset(path).to_table(filter=ds.field("flight_date") <= MINING_END).to_pandas()
    if len(t) and t["flight_date"].max() > MINING_END:
        raise C.InputError("transactions after Apr 2026 were read")
    return t


# --- F1-F3, F8 helpers ------------------------------------------------------------------


def funnel(rules: pd.DataFrame) -> pd.DataFrame:
    """Rules left after each filter, in D-025 order (from the ``status`` column)."""
    n = len(rules)
    c = rules["status"].value_counts()
    steps = [("candidates (support >= 0.5%)", n),
             ("confidence >= 0.03", n - c.get("dropped_confidence", 0)),
             ("lift > 1", n - c.get("dropped_confidence", 0) - c.get("dropped_lift", 0)),
             ("parent margin +10% (kept)", int(c.get("kept", 0)))]
    return pd.DataFrame(steps, columns=["step", "rules"])


def base_rates(rules: pd.DataFrame) -> Dict[str, float]:
    """Consequent base rate = confidence / lift of its rules (the same for every rule)."""
    br = (rules["confidence"] / rules["lift"]).groupby(rules["consequent"]).agg(["min", "max"])
    if not np.allclose(br["min"], br["max"], rtol=1e-12, atol=0):
        raise ValueError("base rate differs between rules of one consequent")
    return br["min"].to_dict()


def best_parent_confidence(rules: pd.DataFrame) -> pd.Series:
    """Highest confidence among each rule's more general rules with the same consequent.

    Parents are every proper subset of the antecedent; the empty one is the base rate.
    Every non-empty parent is itself a candidate (downward closure), so its confidence is
    looked up in ``rules``.
    """
    import itertools
    conf = {(frozenset(a), c): v for a, c, v in zip(rules["antecedent"], rules["consequent"], rules["confidence"])}
    br = base_rates(rules)
    out = []
    for a, c in zip(rules["antecedent"], rules["consequent"]):
        best = br[c]
        a = list(a)
        for k in range(1, len(a)):
            for sub in itertools.combinations(a, k):
                best = max(best, conf[(frozenset(sub), c)])
        out.append(best)
    return pd.Series(out, index=rules.index, name="best_parent_confidence")


def family(item: str) -> str:
    prefix = item.split("=")[0]
    for name, prefixes in FAMILIES:
        if prefix in prefixes:
            return name
    raise ValueError(f"unknown item family: {item}")


def family_table(rules: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Kept rules: (count, highest lift) per consequent x family; a rule counts once per family it uses."""
    k = rules[rules["status"] == "kept"]
    fams = [n for n, _ in FAMILIES]
    cnt = pd.DataFrame(0, index=list(CONSEQUENTS), columns=fams)
    best = pd.DataFrame(np.nan, index=list(CONSEQUENTS), columns=fams)
    for a, c, lift in zip(k["antecedent"], k["consequent"], k["lift"]):
        for f in sorted({family(i) for i in a}):
            cnt.loc[c, f] += 1
            best.loc[c, f] = lift if np.isnan(best.loc[c, f]) else max(best.loc[c, f], lift)
    return cnt, best


# --- F4 sensitivity ---------------------------------------------------------------------


def sensitivity(tx: pd.DataFrame, supports: Sequence[Fraction] = SUPPORT_GRID,
                margins: Sequence[Fraction] = MARGIN_GRID) -> pd.DataFrame:
    """Kept rules and stability for every (minimum support, parent margin) pair."""
    rows = []
    for ms in supports:
        for pm in margins:
            t0 = time.time()
            r, st = R.mine_rules(tx, min_support=ms, parent_margin=pm)
            kept = r["status"] == "kept"
            checkable = kept & r["stable"].notna()
            stable = int((r.loc[checkable, "stable"].astype(bool)).sum())
            rows.append({"min_support": float(ms), "parent_margin": float(pm), "candidates": len(r),
                         "kept": int(kept.sum()), "checkable": int(checkable.sum()), "stable": stable,
                         "stable_share": stable / int(checkable.sum()) if checkable.any() else np.nan,
                         "hash": R.rules_hash(r), "seconds": round(time.time() - t0, 1)})
            log.info("sensitivity: support %.3f, margin %.2f -> %d candidates, %d kept, %d of %d stable (%.1f s)",
                     float(ms), float(pm), len(r), rows[-1]["kept"], stable, rows[-1]["checkable"], rows[-1]["seconds"])
    return pd.DataFrame(rows)


# --- F6 monthly lift --------------------------------------------------------------------


def lift_from_counts(n_rule: int, n_ante: int, n_cons: int, n: int, gap_min: int = GAP_MIN) -> float:
    """(rule / antecedent) / (consequent / transactions); NaN (a gap) if antecedent < ``gap_min``."""
    if n_ante < gap_min or n_cons == 0 or n == 0:
        return float("nan")
    return (n_rule / n_ante) / (n_cons / n)


def monthly_lift(tx: pd.DataFrame, rules: pd.DataFrame, gap_min: int = GAP_MIN) -> pd.DataFrame:
    """Lift of each rule in each calendar month, all counts within that month."""
    month = pd.to_datetime(tx["flight_date"]).dt.to_period("M")
    rows_all = R.full_items(tx)
    need = []
    for a, c in zip(rules["antecedent"], rules["consequent"]):
        need += [frozenset(a), frozenset(a) | {c}, frozenset([c])]
    out = []
    for m in sorted(month.unique()):
        mask = (month == m).to_numpy()
        db = R.counted(r for r, k in zip(rows_all, mask) if k)
        n = int(mask.sum())
        cnt = R.count_itemsets(db, need)
        for rule, a, c in zip(rules["rule"], rules["antecedent"], rules["consequent"]):
            na, nr, nc = cnt[frozenset(a)], cnt[frozenset(a) | {c}], cnt[frozenset([c])]
            out.append({"month": str(m), "rule": rule, "consequent": c, "n": n, "n_ante": na, "n_rule": nr,
                        "n_cons": nc, "lift": lift_from_counts(nr, na, nc, n, gap_min)})
    return pd.DataFrame(out)


# --- F7 bootstrap -----------------------------------------------------------------------


def bootstrap_lift(db: Dict[Tuple[str, ...], int], rules: pd.DataFrame, n_boot: int = N_BOOT,
                   seed: int = C.SEED) -> pd.DataFrame:
    """Percentile 95% interval of each rule's lift over multinomial resamples of the transactions.

    A resample draws N transactions with replacement, i.e. new counts for the distinct
    transactions from Multinomial(N, count / N); the rules' counts follow by indicator sums.
    """
    keys = sorted(db)                                   # fixed order -> reproducible
    w0 = np.array([db[k] for k in keys], dtype="int64")
    n = int(w0.sum())
    sets = [set(k) for k in keys]
    A = np.array([[set(a) <= t for t in sets] for a in rules["antecedent"]], dtype="float64")
    Cc = np.array([[c in t for t in sets] for c in rules["consequent"]], dtype="float64")
    Rr = A * Cc
    rng = np.random.default_rng(seed)
    p = w0 / n
    lifts = np.empty((n_boot, len(rules)))
    with np.errstate(all="ignore"):                      # numpy/macOS matmul false alarms (values are finite)
        point = (Rr @ w0 / (A @ w0)) / (Cc @ w0 / n)
        for b in range(n_boot):
            w = rng.multinomial(n, p).astype("float64")
            lifts[b] = (Rr @ w / (A @ w)) / (Cc @ w / n)
    if not (np.isfinite(lifts).all() and np.isfinite(point).all()):
        raise ValueError("non-finite lift in the bootstrap")
    lo, hi = np.percentile(lifts, [2.5, 97.5], axis=0)
    return pd.DataFrame({"rule": rules["rule"].to_numpy(), "lift": point, "lo": lo, "hi": hi})


# --- figures ----------------------------------------------------------------------------


def fig_funnel(f: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f["rules"], color=[C.OKABE_ITO["grey"]] * (len(f) - 1) + [C.OKABE_ITO["blue"]])
    for yy, v, prev in zip(y, f["rules"], [None] + f["rules"].tolist()[:-1]):
        txt = f"{v:,}" + ("" if prev is None else f"  (-{prev - v:,})")
        ax.text(v + 30, yy, txt, va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(f["step"], fontsize=8)
    ax.set_xlabel("rules"); ax.set_xlim(0, f["rules"].max() * 1.25)
    ax.set_title("Pruning funnel: what each filter removes (D-025 order)")
    return C.save(fig, out_dir, "mining_f1_funnel.png", log)


def fig_support_lift(rules: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(7, 5))
    for st in STATUS_ORDER[::-1]:
        d = rules[rules["status"] == st]
        ax.scatter(d["support"], d["lift"], s=8 if st != "kept" else 14, alpha=0.6, color=STATUS_COLOURS[st],
                   label=f"{st} ({len(d):,})", edgecolors="none")
    ax.axhline(1, color="black", lw=0.8, ls="--", label="lift = 1")
    ax.axvline(float(R.MIN_SUPPORT), color="black", lw=0.8, ls=":", label="minimum support 0.5%")
    ax.set_xscale("log"); ax.set_xlabel("support (share of training transactions, log scale)"); ax.set_ylabel("lift")
    ax.set_title("All 2,637 candidate rules: support vs. lift"); ax.legend(fontsize=7)
    return C.save(fig, out_dir, "mining_f2_support_lift.png", log)


def fig_parent(rules: pd.DataFrame, bp: pd.Series, out_dir: str) -> str:
    plt = C.plt_setup()
    d = rules.assign(bp=bp)[rules["status"].isin(["kept", "dropped_parent"])]
    fig, ax = plt.subplots(figsize=(6, 6))
    for st in ("dropped_parent", "kept"):
        x = d[d["status"] == st]
        ax.scatter(x["bp"], x["confidence"], s=10, alpha=0.6, color=STATUS_COLOURS[st], edgecolors="none",
                   label=f"{st} ({len(x):,})")
    lim = max(d["bp"].max(), d["confidence"].max()) * 1.05
    xs = np.linspace(0, lim, 50)
    ax.plot(xs, xs, color="black", lw=0.8, ls=":", label="y = x (no better than its parent)")
    ax.plot(xs, 1.10 * xs, color="black", lw=0.8, ls="--", label="y = 1.10 x (the +10% margin)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("best parent's confidence (base rate for one-item rules)"); ax.set_ylabel("rule confidence")
    ax.set_title("Rules with lift > 1: does the rule beat every more general rule?"); ax.legend(fontsize=7)
    return C.save(fig, out_dir, "mining_f3_parent_margin.png", log)


def fig_sensitivity(sens: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    sup = sorted(sens["min_support"].unique()); mar = sorted(sens["parent_margin"].unique())
    kept = sens.pivot(index="min_support", columns="parent_margin", values="kept").loc[sup, mar]
    share = sens.pivot(index="min_support", columns="parent_margin", values="stable_share").loc[sup, mar]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(kept.to_numpy(), cmap="cividis", aspect="auto")
    for i in range(len(sup)):
        for j in range(len(mar)):
            chosen = np.isclose(sup[i], float(CHOSEN[0])) and np.isclose(mar[j], float(CHOSEN[1]))
            v = kept.iloc[i, j]
            ax.text(j, i, f"{v:,} kept\n{share.iloc[i, j]:.0%} stable" + ("\n(chosen)" if chosen else ""),
                    ha="center", va="center", fontsize=8, color="white" if v < kept.to_numpy().mean() else "black",
                    fontweight="bold" if chosen else "normal")
            if chosen:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=C.OKABE_ITO["vermillion"], lw=2.5))
    ax.set_xticks(range(len(mar))); ax.set_xticklabels([f"+{(m - 1) * 100:.0f}%" for m in mar])
    ax.set_yticks(range(len(sup))); ax.set_yticklabels([f"{s:.1%}" for s in sup])
    ax.set_xlabel("parent margin"); ax.set_ylabel("minimum support"); ax.grid(False)
    ax.set_title("Sensitivity: kept rules and share stable (of checkable)")
    fig.colorbar(im, ax=ax, fraction=0.04, label="kept rules")
    return C.save(fig, out_dir, "mining_f4_sensitivity.png", log)


def fig_stability(rules: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    k = rules[(rules["status"] == "kept") & rules["stable"].notna()]
    x, y = k["confidence_janapr_2425"], k["confidence_janapr_2026"]
    fig, ax = plt.subplots(figsize=(6.2, 6))
    lim = max(x.max(), y.max()) * 1.05
    xs = np.linspace(0, lim, 50)
    ax.fill_between(xs, xs - 0.05, xs + 0.05, color=C.OKABE_ITO["grey"], alpha=0.2, label="±0.05 (the stability band)")
    ax.plot(xs, xs, color="black", lw=0.8, ls=":")
    for val, lab, col in ((True, "stable", C.OKABE_ITO["blue"]), (False, "not stable", C.OKABE_ITO["vermillion"])):
        sel = k["stable"].astype(bool) == val
        ax.scatter(x[sel], y[sel], s=16, color=col, alpha=0.8, label=f"{lab} ({int(sel.sum())})", edgecolors="none")
    for rule in LABELLED:
        row = k[k["rule"] == rule]
        if len(row):
            ax.annotate(rule.replace(" -> ", " → "), (row["confidence_janapr_2425"].iloc[0],
                        row["confidence_janapr_2026"].iloc[0]), xytext=(8, -12), textcoords="offset points",
                        fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("confidence, Jan–Apr 2024–25"); ax.set_ylabel("confidence, Jan–Apr 2026")
    ax.set_title(f"Stability of the {len(k)} checkable kept rules"); ax.legend(fontsize=7, loc="upper left")
    return C.save(fig, out_dir, "mining_f5_stability.png", log)


def fig_monthly(ml: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    cons = [c for c in CONSEQUENTS if c in set(ml["consequent"])]
    fig, axes = plt.subplots(len(cons), 1, figsize=(10, 2.0 * len(cons)), sharex=True)
    axes = np.atleast_1d(axes)
    months = sorted(ml["month"].unique())
    xi = {m: i for i, m in enumerate(months)}
    styles = ["-o", "--s"]
    for ax, c in zip(axes, cons):
        d = ml[ml["consequent"] == c]
        for st, (rule, part) in zip(styles, d.groupby("rule", sort=True)):
            ax.plot([xi[m] for m in part["month"]], part["lift"], st, ms=3, lw=1.2, color=CONS_COLOURS[c],
                    label=rule.replace(" -> ", " → "))
        ax.axhline(1, color="black", lw=0.7, ls=":")
        ax.axvline(xi.get("2026-01", len(months)) - 0.5, color=C.OKABE_ITO["grey"], lw=0.8)
        ax.legend(fontsize=6.5, loc="upper left"); ax.set_ylabel("lift", fontsize=8)
    axes[-1].set_xticks(range(len(months)))
    axes[-1].set_xticklabels(months, rotation=90, fontsize=6.5)
    fig.suptitle("Monthly lift of the 14 highlight rules (gaps: under 100 transactions with the antecedent; "
                 "grey line: start of Jan–Apr 2026)", fontsize=9)
    fig.tight_layout()
    return C.save(fig, out_dir, "mining_f6_monthly_lift.png", log)


def fig_bootstrap(bl: pd.DataFrame, rules: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    d = bl.merge(rules[["rule", "consequent"]], on="rule").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        ax.errorbar(r["lift"], i, xerr=[[r["lift"] - r["lo"]], [r["hi"] - r["lift"]]], fmt="o", capsize=3,
                    color=CONS_COLOURS[r["consequent"]])
    ax.axvline(1, color="black", lw=0.7, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([r.replace(" -> ", " → ") for r in d["rule"]], fontsize=7)
    ax.set_xlabel("lift on 2024–25 (95% bootstrap interval, 1,000 resamples)")
    ax.set_title("Highlight rules: uncertainty of lift")
    return C.save(fig, out_dir, "mining_f7_bootstrap_lift.png", log)


def fig_heatmap(cnt: pd.DataFrame, best: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    im = ax.imshow(cnt.to_numpy(), cmap="Blues", aspect="auto")
    for i in range(cnt.shape[0]):
        for j in range(cnt.shape[1]):
            v = cnt.iloc[i, j]
            txt = "–" if v == 0 else f"{v}\nmax lift {best.iloc[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                    color="white" if v > cnt.to_numpy().max() * 0.6 else "black")
    ax.set_xticks(range(cnt.shape[1])); ax.set_xticklabels(cnt.columns, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(cnt.shape[0])); ax.set_yticklabels(cnt.index, fontsize=8); ax.grid(False)
    ax.set_title("Kept rules by consequent and antecedent item family (a rule counts once per family it uses)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="kept rules")
    return C.save(fig, out_dir, "mining_f8_family_heatmap.png", log)


def fig_table(h: pd.DataFrame, out_dir: str) -> str:
    plt = C.plt_setup()
    cells = [[r.replace(" -> ", " → "), f"{s:.3f}", f"{c:.3f}", f"{l:.2f}", f"{l26:.2f}"]
             for r, s, c, l, l26 in zip(h["rule"], h["support"], h["confidence"], h["lift"], h["lift_janapr_2026"])]
    fig, ax = plt.subplots(figsize=(10, 0.35 * len(cells) + 0.8))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=["rule", "support", "confidence", "lift (2024–25)", "lift (Jan–Apr 2026)"],
                 loc="center", cellLoc="left", colWidths=[0.56, 0.1, 0.11, 0.11, 0.14])
    t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.25)
    ax.set_title("The 14 highlight rules (kept, stable, best mean rank over five measures; two per consequent)")
    return C.save(fig, out_dir, "mining_f9_highlights.png", log)


# --- main -------------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rules", default=S.RULES.path)
    ap.add_argument("--transactions", default=S.TRANSACTIONS.path)
    ap.add_argument("--out-dir", default=C.FIG_DIR)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--skip-sensitivity", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    t0 = time.time()
    log_path = C.setup_logging("mining_figures", [log])

    rules = pd.read_parquet(args.rules)
    S.validate(rules, S.RULES)
    log.info("rules: %d candidates, content hash %s", len(rules), R.rules_hash(rules))
    tx = read_transactions(args.transactions)
    log.info("transactions read: %d (flight_date %s to %s; test months not read)", len(tx),
             tx["flight_date"].min().date(), tx["flight_date"].max().date())

    f = funnel(rules)
    log.info("F1 funnel:\n%s", C.table(f))
    fig_funnel(f, args.out_dir)
    fig_support_lift(rules, args.out_dir)
    bp = best_parent_confidence(rules)
    d3 = rules.assign(best_parent=bp)[rules["status"].isin(["kept", "dropped_parent"])]
    ratio = d3["confidence"] / d3["best_parent"]
    log.info("F3: %d rules with lift > 1; confidence / best-parent confidence: kept min %.4f, dropped_parent max %.4f "
             "(margin 1.10)", len(d3), ratio[d3["status"] == "kept"].min(), ratio[d3["status"] == "dropped_parent"].max())
    fig_parent(rules, bp, args.out_dir)

    if not args.skip_sensitivity:
        sens = sensitivity(tx)
        log.info("F4 sensitivity grid:\n%s", C.table(sens))
        chosen = sens[np.isclose(sens["min_support"], float(CHOSEN[0])) & np.isclose(sens["parent_margin"], float(CHOSEN[1]))]
        if chosen["hash"].iloc[0] != R.rules_hash(rules):
            raise C.InputError("the D-025 cell of the sensitivity grid does not reproduce rules.parquet")
        log.info("the D-025 cell reproduces rules.parquet (hash %s)", chosen["hash"].iloc[0])
        fig_sensitivity(sens, args.out_dir)

    k = rules[(rules["status"] == "kept") & rules["stable"].notna()]
    log.info("F5: %d checkable kept rules, %d stable; labelled:\n%s", len(k), int(k["stable"].astype(bool).sum()),
             C.table(k[k["rule"].isin(LABELLED)][["rule", "confidence_janapr_2425", "confidence_janapr_2026", "stable"]]))
    fig_stability(rules, args.out_dir)

    h = rules[rules["highlight"].astype(bool)].sort_values(["consequent", "rule"], kind="mergesort").reset_index(drop=True)
    ml = monthly_lift(tx, h)
    gaps = ml[ml["lift"].isna()]
    log.info("F6 monthly lift (%d months x %d rules; %d gaps under %d antecedent transactions):\n%s",
             ml["month"].nunique(), len(h), len(gaps), GAP_MIN,
             C.table(ml.pivot(index="month", columns="rule", values="lift").round(3).reset_index(), 3))
    if len(gaps):
        log.info("F6 gaps: %s", gaps[["month", "rule", "n_ante"]].to_dict("records"))
    fig_monthly(ml, args.out_dir)

    train = tx[R.period_masks(tx["flight_date"])["train"]]
    db = R.counted(R.full_items(train))
    bl = bootstrap_lift(db, h, args.n_boot)
    if not np.allclose(bl["lift"].to_numpy(), h["lift"].to_numpy(), rtol=1e-12):
        raise C.InputError("bootstrap point estimates differ from rules.parquet")
    log.info("F7 bootstrap 95%% intervals on lift (%d resamples of %d training transactions over %d distinct, seed %d):\n%s",
             args.n_boot, len(train), len(db), C.SEED, C.table(bl))
    fig_bootstrap(bl, h, args.out_dir)

    cnt, best = family_table(rules)
    log.info("F8 kept rules per consequent x family:\n%s\nhighest lift:\n%s", cnt.to_string(), best.round(3).to_string())
    fig_heatmap(cnt, best, args.out_dir)
    log.info("F9 highlights:\n%s", C.table(h[["rule", "support", "confidence", "lift", "lift_janapr_2026"]]))
    fig_table(h, args.out_dir)
    log.info("done in %.1f min; log %s", (time.time() - t0) / 60, log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
