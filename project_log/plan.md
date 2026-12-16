# Project plan

Each step lists the tasks for each owner, what "done" means, and the decisions the step will raise. Claude Code logs each expected decision as PROPOSED when it comes up, then waits for both approvals.

A step ends only when both owners' PRs are reviewed by the other person and merged to `main`. Both then pull `main` before starting the next step.

## Target timeline (adjust to the real deadline)

The dated, live status for each person is tracked in `timeline.md`.

| Week | Dates | Steps |
|---|---|---|
| 1 | Nov 17 – 23 | 0 Setup, 1 Clean |
| 2 | Nov 24 – 30 (Thanksgiving week) | 2 Features, 3 Prep |
| 3 | Dec 1 – 7 | 4 Mining |
| 4 | Dec 8 – deadline | 5 Cross-check, 6 Report and video |

---

## Step 0: Setup

**Achintya**
- Inspect the existing scripts and raw data.
- Draft `src/schemas.py` (flights_clean, weather_hourly, features, transactions) with a `validate()` helper.
- Write `requirements.txt` and `tests/test_schemas.py`.
- Once D-013 is approved, apply the repo layout.

**Armaan**
- Review the PR.
- Rerun the download scripts and check row counts against `test_log.md`.

**Done when**
- The schemas are approved by both.
- The layout is applied.
- Both machines reproduce the raw counts (or D-010 picks Drive).
- `pytest` passes.

**Decisions:** D-010, D-011, D-012, D-013 (already open).

---

## Step 1: Clean

### Armaan: `src/flights/clean.py` → `data/clean/flights_clean.parquet`

- Keep the curated columns and filter to the top-30 origins.
- Map every origin **and destination** airport to its IANA timezone (the `airportsdata` package has an IATA → tz field).
- Convert scheduled and actual dep/arr times to UTC per D-011:
  - `2400` becomes 00:00 on the next day.
  - Arrivals earlier than departures roll to the next day.
- Add `cutoff_ts = sched_dep_utc − 2h`.
- Save an unfiltered copy, `flights_all.parquet` (including cancelled and diverted), before excluding those rows.
- Actual times stay in the file because step 2 needs them for the previous-leg feature, but they are tagged in the schema as **never-feature** columns.

**Done when**
- Schema validation passes.
- The row count reconciles: 12,185,464 top-30 flights minus cancelled and diverted, with the exclusions logged.
- No null `cutoff_ts` values, and `sched_arr_utc > sched_dep_utc` for every row.
- A spot-check of 5 flights against the BTS site matches.

### Achintya: `src/weather/clean.py` → `data/clean/weather_hourly.parquet`

- **First, confirm from the LCDv2 documentation which timezone `DATE` is in**, then convert to UTC.
- Clean numeric fields:
  - `T` (trace precipitation) becomes a small positive value.
  - `M` (missing) and blanks become NaN.
  - Strip the `s` (suspect) suffix but count how often it appears.
- Parse `PresentWeatherType` into flags: rain, snow, thunderstorm, fog/mist, freezing, and a max intensity.
- Resample to one row per airport-hour, keeping the **last observation at or before** the end of each hour (never a later one).
- Forward-fill gaps of up to 3 hours. Anything longer stays NaN with a `wx_missing` flag.

**Done when**
- Schema validation passes.
- Exactly one row per airport-hour.
- Hourly coverage per airport is reported (aim for 95% or more).
- The raw record count reconciles with 1,100,569.
- Weather on a known event (for example, a major snowstorm at BOS or ORD) looks right.

### Decisions this step raises
- How to compute scheduled-traffic counts. Proposal: from `flights_all`, because schedules are known in advance even for flights later cancelled.
- The weather resampling and forward-fill rule.
- How trace precipitation is encoded.

---

## Step 2: Features

Armaan's step 1 must be merged first, because Achintya's join needs `cutoff_ts`.

### Armaan: `src/flights/features.py`
- **Schedule:** departure hour, day of week, month, weekend.
- **Route:** carrier, origin, destination, distance bin.
- **Congestion:** departures and arrivals scheduled at the origin in that hour, from `flights_all`.
- **Previous leg** per D-012 (approved 2026-12-07; the full definition is in `decisions.md`): `prev_leg_status` ∈ {arrived_on_time, arrived_late, in_air_dep_late, in_air_dep_on_time, not_departed, no_prev_leg}, plus `prev_leg_known_delay_min` and `sched_turnaround_min`. The lookup runs on all airports, not just the top 30.

### Achintya: `src/weather/features.py`
- **Origin weather** from the latest hour at or before `cutoff_ts`, plus 3-hour precipitation and snow totals ending at the cutoff.
- **Destination weather** the same way, where the destination is a top-30 airport. Otherwise use a `dest_wx_missing` flag.
- **Holidays:** days to the nearest US federal holiday (`holidays` package), plus a Thanksgiving/Christmas window flag.

### Both: `src/build_features.py` → `data/features/features.parquet`

**Done when**
- Leakage tests pass: every time-varying feature has a test that injects a record after the cutoff and shows it isn't used.
- No target leakage (the never-feature columns are absent).
- The share of missing values per feature is logged.

### Decisions this step raises
- The final feature list.
- Whether to use destination weather.
- The `prev_leg_status` categories.
- Whether to add historical route/carrier delay rates. If so, they must be computed **on the training period only** to avoid leakage.

---

## Step 3: Prep

### Armaan
- `src/model/split.py`: split by `FlightDate` per D-005.
- `src/model/baselines.py`: always on-time, and delayed-if-previous-leg-late.
- `src/model/evaluate.py`: F1, PR-AUC, ROC-AUC; threshold chosen on validation; a `per_group_report(df, group_col)` function; learning-curve helper.

### Achintya: `src/mining/transactions.py` → `data/mining/transactions.parquet`
- One transaction per delayed flight (`ArrDel15 = 1`).
- **Items:**
  - `Carrier=`, `Origin=`, `Season=`, `DepHour=` (Morning, Afternoon, Evening, Night), `Dist=` bin
  - Weather items: `Wx=Snow`, `Wx=Rain`, `Wx=Thunder`, `Wx=LowVis`, `Wind=High`
  - `PrevLeg=Late`
- **Consequents:** `Cause=` (the delay-cause column with the most minutes) and `Severity=` (15–60, 60–180, or 180+ minutes).

**Done when**
- The baselines' scores on validation are logged.
- `evaluate.py` has unit tests on a tiny hand-checked example.
- The transaction count matches the number of delayed flights.
- The distribution of items is logged.

### Decisions this step raises
- How to break ties for the dominant delay cause.
- Bin edges.
- Whether rules are mined on the training period only. Proposal: yes, then check that rules stay stable on 2026 data. This doubles as a meaningfulness check and keeps the test set untouched.

---

## Step 4: Mining

### Armaan: `src/model/train.py`
- Models in order: logistic regression (one-hot + scaling, class weights), decision tree, random forest (on a subsample if full data is too slow), LightGBM.
- Tune hyperparameters on validation only.
- Learning curves against training size and model complexity, plus a table of train vs. validation scores.
- Run the test set **once**, on the chosen model.

### Achintya: `src/mining/rules.py`
- FP-Growth. If memory is tight, use sparse input or mine per origin/season and merge.
- Compute support, confidence, lift, leverage, and conviction.
- Prune per D-007 and report how many rules are dropped at each filter.
- Compare stability: support and confidence in train vs. 2026.

**Done when**
- The final model beats both baselines on validation and test.
- The train/validation gap is explained (no significant over- or underfitting).
- The pruned rule set has a "kept vs. dropped, and why" table, with 10–15 highlight rules.

### Decisions this step raises
- The model chosen as final.
- The hyperparameter search space.
- Minimum support and confidence.
- The parent-rule pruning margin.

---

## Step 5: Cross-check

**Achintya** runs on Armaan's final model (code in `src/analysis/`, D-026), using the test predictions, threshold and model saved by the single test run (D-024 rev 1); the test set is never scored again:
- `per_group_report` on test data by carrier, origin, season, hour, `prev_leg_status`, and weather condition.
- SHAP analysis.
- Inspect 20 correct and 20 incorrect predictions.

**Armaan** reviews Achintya's work:
- The rules and pruning.
- 10 transactions behind top rules, checking the rules match reality.
- Contradictions between related rules.

**Done when**
- Each person writes a findings section in `project_log/` and the other agrees with it.

---

## Step 6: Report and video

Roles per D-026 rev 1, with the review scope in the template's section names (D-029 item 7):
**Achintya** drafts the whole report.
**Armaan** reads and agrees to these parts before the report is final, so the numbers and claims match the D-024 logs, the test run and his Step 5 findings: Project Overview (the prediction claims); Input Data (the flights part, including the flight features and the features sample records); Problem: Prediction; Evidence of Success: Prediction; Evidence of Meaningfulness: Prediction; the Evidence of Meaningfulness: Pattern mining text that reports his Step 5 findings; Conclusions; and every limitation below, wherever it lands.
**Both:** the video script and recording.

**Report structure (D-029):** the course template's seven headings, word for word and in order: Team Members and Github Link; Project Overview; Input Data; Problem; Evidence of Success; Evidence of Meaningfulness; Conclusions. Problem, Evidence of Success and Evidence of Meaningfulness each have two subsections, **Prediction** and **Pattern mining**. One appendix after Conclusions, "Appendix: supporting figures" (F2, F7, F9; M2, M3, M4, M8), each referenced from the section it supports; F4 is in the main text (mining tuning result).

**Checklist (D-029 item 2): Step 6 is done when every row is met**

| Section | Content | Source |
|---|---|---|
| Team Members and Github Link | Achintya Shah, Mohammed Armaan; https://github.com/mohammedarmaan/Flight_delay_predictor (public since 2026-12-16) | — |
| Project Overview | one short paragraph on topic and goals; 1–2 short paragraphs of highlights (final model's test scores vs. baselines; 2–3 highlight rules); about half a page | test log, `rules.parquet` |
| Input Data | BTS flights (period, top-30 origins, exclusions and counts), NOAA LCDv2 weather, holidays; the features built from them, including the flight features (previous leg, congestion, schedule and turnaround, D-012, D-020) and the weather and holiday features (D-019); the transactions; sample records from `src/analysis/sample_records.py`, including the features records | Steps 1–3 logs; D-019, D-020, D-022 |
| Problem | Prediction: `ArrDel15` at scheduled departure − 2 h, time split. Pattern mining: rules for delay cause and severity among delayed flights | proposal |
| Evidence of Success: Prediction | F1, PR-AUC, ROC-AUC and why (about 22% of validation flights are delayed, so accuracy misleads; PR-AUC focuses on the delayed class; threshold on validation); validation and test scores vs. both baselines, each PR-AUC read against its own split's delay rate; tuning result | D-006, D-023, D-024; M1, M5; `train_complexity_curves` |
| Evidence of Success: Pattern mining | support, confidence, lift, leverage, conviction and why; rule counts; tuning result | D-025; F1, F9; F4 |
| Evidence of Meaningfulness: Prediction | no significant over- or underfitting (curves, gaps); per-group quality; confusion matrix; how the 20 + 20 flights were picked and what they show | `train_size_curves`, M5, M6, M9, D-028 items 3–5, M7 |
| Evidence of Meaningfulness: Pattern mining | interestingness; which rules can be dropped without losing much (lift and parent pruning); stability; Armaan's Step 5 findings (10 transactions behind top rules, contradictions between related rules) | F1–F3, F5–F8; Step 5 findings |
| Conclusions | one paragraph: main achievements and 1–2 next steps | — |

**Limitations and notes, and where they go (D-029 item 3)**
- Weather is observed at the cutoff, not forecast → Evidence of Meaningfulness: Prediction (with the false negatives); forecast weather as a next step in Conclusions.
- Same-day schedule changes are not visible in the data → Evidence of Meaningfulness: Prediction.
- Only the top-30 airports are covered → Input Data.
- Test covers only spring and summer (D-023 item 5) → Evidence of Meaningfulness: Prediction (per-group by season).
- Test scores are the honest estimate; validation scores are optimistic (D-024 item 6). Test also has a higher delay rate than validation (27.6% vs. 22.5%), which raises every model's PR-AUC, including the always-on-time baseline's (PR-AUC = delay rate); so test and validation PR-AUC are each read against their own baseline, not compared raw → Evidence of Success: Prediction.
- Lift and the parent margin do the pruning; the 0.03 confidence floor drops 1 rule (Armaan's D-025 note) → Evidence of Success: Pattern mining.
- Rule stability uses an absolute 0.05 confidence change, which is loose for rare consequents: `Wx=Rain → Cause=Weather` (−26% relative) and `Carrier=OO → Severity=180+` (+44%) still count as stable (Armaan's review of the rules, 2026-12-16; relative changes in `logs/rules_*.log`) → Evidence of Meaningfulness: Pattern mining.

**Done when**
- Every row of the checklist above is met, and the template's format is followed exactly.
- Armaan has agreed to the parts listed above (D-026 item 3, D-029 item 7).
- All figures and sample records can be regenerated from scripts.
- Copied code is cited.
