# Flight Delay Prediction and Delay-Pattern Mining

CS 6220 (Data Mining Techniques) project by **Achintya Shah** and **Mohammed Armaan**.

We predict, **two hours before scheduled departure**, whether a US domestic flight will arrive 15 or more minutes late (`ArrDel15`), using only information available at that moment. We also mine association rules that describe the **causes and severity** of the delays that happen.

- **Data:** BTS Reporting Carrier On-Time Performance, January 2024 to August 2026, for flights from the 30 busiest origin airports (11,951,549 flights after cleaning), with NOAA LCD v2 hourly weather at those airports and US federal holidays.
- **Prediction:** LightGBM, compared with logistic regression, a decision tree, a random forest and two baselines. The data are split by time: train Jan 2024 – Dec 2025, validation Jan – Apr 2026, test May – Aug 2026. The test set was scored once, at the end.
- **Pattern mining:** FP-Growth on 2,054,055 delayed training flights. Each rule's consequent is a delay cause or a severity band. The rules are pruned by lift and by a margin over their more general parent rules.

---

## Results

### Prediction (test set, May – Aug 2026, 1,547,777 flights, 27.6% delayed)

| Model | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|
| Always on time (baseline) | 0 | 0.276 | 0.500 |
| Delayed if the previous leg is late (baseline) | 0.312 | 0.309 | 0.556 |
| **LightGBM (final)** | **0.616** [0.615, 0.617] | **0.708** [0.707, 0.710] | **0.818** [0.817, 0.818] |

95% bootstrap intervals over test flights (1,000 resamples).

- **At the frozen threshold (0.273, chosen on validation).** The model flags 34% of flights, catches 69% of delayed flights (recall 0.692), and 56% of the flights it flags are delayed (precision 0.555). This roughly doubles the F1 of the previous-leg rule.
- **The validation choices carried over to test.** The best possible F1 on test (threshold 0.326, never used) would be 0.620, against 0.616 at the frozen threshold. The model is well calibrated: in ten equal-count bins of test flights, the observed delay rate is within about 0.04 of the mean score.
- **Read PR-AUC against the delay rate.** Test has a higher delay rate than validation (27.6% vs. 22.5%), which raises every model's PR-AUC. ROC-AUC does not depend on the delay rate, and it rose slightly from validation (0.808) to test (0.818).

**All models, by split.** Train scores are on up to 1M training rows. Only the final model and the baselines were scored on test.

| Model | PR-AUC train / val / test | ROC-AUC train / val / test | F1 train / val / test |
|---|---|---|---|
| Always on time | – / 0.225 / 0.276 | – / 0.500 / 0.500 | – / 0 / 0 |
| Previous leg late | – / 0.260 / 0.309 | – / 0.560 / 0.556 | – / 0.286 / 0.312 |
| Logistic regression (C = 100, 1M rows) | 0.558 / 0.529 / – | 0.770 / 0.754 / – | 0.531 / 0.514 / – |
| Decision tree (depth 20, min leaf 1,000) | 0.647 / 0.613 / – | 0.799 / 0.778 / – | 0.569 / 0.543 / – |
| Random forest (300 trees, max_features 0.5, min leaf 20, 3M rows) | 0.811 / 0.633 / – | 0.930 / 0.794 / – | 0.714 / 0.562 / – |
| **LightGBM** (255 leaves, min 3,000 per leaf, 1,075 rounds) | 0.736 / **0.651** / **0.708** | 0.863 / **0.808** / **0.818** | 0.646 / **0.576** / **0.616** |

| Precision-recall curves (validation and test) | Tuning curves (train dashed, validation solid) |
|---|---|
| ![PR curves](reports/figures/model_m1_pr_curves.png) | ![Tuning curves](reports/figures/train_complexity_curves.png) |

**Where the model works and where it struggles** (test, compared by ROC-AUC):
- **Time of day matters most.** ROC-AUC rises from 0.66 for 5 am departures to 0.83 for 8–9 pm departures. Early flights have little to go on: their aircraft usually landed the night before, and few of them are delayed.
- **The aircraft's previous flight at the cutoff.** The model is best when that flight hasn't departed yet (ROC-AUC 0.86, 70% of these flights are delayed), and weakest when it has already landed late (0.71).
- **Airports and carriers are fairly even:** 0.78 to 0.85 by origin, 0.77 to 0.84 by carrier.
- **Weather.** With a thunderstorm at the origin, the model over-flags: it flags 93% of those flights, while 63% are delayed.

![Per-group results](reports/figures/model_m6_groups.png)

**What drives the predictions (SHAP, 50,000 test flights).** The top features are:
1. the scheduled turnaround from the previous flight;
2. the previous flight's status at the cutoff;
3. the departure hour;
4. the previous flight's known delay.

A negative scheduled turnaround (the aircraft is scheduled to land after the flight is scheduled to leave) is the single strongest signal: 94% of those training flights are delayed.

![SHAP summary](reports/figures/model_m7_shap_summary.png)

**Limitation: tail-number linkage.** The previous-flight features link flights by the BTS tail number, which records the aircraft that *actually* flew. If an airline swapped aircraft after the two-hour cutoff, these features may contain information that wasn't available at the cutoff. We sized this with refits on the training data, scored on validation only:

| Refit of the final model | Val. PR-AUC | Difference to final [95% CI] | ROC-AUC | F1 |
|---|---|---|---|---|
| All 56 features (= final model) | 0.651 | | 0.808 | 0.576 |
| Same, another random seed | 0.651 | −0.000 [−0.000, +0.000] | 0.808 | 0.576 |
| Without `sched_turnaround_min` | 0.594 | −0.057 [−0.058, −0.056] | 0.784 | 0.542 |
| Without all three previous-flight features | 0.425 | −0.226 [−0.228, −0.225] | 0.696 | 0.445 |

About 40% of the 0.057 loss comes from the 1.6% of flights with a negative turnaround, which are likely same-day aircraft swaps. The rest comes from turnaround length on ordinary flights, which is mostly planned schedule information. Even without any of the previous-flight features, the model beats both baselines. The model's honest performance therefore lies between the last row and the final model.

### Pattern mining (training transactions, 2024 – 2025)

- **Mining.** FP-Growth at a minimum support of 0.5% gives 4,266 frequent itemsets and 2,637 candidate rules. It produces exactly the same output as `mlxtend`'s FP-Growth, in 9 seconds instead of 2.7 hours, because it counts each of the 371,250 distinct transactions once.
- **Pruning.** We applied three filters: confidence ≥ 0.03, lift > 1, and a rule must beat every more general rule with the same consequent by at least 10% in confidence. They keep **148 rules**:

  | Consequent | Kept rules |
  |---|---|
  | Late aircraft | 47 |
  | NAS | 33 |
  | 60–180 min | 26 |
  | Carrier | 21 |
  | 180+ min | 11 |
  | Weather | 6 |
  | 15–60 min | 4 |

- **Stability.** We checked the rules on January – April 2026 against January – April of 2024 – 2025. Of the 134 kept rules that can be checked, 133 still have lift above 1 and 120 (90%) are stable.
- **Independent checks.** Every rule was recomputed independently, and ten transactions behind the top rules were traced item by item to the raw BTS and NOAA files.

**Highlight rules** (the two best-ranked kept, stable rules per consequent):

| Rule | Support | Confidence | Lift | Lift Jan–Apr 2026 |
|---|---|---|---|---|
| `Carrier=OO` → `Cause=Carrier` | 0.042 | 0.517 | 1.63 | 1.59 |
| `Carrier=OO, DepHour=Morning` → `Cause=Carrier` | 0.014 | 0.569 | 1.79 | 1.72 |
| `PrevLeg=NotDeparted` → `Cause=LateAircraft` | 0.140 | 0.694 | 1.81 | 1.80 |
| `Carrier=AA, PrevLeg=NotDeparted` → `Cause=LateAircraft` | 0.026 | 0.887 | 2.32 | 2.38 |
| `DestWx=Rain` → `Cause=NAS` | 0.022 | 0.492 | 1.87 | 1.81 |
| `Wx=Snow` → `Cause=NAS` | 0.011 | 0.490 | 1.87 | 1.87 |
| `Carrier=OO` → `Cause=Weather` | 0.009 | 0.107 | 3.05 | 3.42 |
| `Wx=Rain` → `Cause=Weather` | 0.008 | 0.096 | 2.73 | 1.66 |
| `Carrier=AS` → `Severity=15-60` | 0.028 | 0.761 | 1.18 | 1.14 |
| `Carrier=WN, DepHour=Morning` → `Severity=15-60` | 0.030 | 0.787 | 1.23 | 1.24 |
| `PrevLeg=NotDeparted` → `Severity=60-180` | 0.095 | 0.470 | 1.61 | 1.64 |
| `Carrier=AA, PrevLeg=NotDeparted` → `Severity=60-180` | 0.015 | 0.522 | 1.78 | 1.81 |
| `PrevLeg=NotDeparted` → `Severity=180+` | 0.025 | 0.123 | 1.89 | 1.86 |
| `Dist=Medium, PrevLeg=NotDeparted` → `Severity=180+` | 0.015 | 0.146 | 2.24 | 2.13 |

**What the rules show:**
- **An inbound aircraft that hasn't left at the cutoff** usually means a late-aircraft delay, and makes a delay of more than three hours 1.9 times as likely.
- **Thunderstorms at the origin** make a weather-caused delay 8 times as likely (`Wx=Thunder` → `Cause=Weather`, lift 8.06). This is the strongest kept rule, but it is not a highlight because its confidence fell between periods.
- **`Wx=Rain` → `Cause=Weather` is weakening:** it is lower than a year earlier in the same months.
- **Some carrier-cause rules reflect how airlines report their delays.** The causes are coded by each airline, so a rule like `Carrier=OO` → `Cause=Carrier` partly shows that carrier's reporting.
- **Kept rules are averages** and can reverse within subgroups.

| Pruning funnel | Sensitivity to the mining settings |
|---|---|
| ![Funnel](reports/figures/mining_f1_funnel.png) | ![Sensitivity](reports/figures/mining_f4_sensitivity.png) |

| Stability on Jan–Apr 2026 | Monthly lift of the highlights |
|---|---|
| ![Stability](reports/figures/mining_f5_stability.png) | ![Monthly lift](reports/figures/mining_f6_monthly_lift.png) |

All figures are in [`reports/figures/`](reports/figures/).

---

## How to reproduce

### 1. Environment

Python 3.9. On macOS, LightGBM also needs OpenMP (`brew install libomp`).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q          # 498 tests, about 30 s; synthetic data, except one test that uses data/mining/ when present
```

Run every command below from the repository root. Each pipeline script writes a full log to `logs/<script>_<YYYYmmdd-HHMM>.log`. Data, models and logs are gitignored. Every script is deterministic: seeds are fixed (6220) and outputs are sorted.

### 2. Data

```bash
.venv/bin/python scripts/download_bts.py       # BTS monthly zips -> data/raw/, trimmed parquet -> data/clean/ontime_*.parquet
.venv/bin/python scripts/download_weather.py   # NOAA LCD v2, 30 airports x 2024-2026 -> data/weather/
.venv/bin/python -m src.weather.manifest       # compares data/weather/ with scripts/weather_manifest.csv (SHA-256 per file)
.venv/bin/python -m src.utils.raw_summary      # raw counts
```

Expected raw counts:
- 18,809,412 flights, of which 12,185,464 are from the top-30 origins;
- 1,047,026 weather records in the study window.

**Weather data caveat.** NOAA revises past LCD files. The project used a frozen copy downloaded on 10 December 2026, and `scripts/weather_manifest.csv` holds the SHA-256 of every file in it. A new download may differ in a few files. The manifest check names those files, and the weather-dependent hashes below will then differ slightly. The BTS data were downloaded on 8 December 2026 (2026 months) and 10 December 2026 (2024–2025).

### 3. Pipeline

Run the steps in this order. Each output is validated against `src/schemas.py` before it is written.

| Step | Command | Output | Check |
|---|---|---|---|
| Clean weather | `python -m src.weather.clean` | `data/clean/weather_hourly.parquet` (701,550 rows = 30 airports × 23,385 hours) | content hash `88ae7a2c…98872` |
| Clean flights | `python -m src.flights.clean` | `data/clean/flights_all.parquet` (18,809,410), `flights_clean.parquet` (11,951,549) | counts in log |
| Features | `python -m src.build_features` | `data/features/features.parquet` (11,951,549 × 61; 56 features) | content hash `d1b3e0ea…40d1` |
| Transactions | `python -m src.mining.transactions` | `data/mining/transactions.parquet` (2,803,339 delayed flights) | content hash `31d1b5c6…cdf99` |
| Rules | `python -m src.mining.rules` (add `--check-mlxtend` to compare with mlxtend, about 2.7 h) | `data/mining/rules.parquet` (2,637 candidates, 148 kept, 14 highlights) | content hash `3e1352db…4753` |
| Baselines | `python -m src.model.baselines` | log only (validation scores) | prev-leg F1 0.2863 |
| Train and tune | `python -m src.model.train` (about 5 h; `--smoke` for a quick end-to-end run) | `models/*.joblib`, `models/final_model.joblib`, `reports/figures/train_*.png` | validation score hash `3d3142c3…310f` |
| Test (once) | `python -m src.model.test_run` | `data/features/test_predictions.parquet` | content hash `cc7c67db…8453` |
| Model analysis | `python -m src.analysis.model_analysis` | figures M1–M6, M9; per-group tables in the log | checks the three hashes above |
| SHAP | `python -m src.analysis.shap_analysis` | figures M7, M8 (about 7 min) | SHAP sums equal the saved scores |
| Ablation | `python -m src.analysis.ablation` | figure M10 (about 55 min; validation only) | the control refit reproduces `3d3142c3…310f` |
| Mining figures | `python -m src.analysis.mining_figures` | figures F1–F9 | the sensitivity cell at 0.5% / +10% reproduces `rules.parquet` |
| Sample records | `python -m src.analysis.sample_records` | log only (3 flights traced through every table) | |

Use `.venv/bin/python` for `python` in the table above. Full hashes:

| File | SHA-256 |
|---|---|
| `weather_hourly` (content) | `88ae7a2c06f5f8b500855f2e7dcb4e307d5d6ee30b4f42c0c676c1bd8af98872` |
| `features` (content) | `d1b3e0ea09c37d9b63bfd794b8cbc9bd3119543b962ef326a8b4483cd61040d1` |
| `features.parquet` (file, stored in the model bundle) | `ea9dd4fb0fc54dd8b190b08c8b0c7c70ccd97d1356430585423ce21809c9a9de` |
| `transactions` (content) | `31d1b5c63a4ffecb915332375c1bbfb33f4ad50efd91c3af0cc6f6fe4e3cdf99` |
| `rules` (content) | `3e1352dba32ff306b2cda46495f912139d1242d22f892befacd5432d74b64753` |
| final model's validation scores | `3d3142c3623507536c5e81efead675291d656a89c2ac6edac9580331e7a5310f` |
| `test_predictions` (content) | `cc7c67dbe0397378c872fa3aa126a09009f6aa511ca17d66b4815b4464c58453` |

**Notes**
- **The test set is read only by `src.model.test_run`.** It refuses to run if `test_predictions.parquet` already exists or if `features.parquet` is not the file the model was trained on. The analysis scripts work from the saved predictions and never score test rows again.
- **The leakage rule.** Every feature uses only information available at the cutoff (scheduled departure − 2 h). Each time-varying feature has a test proving it (`tests/test_weather_features.py`, `tests/test_flight_features.py`, `tests/test_weather_clean.py`).
- **The tail-number linkage is the one known exception**, described under Results.
- **Delay-cause columns are used only in rule mining**, never as prediction features. The `FEATURES` schema rejects them.
- **Memory.** Feature assembly and transaction building each use about 5.5–6 GB of memory.

## Repository layout

```
scripts/          data downloads and the frozen weather manifest
src/flights/      flight cleaning and flight features
src/weather/      weather cleaning, weather and holiday features, manifest check
src/build_features.py   assembles features.parquet
src/mining/       transactions and FP-Growth rule mining
src/model/        split, baselines, training, the single test run, evaluation
src/analysis/     model analysis, SHAP, ablation, mining figures, sample records
src/schemas.py    columns and dtypes of every handoff file
tests/            pytest suite (synthetic data)
reports/figures/  all figures in the report
```
