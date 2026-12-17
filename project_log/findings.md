# Step 5 findings

> Step 5 exit gate (`plan.md`): each person writes a findings section here and the other agrees with it.
> **Each person edits only their own section**, as in `timeline.md`. Agreement is ticked at the end of the other person's section.

---

## Achintya: analysis of the final model (D-026, D-028 rev 1)

**Sources.** `logs/model_analysis_20261216-2001.log`, `logs/shap_analysis_20261216-1953.log` (code `src/analysis/`, PR #35); Armaan's `logs/train_20261216-0136.log` and `logs/test_20261216-1853.log`; figures `reports/figures/model_m1`–`m9`, `train_*`. Intervals are 95% bootstrap (1,000 resamples). All test numbers come from the saved predictions (`test_predictions.parquet`, hash cc7c67db…8453); the test set was not rescored.

### F-1. The inputs are the frozen model and the single test run
- The predictions hash, the bundle's validation score hash (3d3142c3…310f) and the features sha (ea9dd4fb…a9de) match Armaan's logs. Rescoring validation with the bundle reproduces its hash. Every test prediction joins one-to-one to `features.parquet` with the same label, and `pred` = score ≥ 0.273099 on every row.
- SHAP contributions reproduce the saved test scores to 1.0e-13, so the explanations describe the saved predictions.

### F-2. The final model beats both baselines on test by a wide margin

| Test (1,547,777 flights, delay rate 27.6%) | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|
| LightGBM (final) | 0.616 [0.615, 0.617] | 0.708 [0.707, 0.710] | 0.818 [0.817, 0.818] |
| Previous-leg-late baseline | 0.312 | 0.309 | 0.556 |
| Always on time | 0 | 0.276 | 0.5 |

- Confusion matrix at the frozen threshold (M9): TP 295,819, FP 237,081, FN 131,773, TN 883,104. Precision 0.555, recall 0.692. The baseline: precision 0.408, recall 0.252.
- **Validation vs. test.** Test has more delays (27.6% vs. 22.5%), which raises every PR-AUC, including always-on-time's. So the two are read against their own delay rates, not compared raw (D-028 rev 1, D-029 item 3). ROC-AUC, which doesn't depend on the delay rate, is 0.808 on validation and 0.818 on test: no sign of degradation.
- **The threshold carried over.** Test F1 at the frozen 0.2731 is 0.616. The test-optimal threshold (0.326, information only, not used) would give 0.620.
- **Calibration (M4).** Across 10 equal-count bins on test, the observed delay rate is within about 0.04 of the mean score (largest gap 0.040, in the 9th bin). Scores slightly overstate risk in the top three bins (e.g. 0.578 predicted vs. 0.538 observed) and understate it slightly in the bottom bins. Brier score 0.137 on test, 0.124 on validation.

### F-3. No significant overfitting or underfitting
- **Train–validation gap for LightGBM:** PR-AUC 0.736 vs. 0.651 (0.085), ROC-AUC 0.863 vs. 0.808. On the size curve, validation PR-AUC keeps rising with more data (0.629 at 5% of rows → 0.651 at 100%) while train PR-AUC stays flat. On the complexity curve, validation is flat from 63 to 511 leaves. Together these point to variance that more data would reduce, not memorization that hurts validation. Test ROC-AUC (0.818) is at or above validation's.
- **The forest's larger gap** (0.178) has the same shape, and the forest wasn't chosen.
- **Not underfitting:** every model beats both baselines, and validation still improves with data, so the model isn't capped by its capacity.

### F-4. Where the model struggles (per-group test report, M6; groups compared by ROC-AUC)
- **Departure hour has the biggest effect.** ROC-AUC is 0.66 at 5 am and 0.67 at 6 am, rising steadily to 0.83 at 8–9 pm. F1 is 0.15 at 5 am (delay rate 7.2%) and 0.69 at 8 pm. Early flights have little previous-leg information at the cutoff, and few delays.
- **Previous leg at the cutoff:**
  - best when the previous leg hasn't departed (ROC-AUC 0.859, F1 0.858, delay rate 69.7%) or is in the air and late (0.819);
  - weakest when it already arrived late (0.715), arrived on time (0.740), or doesn't exist (0.729).
  - Flights whose previous leg **arrived late** have only a **14.1%** delay rate, lower than `in_air_dep_on_time` (19.3%). Armaan's check: `arrived_late` means the previous leg landed at least 2 h before departure, and its median scheduled turnaround is 495 min, against 60 min for `in_air_dep_on_time`. The pattern holds in train, validation and test (15.0 / 16.6 / 14.1% vs. 15.5 / 15.1 / 19.3%; recomputed by `flight_date` from `features.parquet`, the same values as Armaan's table). **A late previous leg only matters when the turnaround is tight.**
- **Airports** range from 0.777 (IAH) to 0.852 (DAL). Weakest: IAH, JFK, MSP, DTW and SEA (0.78–0.79). **Carriers** range from 0.766 (AS) to 0.844 (WN); weakest are AS, DL and UA. NK has only 242 test flights and is under the 1,000 minimum.
- **Weather at the cutoff:**
  - At origins with thunderstorms (28,486 flights, delay rate 62.9%), the model flags **92.6%** of flights as delayed. It still ranks reasonably (ROC-AUC 0.789) and has the highest F1 of the weather groups (0.787), but it over-flags.
  - Low visibility is the weakest origin condition (0.774). The `missing` and `snow` groups are under 1,000 flights in summer and were dropped.
  - Destination weather spans 0.781 (high wind) to 0.824 (not covered).
- **Season:** test has only spring (May) and summer (Jun–Aug), per the D-023 item 5 note. Summer ROC-AUC is 0.818 against 0.811 in spring. The intervals don't overlap, but the difference is small.

### F-5. What drives the predictions (SHAP, M7, M8)
- **Top 10 features by mean |SHAP|** on 50,000 test flights: `sched_turnaround_min`, `prev_leg_status`, `dep_hour_local`, `prev_leg_known_delay_min`, `crs_elapsed_min`, `distance_mi`, `dest`, `month`, `origin`, `carrier`. The top 10 is identical in both 25,000-flight halves.
- **Compared with gain importance,** SHAP ranks `crs_elapsed_min` and `distance_mi` much higher (5th–6th against 21st–22nd). Gain puts `origin_dew_point_c` and `days_to_holiday` in its top 10 instead. The report uses SHAP (D-028 item 4).
- **Negative scheduled turnaround is the strongest single signal.** It means the previous leg is scheduled to land after this flight is scheduled to leave. In training, 1.5% of flights have one, and 94.0% of those are delayed, against 21.3% of the other flights with a previous leg (21.8% including `no_prev_leg`; checked by Armaan too). In the inspected flights it adds +5.1 to +6.1 to the log-odds.
  - **Caveat (Armaan, 2026-12-16):** the value uses only scheduled times, but the previous-leg link is keyed on BTS `tail_number`, which is the aircraft that actually flew. A negative turnaround is most likely a same-day aircraft swap, and the data can't show whether the swap was decided before or after the cutoff. So part of this feature's signal may come from information after the cutoff. The same link feeds `prev_leg_status` and `prev_leg_known_delay_min`.
  - The report keeps the finding and states this as a limitation: tail assignment comes from BTS after the fact. The D-020 figure that 97.8% of these flights left after their previous leg landed is circular (a flight can't leave before its plane lands) and is not cited.
  - **`no_prev_leg` partly records swaps too (Armaan, 2026-12-16).** Of the 135,002 `no_prev_leg` test flights (30.5% delayed), 69% are aircraft whose previous leg ended 12 h or more earlier, mostly overnight stops: 24.6% delayed, and 13.5% before 09:00. The other 31% are aircraft whose previous leg ended at a different airport, or none was found: mostly swaps or missing legs, 43.8% delayed.
  - **Measured under D-030 (approved by both; `logs/ablation_20261216-2215.log`, figure M10, PR #39).** Four validation-only refits of the final LightGBM, same settings, all training rows; the test set is not read, and no refit replaces the final model:

    | Validation (1,430,251 flights) | PR-AUC | Change vs. A (95% CI) | ROC-AUC | F1 |
    |---|---|---|---|---|
    | A, all 56 features (control; reproduces the bundle's hash 3d3142c3…310f) | 0.6506 | — | 0.8083 | 0.5762 |
    | A′, all features, another seed (fitting noise) | 0.6506 | −0.0000 [−0.0002, +0.0002] | 0.8082 | 0.5758 |
    | B, without `sched_turnaround_min` | 0.5937 | −0.0569 [−0.0578, −0.0561] | 0.7844 | 0.5419 |
    | C, without all 3 tail-linked features | 0.4245 | −0.2261 [−0.2277, −0.2245] | 0.6964 | 0.4451 |
    | Baselines: prev-leg-late / always on time | 0.2600 / 0.2249 | | 0.5601 / 0.5 | 0.2863 / 0 |

    - **Fitting noise is negligible** (A′ − A within ±0.0002), so B − A is a real effect of the feature.
    - **Verdict under the rule fixed in advance (D-030 item 3):** B loses 0.057 validation PR-AUC, more than the 0.01 margin. So the report states that **the model's lead partly rests on a feature that may carry post-cutoff information** and gives B's numbers next to the final model's. The margin 0.01 is about half the forest–LightGBM gap (0.018) and well above the spread across the LightGBM grid settings (0.0014) (Armaan's note 3).
    - **Where the loss falls:** in flights whose previous leg is in the air and late, or hasn't departed (ROC-AUC −0.063 and −0.050 in B, −0.17 in C). It is small for a previous leg that already arrived, or none (−0.011 to +0.000 in B), and small for 5–7 am flights (−0.005 to −0.012).
    - **How to read C (Armaan's note 2):** C bounds how much the model *relies* on the tail link, not how much it *leaks*, because removing the three features also removes delay information that genuinely is known at the cutoff. Even so, C beats both baselines on every measure. The prev-leg-late baseline uses the same tail link, so it shares the caveat.
    - **Fair reading:** honest performance lies between C and A. The share of swaps decided after the cutoff is unknown, and BTS has no planned aircraft assignments to settle it. Armaan's trace (X-3) found two aircraft swaps among ten traced flights.
- **Other signals:**
  - a previous leg that hasn't departed (+0.9 to +2.4) and its known delay;
  - early departure hours (−0.55 to −1.1 at 5–8 am);
  - humid weather (dew point) in summer;
  - `no_prev_leg` raises the score through the missing turnaround (+0.7 to +0.9), consistent with its 30.5% delay rate.

### F-6. The 40 inspected flights (picked by rule, D-028 item 5)
- **Most confident false positives** (score 0.996):
  - two AA flights from PHL with negative turnarounds (−22 and −30 min) that still arrived on time;
  - three flights whose previous leg was late or hadn't departed, with 71–78 min of known delay at the cutoff.

  In each case the signal was correct at the cutoff and the delay was absorbed afterwards. Nothing available at the cutoff could have shown that.
- **Most confident false negatives** (score 0.011–0.014): two short regional flights from SLC (OO), two early-morning WN flights (5–6 am) and a mid-morning DL flight from BNA, all with an on-time previous leg. Every signal at the cutoff pointed to on time, so the delays arose after the cutoff. This is the limitation "same-day changes are not visible" (D-029 item 3).
- **Random true positives** are driven by previous-leg status and delay, negative turnaround, evening hours and humid summer weather. Random true negatives have on-time previous legs and morning or short flights. Random errors have weak, mixed signals (FN scores 0.06–0.22, FP 0.30–0.42) and sit close to the threshold.

### F-7. Notes for the report and limitations
- Weather is the observed value at the cutoff, not a forecast. It explains the thunderstorm over-flagging and part of the false negatives. Forecast weather is a natural next step.
- Early-morning flights are the clearest weak spot. A feature for the aircraft's previous-evening history might help, as a next step.
- The previous-leg features link legs by the tail number BTS records after the flight. Aircraft swaps after the cutoff can't be ruled out, so part of their signal (above all a negative scheduled turnaround) may not be available at the real cutoff. Using the airline's planned tail assignment would be the fix, but that data isn't in BTS. **Size (D-030):** removing `sched_turnaround_min` costs 0.057 validation PR-AUC (0.651 → 0.594) and 0.024 ROC-AUC; removing all three tail-linked features costs 0.226 PR-AUC (→ 0.425), still above both baselines. The report gives these next to the final model's numbers.
- `Wx=Rain → Cause=Weather` is **weakening**, not only seasonal (Armaan's X-4): its monthly lift is lower than in the same months a year earlier, e.g. December 1.79 → 1.03 and September–November 2.2–3.2 → 1.5–1.7 (F6, checked on my side).

### Questions for Armaan
None open. `arrived_late` is answered in F-4 and `no_prev_leg` in F-5 (Armaan, 2026-12-16).

**Agreed by Armaan:** [x] (2026-12-17; F-1 to F-7 checked against my data: test metrics, confusion counts, rates by `prev_leg_status`, size and complexity curves; PR #35 and #36 outputs and the D-030 ablation reproduced on my machine, all numbers identical)

---

## Armaan: rules cross-check (D-026)

**Sources.** `data/mining/transactions.parquet` and `rules.parquet` rebuilt on my machine from the committed code (`logs/transactions_20261216-2145.log`, `logs/rules_20261216-2146.log`); raw BTS zips (`data/raw/`) and raw NOAA LCDv2 files (`data/weather/`); Achintya's `mining_figures` log and figures (PR #36). Training period (2024–2025) only, as in D-022 and D-025; the test months are not read. The checks use plain pandas, not the code in `src/mining/`.

### X-1. The inputs are the ones Achintya used
- Rebuilt `transactions.parquet`: 2,803,339 rows, content hash 31d1b5c6…cdf99. Rebuilt `rules.parquet`: 2,637 candidates, 148 kept, 14 highlights, content hash 3e1352db…4b64753. Both equal to Achintya's.
- PR #36's mining figures (F1–F9) regenerate byte-identical on my machine, and its real-data test passes (the D-025 cell of the sensitivity grid gives `rules.parquet` again).

### X-2. The measures and the pruning are correct
Recomputed for all 2,637 candidate rules from the transactions with boolean masks (not `rules.py`):
- support, confidence, lift, leverage, conviction and antecedent support: identical (largest difference 0);
- minimum support: the smallest rule count is 10,280, above 0.5% of 2,054,055 (10,271);
- status, with exact integer comparisons in D-025 order (confidence 0.03, lift > 1, parent margin +10% against every proper subset including the empty antecedent): 0 mismatches. Kept 148, dropped by lift 1,048, by parent margin 1,440, by confidence 1;
- `beaten_by` (the strongest parent that failed the rule): 0 mismatches;
- stability columns (support, confidence, lift on Jan–Apr 2024–25 and Jan–Apr 2026) for the 134 checkable kept rules: identical; the 14 others have no antecedent transaction in those months. `stable` under D-025 item 8: 120 of 134, the same 120.
- As noted when approving D-025: the 0.03 confidence floor removes 1 rule, so lift and the parent margin do the pruning. The report should say so.

### X-3. Ten transactions behind the top rules match the raw data
The 10 highlight rules with the highest lift, one supporting training transaction each (seed 6220). Every item of each transaction was checked against the raw files: carrier, origin, season, departure hour, distance, cause (the largest raw delay-cause column, BTS order for ties) and severity (raw `ArrDelay`) from the BTS row; the previous-leg item from the raw rows of the same tail, at the cutoff; weather items from the raw NOAA reports near the scheduled departure (origin) and arrival (destination, top 30 only).

| # | Rule | Flight | Result |
|---|---|---|---|
| 1 | `Carrier=OO → Cause=Weather` | OO 3754 SEA→GEG 2024-12-20 | all items match (weather 22 min, clear at SEA: the weather was elsewhere) |
| 2 | `Wx=Rain → Cause=Weather` | WN 990 LAS→OAK 2024-02-20 | all match (light rain at LAS 12:56 LST) |
| 3 | `Carrier=AA, PrevLeg=NotDeparted → Cause=LateAircraft` | AA 2385 MCO→DFW 2024-07-21 | all match (inbound left CLT 20:26, cutoff 17:44) |
| 4 | `Dist=Medium, PrevLeg=NotDeparted → Severity=180+` | DL 1724 BNA→BOS 2025-06-14 | all match (942 mi, 195 min late) |
| 5 | `PrevLeg=NotDeparted → Severity=180+` | B6 2251 BOS→MCO 2025-08-14 | all match (thunderstorm and rain at MCO at the scheduled arrival) |
| 6 | `DestWx=Rain → Cause=NAS` | UA 2209 SFO→EWR 2025-05-21 | all match (rain at EWR; visibility 4.828 km = 3 mi, correctly not `LowVis`) |
| 7 | `Wx=Snow → Cause=NAS` | NK 107 ORD→LAX 2025-03-05 | all match (snow, visibility 4.0 km at ORD; previous leg landed the night before, so no previous-leg item) |
| 8 | `PrevLeg=NotDeparted → Cause=LateAircraft` | B6 981 BOS→RIC 2025-03-24 | all match |
| 9 | `Carrier=OO, DepHour=Morning → Cause=Carrier` | OO 5550 ORD→CHA 2024-06-09 | all match |
| 10 | `Carrier=AA, PrevLeg=NotDeparted → Severity=60-180` | AA 1545 PHX→BNA 2024-10-25 | all match |

- **The weather join behaves as designed (D-019).** The hour bucket of the scheduled time is used, so a later report doesn't count. At ORD (#7), the 16:51 report (wind 10.3 m/s, gust 15.4) is after the 16:45 departure and correctly adds no `Wind=High`. At LAX (#7, 19:35 arrival), the 19:00 hour (rain, 3.2 km) is used rather than a 19:22 special report without rain.
- **Two of the ten are aircraft swaps, which supports the F-5 caveat.** In #9 the inbound plane (OO 5309 SBN→ORD) was scheduled to land 55 min *after* this flight's scheduled departure. In #10 (AA 1574 EUG→PHX) it was 88 min after. Both are negative scheduled turnarounds, both delayed.
- **Five highlight rules recomputed straight from the raw zips,** with no pipeline code: the ones whose items are raw BTS fields (`Carrier=OO → Cause=Carrier` and `→ Cause=Weather`, `Carrier=OO, DepHour=Morning → Cause=Carrier`, `Carrier=AS → Severity=15-60`, `Carrier=WN, DepHour=Morning → Severity=15-60`). Delayed, not cancelled or diverted flights from the top 30 in 2024–2025: 2,054,055, the same count as the training transactions. Support, confidence and lift are identical to `rules.parquet` to 6 decimals.

### X-4. Contradictions between related rules
- **No logical contradictions.**
  - No antecedent, and no pair of nested antecedents, is kept for both `Severity=15-60` and `Severity=180+`.
  - Three antecedents are kept for both `60-180` and `180+`, which is consistent: long delays.
  - Six antecedents are kept for two causes (e.g. `DepHour=Morning → Cause=Carrier` and `→ Cause=NAS`). Both can sit above their base rates because another cause (here late aircraft) is below its own, and the confidences sum to under 1.
  - No kept rule combines snow with summer.
- **Kept rules are averages: 14 of the 148 reverse in a narrower group.** For these 14, a more specific candidate with the same consequent has lift ≤ 1 (50 pairs). The parent margin only checks that a rule beats its more general rules, not the other way round. The reversing rules are `dropped_lift`, so they never show in the kept list. Most are expected:
  - `Carrier=WN → Cause=LateAircraft` (lift 1.28) and `Carrier=AA → Cause=LateAircraft` (1.16) fall below 1 in the morning (0.66, 0.79), when first flights have no inbound plane;
  - `Carrier=WN → Severity=15-60` (1.11) falls below 1 when the previous leg hasn't departed (0.67–0.77): those delays run longer.

  The report should present kept rules as "on average", not as true for every subgroup.
- **One highlight reverses for one carrier, which points to how causes are reported.**
  - `PrevLeg=NotDeparted → Cause=LateAircraft` (confidence 0.694, lift 1.81) drops to 0.305 (lift 0.80) for SkyWest: `Carrier=OO, PrevLeg=NotDeparted` delays are coded `Carrier` 41.6% of the time instead.
  - Together with the highlights `Carrier=OO → Cause=Carrier` (lift 1.63) and `→ Cause=Weather` (3.05), and transaction #9 (OO, inbound plane late, coded 55 min carrier), this suggests SkyWest codes delays from a late inbound plane as carrier delays more often than others do.
  - BTS delay causes are reported by each airline. So rules from a carrier to a cause partly describe how that carrier codes its delays, not only how it operates. This belongs in the report's limitations.
- **Changes over time.**
  - `Origin=SAN → Cause=NAS` is the only kept rule with lift ≤ 1 on Jan–Apr 2026 (0.96); it is already marked not stable.
  - `Wx=Rain → Cause=Weather` (a highlight) is `stable` under D-025's absolute rule (confidence 0.076 → 0.056, within 0.05), but that is a 26% relative drop.
  - Its monthly lift (F6) has a seasonal cycle, about 3.0–4.3 in summer and 1.5–2.4 in winter. On top of that it is lower in the same months of 2025–26: September–November 2.2–3.2 in 2024 vs 1.5–1.7 in 2025; December 1.79 vs 1.03; January 1.51 (2024) and 2.39 (2025) vs 1.08 (2026).
  - So the drift Achintya noted is partly seasonal and partly real. The report should flag this rule as weakening rather than list it as a plain stable highlight.
  - `Carrier=OO → Severity=180+` (+44% relative, not a highlight) is the other loose case from my D-025 note.

### X-5. Notes for the report
- Lift and the parent margin do the pruning; the confidence floor removes one rule (X-2).
- The rules were checked against the raw data at three levels: every measure recomputed, 10 transactions traced to the raw files, and five rules recomputed from the raw zips (X-2, X-3).
- Limitations: delay causes are reported by the carriers (X-4, SkyWest); kept rules are averages that can reverse in subgroups (X-4); `Wx=Rain → Cause=Weather` is weakening (X-4); two of ten traced transactions are aircraft swaps, consistent with the F-5 caveat on the previous-leg features (X-3).

**Agreed by Achintya:** [x] (2026-12-17; X-1 to X-5 checked against my rules and mining outputs; the report's Pattern mining section reports X-2 to X-5)
