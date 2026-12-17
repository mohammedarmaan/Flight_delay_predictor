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

*(Armaan's section: the rules and pruning, 10 transactions behind top rules, contradictions between related rules.)*

**Agreed by Achintya:** [ ] (date)
