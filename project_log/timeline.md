# Timeline (live sync board)

> This file is temporary. It is removed from the repo in the final commit (see CLAUDE.md rule 10).
> **Each person edits only their own section.** The "Current step" block changes only when a step closes, on the merge that closes it. This keeps merge conflicts rare.

**Last updated:** 2026-12-17 by Armaan
**Deadlines:** final report TBD · video TBD

---

## Current step: Step 6 (Report and video)

**Exit gate:** every row of the D-029 checklist in `plan.md` Step 6 is met and the template's format is followed exactly; Armaan has agreed to the parts listed there (D-026 item 3, D-029 item 7); all figures and sample records can be regenerated from scripts; copied code is cited. Both write and record the video.
**Decided for this step:** D-029 rev 2 (report structure); D-027 and D-028 rev 2 (figures); D-030 (ablation, reported with the tail-number limitation)
**Inputs (frozen):** `reports/figures/`, `project_log/findings.md` and the Step 5 run logs. The report is written in LaTeX on Overleaf, outside the repo (not committed).
**Step 5 closed:** 2026-12-17 (PRs #35 model analysis, #36 mining figures and sample records, #37 findings and D-030, #38 rules cross-check, #39 D-030 ablation and D-028 rev 2 figures merged to `main`). Exit gate met: both findings sections are in `project_log/findings.md`, each agreed by the other (Armaan on F-1 to F-7, Achintya on X-1 to X-5, both 2026-12-17); 498 tests pass on `main` @ 7b62f7a.
**Step 4 closed:** 2026-12-16 (PRs #20 D-025, #21 D-024, #22 rules, #25 D-024 wording, #30 train and test run merged to `main`). Exit gate met: final LightGBM beats both baselines on validation (PR-AUC 0.6506 / F1 0.5762 vs. prev_leg_late 0.2600 / 0.2863, always-on-time 0.2249 / 0) and on test (PR-AUC 0.708 / F1 0.616 / ROC-AUC 0.818 vs. prev_leg_late 0.309 / 0.312 / 0.556, always-on-time 0.276 / 0); test metrics recomputed from the saved predictions on Achintya's machine; features sha and all four validation score hashes identical on both machines (D-024 item 8); train–validation PR-AUC gaps (forest 0.178, LightGBM 0.085) explained as variance by the size and complexity curves (validation still rising with more rows, flat across capacity); `rules.parquet` 2,637 candidates with status and `beaten_by` (kept 148, dropped by confidence 1, lift 1,048, parent margin 1,440), 14 highlights, hash 3e1352db…4753 reproduced on both machines and equal to `mlxtend` on all training data; 461 tests pass on `main` (1346e8c). Step 4 decisions: final model and search space (D-024 rev 1), minimum support 0.5%, minimum confidence 0.03, parent margin +10% (D-025 rev 1).
**Step 3 closed:** 2026-12-14 (PRs #14 D-021, #15 D-022, #16 D-023, #17 transactions, #18 split, baselines and evaluation merged to `main`). Exit gate met: baselines' validation scores logged and reproduced on both machines (prev_leg_late F1 0.2863 / PR-AUC 0.2600 / ROC-AUC 0.5601; always on time PR-AUC 0.2249); `evaluate.py` unit-tested on a hand-checked example; `data/mining/transactions.parquet` 2,803,339 transactions = delayed flights, content hash `31d1b5c6…df99` reproduced on both machines; item distribution logged; 359 tests pass. Step 3 decisions: full-data time checks replace the BTS spot-check (D-021); cause tie-break in BTS order, `Cause=Unknown` for 90 flights, bin edges, weather at the scheduled times, previous leg at the cutoff, mining on the training period only (D-022 rev 1); split, baselines, metrics, threshold, per-group reports and learning curves (D-023).
**Step 2 closed:** 2026-12-13 (PRs #10 flight features, #11 weather, holidays and `build_features`, #12 log merged to `main`; D-019 and D-020 approved). Exit gate met: `data/features/features.parquet` 11,951,549 x 61, schema-valid, no never-feature columns, content hash `d1b3e0ea…40d1` reproduced on both machines; leakage tests for weather, the assembly, previous leg and congestion; missing share per feature logged; 235 tests pass. Step 2 decisions: feature list (D-019, D-020), destination weather used (D-019), `prev_leg_status` categories unchanged (D-020), no historical delay rates in v1 (D-020).
**Step 1 closed:** 2026-12-13 (PRs #3 weather and #4 flights merged to `main`; D-015 to D-018 approved). Exit gate met: `flights_all` 18,809,410, `flights_clean` 11,951,549 (12,185,464 top-30 flights minus exclusions, logged), `weather_hourly` 701,550 rows, one per airport-hour (1,047,026 raw weather records in window under D-015, not 1,100,569), 158 tests pass. Both outputs reproduced on both machines (same content hashes).
**Step 0 closed:** 2026-12-10 (PR #1 merged to `main`; D-010 to D-014 approved)

---

## Achintya (weather + rule mining)

**Now:** Step 6: report drafted in LaTeX (outside the repo) with Armaan's ablation split; zip sent to Armaan for his D-029 item 7 review.
**Next:** apply Armaan's review; video script with Armaan.
**Waiting on:** Armaan: review of the report parts in D-029 item 7; BTS and NOAA download dates for the references.
**Armaan is waiting on me for:** nothing

**Log**
- 2026-11-17: set up `CLAUDE.md`, `.gitignore`, and `project_log/`. D-008 and D-009 approved.
- 2026-12-07: pushed the conventions scaffold to `main` (no PR). D-010 to D-013 approved by both (D-012 revised). Step 0 has no open decisions left.
- 2026-12-07: applied the D-013 layout, drafted `src/schemas.py` (D-014 proposed), and added `requirements.txt`, `pytest.ini` and `tests/test_schemas.py`. 63 tests pass. Raw counts reproduced on my machine. Opened PR #1 for review.
- 2026-12-08: checked LCDv2 `DATE` against the data: it is LST with no DST, so D-011 holds (note added). Found that LCDv2 is metric, so the `weather_hourly` columns were renamed in PR #1 (D-014). 65 tests pass.
- 2026-12-10: fixed Armaan's four D-014 review items in PR #1 (key collision handled in Step 1, sort-check bug, dest weather coverage note, key/meta roles). 72 tests pass. Reviewed his `s0-repro` branch: looks good.
- 2026-12-10: merged Armaan's PR #2 into `s0-setup`. D-014 approved by both. Step 0 closed with PR #1 into `main`.
- 2026-12-10: started Step 1 on `s1-weather-clean`. Profiled the raw weather and proposed D-015 (report types, time and duplicates, 3h resampling and fill, precip and trace, value cleaning, weather flags).
- 2026-12-11: revised D-015 after Armaan's review: no precipitation forward-fill (routine-minute reports only), SG/UP added, hourly rows extended to Sep 1 08:00 UTC, raw window capped with new K target 1,042,971.
- 2026-12-11: our weather copies differ by 4,055 rows (all 2025, NOAA revisions). Revision 2 of D-015 freezes Armaan's Dec 10 copy plus a SHA-256 manifest, with K = 1,047,026. Approvals reset.
- 2026-12-11: D-015 revision 2 approved by both. Swapped in the frozen copy (all 90 SHA-256 match), committed `scripts/weather_manifest.csv`, capped `download_weather.py`, raw_summary checks the manifest (K = 1,047,026, match). 77 tests pass. Reviewed D-016 (top 30 and DJT verified; GUM→HNL date-line bug in rule 3). Proposed D-015 revision 3: intensity is only marked in the first present-weather part.
- 2026-12-12: D-015 revision 3 approved by both; approved D-016 revision 1 (date-line rule checked: exactly 974 GUM→HNL). Wrote and ran `src/weather/clean.py`: 701,550 rows, K reconciles, coverage min 96.91% (FLL), IAH and DCA snowstorms look right. 114 tests pass, including two leakage tests. The first run showed rules 3 and 5 conflict for gust and wind direction (about 80k hours), so I proposed revision 4.
- 2026-12-12: D-015 revision 4 approved by both. Applied the wind group and reran: only gust and direction changed (79,539 and 73,523 hours, as proposed). 116 tests pass. Weather cleaning moved to review.
- 2026-12-13: Armaan reran clean.py and all five counts match. Added the wind-group counts and a content hash to the log so both machines can compare the whole output. 117 tests pass. Reviewed and approved D-017 (option a: drop the one flight with no flight number; Armaan ticks my box on his branch).
- 2026-12-13: Armaan's recheck of `cb255cc` matched the content hash and wind-group counts; he approved PR #3 and I merged it to `main`. Reviewed his PR #4 (flights cleaning): 113 tests pass and the full run on my data matches his counts (18,809,410 / 11,951,549). No code issues; asked for the `main` merge, a PR title and description, and his timeline update.
- 2026-12-13: checked Armaan's `main` merge in PR #4 (both sides kept, code unchanged since review), approved and merged it. 158 tests pass on `main` (`6d817a4`). Only the BTS spot-check is left before Step 1 closes.
- 2026-12-13: transtats.bts.gov still down. Proposed D-018: close Step 1 now and carry the BTS spot-check over, due before Step 3 starts.
- 2026-12-13: D-018 approved by both (revision 1 lists the 5 flights and adds a hash recheck after any fix). Merged PR #7 (D-018) and PR #8 (shorter commit messages). Closed Step 1.
- 2026-12-13: started Step 2. Rebuilt `flights_all` and `flights_clean` from `main` (same content hashes), profiled them with `weather_hourly`, and proposed D-019 (origin and destination weather at the cutoff, 3h totals, `dest_wx_covered`, wind direction as sin/cos, holidays). Approved it myself.
- 2026-12-13: D-019 approved by both (Armaan's notes: item 7 names the input columns and keeps row order, now added; gust NaN means "no gust", for Step 3 transactions). We both used D-019, so Armaan renumbered his flight features to D-020; I approved D-020.
- 2026-12-13: pushed the weather and holiday features to PR #11 (draft): `src/weather/features.py`, the schema change, 191 tests pass; full-data dry run 9 s, 4.6 GB. Armaan reviewed the schema change and agreed the `build_features.py` interface. Wrote `src/build_features.py` and its tests with a stub flight function: 204 tests pass; full-data dry run with the stub 56 s, 5.7 GB.
- 2026-12-13: reviewed Armaan's PR #10 (flight features): matches D-012 and D-020; 235 tests pass with both branches combined; full assembly with his real `flight_features` 210 s, 5.7 GB, and his flight block hash matches. `build_features` now also logs his `flight_features` logger. Approved; waiting for PR #10 on `main` for the real run.
- 2026-12-13: merged `main` (PR #10) into `s2-weather-features` (conflicts in decisions.md and test_log.md kept both sides; D-019 before D-020); 235 tests pass. Ran `build_features`: 11,951,549 x 61, schema-valid, hash `d1b3e0ea…40d1`, missing share per feature logged. Moved Step 2 to review.
- 2026-12-13: Armaan's rerun matched the `features.parquet` hash and he approved PR #11; merged it, then approved his log PR #12. 235 tests pass on `main` (`9bdecb5`). Closed Step 2. Step 3 waits for the BTS spot-check (D-018).
- 2026-12-14: transtats still down. Checked the UTC conversion on the full data instead: every `flights_all` row converts back to its raw local times (2,078 exceptions, all explained by D-016), block time matches BTS `CRSElapsedTime` for 99.997% of `flights_clean`, and the 5 D-018 flights match. Proposed D-021: these checks replace the spot-check. Approved it myself.
- 2026-12-14: D-021 approved by both (Armaan reproduced the checks) and merged (PR #14); Step 3 unblocked. Profiled the transactions (weather at the scheduled times vs the cutoff, previous leg at the cutoff vs departure, bins) and proposed D-022.
- 2026-12-14: reviewed and approved Armaan's D-023 (split, baselines, evaluation; proposed as D-022, renumbered). Armaan's review of my D-022 found 90 delayed flights with no usable cause (3 null, 87 all zero); reproduced it and wrote revision 1 with `Cause=Unknown`. Approvals reset.
- 2026-12-14: D-022 revision 1 approved by both and merged (PR #15). Wrote `src/mining/transactions.py` and 86 tests; 321 tests pass. Built `data/mining/transactions.parquet`: 2,803,339 transactions (train 2,054,055, validation 321,692, test 427,592), 19,463 ties, 90 `Cause=Unknown` (3 null, 87 zero), item shares logged and matching the D-022 evidence. 46 s, 5.5 GB. Moved to review.
- 2026-12-14: Armaan's rerun matched the transactions hash; PR #17 merged. Reviewed his PR #18 (split, baselines, evaluation, D-021 log checks): 359 tests pass and the baselines on my data match his (validation prev_leg_late F1 0.2863 / PR-AUC 0.2600 / ROC-AUC 0.5601). Approved and merged it; 359 tests pass on `main` (`af9b1ec`).
- 2026-12-14: both agreed to close Step 3. Closed it in the timeline (Current step is now Step 4).
- 2026-12-14: started Step 4. `mlxtend` FP-Growth would take hours on 2 million transactions (824 s at 0.5% on a 10% sample); FP-Growth over the 371,250 distinct transactions with counts gives identical itemsets in 7–10 s. Exact rule counts on all training data: 148 kept at 0.5% support and +10% margin, 90% stable on Jan–Apr 2026. Proposed D-025. Also found iCloud had offloaded most of `.venv` and `data/` (slow first imports); set the project folder to Keep Downloaded.
- 2026-12-14: declined the first D-025 draft (quality first, keep everything the proposal and plan set). Revision 1 restores a minimum confidence (0.03, keeps all 148 rules), ranking by all five measures, and support in the stability check; removes the antecedent length limit; keeps the counted FP-Growth and adds a full-data `mlxtend` comparison.
- 2026-12-15: full-data check: `mlxtend.fpgrowth` on all 2,054,055 training transactions at 0.5% took 2.29 h and gives the same 4,266 itemsets and counts as the counted FP-Growth (8.5 s). Added to D-025's evidence.
- 2026-12-15: D-025 rev 1 approved by both (Armaan reproduced it with an independent Apriori) and merged (PR #20). Wrote `src/mining/rules.py`, the `RULES` schema and 55 tests; 424 tests pass. Built `data/mining/rules.parquet`: 2,637 candidates, 148 kept, 120 of 134 stable, 14 highlights, same counts as the D-025 evidence. Found and corrected an evidence error in D-025 (lift > 1 shares were over all 148 rules, not the 134 checkable: 99.3%, not 89.9%; no setting changes). Moved to review.
- 2026-12-16: `python -m src.mining.rules --check-mlxtend`: `rules.py` matches `mlxtend.fpgrowth` on all 2,054,055 training transactions (4,266 itemsets and counts identical; mlxtend 2.67 h, counted 8.7 s); content hash unchanged (3e1352db…4753). Proposed D-026 (Steps 5–6 split; PR on `s5-d026-split`); revision 1 after Armaan's review (Armaan keeps the rules cross-check, Step 5 closes with agreement, Armaan reviews the report parts about Armaan's work, solo approval only for Achintya's own analysis choices). Achintya approved rev 1; waiting on Armaan.
- 2026-12-16: D-024 rev 1 approved by both and merged (PR #21; wording note PR #25). D-026 rev 1 approved by both (PR #23) and applied to `plan.md` and `CLAUDE.md` (PR #24). Armaan reproduced the rules hash; merged main into `s4-rules` (424 tests pass) and PR #22 merged. My Step 4 work is merged.
- 2026-12-16: reviewed Armaan's `s4-train` @ c9c9a37 (461 tests pass; fixed-order forest scores match scikit-learn to 3.3e-16, bit-identical across runs). Reran training on my machine (299.5 min): final model LightGBM (num_leaves 255, min_child_samples 3000), val PR-AUC 0.6506, ROC-AUC 0.8083, F1 0.5762 at threshold 0.2731; beats both baselines on validation; gaps forest 0.178, LightGBM 0.085 (explained by the size and complexity curves). Proposed and approved D-027 (mining figures, PR #27) and D-028 (Step 5 model analysis, PR #28). On `main` @ 1998cb5: 424 tests pass and the rules rebuild in memory gives the same hash (3e1352db…4753).
- 2026-12-16: read the course report template (7 fixed sections, no Limitations section, sample records and a tuning result required; the repo is private). Proposed D-029 (report follows the template, limitations placed by section, appendix, `sample_records.py`, public repo at the final commit, Armaan's review scope in template terms) and approved it; waiting on Armaan. Armaan's features sha and logreg, tree and forest validation score hashes match my rerun; LightGBM pending.
- 2026-12-16: D-029 revision 1 after Armaan's review (his scope adds the mining Meaningfulness text with his Step 5 findings and the flight features in Input Data; test delay rate 27.6% vs. validation 22.5% noted; appendix only if the course staff allow it). Approvals reset.
- 2026-12-16: D-029 revision 2 after Armaan's review: the appendix is unconditional (no staff check). Approvals reset.
- 2026-12-16: D-029 rev 2 approved by both (Armaan ticked on PR #29; repo made public by Armaan) and merged. Applied item 8: `plan.md` Step 6 and the `CLAUDE.md` roles paragraph.
- 2026-12-16: Armaan's LightGBM validation score hash matches mine (D-024 item 8: 4 of 4). Reviewed `s4-train` @ 5082123 (PR #30): 461 tests pass; the changes since c9c9a37 (baseline YES/NO line and test, blank line) are fine. PR #30 conflicts with `main` and needs a `main` merge.
- 2026-12-16: checked `test_predictions.parquet` (hash, schema, keys and labels against `features.parquet`, metrics recomputed from the saved scores: all match Armaan's). D-028 rev 1 (groups compared by ROC-AUC) approved and merged (PR #32). Armaan merged `main` into `s4-train`; 461 tests pass; approved and merged PR #30. 461 tests pass on `main`. Closed Step 4 (Current step is now Step 5).
- 2026-12-16: Step 5: wrote `src/analysis/` (common, model_analysis, shap_analysis) per D-028 rev 1 with 19 tests (480 pass). Ran both on the real data: inputs checked, test metrics from the saved scores with bootstrap intervals, per-group reports for 7 groupings, SHAP on 50,040 test rows (matches the saved scores to 1e-13, top 10 stable), 40 flights, figures M1–M9.
- 2026-12-16: wrote `src/analysis/mining_figures.py` (D-027) and `sample_records.py` (D-029 item 5), optional `min_support` / `parent_margin` in `rules.py` (defaults unchanged, hash unchanged), 11 tests (491 pass). Ran both: 9 mining figures, the D-025 cell of the sensitivity grid reproduces `rules.parquet`; sample records logged.
- 2026-12-16: Step 5 findings written (`project_log/findings.md`, PR #37) with Armaan's answers (`arrived_late`, `no_prev_leg`) and his tail-number caveat. Proposed D-030 (ablation of the tail-linked previous-leg features); approved by both with Armaan's notes. Ran it: control reproduces the bundle, fitting noise ~0, without turnaround validation PR-AUC −0.057, without all three −0.226. D-028 rev 2 (M6 hours in clock order).
- 2026-12-16: D-030 ablation run (`src/analysis/ablation.py`, PR #39; 498 tests pass): validation PR-AUC A 0.6506, A' 0.6506, B (no `sched_turnaround_min`) 0.5937, C (no tail-linked features) 0.4245. Results added to F-5 and F-7; Armaan reproduced all four exactly.
- 2026-12-17: agreed to Armaan's findings (X-1 to X-5). Merged #37, #38 and #39 (append-only conflicts in `progress.md` and `test_log.md`, all rows kept in date order). 498 tests pass on `main` @ 7b62f7a. Step 5 closed; Current step is Step 6. Report drafted in LaTeX outside the repo.

---

## Armaan (flights + prediction)

**Now:** Step 6: reviewing Achintya's report draft (the parts in D-029 item 7: prediction parts of Project Overview, Input Data, Problem, Evidence of Success and Meaningfulness; my mining findings text; Conclusions; limitations).
**Next:** send review notes and agree to those parts; then record the video with Achintya.
**Waiting on:** nothing
**Achintya is waiting on me for:** my report review (D-029 item 7).

**Log**
- 2026-12-10: reran the downloads (set YEARS = [2024, 2025, 2026], removed the extra Sep 2026 file). Raw counts match (18,809,412 / 12,185,464 / 1,100,569). `pytest`: 65 passed. Reviewed D-014 against the raw data and logged four review items.
- 2026-12-10: checked Achintya's D-014 fixes in PR #1 (all four resolved). Merged `origin/s0-setup` into `s0-repro` and resolved conflicts in `test_log.md` and `timeline.md`. `pytest`: 72 passed.
- 2026-12-10: approved D-014 (ticked my box in `decisions.md`).
- 2026-12-11: reviewed D-015 (weather cleaning). Raised precipitation double-counting and the missing download cap, both fixed in revision 1. The weather copies differed by 4,055 rows (all 2025, NOAA additions), so revision 2 freezes my Dec 10 copy, with K = 1,047,026. Approved revision 2.
- 2026-12-12: approved D-015 revisions 3 and 4 (wind-group counts checked: 79,519 / 73,517). Proposed D-016 (flights cleaning); revision 1 approved by both. Wrote `src/flights/clean.py` and `src/utils/airports.py` with tests (112 passed). The first full run stopped on one row with no flight number, so I proposed D-017.
- 2026-12-13: D-017 approved by both (option a: drop the row). Full run: `flights_all` 18,809,410, `flights_clean` 11,951,549. 113 tests pass. Reran Achintya's weather `clean.py` on my data: all counts, wind-group counts and content hash match. Approved PR #3 and PR #5, opened PR #4, merged `main` into `s1-flights-clean`. BTS spot-check pending (site down).
- 2026-12-13: transtats.bts.gov still down. Reviewed D-018 (asked for the 5 flights and a hash recheck after any fix, both added in revision 1) and approved it. Approved PR #8 and PR #9. Step 1 closed.
- 2026-12-13: profiled the previous-leg and congestion features on the full data and proposed D-020 (flight features; first numbered D-019, renumbered because Achintya's weather-features decision took D-019).
- 2026-12-13: D-020 approved by both.
- 2026-12-13: reviewed and approved D-019 (Achintya's weather and holiday features) and checked PR #11 (schema change OK, 191 tests pass). Wrote `src/flights/features.py` (`flight_features`, `FLIGHTS_ALL_COLUMNS`) and 31 tests. Full run matches the D-020 profile.
- 2026-12-13: PR #10 merged. Reran `build_features` from PR #11 on my data: `features.parquet` hash `d1b3e0ea…40d1` matches Achintya's. Approved PR #11; merged `main` into my log PR #12 (both sides kept). Step 2 closed.
- 2026-12-14: reproduced D-021 checks 1 and 2 on my data and approved D-021 (PR #14 merged). Started Step 3: profiled the split and the baselines on validation and proposed D-022.
- 2026-12-14: Achintya approved it; renumbered it D-023 because their transactions decision (PR #15) took D-022. Reviewed their D-022 on my data.
- 2026-12-14: reviewed D-022 rev 1 (90 flights without a usable cause now `Cause=Unknown`) and approved it. Reran Achintya's `transactions.py`: hash and counts match; PR #17 merged.
- 2026-12-14: wrote `src/model/split.py`, `evaluate.py`, `baselines.py` and 36 tests (D-023), and added the D-021 checks to the `clean.py` run log (counts match D-021, hashes unchanged). Validation: prev_leg_late F1 0.286 / PR-AUC 0.260 / ROC-AUC 0.560. 359 tests pass. Moved to review.
- 2026-12-14: Achintya reviewed PR #18 (baselines match on their data) and merged it. Step 3 closed.
- 2026-12-15: reproduced D-025 with an independent weighted Apriori (all counts identical) and approved it. Timed logistic regression, tree, forest and LightGBM (best so far: LightGBM on all rows, validation PR-AUC 0.647) and proposed D-024.
- 2026-12-16: merged `main` (D-025) into `s4-d024-models`, D-024 kept before D-025. Asked for changes to D-026 (keep my rules cross-check, Step 5 closes with agreement, I review the report sections on my work). Wrote D-024 revision 1 with Achintya's requested changes; approvals reset.
- 2026-12-16: D-024 revision 1 approved by both (wording note added after Achintya's tick). Approved D-026 revision 1. Reviewed Achintya's rules PR (`s4-rules`): `rules.py` hash 3e1352db…4b64753 matches on my data, 424 tests pass, 148 kept / 120 of 134 stable / 14 highlights, D-025 correction (133 of 134) confirmed; the `--check-mlxtend` commit is logs only.
- 2026-12-16: wrote `train.py`, `test_run.py` and the `TEST_PREDICTIONS` schema per D-024 with 27 tests (461 pass). Found and fixed a non-repeatable forest predict (threaded sums); two smoke runs give identical validation score hashes. Started the full tuning run (01:36).
- 2026-12-16: tuning run finished (final LightGBM, val PR-AUC 0.651 / F1 0.576); the features file hash and all four validation score hashes match Achintya's rerun. Approved D-029 rev 2.
- 2026-12-16: single test run: final LightGBM F1 0.616 / PR-AUC 0.708 / ROC-AUC 0.818 on test (prev_leg_late 0.312 / 0.309 / 0.556), beats both baselines; test_predictions.parquet written (hash cc7c67db…8453). Opened the `s4-train` PR.
- 2026-12-16: merged `main` into `s4-train` (461 pass); PR #30 approved by Achintya and merged. Agreed to close Step 4 (all three done criteria met).
- 2026-12-16: Step 5 started. Reviewed and reproduced PR #35 (480 pass; every number and all 9 model figures identical) and PR #36 (491 pass after rebuilding transactions and rules, hashes match; all 9 mining figures identical). Answered the `prev_leg_status` and `no_prev_leg` questions; raised the tail-number caveat that led to D-030.
- 2026-12-16: rules cross-check (D-026): rebuilt transactions and rules (hashes match); all 2,637 candidates recomputed independently (measures, status, `beaten_by`, stability identical); 10 transactions traced to the raw BTS and NOAA files (all items match; 2 are aircraft swaps); 5 highlights recomputed from the raw zips; contradiction scan (14 kept rules reverse in subgroups, SkyWest cause coding, `Wx=Rain → Cause=Weather` weakening). Findings section X-1 to X-5 written.
- 2026-12-17: reproduced the D-030 ablation (A/A′/B/C identical, M10 identical) and split B's loss (negative-turnaround flights 0.024, the rest 0.029); agreed to Achintya's findings; Achintya agreed to mine. PRs #37, #38, #39 merged (498 pass on `main` @ 7b62f7a). Step 5 closed.

---

## Schedule

Status legend: ⬜ not started · 🔄 in progress · 👀 in review · ✅ merged · ⛔ blocked

| Step | Target | Achintya | Armaan | Merged on |
|---|---|---|---|---|
| 0. Setup | Nov 17 – 19 | ✅ | ✅ | 2026-12-10 |
| 1. Clean | Nov 19 – 23 | ✅ | ✅ | 2026-12-13 |
| 2. Features | Nov 24 – 27 | ✅ | ✅ | 2026-12-13 |
| 3. Prep | Nov 27 – 30 | ✅ | ✅ | 2026-12-14 |
| 4. Mining | Dec 1 – 7 | ✅ | ✅ | 2026-12-16 |
| 5. Cross-check | Dec 8 – 10 | ✅ | ✅ | 2026-12-17 |
| 6. Report and video | Dec 10 – deadline | 🔄 | 🔄 | |
