# Decision log

A decision is APPROVED only when both boxes are ticked. Claude Code writes new entries as PROPOSED and waits.

## Already approved (in the submitted proposal)

| ID | Decision |
|---|---|
| D-001 | Topic: flight delay prediction plus delay-pattern mining |
| D-002 | Data: BTS on-time performance (Jan 2024 – Aug 2026, top-30 origins) and NOAA LCDv2 weather |
| D-003 | Target `ArrDel15`; prediction cutoff = scheduled departure − 2h, anchored to scheduled time |
| D-004 | Exclude cancelled and diverted flights; no post-departure features |
| D-005 | Time split: train 2024–2025, validation Jan–Apr 2026, test May–Aug 2026 |
| D-006 | Metrics F1 / PR-AUC / ROC-AUC; threshold set on validation; two baselines |
| D-007 | FP-Growth on delayed flights; consequent = delay cause or severity; lift and parent-rule pruning |

## Open decisions

### D-008: Work split
- **Status:** APPROVED (2026-11-17)
- **Proposal:** Achintya owns weather and rule mining. Armaan owns flights and prediction. Step 5 is a cross-check: Achintya runs per-group analysis and SHAP on Armaan's final model, and Armaan reviews Achintya's rules and pruning.
- **Approved by:** [x] Achintya [x] Armaan

### D-009: Decision and test logs live in git
- **Status:** APPROVED (2026-11-17)
- **Proposal:** `project_log/` is committed. Raw run logs in `logs/` stay local.
- **Approved by:** [x] Achintya [x] Armaan

### D-010: How data is shared
- **Status:** APPROVED (2026-12-07)
- **Proposal:** Each member reruns the download scripts and regenerates every intermediate file from committed code. Use a shared Drive folder only for any stage that takes more than about 30 minutes to run.
- **Why:** This proves the pipeline is reproducible and prevents the two copies of the data from drifting apart.
- **Approved by:** [x] Achintya [x] Armaan

### D-011: Timestamp handling
- **Status:** APPROVED (2026-12-07)
- **Proposal:**
  - All timestamps are stored in UTC.
  - BTS local times are converted using each airport's IANA timezone.
  - LCD local *standard* times are converted using a fixed UTC offset (LCD ignores DST).
  - `2400` is treated as 00:00 on the next day.
  - Arrivals earlier than departures roll to the next day.
- **Approved by:** [x] Achintya [x] Armaan

### D-012: Previous-leg feature
- **Status:** APPROVED (2026-12-07)
- **Proposal:**
  - **Search space.** Look up the previous leg in the unfiltered flights table (all origins, including cancelled and diverted), not the top-30 subset. A top-30 departure's inbound leg usually comes from a smaller airport. Timezone mapping must therefore cover every airport.
  - **Linking.** The previous leg is the flight with the same `Tail_Number` and the latest `sched_dep_utc` before this flight's, subject to:
    - previous `Dest` == this `Origin`,
    - previous `sched_arr_utc` ≥ this `sched_dep_utc` − 12h,
    - `Tail_Number` not null or empty.
    If any check fails: `no_prev_leg`.
  - **`prev_leg_status`**, evaluated at this flight's `cutoff_ts`. Actual times count only if ≤ `cutoff_ts`:
    | Status | Condition |
    |---|---|
    | `arrived_on_time` | actual arrival ≤ cutoff, arrival delay < 15 min |
    | `arrived_late` | actual arrival ≤ cutoff, arrival delay ≥ 15 min |
    | `in_air_dep_late` | actual departure ≤ cutoff, departure delay ≥ 15 min, no arrival by cutoff |
    | `in_air_dep_on_time` | actual departure ≤ cutoff, departure delay < 15 min, no arrival by cutoff |
    | `not_departed` | no actual departure ≤ cutoff (includes legs later cancelled; only "had not left" is used) |
    | `no_prev_leg` | no linked leg |
  - **Numeric features:**
    - `prev_leg_known_delay_min`: the arrival delay if arrived; else the departure delay if departed; else `max(0, cutoff_ts − prev_sched_dep_utc)` in minutes (a lower bound known at the cutoff). Null for `no_prev_leg`.
    - `sched_turnaround_min` = this `sched_dep_utc` − previous `sched_arr_utc`.
  - **Computation.** Delays are computed from UTC timestamps gated by `cutoff_ts`, never read from `ArrDelay`/`DepDelay`/`ArrDel15`/`DepDel15`.
  - **Leakage test.** Moving a previous leg's actual times to just after `cutoff_ts` must change its status and its known delay.
  - **Baseline.** "Previous leg late" = `arrived_late` or `in_air_dep_late`.
- **Approved by:** [x] Achintya [x] Armaan

### D-013: Repo layout
- **Status:** APPROVED (2026-12-07)
- **Proposal:**
  - Move the download scripts into `scripts/`.
  - Move the stray `On_Time_Reporting_Carrier_On_Time_Performance…` folder into `data/raw/` (or delete it).
  - Fold `helper.py` into `src/utils/`.
- **Approved by:** [x] Achintya [x] Armaan
