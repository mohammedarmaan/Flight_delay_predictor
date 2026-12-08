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
- **Status:** PROPOSED
- **Proposal:** Each member reruns the download scripts and regenerates every intermediate file from committed code. Use a shared Drive folder only for any stage that takes more than about 30 minutes to run.
- **Why:** This proves the pipeline is reproducible and prevents the two copies of the data from drifting apart.
- **Approved by:** [ ] Achintya [ ] Armaan

### D-011: Timestamp handling
- **Status:** PROPOSED
- **Proposal:**
  - All timestamps are stored in UTC.
  - BTS local times are converted using each airport's IANA timezone.
  - LCD local *standard* times are converted using a fixed UTC offset (LCD ignores DST).
  - `2400` is treated as 00:00 on the next day.
  - Arrivals earlier than departures roll to the next day.
- **Approved by:** [ ] Achintya [ ] Armaan

### D-012: Previous-leg feature
- **Status:** PROPOSED
- **Proposal:** Link legs by `Tail_Number` and scheduled time. `prev_leg_late` uses the previous leg's actual arrival only if that arrival happened at or before `cutoff_ts`. Otherwise the feature is "unknown", plus how delayed that leg's departure was if its departure happened before the cutoff.
- **Approved by:** [ ] Achintya [ ] Armaan

### D-013: Repo layout
- **Status:** PROPOSED
- **Proposal:**
  - Move the download scripts into `scripts/`.
  - Move the stray `On_Time_Reporting_Carrier_On_Time_Performance…` folder into `data/raw/` (or delete it).
  - Fold `helper.py` into `src/utils/`.
- **Approved by:** [ ] Achintya [ ] Armaan
