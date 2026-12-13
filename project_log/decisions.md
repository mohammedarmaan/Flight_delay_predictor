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
- **Verified (2026-12-08, Achintya):** LCDv2 `DATE` is local standard time with a fixed offset and no DST, as assumed. The v2 doc page is a 404, so this was checked against our own files:
  - FM-12 (SYNOP) reports at ATL, ORD, DEN, PHX and SEA fall on the 3-hourly UTC synoptic hours after the standard offset, in both January and July.
  - The daily temperature cycle on the file's clock peaks at 12:00–15:00 and bottoms at 03:00–07:00 (local time, not UTC), and does not jump an hour at the DST changes.
  - Known artifact: on each DST-change day, 02:xx is missing (spring) and 01:xx appears twice (fall) at every airport, including PHX. This is NOAA processing, not a clock shift. Step 1 handles it as one missing hour and one duplicate timestamp.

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

### D-014: Schemas v1 (`src/schemas.py`)
- **Status:** APPROVED (2026-12-10)
- **Proposal:** Adopt the draft in `src/schemas.py` as the handoff contract. Key choices:
  - Column names are snake_case. Every `*_utc` column and `cutoff_ts` is `datetime64[ns, UTC]`. `flight_date` stays BTS's local calendar date (tz-naive), because it is used only for the D-005 split.
  - Flight primary key: (`flight_date`, `carrier`, `flight_number`, `origin`, `sched_dep_utc`).
  - Five schemas: `flights_all` (all airports, with cancelled and diverted, per D-012), `flights_clean`, `weather_hourly`, `features`, `transactions`.
  - Every column has a role: key, target, feature, never_feature, mining_only, or meta. `validate()` rejects any never-feature or mining-only column in `features`.
  - `weather_hourly` is keyed on (`airport`, `hour_end_utc`) and keeps `obs_time_utc` (≤ `hour_end_utc`), so leakage tests can check which observation was used.
  - Weather values stay in LCDv2's metric units, and the names carry the unit: `temp_c`, `dew_point_c`, `wind_speed_ms`, `wind_gust_ms`, `visibility_km`, `altimeter_hpa`, `precip_mm` (and `*_precip_3h_mm` in `features`). Checked against the data on 2026-12-08. The first draft wrongly assumed °F/mph/mi/inHg/in.
  - `validate()` checks the exact column set and order, dtypes, non-null columns, a unique primary key, and sort order, and reports every problem at once.
  - The `features` column list is a draft. The final list is still a Step 2 decision, and trace-precipitation encoding and the cause tie rule are Step 1 and Step 3 decisions.
- **Review (2026-12-10, Armaan).** Checked against the raw BTS data (18,809,412 rows) on Armaan's machine. To resolve before approval:
  1. **Primary key isn't unique in `flights_all`.** One pair of rows collides: F9 3237, JFK, 2026-01-04, CRS 0659, both cancelled, no tail number, one to CVG and one to LAS. `validate(FLIGHTS_ALL)` will reject the file. Kept flights (not cancelled or diverted) have 0 duplicates, so `flights_clean`, `features` and `transactions` are fine. Options: (a) add `dest` to the `flights_all` key, or (b) drop exact-key duplicates among cancelled rows in Step 1 and log the count. Armaan prefers (b): one row, and cancelled rows matter only as previous legs, which this one can't be (no tail number).
  2. **`validate()` sort check can pass unsorted data.** It compares `df.index` with the sorted index, so a frame whose index has duplicate labels (e.g. after `pd.concat` without `ignore_index=True`) passes while unsorted. Reproduced on a 2-row `weather_hourly` frame with index `[0, 0]`. Fix: compare the sort-column values (e.g. check that `df[sort_by]` equals `df.sort_values(sort_by, kind="mergesort")[sort_by]` after `reset_index(drop=True)`), and add a test.
  3. **`dest_*` weather is structurally missing for 44.3% of kept top-30 flights**, because `weather_hourly` covers only top-30 airports and those flights go to other airports. `dest_wx_missing` then mixes "airport not covered" with "station gap". Suggest making that explicit in the column description now and settling it in the Step 2 feature decision (e.g. a separate `dest_wx_covered` flag).
  4. Nit: `sched_arr_utc` and `cutoff_ts` have role `key` but aren't part of the key. `meta` fits the role definitions better. No behaviour changes either way.
  - Not schema issues, but found in the same check and handled in Step 1 (`src/flights/`): 1 kept flight has null `ArrDel15` (YX 5859 JFK→MVY, 2025-09-06; departed, no arrival time). It must be dropped because `arr_del15` is non-null in `flights_clean`. Also 5 null `CRSElapsedTime` (nullable, OK), 47,217 null or empty `Tail_Number` (→ `no_prev_leg`), 2 `CRSDepTime` = 2400 (D-011), and 365 distinct airports need a timezone.
- **Approved by:** [x] Achintya [x] Armaan (2026-12-10, after checking the PR #1 fixes)
- **Response to Armaan's review (2026-12-10, Achintya), fixed in PR #1:**
  1. Key collision in `flights_all`: agree with option (b). The key stays the same. Step 1 drops exact-key duplicates (keeping the first after sorting by key then `dest`) and logs the count; this is noted in `FLIGHTS_ALL.notes`. Confirmed on my machine: the only collision is F9 3237 JFK 2026-01-04 0659 (CVG and LAS, both cancelled, no tail).
  2. Sort-check bug: reproduced. `validate()` now compares the sort-column values with the index reset, so repeated or shuffled index labels no longer matter. Added `test_rejects_unsorted_rows_with_repeated_index_labels` and `test_sorted_rows_with_shuffled_index_labels_pass`.
  3. `dest_wx_missing`: the description now says it also covers destinations outside the top 30 (~44%). Splitting that into a separate coverage flag stays a Step 2 decision.
  4. Roles: `sched_arr_utc` and `cutoff_ts` are now `meta`. Added `test_key_role_only_on_primary_key_columns`.
  - `pytest`: 72 passed.

### D-016: Flights cleaning rules (`src/flights/clean.py` → `flights_all`, `flights_clean`)
- **Status:** APPROVED (2026-12-12, revision 1)
- **Evidence (2026-12-11, Armaan):** profiled all 18,809,412 raw BTS rows on Armaan's machine.
- **Revision 1 (2026-12-11), after Achintya's review:**
  - Rule 3: fixed the date-line bug Achintya found (974 GUM→HNL arrivals a day late). Achintya's suggested fix ("closest of D−1, D, D+1 to departure + `CRSElapsedTime`") was tested on all rows. It also moves 138 other flights, 78 of them to arrive before they depart, because of bad `CRSElapsedTime` values, so a narrower version is used. Also fixed two bugs found while testing: rolling by 24h of UTC instead of one local calendar day (wrong by 1h on clock-change nights), and the fall-back hour, which occurs twice.
  - Rule 1: `src/utils/airports.py` also gives every airport's timezone, so flights and weather use one source.
  - Rule 2: added a test that previous-leg linking works across PBI/DJT.
- **Proposal:**
  1. **Fixed top-30 list and one timezone source.** A new shared module, `src/utils/airports.py`, holds `TOP30` (the 30 origins, written out, not recomputed on each run) and `airport_tz(code)` (IANA timezone for any airport, from `airportsdata`, with the PBI/DJT handling of rule 2). Both `src/flights/` and `src/weather/` take timezones from it. They are the 30 busiest origins over Jan 2024 – Aug 2026, and the same 30 as over the training period alone, so choosing them uses no test-period information. They are also exactly the 30 weather stations. #30 is DAL (190,989 flights), well clear of #31, STL (171,402).
  2. **Airport code DJT → PBI.** West Palm Beach changed its code from PBI to DJT in August 2026 (4,142 rows, all 2026-08-01 to 08-31; no PBI rows that month). All DJT values in `origin`/`dest` are mapped back to PBI. Otherwise:
     - `dest = DJT` appears only in the test set (a category never seen in training), and
     - previous-leg linking (D-012) breaks for aircraft that arrive as PBI and leave as DJT.
     PBI's timezone is America/New_York. The other 364 airports get their IANA timezone from `airportsdata`. Any airport without one fails the run.
     - **Test:** a synthetic aircraft that arrives at PBI on 2026-07-31 and departs as DJT on 2026-08-01 must link as previous leg (D-012).
  3. **Scheduled times (D-011, made precise).** All "add a day" steps change the **local calendar date** and then convert to UTC. Adding 24h of UTC time is wrong by 1h when the clocks change overnight. On 2025-11-02 that put two SEA departures' arrivals before their departures.
     - `sched_dep_utc` = `FlightDate` + `CRSDepTime` in the origin's zone (`2400` → 00:00 on the next day).
     - `sched_arr_utc`: start from `FlightDate` + `CRSArrTime` in the destination's zone. If that is not after `sched_dep_utc`, move to the next local day. This moves 613,048 arrivals, comparing UTC times (628,590 is the number of rows whose local arrival clock time is earlier than the departure clock time, which is not the same thing). `clean.py` logs the actual count.
     - **Date line:** then, if the previous local day is still after `sched_dep_utc` and is closer to `sched_dep_utc` + `CRSElapsedTime`, use it instead. This changes exactly the 974 GUM→HNL flights, which land at HNL on the local day before they left Guam. The rule only moves an arrival one day *earlier*, and only when a valid `CRSElapsedTime` agrees, so bad durations can't push arrivals later. Achintya's three-candidate version would have moved 138 other flights on such values, 78 of them to before departure.
     - **Clock-change hours.** A local time in the fall-back hour occurs twice (10 departures, 61 arrivals). A departure takes the first occurrence (daylight time). An arrival takes whichever occurrence is closer to `sched_dep_utc` + `CRSElapsedTime`, or the first if there is no valid duration. A local time in the spring-forward gap doesn't exist, so it moves forward to the first valid time. Both counts are logged.
     - Checks: `sched_arr_utc > sched_dep_utc` for every row (a failure stops the run), and `cutoff_ts` = `sched_dep_utc` − 2h.
     - `crs_elapsed_min` = BTS `CRSElapsedTime`, but set to NaN when it is ≤ 0 or > 900 min (22 rows; values of −160 to 1,510 min; almost all cancelled or diverted). The count is logged.
     - Rows where `sched_arr_utc − sched_dep_utc` differs from `CRSElapsedTime` by more than 60 min are counted and logged, not dropped. About 270 rows after the fixes above, down from 1,247 before.
  4. **Actual times (never-feature columns).** `dep_actual_utc` = `sched_dep_utc` + `DepDelay` minutes, and `arr_actual_utc` = `sched_arr_utc` + `ArrDelay` minutes. Null when the delay is null (cancelled, and diverted arrivals).
     - Why not roll clock times forward like the scheduled ones: 117,040 flights left on the local day after their scheduled date, 219 left before midnight of the previous day (early departures), and 1,718 were delayed by 24h or more. A clock time alone can't place those on the right day. The delay columns carry the day: `DepTime` matches `CRSDepTime` + `DepDelay` (mod 24h) in 99.999% of rows, and `ArrTime` matches `CRSArrTime` + `ArrDelay` in 99.998% (289 rows off; logged).
     - **Clarifies D-012:** D-012 forbids reading `DepDelay`/`ArrDelay` as previous-leg features. Here they are used only to place the actual timestamps on the right day. Previous-leg status and known delay are still computed from these timestamps, gated by `cutoff_ts`, exactly as D-012 says.
  5. **Rows dropped, each logged.**
     - `flights_all`: exact primary-key duplicates. Keep the first after sorting by key, then `dest` (1 row: F9 3237 JFK 2026-01-04, as agreed under D-014). Expected: 18,809,411 rows.
     - `flights_clean`: top-30 origins only. Then drop cancelled and diverted flights (D-004), then rows with null `ArrDel15` (1 row: YX 5859 JFK→MVY 2025-09-06, departed but no arrival recorded). Expected: 12,185,464 top-30 flights → 11,951,551 after cancelled/diverted → **11,951,550** rows.
  6. **Scheduled-traffic counts (for Step 2).** `origin_sched_deps_hour` and `origin_sched_arrs_hour` are counted from `flights_all`, including cancelled and diverted flights, by scheduled local hour at the origin. Schedules are known in advance, but whether a flight is cancelled often isn't known at the cutoff, so leaving cancelled flights out would leak.
- **Approved by:** [x] Achintya (2026-12-12, revision 1; checked that the date-line rule moves exactly the 974 GUM→HNL flights) [x] Armaan (2026-12-12, revision 1)

### D-017: A flight with no flight number
- **Status:** APPROVED (2026-12-13), option (a)
- **Found on the first full run of `src/flights/clean.py`** (it stopped at schema validation, so nothing was written). One raw row has a null `Flight_Number_Reporting_Airline`: F9, MIA→ATL, 2024-08-25, CRS 06:00, tail N343FR, not cancelled or diverted, arrived 5 min early (`ArrDel15` = 0). `flight_number` is part of the primary key and non-nullable (D-014), so the row can't be stored as is.
- **Options:**
  - **(a) Drop it from both files and log it (proposed).** One row out of 18.8M. The only knock-on effect: N343FR's next departure from ATL that day can't link to it, so it gets `no_prev_leg` (D-012) instead of `arrived_on_time`.
  - (b) Keep it in `flights_all` with a placeholder flight number (e.g. 0) so the previous-leg chain stays intact, and drop it from `flights_clean`. This adds a fake key value to a handoff file for one row.
- **Expected counts under (a):** `flights_all` 18,809,410 rows (D-016 said 18,809,411), and `flights_clean` 11,951,549 (D-016 said 11,951,550).
- **First-run counts, for the record.** D-016's estimates came from quick profiling. The run logs the exact numbers:
  - fall-back hour: 10 departures and **20** arrivals (D-016 said 61; that counted arrival clock times before the next-day roll, not the final arrival times);
  - spring-forward gap: 0 departures, 8 arrivals;
  - scheduled duration off from `CRSElapsedTime` by > 60 min: 266 (D-016: about 270);
  - `DepTime` inconsistent with `CRSDepTime` + `DepDelay`: 100; `ArrTime`: 289;
  - everything else matches D-016 exactly: 4,142 DJT→PBI, 613,048 next-day arrivals, 974 date-line arrivals, 22 invalid `CRSElapsedTime`, 1 key duplicate.
- **Approved by:** [x] Achintya (2026-12-13, option (a)) [x] Armaan (2026-12-13, option (a))
