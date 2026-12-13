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

### D-015: Weather cleaning rules (`src/weather/clean.py` → `weather_hourly`)
- **Status:** APPROVED (2026-12-12, revision 4; wind group in rules 3 and 5, rule 6 as revised in revision 3, the rest as approved in revision 2)
- **Evidence (2026-12-10, Achintya):** profiled all 1,100,569 raw LCDv2 rows. The 30 stations are the correct airports (checked against `NAME`).
- **Revision 1 (2026-12-11), after Armaan's review:**
  - Precipitation is never forward-filled. It comes only from each station's routine-minute report (rules 3 and 4).
  - Added SG and UP to the precipitation codes (rule 4).
  - Extended the hourly rows to 2026-09-01 08:00 UTC so late-evening West Coast flights have weather at their cutoff (rule 3).
  - Capped the raw weather window and replaced the K target (rule 7).
- **Revision 2 (2026-12-11):** the two copies differed by 4,055 rows, all in 2025 (Achintya's Nov 6 download: 391,378; Armaan's Dec 10 download: 395,433). 2024 and 2026-to-cap match exactly. NOAA added 2025 reports between the two downloads. Rule 7 now freezes Armaan's newer copy, adds a checksum manifest, and sets K = 1,047,026.
- **Proposal:**
  1. **Which reports.** Use METAR reports only: `FM-15` (routine) and `FM-16` (special). Drop `FM-12` (SYNOP, repeats METAR values at a coarser precision), `SOD`/`SOM` (daily and monthly summaries) and `SHEF`/`FM94_1`/`MESOW` (732 rows). From April 2026, NOAA also labels specials as `FM-15` (3,421 `FM-15` reports off the routine minute, vs about 150 airport-hours with extra `FM-15`s per year before).
  2. **Time.** Per D-011: `DATE` is LST, so UTC = `DATE` − the station's fixed standard offset (the IANA zone's January offset, e.g. PHX −7). **Duplicate timestamps:** about 60 per year, all near DST changes (01:51/01:53 on fall-back day, 20:53 the evening before spring-forward). The two rows always differ, so keep the last one in file order and log the count.
  3. **Resampling (one row per airport-hour).** Rows run from 2024-01-01 00:00 UTC to **2026-09-01 08:00 UTC** for each airport. The latest cutoff in the data is about 05:00 UTC on Sep 1 (a 23:59 PDT departure), so this covers every flight. Flights whose cutoff falls before the first 2024 report are `wx_missing` (no Dec 2023 data per D-002).
     - **Every variable except precipitation** takes its latest non-null value from a report with `hour_end_utc − 3h < obs_time ≤ hour_end_utc`. Reports after `hour_end_utc` are never used.
     - `obs_time_utc` = time of the latest report used.
     - `wx_filled` = the latest report is more than 1h old (a forward fill of up to 3h).
     - `wx_missing` = no report in the 3h window. All values are then NaN and the weather flags are null.
     - Expect roughly 2,000 filled and 4,300 missing airport-hours. `clean.py` logs the exact counts, and they must match on both machines.
  4. **Precipitation (`precip_mm`). Never forward-filled.**
     - Taken only from the station's **routine-minute** report in `(hour_end_utc − 1h, hour_end_utc]`. The routine minute is the most common `FM-15` minute in 2024–25 (:51–:56 by station; at least 99.6% of each station's routine reports fall on it). Specials, including the 2026 ones labelled `FM-15` (1,358 of which carry a precipitation value), hold partial accumulations and are not used.
     - An hour without its own routine report gets NaN precipitation, even when other values were forward-filled. So Step 2's 3h totals never count the same rain twice.
     - **Trace `T` → 0.1 mm** (below the 0.25 mm minimum measurable amount). 61,030 rows.
     - **Blank → 0.0** when the same report shows no RA/SN/DZ/PL/GS/GR/SG/UP, and **NaN** otherwise. Reason: blank precipitation went from 3.6k routine reports in 2024 to 84k in 2025 and 148k in 2026, almost all with no precipitation reported. Leaving blank as NaN would make 2026 (validation and test) look systematically different from training.
  5. **Value cleaning.**
     - Strip the `s` (suspect) suffix and keep the value. Counts are logged per column (1,373 visibility, 65 wind).
     - Strip the `V` (variable) suffix from visibility (920 rows).
     - Visibility > 16.1 km → NaN: 6 rows, values 51–177 km, above the 16.09 km reporting cap.
     - Wind direction `VRB` → NaN (26,419). Wind direction is also NaN when wind speed is 0 (calm).
     - Wind speed `*` → NaN (3).
     - Gust stays NaN when no gust is reported. Whether to fill it is a Step 2 feature question.
  6. **Present weather → flags.** Split `HourlyPresentWeatherType` on `|` and take the union of tokens from all parts, dropping `:NN` suffixes.
     - `wx_rain` = RA, DZ or SH
     - `wx_snow` = SN, SG, PL or GS
     - `wx_thunder` = TS, including VCTS (thunder in the vicinity stops ramp work)
     - `wx_fog` = FG, BR or HZ
     - `wx_freezing` = FZ
     - `wx_intensity` = the highest of `-` (1), no prefix (2) and `+` (3) over precipitation tokens, or 0 if there are none.
     - A blank present-weather field means no weather (flags False), not missing.
  7. **Raw window, frozen copy and the K target.** NOAA publishes whole-year files and keeps revising them: 2025 gained 4,055 in-window rows between Nov 6 and Dec 10, and the 2026 file keeps growing past the cap. Re-downloading is therefore not reproducible, and `data/weather/` is frozen as follows.
     - **Frozen copy:** Armaan's Dec 10 download (90 files). Armaan shares it on the team Drive, and Achintya replaces their local `data/weather/` with it once. This one replacement is the shared-copy exception under D-010; after it, rule 7 of CLAUDE.md (never modify `data/weather/`) applies as usual.
     - **Manifest:** `scripts/weather_manifest.csv` (committed) lists each file's name, SHA-256, total rows and in-window rows. It is generated once from the frozen copy. `src/utils/raw_summary.py` checks the local files against it and reports any mismatch.
     - **Window cap:** `scripts/download_weather.py` keeps only rows with LST `DATE` < **2026-09-01T06:00** (at least 11:00 UTC at every top-30 station, covering the last hourly row and its 3h lookback). `src/weather/clean.py` applies the same cap. The download script remains for documentation and recovery, but the manifest is the source of truth.
     - **New K target: 1,047,026** in-window rows (2024 = 393,165, 2025 = 395,433, 2026 = 258,428), replacing 1,100,569 in `test_log.md`.
- **Not in this decision:** the scheduled-traffic count source (Armaan's Step 1, `src/flights/`).
- **Approved by:** [x] Achintya (2026-12-11, revision 2) [x] Armaan (2026-12-11, revision 2; K = 1,047,026 confirmed on the frozen copy)
- **Revision 3 (PROPOSED 2026-12-11, Achintya): rule 6 only.** Found while writing the parser (frozen copy, in-window METAR reports).
  - **Evidence.** `HourlyPresentWeatherType` always has three `|` parts: automated METAR codes, then two manual-code parts. Only the first part carries intensity: 57,124 of its 99,767 non-empty values have a `-` or `+`, against 11 of 134,385 in part 2 and 0 of 78,186 in part 3. Parts 2 and 3 write light rain as plain `RA` (for example `-RA:02 |RA |RA`). Taking the highest intensity over all parts, as rule 6 says, would therefore score almost every light-precipitation report as moderate (2).
  - **6a. Intensity from part 1 only.** `wx_intensity` = the highest of `-` (1), no prefix (2) and `+` (3) over precipitation tokens (RA/SN/DZ/PL/GS/GR/SG/UP, as in rule 4) in the first part. If the first part has no precipitation token but part 2 or 3 does (22,854 reports), `wx_intensity` = 2: METAR's default when no mark is given. If no part has one, 0.
  - **6b. Token clean-up.**
    - Ignore `s` (suspect marker), bare numbers (`27`, `12`, ...: manual codes with no METAR meaning) and `*`.
    - Read `HAIL` as `GR`, so it counts as precipitation (rule 4) and for intensity.
    - An intensity mark inside a token applies to the code after it (`TS+HAIL` is heavy hail). A mark on a code with no precipitation (`-FZ DZ`) applies to the precipitation token that follows it in the same part.
  - **6c. "Vicinity" (`VC`) codes count only for thunder.** `VCTS` sets `wx_thunder` as before (thunder nearby stops ramp work). `VCSH` (1,521 tokens) and `VCFG` (78) describe weather near, not at, the airport, so they no longer set `wx_rain` or `wx_fog`. Under the current wording they would.
  - Flags are otherwise unchanged: the union over all three parts.
- **Revision 3 approved by:** [x] Achintya (2026-12-11) [x] Armaan (2026-12-11; counts checked on the frozen copy: 6a and 6c confirmed, 22,936 vs 22,854 part-2/3-only reports is a token-matching detail)
- **Revision 4 (PROPOSED 2026-12-12, Achintya): wind group, rules 3 and 5.** Found on the first full run of `clean.py`.
  - **Conflict.** Rule 3 fills *every* variable with its latest non-null value in the 3h lookback. Rule 5 says gust "stays NaN when no gust is reported", and wind direction is NaN for calm or `VRB`. In those cases NaN means "no gust" or "no single direction", not "missing". Rule 3 then replaces it with an older value.
  - **Size (frozen copy, 699,833 hours with weather).** In **79,539** hours (11%) the latest wind report has no gust, but rule 3 copies a gust from an earlier report. In **73,523** hours the latest report is calm or variable, but rule 3 copies an older direction. These are reported gusts and directions that the current observation contradicts.
  - **Proposal.** Treat wind as one group. `wind_speed_ms`, `wind_gust_ms` and `wind_dir_deg` all come from the latest report with a non-null wind speed in the 3h lookback, including its NaNs. Every other variable keeps rule 3 unchanged. Wind speed itself is unchanged, since it is already the latest non-null value.
  - Leakage is unaffected: the group still uses only reports with `obs_time_utc ≤ hour_end_utc`.
- **Revision 4 approved by:** [x] Achintya (2026-12-12) [x] Armaan (2026-12-12; counts checked on the frozen copy: 79,519 gust and 73,517 direction hours, matching up to hour-grid detail)
