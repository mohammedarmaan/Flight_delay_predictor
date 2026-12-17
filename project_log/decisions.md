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

### D-018: Close Step 1 with the BTS spot-check deferred
- **Status:** APPROVED (2026-12-13, revision 1)
- **Revision 1 (2026-12-13), after Armaan's review:** lists the 5 flights; point 3 adds a cross-machine content-hash check after any fix.
- **Situation:** everything in Step 1 is merged to `main` (PRs #3 to #6) and 158 tests pass. The one done-criterion left is Armaan's 5-flight spot-check against transtats.bts.gov (`plan.md`, Step 1). The site refused connections on 2026-12-13 from both our networks, and it's not known when it will be back.
- **What the spot-check guards against:** a systematic error in turning BTS local times into UTC (wrong day, wrong zone, a clock-change slip) that both our machines would reproduce identically. Our existing checks can't catch that: the two runs match exactly (same counts and content hashes), every `cutoff_ts` is `sched_dep_utc` − 2h, every scheduled arrival is after its departure, and the time rules have unit tests (D-016).
- **Proposal:**
  1. Close Step 1 now. The spot-check becomes a carried-over item, listed in the timeline's "Current step" block until it's done. Armaan still owns it, on `s1-bts-spotcheck`.
     - **The 5 flights** (local dates; compare scheduled and actual departure at the origin and arrival at the destination):
       1. DL 827 ATL→DTW, 2024-01-15
       2. AA 1166 DFW→LGA, 2025-07-04
       3. B6 2724 LAX→JFK, 2025-03-20 (arrives after midnight, on 03-21)
       4. UA 2137 ORD→SLC, 2024-12-20
       5. WN 1364 DEN→DAL, 2026-08-10
  2. **Deadline:** the spot-check must be merged before Step 3 (Prep) starts, so no model is trained on unchecked data.
  3. **If a flight doesn't match:** it's treated as a Step 1 bug. Fix `src/flights/clean.py` (a new decision if a rule changes), rerun it, and rebuild every Step 2 output that reads `flights_all` or `flights_clean`. Both of us then rerun `clean.py` and compare the `flights_all` and `flights_clean` content hashes again before the fix is merged. All scripts are deterministic, so this is a rerun, not lost work.
  4. When closing Step 1, also fix the exit gate's weather count: 1,047,026 (D-015), not 1,100,569.
- **Alternative:** keep Step 1 open and wait for the site. Step 2 can't start until then.
- **Approved by:** [x] Achintya (2026-12-13, revision 1) [x] Armaan (2026-12-13, revision 1)

### D-019: Weather and holiday features (`src/weather/features.py`)
- **Status:** APPROVED (2026-12-13)
- **Evidence (2026-12-13, Achintya):** profiled `weather_hourly` (701,550 rows) and `flights_clean` (11,951,549 rows, rebuilt from `main`, content hash `8108b4bc…` as before).
  - 55.66% of flights go to a top-30 destination (delay rate 23.97%); 44.34% don't (22.81%).
  - Under 1% of hours are missing for any weather value, except gust (84% NaN: no gust reported) and wind direction (13.5% NaN: calm or variable).
  - Each hourly row comes from a report taken 7–9 min before the hour (median 7).
  - 28 flights on 2024-01-01 have a cutoff before their origin's first weather report (the raw files start at local midnight), so their origin weather is missing.
- **Proposal:**
  1. **Join rule (origin).** For each flight, use the `weather_hourly` row of its origin with the latest `hour_end_utc` ≤ `cutoff_ts`, i.e. `hour_end_utc` = `cutoff_ts` floored to the hour. Every value in that row comes from reports at or before `hour_end_utc` (D-015), so nothing after the cutoff is used. Columns: the 16 hourly weather values in the schema plus `origin_wx_missing` (that row's `wx_missing`).
     - Known limitation: when the cutoff minute is past the report minute (about 17% of flights have a cutoff at :50 or later), a report from just before the cutoff exists but isn't used, because the row for that hour ends after the cutoff. The weather used is then up to about 1h old. Accepted to keep one hourly table.
  2. **3-hour totals.** `precip_3h_mm` = sum of `precip_mm` over the three rows ending at that hour (`hour_end_utc` = h, h − 1h, h − 2h). `snow_hours_3h` = number of those three hours with `wx_snow`. Each is NaN if any of the three hours is missing, so a gap never reads as "no rain".
  3. **Destination weather: use it, at the cutoff.** Same columns and rules for the destination, taken at `cutoff_ts`, not at the scheduled arrival (weather at arrival time would be a forecast we don't have, and using observed weather then would leak).
  4. **Split coverage from gaps (schema change).** Add `dest_wx_covered` (boolean: destination is a top-30 airport). `dest_wx_missing` then means only "covered, but no usable weather". For uncovered destinations all `dest_*` weather values are NaN and `dest_wx_missing` is false. This settles the note D-014 left in the schema.
  5. **Wind direction (schema change).** Replace `{origin,dest}_wind_dir_deg` in `features` with `_wind_dir_sin` and `_wind_dir_cos`, so 359° and 1° are close. NaN when calm or variable. `weather_hourly` keeps degrees.
  6. **Holidays.**
     - `days_to_holiday` = signed days from the flight's local `flight_date` to the nearest US federal holiday (`holidays==0.83`, `holidays.US`, years 2023–2027), positive = holiday ahead. Actual holiday dates only; "(observed)" days are left out, so each holiday counts once. A tie goes to the holiday ahead.
     - `holiday_window` = `flight_date` in the Thanksgiving window (Tuesday before to Monday after) or the year-end window (Dec 20 to Jan 3).
     - Note: the test months (May – Aug 2026) contain no holiday-window days; validation has Jan 1–3 2026.
  7. **Interface, no new handoff file.** `src/weather/features.py` exposes `weather_features(flights, weather_hourly)` and `holiday_features(flight_date)`, each returning columns aligned to the input rows. `src/build_features.py` calls them and validates the result against `FEATURES`. *Clarified 2026-12-13 after Armaan's approval note (no rule change):* `weather_features` reads only the columns `origin`, `dest` and `cutoff_ts` of `flights`; `holiday_features` takes the `flight_date` column. Both return a frame with the same index and row order as their input.
  8. **Tests (rule 5).** For every weather feature: (a) changing or adding `weather_hourly` rows with `hour_end_utc` > `cutoff_ts` leaves the features unchanged; (b) a brute-force check on sample flights that recomputes each feature from rows ≤ `cutoff_ts` only. Holiday features use only the calendar; they get exact-value tests (ties, window edges, year boundary).
- **Alternatives:**
  - (1) Join on raw reports instead of hourly rows: fresher weather for ~17% of flights, but a second weather table and a new decision on D-015.
  - (3) Leave destination weather out: simpler, but loses weather at the 55.66% of destinations we cover.
  - (5) Keep degrees: fine for LightGBM, misleading for logistic regression.
- **Approved by:** [x] Achintya (2026-12-13) [x] Armaan (2026-12-13; notes: item 7 should name the input columns and keep row order; gust NaN means "no gust", to be handled in Step 3)

### D-020: Flight features (`src/flights/features.py`)
- **Status:** APPROVED (2026-12-13; proposed by Armaan as D-019, renumbered because Achintya's weather and holiday features took D-019)
- **Scope:** Armaan's half of the Step 2 decisions: the flight columns of the feature list, the `prev_leg_status` categories, congestion counts, and historical delay rates. Destination weather and the weather/holiday columns are Achintya's. Columns, types and roles are already in `FEATURES` (D-014); this decision only adds rules and changes no schema.
- **Evidence (profiled 2026-12-13 on `flights_all` / `flights_clean`):**
  - D-012 linking as written: 90.8% of `flights_clean` rows find a previous leg. `prev_leg_status` shares and the `ArrDel15` rate in each:

    | Status | Share | Delayed |
    |---|---|---|
    | `in_air_dep_on_time` | 54.3% | 15.9% |
    | `arrived_on_time` | 15.0% | 13.2% |
    | `in_air_dep_late` | 9.5% | 50.8% |
    | `no_prev_leg` | 9.2% | 27.4% |
    | `not_departed` | 7.2% | 66.2% |
    | `arrived_late` | 4.8% | 15.0% |

  - `no_prev_leg` reasons: 72% gap over 12h (first flight of the day), 28% previous `dest` ≠ this `origin` (tail swap or missing leg), under 1% first flight of a tail.
  - **Negative scheduled turnaround: 187,355 rows (1.6%)**, i.e. the previous leg's *scheduled* arrival is after this flight's scheduled departure. These are real links, not errors: all are the same carrier, and when both actuals exist the previous leg actually landed before this flight left in 97.8% of cases (padded schedules, e.g. DL 939 LAX→JFK then DL 752 JFK→LAX at −20 min). Only 777 are below −240 min.
  - Ties: 3,619 rows share a tail and `sched_dep_utc` with another row.
  - Previous leg cancelled: 33,479 (→ `not_departed`); diverted: 21,696 (no actual arrival, so → `in_air_*`).
  - `not_departed` split by whether the previous leg was already due at the cutoff: overdue 508,652 rows (76.8% delayed), not yet due 351,359 (50.8%).
  - Congestion: scheduled departures at the origin in the same hour, median 28 (max 108); scheduled arrivals, median 23 (max 114). Every airport in the data has a whole-hour UTC offset, so the UTC hour and the local hour are the same bucket.
- **Proposal:**
  1. **Flight feature columns:** `carrier`, `origin`, `dest` (categorical); `dep_hour_local`, `day_of_week`, `month`, `is_weekend` (from local `flight_date` and scheduled departure); `distance_mi`, `distance_group`, `crs_elapsed_min`; `origin_sched_deps_hour`, `origin_sched_arrs_hour`; `prev_leg_status`, `prev_leg_known_delay_min`, `sched_turnaround_min`. `carrier` and `origin` are key columns in the schema but are also used as features. Not features: `flight_number`, `tail_number`, `flight_date`, `sched_dep_utc`, `sched_arr_utc`, `cutoff_ts` (IDs or timestamps), and every never-feature column.
  2. **`prev_leg_status`: keep D-012's six categories unchanged.** Don't split `not_departed`: `prev_leg_known_delay_min` already separates the two cases (positive when overdue, 0 when not yet due), so a tree can learn the split.
  3. **Linking, two clarifications to D-012:**
     - Ties: if several legs of the same tail share the latest earlier `sched_dep_utc`, take the one whose `dest` = this `origin`, then the latest `sched_arr_utc`, then `carrier`, `flight_number`. Deterministic.
     - Negative `sched_turnaround_min` is kept as a valid value (no extra filter). The 12h window from D-012 is unchanged.
  4. **Congestion:** count flights in `flights_all` (all carriers in BTS, cancelled flights included, since the schedule is known in advance) whose scheduled departure (`origin_sched_deps_hour`), or scheduled arrival at that airport (`origin_sched_arrs_hour`), falls in the same clock hour as this flight's scheduled departure. The count includes the flight itself. It uses only scheduled times, never actuals or cancellation status. Limitation, noted in the report: BTS covers only reporting US carriers, so foreign, cargo and GA traffic isn't counted.
  5. **Historical route/carrier delay rates: not in v1.** `carrier`, `origin` and `dest` go in as categoricals, which LightGBM and the tree models handle directly. Rates computed on training rows and applied back to those same rows leak the target unless done out-of-fold. Revisit in Step 4 only if logistic regression needs it, as a new decision.
  6. **Leakage tests** (CLAUDE.md rule 5):
     - Previous leg: moving its actual arrival, or actual departure, to one minute after `cutoff_ts` changes its status and known delay. Moving it to exactly `cutoff_ts` keeps it.
     - Congestion: changing another flight's cancellation flag or actual times leaves both counts unchanged.
     - A test that no never-feature column appears in the output.
- **Approved by:** [x] Achintya (2026-12-13) [x] Armaan (2026-12-13)

### D-021: Replace the transtats spot-check with full-data time checks
- **Status:** APPROVED (2026-12-14)
- **Situation:** transtats.bts.gov has not responded since 2026-12-13 (still down on 2026-12-14 from Achintya's network, while bts.gov itself responds). D-018 blocks Step 3 until Armaan's 5-flight spot-check is merged, and the deadline is close.
- **What the spot-check guards against (D-018):** a systematic error in turning BTS local times into UTC (wrong day, wrong zone, a clock-change slip) that both machines would reproduce. Transtats shows the same BTS records we downloaded, so the spot-check tests our conversion, not BTS itself.
- **Evidence (2026-12-14, Achintya, `main` @ d51fc1a, scratch scripts, nothing written):**
  1. **Round trip, all of `flights_all` (18,809,410 rows).** Converting `sched_dep_utc` and `sched_arr_utc` back to local time in `origin_tz` and `dest_tz` gives the raw `FlightDate`, `CRSDepTime` and `CRSArrTime` exactly for 18,807,332 rows. The other 2,078 are expected: 2,070 depart from DJT, renamed PBI under D-016, so the origin differs from raw by design; 8 Spirit arrivals were scheduled 02:07–02:58 on 2024-03-10, a local time that does not exist (spring forward), and D-016 moves them to 03:00. This catches a wrong day, a wrong offset sign and an ignored clock change.
  2. **Block time against an independent BTS field, all of `flights_clean`.** `sched_arr_utc` − `sched_dep_utc` equals `CRSElapsedTime` for 11,951,186 of 11,951,544 rows (99.997%). Each end uses its own airport's timezone, so a wrong zone at any airport would break its cross-zone flights. Of the 358 differences, 157 are exactly ±60 min (120 of them on the night before a clock change, where BTS's block time ignores the change); the rest are small inconsistencies inside BTS's schedule fields (mostly 1–10 min).
  3. **The 5 D-018 flights** all match: local scheduled departure and arrival equal the raw `CRSDepTime`/`CRSArrTime`, the UTC block time equals `CRSElapsedTime`, and `arr_del15` equals the raw `ArrDel15` (DL 827 0600→0802, AA 1166 0606→1030, B6 2724 1635→0058 next day, UA 2137 0909→1154, WN 1364 0500→0755).
- **Proposal:**
  1. Checks 1–3 replace the transtats spot-check as the last Step 1 done-criterion. When this is approved, D-018's Step 3 gate is lifted.
  2. Armaan adds checks 1 and 2 to the `src/flights/clean.py` run log (counts of rows that match and don't), so any rerun reproduces them. This lands during Step 3 and does not block it.
  3. If transtats comes back before the report, Armaan may still check the 5 flights there. A mismatch is then handled under D-018 item 3.
- **Alternatives:**
  - Keep waiting: Step 3 stays blocked for an unknown time.
  - An independent flight-history source (airline status history or a flight-tracking archive) for the 5 flights: slower, and it checks 5 flights instead of all of them.
  - Drop the check with nothing in its place.
- **Approved by:** [x] Achintya (2026-12-14) [x] Armaan (2026-12-14; checks 1 and 2 reproduced on Armaan's data: 0 departure and 8 arrival round-trip mismatches with DJT mapped to PBI, 358 block-time differences, 157 at ±60 min)

### D-022: Transactions for rule mining (`src/mining/transactions.py`)
- **Status:** APPROVED (2026-12-14, revision 1)
- **Scope:** Achintya's Step 3 decisions from `plan.md`: dominant-cause tie-break, bin edges, mining period. Also when the time-varying items are measured, and how missing weather is handled (Armaan's D-019 note on gust). No schema change: `TRANSACTIONS` already has the flight key, `items`, `cause` and `severity`.
- **Evidence (2026-12-14, Achintya, `main`, scratch scripts, nothing written):**
  - Delayed flights (`arr_del15` = 1): 2,803,339 (train 2,054,055, validation 321,692, test 427,592).
  - Delay-cause minutes sum to `arr_delay_min` for every delayed flight except 90 (found by Armaan in his review, reproduced on Achintya's data): 3 have all five cause columns null, and 87 have all five at 0 with delays of 63–813 min. The 90 are 12 in train, 17 in validation and 61 in test, mostly Nov 2025 and Mar–Aug 2026. Dominant cause (excluding the 90): late aircraft 38.6%, carrier 31.6%, NAS 26.1%, weather 3.5%, security 0.2%. Ties for the most minutes: 19,463 (0.69%), mostly carrier + late aircraft (7,294), carrier + NAS (6,204), NAS + late aircraft (4,557). Counting the 87 all-zero flights as ties gives Armaan's 19,550.
  - Severity: 15–59 min 64.0%, 60–179 29.4%, 180+ 6.6%. Exactly 60 min: 17,757 flights; exactly 180: 2,166.
  - **Weather timing** (training-period delayed flights, origin weather; lift for `Cause=Weather`, base rate 3.5%):

    | Item | Support at cutoff | Lift at cutoff | Support at sched. departure | Lift at sched. departure |
    |---|---|---|---|---|
    | Thunder | 2.05% | 3.79 | 2.54% | 8.06 |
    | Rain | 7.59% | 1.79 | 7.96% | 2.73 |
    | Low visibility (< 4.8 km) | 4.32% | 2.14 | 4.13% | 2.72 |
    | High wind (≥ 10.3 m/s) | 2.47% | 1.13 | 2.56% | 1.46 |

    Destination weather at the scheduled arrival goes with NAS (air traffic control) delays: thunder lift 2.33, low visibility 1.91, snow 1.65 for `Cause=NAS`.
  - **Previous-leg timing** (Armaan's `flight_features`, unchanged, called a second time with `cutoff_ts` = `sched_dep_utc`): `PrevLeg=Late` has lift 1.49 for `Cause=LateAircraft` at the cutoff and 1.71 at departure. At departure it is close to the BTS definition of a late-aircraft delay. At the cutoff, `PrevLeg=NotDeparted` covers 20.2% of delayed flights (69.4% late aircraft); at departure it shrinks to 2.5%.
  - Bins (all delayed flights): DepHour Morning 26.0%, Afternoon 31.3%, Evening 37.8%, Night 4.9%; Dist Short 27.7%, Medium 56.8%, Long 15.6%; Season (training) Summer 32.2%, Spring 25.7%, Winter 22.5%, Fall 19.5%. 15 carriers.
- **Proposal:**
  1. **One transaction per delayed flight in `flights_clean`, all periods** (2,803,339), sorted per `TRANSACTIONS`. Mining filters by `flight_date` (item 7).
  2. **`cause`:** `Cause=<the delay-cause column with the most minutes>`: `Carrier`, `Weather`, `NAS`, `Security`, `LateAircraft`. Ties go to the first in BTS column order (carrier, weather, NAS, security, late aircraft). `Cause=Unknown` when all five columns are null or all are 0 (90 flights); these stay in the transactions, so the count still equals the number of delayed flights. Both counts (ties, unknown) are logged. With 12 training transactions, `Cause=Unknown` is far below any support threshold, so it cannot produce rules.
  3. **`severity`:** `Severity=15-60` for 15 ≤ `arr_delay_min` < 60, `Severity=60-180` for 60 ≤ … < 180, `Severity=180+` for ≥ 180. A value on an edge goes to the higher band.
  4. **Schedule and route items** (from `features.parquet`): `Carrier=<code>`, `Origin=<code>`; `Season=` Winter (Dec–Feb), Spring (Mar–May), Summer (Jun–Aug), Fall (Sep–Nov) from the local `flight_date`; `DepHour=` Morning 05–11, Afternoon 12–16, Evening 17–21, Night 22–04 from `dep_hour_local`; `Dist=` Short < 500 mi, Medium 500–1,499, Long ≥ 1,500.
  5. **Weather items, at the scheduled times.** Origin weather from the hour at or before the scheduled departure; destination weather from the hour at or before the scheduled arrival (top-30 destinations only). Both use `weather_features` from D-019 with the timestamp swapped, so the hour join and missing-data rules are the same. Mining describes what happened and its items are never model inputs, so the cutoff rule for features (CLAUDE.md rule 5) does not apply. These are weather reports, not post-departure flight fields; the only post-departure fields used are the delay-cause columns and `arr_delay_min`, for the consequents (as `plan.md` and the schema intend).
     - Origin: `Wx=Snow`, `Wx=Rain`, `Wx=Thunder` (the weather flags), `Wx=LowVis` (visibility < 4.8 km, i.e. 3 miles), `Wind=High` (sustained ≥ 10.3 m/s, i.e. 20 kt, or gust ≥ 15.4 m/s, i.e. 30 kt).
     - Destination: the same five as `DestWx=Snow`, `DestWx=Rain`, `DestWx=Thunder`, `DestWx=LowVis`, `DestWind=High`.
     - Fog and freezing get no item: fog overlaps low visibility, and freezing is under 0.2% of delayed flights.
     - Missing data: a missing gust means "no gust" (Armaan's D-019 note), so it never makes `Wind=High` by itself. A missing weather hour, or a destination without a station, adds no weather items. Counts of both are logged.
  6. **Previous-leg items, at the cutoff** (from `features.parquet`, D-012): `PrevLeg=Late` (`arrived_late` or `in_air_dep_late`, the same as Armaan's baseline) and `PrevLeg=NotDeparted`. At the cutoff they say what was known 2 hours ahead, instead of restating the late-aircraft label.
  7. **Mining period:** mine rules on the training period only (2024–2025, 2,054,055 transactions). Check stability on validation (Jan–Apr 2026) against Jan–Apr of 2024–2025, so a change in season is not read as a change in the rules. The test months (May–Aug 2026) are not used until Step 5.
  8. **Logs:** transaction count (must equal the number of delayed flights), item and consequent distributions by period, tie count, `Cause=Unknown` count (null vs all-zero), missing-weather counts, and a content hash.
  9. **Tests:** transaction count; every tie pattern; all-null and all-zero causes give `Cause=Unknown`; severity edges at 15, 60 and 180; every bin edge (hours 4/5, 11/12, 16/17, 21/22; 499/500 and 1,499/1,500 mi; Feb/Mar, May/Jun, Aug/Sep, Nov/Dec); low visibility and wind thresholds; a missing gust; a missing weather hour; an uncovered destination; weather taken at the scheduled times (a change one hour later does not show up); items sorted and unique; deterministic output.
- **Alternatives:**
  - (2) `Cause=Mixed` for ties: a rare sixth consequent with no clear meaning.
  - (2) Drop the 90 flights without a usable cause: the transaction count would no longer equal the number of delayed flights (Step 3 exit gate). Or let the tie rule make the 87 all-zero flights `Cause=Carrier`: labels them with a cause the data does not support.
  - (5) Weather at the cutoff, the same as the model features: one timing everywhere, but much weaker weather rules (thunder lift 3.79 instead of 8.06).
  - (6) Previous leg at departure: slightly higher lift, but mostly restates the late-aircraft label.
  - (6) Also `PrevLeg=OnTime` and `PrevLeg=None`: informative (on time lifts `Cause=NAS` to 1.49) but in 46% and 11% of transactions, which multiplies the itemsets FP-Growth has to count. Can be added in Step 4 if wanted.
  - (7) Mine on all of 2024–2026: more data, but the test months would be used before Step 5.
- **Revision 1 (2026-12-14, after Armaan's review):** adds `Cause=Unknown` for the 90 flights without a usable cause, and corrects the evidence line that said the cause minutes always sum to `arr_delay_min`. Approvals reset.
- **Approved by:** [x] Achintya (2026-12-14, revision 1) [x] Armaan (2026-12-14, revision 1; counts reproduced on Armaan's data: 90 without a usable cause, 12 train / 17 validation / 61 test)

### D-023: Split, baselines and evaluation (`src/model/`)
- **Number:** proposed as D-022 and renumbered on 2026-12-14, because Achintya's transactions decision (PR #15) took D-022 first. Content and approvals are unchanged.
- **Status:** APPROVED (2026-12-14)
- **Evidence (2026-12-14, Armaan, `main` @ c1db5b8, `features.parquet` hash `d1b3e0ea…40d1`, scratch script, nothing written):**
  - Split sizes by `flight_date`: train 8,973,521 (delay rate 22.9%), validation 1,430,251 (22.5%), test 1,547,777. Total 11,951,549, so no row is left out. The profile also printed the test delay rate (27.6%, summer). Nothing else was computed on test.
  - Validation delay rate by `prev_leg_status`: not_departed 64.8%, in_air_dep_late 47.7%, no_prev_leg 27.3%, arrived_late 16.6%, in_air_dep_on_time 15.1%, arrived_on_time 13.1%. Train is within 3 points for every status.
  - Validation scores of the baselines (binary predictions as the score):
    | Baseline | F1 | PR-AUC | ROC-AUC | Predicted delayed |
    |---|---|---|---|---|
    | Always on time | 0.000 | 0.225 (= delay rate) | 0.500 | 0% |
    | Previous leg late (D-012: arrived_late or in_air_dep_late) | 0.286 | 0.260 | 0.560 | 13.8% |
    | Variant: also counts not_departed | 0.446 | 0.328 | 0.643 | 20.6% |
  - `dep_hour_local` 2–4 has 1–2 validation flights per hour, and hour 1 has 424.
- **Proposal:**
  1. **Split (`split.py`).** Uses the local `flight_date` (D-005). Train: 2024-01-01 – 2025-12-31. Validation: 2026-01-01 – 2026-04-30. Test: 2026-05-01 – 2026-08-31. All bounds are inclusive and there is no gap. A gap is not needed, because no feature uses past delay rates (D-020) and every feature is gated by `cutoff_ts`. `split.py` adds a `split` label in memory and writes no new files. Copies of the 6 GB table are not stored. The test rows load only with an explicit `include_test=True`, so the test set can't be scored by accident before the end.
  2. **Baselines (`baselines.py`).**
     - "Always on time" predicts 0.
     - "Previous leg late" follows D-012: it predicts 1 for `arrived_late` or `in_air_dep_late`, and 0 for everything else, including `not_departed` and `no_prev_leg`.
     - The `not_departed` variant is logged next to it for information only. It is not a third official baseline. It shows how much the previous-leg status alone already gives the models.
     - Baselines have no threshold. Their 0/1 prediction is also the score for PR-AUC and ROC-AUC.
  3. **Metrics (`evaluate.py`).** The positive class is `arr_del15 = 1`. PR-AUC is scikit-learn's `average_precision_score` (step-wise, not trapezoidal). ROC-AUC is `roc_auc_score`. F1 is computed at the chosen threshold, and the result is 0 when nothing is predicted positive. A group with only one class gets NaN for both AUCs.
  4. **Threshold.** The threshold maximises F1 on validation over the candidate thresholds from `precision_recall_curve`. If there is a tie, the highest threshold wins. The threshold is then fixed for train and test.
  5. **`per_group_report(df, group_col, min_n=1000)`.** One row per group: n, delay rate, F1 at the fixed threshold, PR-AUC and ROC-AUC, sorted by group. Groups with fewer than `min_n` flights are dropped, and their count is logged (for example, hours 1–4).
     - Groups: `carrier`, `origin`, `dep_hour_local`, and `season` from `month`. The seasons are meteorological: Dec–Feb winter, Mar–May spring, Jun–Aug summer, Sep–Nov fall. Achintya's `Season=` item should use the same definition.
     - The test period only has May (spring) and Jun–Aug (summer). The report will say that.
  6. **Learning-curve helper.** The model is trained on nested random subsamples of train: 5%, 10%, 25%, 50% and 100%, with seed 6220. Each larger subsample contains the smaller ones. For each subsample, it reports train and validation PR-AUC, F1 and ROC-AUC. Random rather than chronological subsamples keep the effect of size separate from seasonal drift. This helper is used from Step 5; Step 3 only tests it.
  7. **Output.** The baseline run writes `logs/baselines_<YYYYmmdd-HHMM>.log` with the scores above, plus a one-line summary in `progress.md`. No new data files.
- **Alternatives:**
  - Write split parquets: faster to reload, but triples the disk use and adds files to keep in sync.
  - Make the `not_departed` variant the official second baseline: a stronger bar, but it changes D-012.
  - Choose the threshold for a target precision or recall instead of maximum F1: F1 is our headline metric (D-006).
  - Chronological learning curves: they mix the size effect with drift.
- **Approved by:** [x] Achintya (2026-12-14) [x] Armaan (2026-12-14)

### D-024: Models, tuning and the final-model rule (`src/model/train.py`)
- **Status:** APPROVED (2026-12-16, revision 1)
- **Scope:** Armaan's Step 4 decisions from `plan.md`: the hyperparameter search space and how the final model is chosen. Also the features each model uses, how much training data each gets, the learning curves, the single test-set run, reproducibility and the outputs. Adds a `TEST_PREDICTIONS` schema (CLAUDE.md rule 4). (D-025 is Achintya's mining decision.)
- **Evidence (2026-12-14/15, Armaan, `main` @ 025b949, `features.parquet` hash `d1b3e0ea…40d1`, scratch scripts, train and validation only, test not read):**
  - Training matrix: 8,973,521 × 56 features, 2.0 GB as float32. 17.7% of the values are missing, mostly destination weather (uncovered destinations) and gusts.
  - Fit time and validation scores at default-like settings. Subsamples are nested random draws, seed 6220. Machine: 10 cores, 16 GB.

    | Model | Train rows | Fit | Val PR-AUC | Val ROC-AUC | Val F1 |
    |---|---|---|---|---|---|
    | Logistic regression (one-hot, balanced, C = 1) | 1M | 87 s | 0.529 | 0.754 | 0.514 |
    | Logistic regression | 3M | 237 s | 0.530 | 0.754 | 0.514 |
    | Decision tree (depth 12, leaf 100) | 1M | 18 s | 0.597 | 0.767 | 0.537 |
    | Decision tree | 9.0M (all) | 186 s | 0.605 | 0.771 | 0.541 |
    | Random forest (100 trees, leaf 50, sqrt) | 500k | 25 s | 0.609 | 0.785 | 0.547 |
    | Random forest | 1M | 56 s | 0.613 | 0.787 | 0.550 |
    | LightGBM (500 trees, 127 leaves, lr 0.05) | 1M | 82 s | 0.639 | 0.800 | 0.569 |
    | LightGBM | 9.0M (all) | 229 s | 0.647 | 0.806 | 0.574 |

  - Best baseline on validation (D-023): previous leg late, PR-AUC 0.260, F1 0.286. Every model above beats it by a wide margin.
  - More data barely helps logistic regression (1M → 3M: +0.001) or the forest (500k → 1M: +0.004). LightGBM on all data was still improving at tree 500. Its train PR-AUC (on 1M training rows) was 0.692, against 0.647 on validation.
- **Proposal:**
  1. **Features.** All 56 `feature` columns of `FEATURES`, and nothing else: no key, meta or target column. Category lists come from the training rows only.
     - Logistic regression: one-hot for `carrier`, `origin`, `dest`, `prev_leg_status`, `dep_hour_local`, `month` and `day_of_week` (categories with fewer than 100 training rows are pooled; unseen ones are ignored). Every other column gets median imputation (training medians), a missing-value flag per column with missing values, and standard scaling. Class weight `balanced`, as in `plan.md`.
     - Decision tree and random forest: the four string columns as integer codes (sorted training categories), booleans as 0/1, and missing values left as NaN (scikit-learn 1.6 handles them natively).
     - LightGBM: the four string columns as native categorical features, and missing values left as NaN.
     - **Class weights:** only logistic regression is weighted (`balanced`). The decision tree, random forest and LightGBM are unweighted: weights would change how they are fitted, and the validation threshold (D-023) already handles the 23% positive rate.
  2. **Training rows.**
     - Decision tree and LightGBM use all training rows.
     - Logistic regression uses a fixed 1M-row subsample: the first 1M positions of the D-023 permutation (seed 6220), the same for every setting. If its size learning curve (item 5) still gains more than 0.005 PR-AUC from 50% to 100% of the 1M, the subsample is raised to 3M and the change is logged.
     - The random forest uses a fixed 3M-row subsample from the start: the first 3M positions of the same permutation (so it contains the 1M). Estimated at about 10 minutes per 300-tree fit, about 1 hour for its 6 fits.
     - Every model is trained on the training period only, never on train plus validation. That keeps the validation threshold and the comparison fair.
  3. **Search space (grid, every fit seeded 6220, scored by validation PR-AUC):**
     - Logistic regression: C ∈ {0.01, 0.1, 1, 10} (4 fits).
     - Decision tree: `max_depth` ∈ {6, 8, 10, 12, 14, 16, 20}, `min_samples_leaf` ∈ {100, 1000} (14 fits).
     - Random forest: 300 trees, `max_features` ∈ {sqrt, 0.3}, `min_samples_leaf` ∈ {20, 50, 200} (6 fits).
     - LightGBM: learning rate 0.05, up to 3,000 trees with early stopping on validation PR-AUC (patience 100), `num_leaves` ∈ {63, 127, 255}, `min_child_samples` ∈ {100, 1000}, feature and bagging fraction 0.8 (6 fits). Always run with `deterministic=True`, `force_col_wise=True`, `num_threads=8` and `seed=6220` (CLAUDE.md rule 7).
     - scikit-learn models use `random_state=6220`. Their results don't depend on `n_jobs`.
     - If a model's best setting is on an edge of its grid, the grid is extended once in that direction and the extension is logged.
     - The total is about 30 fits, a few hours on one machine. A small grid also limits how much validation can be overfitted by the search.
  4. **Final model rule.**
     - The final model is the tuned model with the highest validation PR-AUC. PR-AUC is threshold-free and suited to a 23% positive rate.
     - If two are within 0.002, the simpler one wins, in the order logistic regression < decision tree < random forest < LightGBM.
     - Its threshold is chosen on validation by the D-023 rule and then frozen.
     - It must beat both baselines on validation F1 and PR-AUC; otherwise this decision is reopened.
     - F1 and ROC-AUC are reported next to PR-AUC for every model.
  5. **Learning curves and the overfitting check.**
     - Size: the D-023 helper (5, 10, 25, 50 and 100% of each model's training rows, nested, seed 6220) with each model's tuned settings.
     - Complexity: train and validation PR-AUC across each model's grid: tree depth; forest leaf size; LightGBM leaves, plus validation PR-AUC per boosting round; logistic regression C.
     - Train scores are computed on up to 1M of the training rows the model saw.
     - A table gives train vs. validation F1, PR-AUC and ROC-AUC for the four tuned models. The report explains any train–validation PR-AUC gap larger than 0.05, using the curves.
  6. **Test set, once (D-005, D-023).**
     - After the final model and its threshold are frozen, a single run scores the final model and both baselines on test with `include_test=True`.
     - It also writes per-group reports by carrier, origin, hour and season. The season report states that test has only spring (May) and summer (Jun–Aug) (D-023 item 5).
     - It writes the predictions to `data/features/test_predictions.parquet` (new `TEST_PREDICTIONS` schema, validated before writing; one row per test flight, 1,547,777 expected; sorted like `FEATURES`). Columns: the five `FLIGHT_KEY` columns, `arr_del15`, `score` (final model, float64), `pred` (Int8, 1 when `score` ≥ the frozen threshold), and `pred_prev_leg_late` (Int8, the D-023 baseline; always-on-time is 0 for every row and isn't stored). Other features are joined from `features.parquet` on the key. Step 5 uses this file and the saved model, so the test set is never scored again.
     - The run is logged with the content hash of the predictions file. The other three models are not scored on test.
     - The report treats the test scores as the honest estimate. Validation scores are optimistic, because validation chose the early-stopping round, the grid settings, the final model and the threshold.
  7. **Outputs.**
     - Logs: `logs/train_<YYYYmmdd-HHMM>.log` (every fit, the grids, the curves, the tables) and `logs/test_<YYYYmmdd-HHMM>.log`.
     - The tuned models are saved to `models/` with joblib (gitignored; regenerable). The final model is saved as one bundle, `models/final_model.joblib`: the fitted model and its preprocessing, the feature list, the training category lists, the settings, the frozen threshold, its validation metrics and the `features.parquet` hash. The test run loads the threshold from this bundle and doesn't recompute it.
     - Figures go to `reports/figures/` (PNG): the size and complexity learning curves, plus the final model's feature importance (LightGBM gain or tree impurity) for the report.
     - One new data file: the test predictions (item 6).
  8. **Reproducibility check across machines.** The train log records the content hash (`content_hash`) of each tuned model's validation scores. The other person reruns `train.py` and compares those hashes. The check never reruns the test set. If a LightGBM hash differs across machines (floating-point differences between CPUs are possible even when deterministic), the log compares scores instead: the largest absolute difference and the metrics to 4 decimals. The result is logged either way.
  9. **Dependency.** Add `matplotlib==3.9.4` (already in the venv) to `requirements.txt` for the figures.
  10. **Tests.** The feature list equals the 56 `feature` columns and contains no never-feature, key, meta or target column. Category codes come from training only, and unseen categories don't fail. The logistic regression preprocessing imputes with training medians and adds the flags. The subsample is the fixed nested one. The grid selection and the edge rule are tested on a toy scorer, and so is the final-model tie rule (within 0.002 → simpler). The test set can't be loaded by `train.py`: only the test-run entry point passes `include_test=True`. Same seed, same scores on a tiny dataset, including LightGBM with the item 3 settings. The predictions frame passes `TEST_PREDICTIONS` validation, and `pred` matches `score` ≥ threshold. The saved bundle round-trips, and the test run uses its threshold.
- **Alternatives:**
  - (2) Train every model on all rows: logistic regression gains nothing from 1M to 3M, and a 300-tree forest on 9M rows would take hours per setting.
  - (2) Refit the final model on train plus validation before the test run: more data, but the frozen threshold would then come from data the model was trained on.
  - (3) Random search or Bayesian tuning: more settings for the same time, but harder to reproduce exactly and easier to overfit validation with.
  - (3) Time-based cross-validation inside the training period: a sturdier choice, but several times the cost. `plan.md` tunes on validation.
  - (4) Choose by validation F1: depends on the threshold, which is itself tuned on validation. PR-AUC is reported alongside it either way.
  - (6) Score all four models on test: more to report, but only one model may be run on test (`plan.md`).
  - (6) Don't save test predictions: no new data file, but Step 5 would need the test set scored a second time.
  - (8) Check reproducibility by rerunning the test run: it would score the test set again.
- **Revision 1 (2026-12-16, after Achintya's review):** saves the test predictions with a new `TEST_PREDICTIONS` schema and the frozen threshold with the final model; makes LightGBM deterministic with a fixed thread count; adds the cross-machine check on validation score hashes; trains the forest on 3M rows from the start; states that test is the honest estimate; states the class weights. Approvals reset.
- **Wording note (2026-12-16, Armaan, after Achintya's approval note):** item 1's class-weight sentence no longer says weights "only rescale scores" (they change how the trees are fitted). The decision is unchanged.
- **Approved by:** [x] Achintya (2026-12-16, revision 1) [x] Armaan (2026-12-16, revision 1)

### D-025: Rule mining settings (`src/mining/rules.py`)
- **Status:** APPROVED (2026-12-15, revision 1)
- **Scope:** Achintya's Step 4 decisions from `plan.md`: minimum support and confidence, the parent-rule pruning margin (D-007). Also how FP-Growth is run on 2 million transactions, how rules are ranked (by the five measures in the proposal), how stability is judged (`plan.md` and D-022 item 7), how the highlight rules are picked, and the output file. Adds a `RULES` schema (CLAUDE.md rule 4). (D-024 is left for Armaan's model decision.)
- **Evidence (2026-12-14, Achintya, `main` @ 025b949, `transactions.parquet` hash `31d1b5c6…df99`, scratch scripts, nothing written):**
  - Training transactions: 2,054,055, of which 371,250 are distinct. 77 items, including 6 `Cause=` and 3 `Severity=` values. Base rates (train): late aircraft 38.3%, carrier 31.7%, NAS 26.3%, weather 3.5%, security 0.2%; 15–60 min 64.2%, 60–180 29.2%, 180+ 6.5%.
  - **FP-Growth run time and exactness.** `mlxtend.fpgrowth` (one row per transaction) on a 10% sample: 331 s at 1% support, 824 s at 0.5%, 2,516 s at 0.2%. The same FP-Growth run once per distinct transaction with its count found exactly the same itemsets and supports as `mlxtend` on a 2% sample (1,807 at 1%, 4,276 at 0.5%) and takes 7–10 s on all training data. **Full-data check:** `mlxtend.fpgrowth` on all 2,054,055 training transactions at 0.5%, no length limit: 2.29 h (8,243 s, 2026-12-14 23:10 to 2026-12-15 01:27), 5,309 itemsets in all; the 4,266 with at most one `Cause=`/`Severity=` item are **identical, itemsets and counts,** to the counted FP-Growth (8.5 s).
  - **No antecedent length limit is needed.** With no limit, 0.5% support gives the same 4,266 itemsets; the longest has 5 items (antecedent of 4).
  - **Rules on all training data** (consequent = one `Cause=` or `Severity=` item; "margin" = the rule's confidence must be at least (1 + margin) × the confidence of every more general rule with the same consequent, including the empty antecedent, i.e. the base rate):

    | Min support | Itemsets | Candidate rules | Lift > 1 | Kept, +5% | Kept, +10% | Kept, +20% |
    |---|---|---|---|---|---|---|
    | 0.5% (10,271) | 4,266 | 2,637 | 1,588 | 314 | 148 | 56 |
    | 0.2% (4,109) | 12,363 | 7,962 | 4,740 | 702 | 333 | 114 |

  - At 0.5% and +10%, the 148 kept rules are late aircraft 47, NAS 33, carrier 21, weather 6; 60–180 min 26, 180+ 11, 15–60 4. Antecedents have 1 item (82), 2 (64) or 3 (2). No security rule can reach 0.5% support (its base rate is 0.2%).
  - **Confidence of the 148 kept rules** (min / median / max): late aircraft 0.43 / 0.53 / 0.94; carrier 0.35 / 0.44 / 0.57; NAS 0.29 / 0.38 / 0.61; weather 0.041 / 0.071 / 0.28; 15–60 0.71 / 0.76 / 0.79; 60–180 0.32 / 0.35 / 0.54; 180+ 0.072 / 0.100 / 0.17. Kept at a fixed minimum confidence of 0.03: 148; 0.05: 145 (weather 3); 0.10: 138 (weather 2, 180+ 5); 0.20: 132 (weather 1, 180+ 0); 0.30: 128 (no weather, no 180+).
  - **Stability** of the 148 (134 can be checked; 14 need a summer or fall item): lift > 1 on Jan–Apr 2026 for 89.9% and on Jan–Apr 2024–25 for 90.5%. Confidence, Jan–Apr 2026 vs Jan–Apr 2024–25: median difference 0.019 (90th percentile 0.049); vs all of 2024–25: 0.021 (0.046). Support ratio, Jan–Apr 2026 / Jan–Apr 2024–25: median 0.99 (10th–90th percentile 0.77–1.22, range 0.52–2.13); vs all of 2024–25: 0.97 (0.75–1.32). Stable under item 8: 120 of 134. At 0.2% support, the share with lift > 1 falls to 85.0%.
  - Strongest rules per consequent at 0.5% / +10% (confidence, lift; validation lift): `Wx=Thunder → Cause=Weather` (0.28, 8.06; 7.05); `Carrier=F9, PrevLeg=NotDeparted → Cause=LateAircraft` (0.94, 2.45; 2.54); `DestWx=Thunder → Cause=NAS` (0.61, 2.33; 2.49); `Carrier=OO, DepHour=Morning → Cause=Carrier` (0.57, 1.79; 1.72); `Carrier=AA, PrevLeg=NotDeparted → Severity=180+` (0.17, 2.66; 2.57); `Carrier=UA, PrevLeg=NotDeparted → Severity=60-180` (0.54, 1.85; 1.82); `Carrier=WN, DepHour=Morning → Severity=15-60` (0.79, 1.23; 1.24).
- **Proposal:**
  1. **Data:** all training transactions (2024–2025, 2,054,055, D-022 item 7), never a sample. Jan–Apr 2026 and Jan–Apr 2024–25 are used only to measure the mined rules; test months are not read.
  2. **FP-Growth (D-007), counted once per distinct transaction.** `src/mining/rules.py` runs FP-Growth (conditional pattern bases, items in frequency order) over the 371,250 distinct transactions, each with its count. This is the same algorithm with the same output as one row per transaction (FP-Growth's tree already stores counts); nothing is approximated. Its correctness is checked three ways: pytest against `mlxtend.fpgrowth` on small and sampled data (identical itemsets and supports), the one-time full-data comparison in the evidence above, and the same comparison recorded in the run log whenever `rules.py` is run with `--check-mlxtend` (about 2+ hours). `mlxtend` stays in `requirements.txt` as that reference.
  3. **Rule shape (D-007):** the consequent is exactly one `Cause=` or `Severity=` item; the antecedent has one or more items, no length limit, and no `Cause=` or `Severity=` item. `Cause=Unknown` is never a consequent (D-022).
  4. **Minimum support: 0.5%** of training transactions (≥ 10,271) for the rule (antecedent and consequent together). Chosen for stability and readability, not speed (0.2% runs in 10 s): 0.2% gives more rules, but fewer hold up in 2026.
  5. **Minimum confidence: 0.03** (fixed, all consequents). Just under the lowest base rate with rules (weather, 3.5%). It removes rules that say almost nothing, and no rule that passes the next two filters. A higher value would remove the weather and 180+ rules first (see evidence).
  6. **Pruning (D-007), after the support and confidence thresholds, in order, each with a drop count in the log:**
     - (a) lift > 1;
     - (b) **parent margin +10%:** the rule's confidence is at least 1.10 × the confidence of every more general rule with the same consequent (every proper subset of the antecedent, including the empty one). Comparing confidences with the same consequent is the same as comparing lifts.
  7. **Measures and ranking (proposal):** support, confidence, lift, leverage and conviction for every candidate rule (conviction is infinite when confidence is 1). Each kept rule gets a rank on each of the five measures within its consequent (ties by rule text), and the log prints the top 10 kept rules by each measure. Within one consequent, confidence, lift and conviction give the same order; support and leverage differ.
  8. **Stability (`plan.md`: support and confidence in train vs 2026; D-022 item 7):** for each kept rule, support, confidence and lift on Jan–Apr 2026, on Jan–Apr 2024–25 (same months, so season is not mistaken for change) and on all of 2024–25 (the mining data). `stable` = lift > 1 on Jan–Apr 2026, |confidence Jan–Apr 2026 − Jan–Apr 2024–25| ≤ 0.05, and support ratio Jan–Apr 2026 / Jan–Apr 2024–25 between 0.5 and 2. Rules that need a summer or fall item get no value and are counted.
  9. **Highlights (`plan.md`: 10–15):** for each consequent that has any, the 2 kept, stable rules with the best mean rank over the five measures (ties by lift, then rule text), up to 14.
  10. **Output `data/mining/rules.parquet`** (new `RULES` schema in `src/schemas.py`): one row per candidate rule (all 2,637), with `rule` (text, primary key), `antecedent` (sorted list), `consequent`, the five measures, antecedent support, `status` (`kept`, `dropped_confidence`, `dropped_lift`, `dropped_parent`), `beaten_by` (the parent rule that failed it), the five rank columns (kept rules only), support / confidence / lift for each stability period, `stable` and `highlight`. Sorted by consequent then rule text. This is the "kept vs. dropped, and why" table; the log has the counts per filter, the top 10 by each measure, the highlight table and a content hash.
  11. **Tests:** FP-Growth against `mlxtend` (identical itemsets and supports, including counted vs one row each, and with no length limit); rule shape; each measure on a hand-checked example (including conviction at confidence 1); the confidence threshold edge (0.03 kept, just below dropped); margin edge (exactly 1.10 × parent kept, just below dropped); a rule beaten by a 2-level-up parent; the empty-antecedent parent; the five ranks and their ties; stability with a rule whose antecedent has no Jan–Apr rows, and the support-ratio edges 0.5 and 2; highlight selection; deterministic output.
- **Alternatives:**
  - (2) `mlxtend.fpgrowth` directly on all training data: library code instead of our own, but about 2+ hours each time either of us regenerates the rules, for the same output (full-data check above).
  - (2) Mine a sample with `mlxtend`, then count exactly on all data: faster, but complete only with an extra check of borderline itemsets. Rejected: never mine a sample.
  - (4) 0.2% support: 333 rules, more specific (e.g. `Carrier=OO` at single hubs), but less stable (85.0%) and twice as many to read. 1% (10% sample): 80 rules, only 2 for weather.
  - (5) Minimum confidence 0.05 / 0.10 / 0.30: 145 / 138 / 128 rules, losing weather and 180+ rules first. No minimum confidence (first draft): the plan asks for one.
  - (6) Margin +5%: 314 rules, many near-copies of their parents; +20%: 56 rules, only 2 for 60–180 min. An absolute margin (+0.01 or +0.02 confidence): favours common consequents and lets few weather rules through.
  - (7) Rank by lift only (first draft): drops four of the five measures from the ranking the proposal lists.
  - (8) No support condition in `stable`: 121 stable instead of 120.
  - (4) A separate support threshold for security delays: rules would rest on a few hundred flights.
- **Correction (2026-12-15, Achintya, evidence only; no setting changes):** the shares with lift > 1 in the Stability evidence line were divided by all 148 kept rules, counting the 14 that cannot be checked as failures. Out of the 134 checkable rules, lift > 1 holds for 133 (99.3%) on Jan–Apr 2026 and 134 (100%) on Jan–Apr 2024–25, not 89.9% and 90.5%. At 0.2% support: lift > 1 for 283 of 288 (98.3%), not 85.0%. The stable counts are right: 120 of 134 (89.6%) at 0.5% and 246 of 288 (85.4%) at 0.2%, so 0.5% is still the more stable choice. Found by `src/mining/rules.py` (log `rules_20261215-2150`).
- **Revision 1 (2026-12-14, after Achintya declined the first draft):** quality first, and nothing from the proposal or `plan.md` dropped. Restores a fixed minimum confidence (0.03), ranking by all five measures, and support in the stability check (including against all of 2024–25). Removes the antecedent length limit. Keeps the counted FP-Growth (identical output to `mlxtend`) and adds a full-data `mlxtend` comparison as evidence and as an optional run-log check.
- **Approved by:** [x] Achintya (2026-12-14, revision 1) [x] Armaan (2026-12-15, revision 1; reproduced on Armaan's data with an independent weighted Apriori: 371,250 distinct transactions, 4,266 itemsets, 2,637 candidates, 1,588 with lift > 1, 148 kept with the same split by consequent and antecedent length, 120 of 134 stable. Notes, not blocking: the 0.03 confidence floor drops 1 rule at these settings, so the report should say lift and the margin do the pruning; please also log the relative confidence change for the weather and 180+ rules, where an absolute 0.05 is loose)

### D-026: Steps 5 and 6 mostly done by Achintya; video by both
- **Status:** APPROVED (2026-12-16, revision 1)
- **Scope:** changes the work split (D-008) for Steps 5 and 6, the Step 5 and 6 tasks in `plan.md`, the ownership table in `CLAUDE.md`, and who approves Achintya's own analysis choices from Step 5 on (`CLAUDE.md` rule 2). Steps 0–4 and the code each person already owns are unchanged.
- **Proposal:**
  1. **Step 5 (cross-check).**
     - **Achintya**, on Armaan's final model: `per_group_report` on test by carrier, origin, season, hour, `prev_leg_status` and weather condition; SHAP analysis; 20 correct and 20 incorrect predictions. All from the test predictions, threshold and model saved by Armaan's single test run (D-024 rev 1); the test set is never scored again.
     - **Armaan**, on Achintya's rules (as in `plan.md`): review of the rules and pruning; 10 transactions behind the top rules, checked against the data; contradictions between related rules.
  2. **Step 5 exit gate (as in `plan.md`):** each person writes a findings section in `project_log/`, and the other agrees to it. Armaan replies quickly so the gate does not hold Achintya up.
  3. **Step 6 (report): Achintya drafts the whole report**: the data, weather and pattern-mining sections, and also the flights, prediction and evaluation sections (formerly Armaan's), the introduction, conclusions and limitations (including the three in `plan.md`). **Before it is final, Armaan reads and agrees to** the flights, prediction and evaluation sections, the conclusions and the limitations, so that the numbers and claims match the D-024 logs and the test run. The exit gate (every PDF requirement checked off) is checked by Achintya.
  4. **Video: both.** Achintya and Armaan write the video script and record it together, as before.
  5. **Code and ownership.** Step 5 code goes in a new folder `src/analysis/`, owned by Achintya. `src/flights/` and `src/model/` stay Armaan's: if Step 5 or 6 needs a change there, it goes under "Requests" in `progress.md`, as now.
  6. **Achintya's own analysis choices from Step 5 on: Achintya's approval only**, to save time. This covers how Achintya's analysis is done: e.g. the SHAP library and sample size, figures, and new schemas for Achintya's own outputs. These decisions are still written in `decisions.md` with their evidence and alternatives, but they are APPROVED when Achintya approves; the entry says `Approved by: [x] Achintya (date) — Armaan's approval not needed (D-026)`. **Still need both approvals:** findings or report text about Armaan's models or the flight data; anything that changes Armaan's files or outputs (`src/flights/`, `src/model/`, the predictions and models from Armaan's test run); any change to an existing schema in `src/schemas.py` or to `src/utils/` or `src/build_features.py`; and anything about the video.
  7. **After approval:** update `plan.md` (Steps 5 and 6), the `CLAUDE.md` ownership table (`src/analysis/` → Achintya; Step 5 per item 1, Step 6 report drafted by Achintya with Armaan's review per item 3, video → both) and `CLAUDE.md` rule 2 (the item 6 exception, pointing to D-026). Each person updates their own timeline section and schedule column.
- **Alternatives:**
  - Keep the `plan.md` split (each person writes their own report sections): two people on Step 6.
  - Revision 0: Achintya does all of Step 5 (including the rules check), closes it without agreement, writes the report without review, and approves every decision about Achintya's Step 5 and 6 work alone. Faster, but neither the rules nor the report would get an independent check before submission (Armaan's review).
  - Keep both approvals for all Step 5 and 6 decisions: Armaan sees every choice, but each one waits for Armaan.
- **Revision 1 (2026-12-16, after Armaan's review):** Armaan keeps the rules cross-check in Step 5; Step 5 closes with agreement, as in `plan.md`; Armaan reviews the report sections about Armaan's work and the conclusions and limitations before submission; Achintya's solo approval is limited to Achintya's own analysis choices, and findings or report text about Armaan's models or the flight data need both. Approvals reset.
- **Approved by:** [x] Achintya (2026-12-16, revision 1) [x] Armaan (2026-12-16, revision 1)

### D-027: Figures for the pattern-mining section (`src/analysis/mining_figures.py`)
- **Status:** APPROVED (2026-12-16)
- **Scope:** Achintya's own analysis choice for Step 6 (D-026 item 6: Achintya's approval only): which figures show the rule-mining results, how each is computed, and the script that makes them. Implemented only after Step 4 closes (CLAUDE.md rule 3). No schema change and no new data file: figures go to `reports/figures/`, the numbers behind them to the run log. A small optional-parameter change to Achintya's own `src/mining/rules.py` (item 3), with its defaults and output unchanged.
- **Evidence:** `data/mining/rules.parquet` (2,637 candidate rules, 148 kept, 14 highlights, content hash `3e1352db…4753`) and its log (`logs/rules_20261215-2150.log`); stability and relative confidence changes as logged (D-025 item 8, Armaan's notes). Each figure below answers a question a reader could ask about the rules.
- **Proposal:**
  1. **Inputs:** `rules.parquet` and `transactions.parquet`, training months (2024–25) and Jan–Apr 2026 only. The test months (May–Aug 2026) are not read, as in D-022 item 7 and D-025.
  2. **"Did pruning do real work?"**
     - **F1 Pruning funnel:** candidates → minimum confidence 0.03 → lift > 1 → parent margin +10% → kept (2,637 → 2,636 → 1,588 → 148), from the `status` column.
     - **F2 Support vs. lift** for every candidate (log support axis), coloured by status, with lines at lift = 1 and at minimum support.
     - **F3 Rule vs. best-parent confidence** for every candidate with lift > 1 (kept and dropped by the parent margin): x = the highest confidence among the rule's more general rules with the same consequent (the base rate for the empty antecedent), y = the rule's confidence, with the lines y = x and y = 1.10 x. Parent confidences come from `rules.parquet` itself (every parent is a candidate, by downward closure) and the base rates (confidence / lift).
  3. **"Are the settings cherry-picked?"**
     - **F4 Sensitivity grid:** rules kept, and the share of checkable kept rules that are stable, for minimum support 0.2% / 0.5% / 1% × parent margin +5% / +10% / +20% (9 runs of the D-025 pipeline, about a minute), with the chosen cell (0.5%, +10%) marked. Needs optional `min_support` and `parent_margin` arguments in `src/mining/rules.py` (defaults = D-025, so `rules.parquet` and its hash are unchanged).
  4. **"Do the rules hold up over time?"**
     - **F5 Stability scatter:** confidence on Jan–Apr 2024–25 vs. Jan–Apr 2026 for the 134 checkable kept rules, the line y = x and the ±0.05 band, coloured stable / not stable. Labels `Wx=Thunder → Cause=Weather` (not stable) and Armaan's two loose cases, `Wx=Rain → Cause=Weather` (−26% relative) and `Carrier=OO → Severity=180+` (+44%).
     - **F6 Monthly lift of the 14 highlights,** Jan 2024 – Apr 2026 (28 months): lift in month m = (rule count / antecedent count) / (consequent count / transactions), all within that month. A month with fewer than 100 transactions containing the antecedent is shown as a gap (e.g. summer-only rules in winter). Small multiples, one panel per consequent, with lift = 1 marked.
     - **F7 Bootstrap 95% intervals on lift** for the 14 highlights: 1,000 resamples of the 2,054,055 training transactions (a multinomial draw over the 371,250 distinct transactions with their counts, seed 6220); percentile interval (2.5%, 97.5%) of each rule's lift; the point estimate from `rules.parquet`.
  5. **"What drives each delay cause?"**
     - **F8 Heatmap of the kept rules:** rows = the 7 consequents, columns = antecedent item families (Carrier, Origin, Season, DepHour, Dist, origin weather `Wx=`/`Wind=`, destination weather `DestWx=`/`DestWind=`, PrevLeg); each cell = number of kept rules with an item of that family, annotated with the highest lift among them.
     - **F9 Highlight table** as a figure: the 14 rules with support, confidence, lift and Jan–Apr 2026 lift.
  6. **Placement:** F1, F3, F5, F6 and F8 in the report's main text; F2, F4, F7 and F9 in the appendix.
  7. **Output and style:** `src/analysis/mining_figures.py` (D-026: Achintya's folder) writes `reports/figures/mining_f1_funnel.png` … `mining_f9_highlights.png` (PNG, 200 dpi), and a log `logs/mining_figures_<YYYYmmdd-HHMM>.log` with the numbers behind every figure (counts, intervals, monthly lifts). matplotlib (already in `requirements.txt`), one fixed colour per consequent across all figures, a colour-blind-safe palette (Okabe–Ito). Deterministic: seed 6220, sorted inputs, so either teammate can regenerate the figures.
  8. **Tests:** funnel counts equal the `status` counts; best-parent confidence on a hand-built example (including the empty antecedent); the monthly-lift formula and the 100-transaction gap rule; the bootstrap is reproducible with the seed and its interval contains the point estimate on a toy example; the sensitivity runs at the D-025 settings reproduce 148 kept and 120 stable; the heatmap counts on a toy rule set; no test-month row is read.
- **Alternatives:**
  - (1) Include the test months in F6: four more months, but D-022 and D-025 keep the test months out of mining.
  - (4) Analytic intervals for F7 (Wilson for confidence, a delta-method interval for log lift) instead of the bootstrap: instant, but they rest on approximations; with counted transactions the bootstrap takes minutes.
  - (2–5) Fewer figures (only F1, F5, F8): shorter, but no evidence on the settings (F4) or on uncertainty (F7).
  - (4) A different gap threshold in F6 (e.g. 50 or 500 transactions): 100 keeps a monthly lift from resting on a handful of flights, and the log lists every gap so the choice can be checked.
- **Approved by:** [x] Achintya (2026-12-16) — Armaan's approval not needed (D-026)
- **Correction (2026-12-16):** item 7 says matplotlib is "already in `requirements.txt`". It is installed (3.9.4) but not yet listed on `main`; Armaan's `s4-train` branch adds `matplotlib==3.9.4`, so it is listed once that branch merges. Nothing else changes.

### D-028: Step 5 model analysis and the model figures for the report (`src/analysis/`)
- **Status:** APPROVED (2026-12-16, revision 2)
- **Revision 2 (2026-12-16, Achintya, after Armaan's review of PR #35):** in M6, the departure-hour panel shows hours in clock order (0–23) instead of by ROC-AUC, so the weakness of early-morning flights reads at a glance. Every other panel, and every per-group table in the log, stays sorted by ROC-AUC (item 6). Also from the same review: the M5 caption says the train bars come from the 1M-row scoring sample of training rows, and the M6 legend moves into the empty eighth panel slot (presentation only).
- **Revision 1 (2026-12-16, Achintya):** groups are compared by ROC-AUC, and each group's PR-AUC is shown next to its own delay rate; the PR-AUC ÷ delay rate column is dropped (items 3, 6, 8). Evidence below. Approvals reset.
- **Scope:** Achintya's own analysis choices for Step 5 (D-026 item 6: Achintya's approval only): how the per-group test report, the SHAP analysis and the 20 + 20 inspected predictions are done, and which model figures go in the report. Implemented only after Step 4 closes (CLAUDE.md rule 3). No change to Armaan's files or outputs, to an existing schema, to `src/utils/` or to `src/build_features.py`, and no new data file: figures go to `reports/figures/`, tables and numbers to the run logs. The **findings** (what the analysis says about Armaan's model) still need both approvals (CLAUDE.md rule 2) and Armaan's agreement (Step 5 done criterion).
- **Evidence (measured 2026-12-16 on the final model from Achintya's rerun of `s4-train` @ c9c9a37, validation rows only):** LightGBM's built-in TreeSHAP (`Booster.predict(..., pred_contrib=True)`) gives 56 feature contributions plus a bias per row; sigmoid(sum) equals the model's score to within 5e-14 (4,000 rows), and it takes 6.3 ms per row (50,000 rows ≈ 5 min). The `shap` package is not installed and is not needed. The test run saves scores for the final model only (`TEST_PREDICTIONS`: key, `arr_del15`, `score`, `pred`, `pred_prev_leg_late`).
- **Proposal:**
  1. **Inputs, checked before use:**
     - `data/features/test_predictions.parquet` from Armaan's single test run. Achintya gets the file from Armaan (data is gitignored) and the script refuses to run unless its content hash equals the one in Armaan's test log. The test run is **not** repeated on Achintya's machine.
     - `models/final_model.joblib` and the other three bundles: either Armaan's files, or Achintya's rerun if its four validation score hashes match Armaan's (D-024 item 8). The script checks the final bundle's `val_score_hash` and `features_file_sha256` against Armaan's logs.
     - `data/features/features.parquet` (byte sha256 checked against the bundle), joined on the flight key only to add group columns and to build the SHAP matrix.
     - Delay-cause and other post-departure columns are not read: CLAUDE.md allows delay causes only in rule mining.
  2. **Test scores are never recomputed.** Every test metric comes from the saved `score` / `pred` / `pred_prev_leg_late` at the frozen threshold 0.2731 (from the bundle). The model is run on test rows only to get SHAP contributions (item 4), and the script asserts that sigmoid(sum of contributions) equals the saved score (to 1e-9) for every such row, so the analysis explains the saved predictions and makes no new ones. No threshold, setting or model choice is made from test.
  3. **Per-group test report** (`src/analysis/model_analysis.py`), using Armaan's `per_group_report` from `src/model/evaluate.py` unchanged (imported, `min_n` = 1,000):
     - Groups: carrier, origin, `dep_hour_local`, season (May = spring, Jun–Aug = summer, D-023 item 5), `prev_leg_status`, origin weather condition and destination weather condition.
     - Weather condition at the cutoff (the values the model saw), one label per flight by priority: `missing` (`*_wx_missing`), then `thunder`, `snow`, `rain` (`*_wx_*` flags), `low_vis` (visibility < 4.8 km), `high_wind` (sustained ≥ 10.3 m/s or gust ≥ 15.4 m/s), else `none`; destination also has `not_covered` (`dest_wx_covered` false). The thresholds are D-022's, so the groups line up with the mining items.
     - Per group: n, delay rate, share predicted delayed, F1, PR-AUC, ROC-AUC, and the previous-leg baseline's F1. Bootstrap 95% intervals for F1, PR-AUC and ROC-AUC: 1,000 resamples within each group, seed 6220.
     - **Comparing groups (revision 1):** groups are ranked and compared by ROC-AUC, which does not depend on the group's delay rate. PR-AUC is always shown next to the group's own delay rate (the PR-AUC of always-on-time), never as one combined number: neither PR-AUC ÷ delay rate nor (PR-AUC − delay rate) ÷ (1 − delay rate) removes the dependence (evidence in revision 1). The same rule applies to validation vs. test in the report (test delay rate 27.6% vs. 22.5%, D-029 item 3).
     - Groups under 1,000 flights are dropped and listed in the log (as `per_group_report` does).
  4. **SHAP** (`src/analysis/shap_analysis.py`), LightGBM's built-in TreeSHAP on the final booster at its best iteration:
     - A random sample of 50,000 test rows (seed 6220), plus the 40 inspected flights (item 5).
     - Global importance = mean |contribution| per feature. Stability check: the top 10 from two disjoint halves of the sample (25,000 each) are compared and the overlap logged.
     - The model's own gain importance (`train_final_importance.png`, Armaan's figure) is logged next to it; where they disagree, the report uses SHAP.
  5. **20 correct and 20 incorrect predictions**, picked by rule, not by eye, from the test predictions at the frozen threshold, seed 6220:
     - correct: 10 random true positives and 10 random true negatives;
     - incorrect: the 5 most confident false positives (highest score among on-time flights), the 5 most confident false negatives (lowest score among delayed flights), 5 random false positives and 5 random false negatives.
     - For each: key, score, prediction, label, `prev_leg_status`, weather condition and the top 5 SHAP contributions, written to the log as a table for the findings.
  6. **Model figures** (`reports/figures/model_*.png`, 200 dpi, Okabe–Ito palette, one fixed colour per model, the same style as D-027):
     - **M1 PR curves:** the final model on validation and on test, the previous-leg baseline as a point, the delay rate (always on time) as a line.
     - **M2 ROC curves:** the same three.
     - **M3 F1 vs. threshold** on validation and test, with the frozen 0.2731 marked. The test-optimal threshold is marked for information only, to show how well the threshold carries over; it is not used.
     - **M4 Calibration:** observed delay rate vs. mean score in 10 equal-count bins on test, with the Brier score.
     - **M5 Score comparison:** train / validation PR-AUC, ROC-AUC and F1 for all four models (from the bundles' saved metrics), test for the final model and both baselines. Test bars exist only for the final model and baselines: scoring the other models on test would break the single test run (D-024).
     - **M6 Per-group test results:** one panel per grouping, groups sorted by ROC-AUC (revision 2: the hour panel in clock order): ROC-AUC and F1 as dots with 95% intervals, and PR-AUC as a dot with the group's delay rate marked beside it (a line from the delay rate to the PR-AUC shows the gain over always-on-time).
     - **M7 SHAP summary:** top 15 features by mean |contribution|, with the contribution spread (beeswarm style, drawn with matplotlib).
     - **M8 SHAP dependence** for the top 4 features.
     - **M9 Confusion matrices** on test at the frozen threshold: final model and previous-leg baseline side by side.
     - Armaan's four training figures (`train_size_curves`, `train_complexity_curves`, `train_lgbm_rounds`, `train_final_importance`) are used as they are; they explain the train–validation gaps (forest 0.178, LightGBM 0.085) for Step 4.
     - Placement: M1, M5, M6, M7 and M9 in the main text; M2, M3, M4 and M8 in the appendix.
  7. **Logs and determinism:** `logs/model_analysis_<YYYYmmdd-HHMM>.log` and `logs/shap_analysis_<YYYYmmdd-HHMM>.log` hold every number behind the figures and the tables. Seed 6220, sorted inputs, fixed thread count for LightGBM, so either teammate can regenerate everything.
  8. **Tests:** no PR-AUC ÷ delay rate column in the per-group table; groups sorted by ROC-AUC; weather-condition priority on hand-built rows; the join keeps the row count and a unique key; the input hash check refuses a changed file; test metrics equal `metrics()` on the saved scores; the 40-flight selection is deterministic with the right counts per stratum and the most confident errors first; on a tiny LightGBM model, sigmoid(sum of contributions) equals the score and the script refuses when it does not; bootstrap intervals are reproducible with the seed and contain the point estimate; no test-month row is scored outside the SHAP step.
- **Evidence for revision 1 (2026-12-16, validation rows only, final model from Achintya's rerun, whose hashes match Armaan's):** Spearman correlation between each group measure and the group's delay rate, `per_group_report` with `min_n` 1,000:
  - hour (20 groups, delay rate 9.3–29.8%): PR-AUC ÷ delay rate −0.77, (PR-AUC − rate) ÷ (1 − rate) +0.96, ROC-AUC +0.84;
  - origin (30 groups, 14.7–33.5%): −0.91, +0.52, +0.16;
  - carrier (13 groups, 18.5–36.4%): −0.83, +0.69, +0.27.
  - The ratio's ceiling (1 ÷ delay rate) falls as the delay rate rises, so it penalises high-delay groups; the normalised form leans the other way. ROC-AUC barely moves with the delay rate for origins and carriers; for hours all three rise together, and the ROC-AUC rise suggests part of it is real (later flights have more previous-leg information). On the whole split, validation → test: ratio 2.89 → 2.56, normalised 0.549 → 0.597, ROC-AUC 0.808 → 0.818.
- **Alternatives:**
  - (2, 4) SHAP on validation rows instead of test: never touches test with the model, but the inspected errors (item 5) are test flights and could not be explained.
  - (4) The `shap` package: same TreeSHAP values, its plotting built in, but a new dependency on Python 3.9; LightGBM's built-in values are exact for this model and already installed.
  - (4) 20,000 SHAP rows (≈ 2 min) instead of 50,000: faster, but a noisier ranking for the lower features.
  - (3) Multi-label weather groups (a flight in every group whose flag is set): overlapping groups, harder to read; one label by priority keeps the groups disjoint.
  - (5) 20 + 20 purely random predictions: unbiased but would mostly show easy cases; the most confident errors show where the model is surely wrong.
  - (1) Read the delay causes to explain the false negatives: useful, but CLAUDE.md allows delay causes only in rule mining; changing that needs both approvals.
  - (3) (PR-AUC − delay rate) ÷ (1 − delay rate) for comparing groups: 0 for a random ranking and 1 for a perfect one, but it rises with the delay rate (+0.52 to +0.96 above), so it favours high-delay groups.
  - (3) PR-AUC ÷ delay rate (the first version of this decision): its ceiling 1 ÷ delay rate makes high-delay groups look worse (−0.77 to −0.91 above).
- **Approved by:** [x] Achintya (2026-12-16, revision 2) — Armaan's approval not needed (D-026)

### D-029: Report structure follows the course template
- **Status:** APPROVED (2026-12-16, revision 2)
- **Revision 1 (2026-12-16, after Armaan's review):** Armaan's review scope adds the Pattern mining Meaningfulness text that reports his Step 5 findings, and Input Data explicitly covers the flight features and the features sample records (items 2, 5, 7); the honest-estimate note adds that test has a higher delay rate than validation, so each PR-AUC is read against its own baseline (items 2, 3); the appendix is used only if the course staff allow it, otherwise none (items 1, 4). Approvals reset.
- **Revision 2 (2026-12-16, after Armaan's review):** the appendix is unconditional, as in item 4, with no staff check (items 1, 4). Approvals reset.
- **Scope:** how the Step 6 report is organised, where the limitations and notes in `plan.md` go, Armaan's review scope restated in the template's section names (D-026 rev 1 item 3), one new script for sample records, and repository access for the graders. It changes `plan.md` Step 6, the `CLAUDE.md` roles paragraph and the figure placement in D-027 item 6 and D-028 item 6, and concerns Armaan's repository, so it needs **both** approvals (the D-026 item 6 exception does not cover it).
- **Evidence:** the course's *CS 6220: Project Report Template* (2 pages, read 2026-12-16; kept locally, not committed) asks to "precisely follow the format" and warns that "not following these requirements can result in point deduction". Its sections, in order: Team Members and Github Link; Project Overview; Input Data; Problem; Evidence of Success; Evidence of Meaningfulness; Conclusions. It has no Limitations, Methods or Appendix section. It asks for "a few data records" in Input Data, the metric and **why it was chosen** plus "at least 1 result demonstrating how you tuned the hyper-parameters" in Evidence of Success, and Conclusions in **one paragraph** with 1–2 next steps. `plan.md` and D-026 use other section names ("flights, prediction and evaluation sections, the introduction, conclusions and limitations"). `gh repo view` (2026-12-16): `mohammedarmaan/Flight_delay_predictor` is **private**. Delay rate by split (delayed flights in `transactions.parquet` ÷ rows in `features.parquet`, both logged): train 2,054,055 / 8,973,521 = 22.9%, validation 321,692 / 1,430,251 = 22.5%, test 427,592 / 1,547,777 = 27.6% (Armaan's review; a label count only, no test scores).
- **Proposal:**
  1. **Sections:** the report uses the template's seven headings, word for word and in order, and no other top-level section except the appendix in item 4. Problem, Evidence of Success and Evidence of Meaningfulness each have two subsections, **Prediction** and **Pattern mining**, in that order.
  2. **What goes where** (the requirements checklist; Step 6 is done when every row is met):

     | Section | Content | Source |
     |---|---|---|
     | Team Members and Github Link | Achintya Shah, Mohammed Armaan; repo link (item 6) | — |
     | Project Overview | one short paragraph on topic and goals; 1–2 short paragraphs of highlights (final model's test scores vs. baselines; 2–3 highlight rules); about half a page | test log, `rules.parquet` |
     | Input Data | BTS flights (period, top-30 origins, exclusions and counts), NOAA LCDv2 weather, holidays; the features built from them, **including the flight features** (previous leg, congestion, schedule and turnaround, D-012, D-020) and the weather and holiday features (D-019); the transactions; **sample records**, including the features records (item 5) | Steps 1–3 logs; D-019, D-020, D-022 |
     | Problem | Prediction: `ArrDel15` at scheduled departure − 2 h, time split. Pattern mining: rules for delay cause and severity among delayed flights | proposal |
     | Evidence of Success: Prediction | F1, PR-AUC, ROC-AUC and **why** (about 22% of validation flights are delayed, so accuracy misleads; PR-AUC focuses on the delayed class; threshold on validation); validation and test scores vs. both baselines, each PR-AUC read against its own split's delay rate (item 3); tuning result | D-006, D-023, D-024; M1, M5; `train_complexity_curves` |
     | Evidence of Success: Pattern mining | support, confidence, lift, leverage, conviction and why; rule counts; tuning result | D-025; F1, F9; F4 |
     | Evidence of Meaningfulness: Prediction | no significant over- or underfitting (curves, gaps); per-group quality; confusion matrix; how the 20 + 20 flights were picked and what they show | `train_size_curves`, M5, M6, M9, D-028 items 3–5, M7 |
     | Evidence of Meaningfulness: Pattern mining | interestingness; which rules can be dropped without losing much (lift and parent pruning); stability; Armaan's Step 5 findings (10 transactions behind top rules, contradictions between related rules) | F1–F3, F5–F8; Step 5 findings |
     | Conclusions | one paragraph: main achievements and 1–2 next steps | — |

  3. **Limitations and notes** (from `plan.md` Step 6), placed where they qualify a result:
     - Weather is observed at the cutoff, not forecast → Evidence of Meaningfulness: Prediction (with the false negatives); forecast weather as a next step in Conclusions.
     - Same-day schedule changes are not visible → Evidence of Meaningfulness: Prediction.
     - Only the top-30 airports → Input Data.
     - Test covers only spring and summer (D-023 item 5) → Evidence of Meaningfulness: Prediction (per-group by season).
     - Test scores are the honest estimate, validation scores optimistic (D-024 item 6). Test also has a higher delay rate than validation (27.6% vs. 22.5%), which raises the PR-AUC of every model, including the always-on-time baseline (PR-AUC = delay rate); so test and validation PR-AUC are each read against their own baseline, not compared raw → Evidence of Success: Prediction.
     - The 0.03 confidence floor drops 1 rule; lift and the parent margin do the pruning → Evidence of Success: Pattern mining.
     - The absolute 0.05 stability band is loose for rare consequents (`Wx=Rain → Cause=Weather` −26% relative, `Carrier=OO → Severity=180+` +44%) → Evidence of Meaningfulness: Pattern mining.
  4. **Appendix:** one section after Conclusions, titled "Appendix: supporting figures", holding only the figures D-027 and D-028 place there (F2, F4, F7, F9; M2, M3, M4, M8), each referenced from the section it supports. Exception: F4 (mining tuning) moves to the main text, because the template asks for a tuning result in Evidence of Success. D-027 item 6 and D-028 item 6 are read with this change.
  5. **Sample records** (`src/analysis/sample_records.py`, Achintya's folder): writes `logs/sample_records_<YYYYmmdd-HHMM>.log` with 3 rows each from `flights_clean`, `weather_hourly`, `features`, `transactions` and `rules` (kept highlights), training period only, picked with seed 6220, and at most 8 columns per table (shown transposed if wider) so no line is too long. The `features` records are shown as two tables: the flight features and the weather and holiday features. Reads the files only; no change to Armaan's code or outputs. Tests: deterministic with the seed, no test-month rows, line width ≤ 100 characters.
  6. **Repository access for the graders:** the repo is made **public** when the final commit is pushed (after the timeline is untracked, CLAUDE.md rule 10), so the link in the report works for anyone. Data, models and logs are gitignored and stay private. Armaan, as the repo owner, makes the change.
  7. **Armaan's review scope** (replaces the section names in D-026 rev 1 item 3, same intent): before the report is final, Armaan reads and agrees to Project Overview (the prediction claims), Input Data (the flights part, including the flight features and the features sample records), Problem: Prediction, Evidence of Success: Prediction, Evidence of Meaningfulness: Prediction, the Evidence of Meaningfulness: Pattern mining text that reports his Step 5 findings, Conclusions, and every limitation from item 3 wherever it lands.
  8. **After approval:** update `plan.md` Step 6 (the table in item 2 as the checklist, the item 3 placement, the item 7 review scope) and the `CLAUDE.md` roles paragraph (item 7 wording). Each person updates their own timeline section.
- **Alternatives:**
  - (1) Our own structure (Introduction, Methods, Results, Limitations): reads like a paper, but the template asks for its own format and deducts points otherwise.
  - (3) A separate Limitations subsection inside Conclusions: keeps them together, but the template asks for Conclusions in one paragraph.
  - (4) Use the appendix only if the course staff allow it (revision 1): safest against a strict reading of the format, but both members chose not to wait on the staff.
  - (4) No appendix and no figures beyond the main text: strictest, but the uncertainty and sensitivity evidence would not be reachable from the report.
  - (6) Add the course staff as collaborators instead of making the repo public: keeps it private, but needs their GitHub usernames and fails for anyone else given the link.
  - (5) Hand-copied records in the report: quicker, but not regenerable (Step 6: "all figures can be regenerated from scripts").
- **Approved by:** [x] Achintya (2026-12-16) [x] Armaan (2026-12-16, revision 2; repo already made public on 2026-12-16, so item 6's "at the final commit" is already met)
- **Applied (2026-12-16):** item 8 done: `plan.md` Step 6 (checklist, limitation placement, review scope, structure) and the `CLAUDE.md` roles paragraph. Item 6 is already met: Armaan made the repo public on 2026-12-16, before the final commit.

### D-030: Measure how much the final model relies on the tail-linked previous-leg features (validation only)
- **Status:** APPROVED (2026-12-16)
- **Scope:** a validation-only ablation of the final LightGBM, to quantify a limitation raised in Step 5. It adds findings about Armaan's model, so it needs **both** approvals (CLAUDE.md rule 2; not covered by the D-026 item 6 exception). The final model, its threshold, the test predictions and every test number stay as they are. The test set is not read.
- **Evidence:**
  - Step 5 SHAP (`logs/shap_analysis_20261216-1953.log`): `sched_turnaround_min` is the top feature by mean |SHAP| (0.430), `prev_leg_status` 2nd (0.394), `prev_leg_known_delay_min` 4th (0.347).
  - Negative scheduled turnaround: 1.5% of training flights, 94.0% of them delayed, against 21.3% of the other flights with a previous leg (21.8% including `no_prev_leg`; wording corrected 2026-12-16 at Armaan's request, the numbers are unchanged) (Achintya, checked by Armaan).
  - Armaan's caveat (2026-12-16): the previous-leg link (D-012) is keyed on BTS `tail_number`, the aircraft that actually flew. A negative turnaround is most likely a same-day aircraft swap, and the data can't show whether the swap was decided before or after the cutoff. So part of the signal of all three previous-leg features may come from after the cutoff (CLAUDE.md rule 5). The D-020 figure (97.8%) is circular and is not used as evidence.
  - Armaan's `fit_model` hard-codes the full feature list (`P.FEATURE_COLUMNS`, `P.STRING_IDX`), so a refit with fewer features needs a mirror of its LightGBM branch.
- **Proposal:**
  1. **Three refits of the final LightGBM**, each on all 8,973,521 training rows with the final settings: `lgbm_params(255, 3000)`, imported unchanged; early stopping on validation PR-AUC, at most 3,000 rounds, patience 100, as in D-024.
     - **A, control:** all 56 features. It must reproduce the bundle's validation score hash (3d3142c3…310f). That proves the mirror equals Armaan's `fit_model`, and the run stops otherwise.
     - **B, without `sched_turnaround_min`** (55 features).
     - **C, without all three tail-linked features** (`prev_leg_status`, `prev_leg_known_delay_min`, `sched_turnaround_min`; 53 features). This is an upper bound on how much the model leans on the tail link.
  2. **Measures, on validation only:**
     - PR-AUC, ROC-AUC, and F1 at each refit's own validation-chosen threshold (`choose_threshold`); also F1 at the frozen 0.2731;
     - the best iteration;
     - paired bootstrap 95% intervals of the differences B − A and C − A (1,000 resamples of validation rows, the same resample for every model, seed 6220);
     - ROC-AUC by departure hour and by `prev_leg_status` for A, B and C, to see where the loss falls.
  3. **Interpretation, fixed before the run:**
     - If B loses ≤ 0.01 validation PR-AUC against A, the report keeps the headline, with the caveat as a limitation and B's numbers as support.
     - If B loses more, the report says the model's lead partly rests on a feature that may carry post-cutoff information, and gives B's validation numbers next to the final model's.
     - C is reported either way, as the bound.
     - **No refit becomes the final model,** and none is scored on test: choosing a model after the test run would break the single test run (D-024 item 6). The ablation only measures; it never selects.
  4. **Code and outputs:** `src/analysis/ablation.py` (Achintya's folder) imports Armaan's `lgbm_params`, `to_matrix`, `choose_threshold` and `metrics` without changing them. The validation rows are read with `guard_not_test`. Its only output is `logs/ablation_<YYYYmmdd-HHMM>.log`, plus one appendix figure, `reports/figures/model_m10_ablation.png` (validation PR-AUC and ROC-AUC for A, B and C with the paired intervals). No model file is saved. Run time about 40 minutes (three fits of about 12 minutes each).
  5. **Tests:** column subsetting keeps the categorical indices correct; on synthetic data the mirror gives the same booster scores as `fit_model` with all features; the paired bootstrap is reproducible and its interval contains the point difference; no test row is read.
  6. **After the run:** the results go into `findings.md` F-5 and F-7 (Achintya's section, for Armaan's agreement) and into the report's Evidence of Meaningfulness: Prediction, as D-029 item 3 places limitations.
- **Alternatives:**
  - (1) Keep it as a limitation only (Armaan's suggestion): no run, but the report could only say the strongest feature "may" use post-cutoff information, with no size attached.
  - (1) Only set negative turnarounds to missing: narrower, but a swap can also change `prev_leg_status` without a negative turnaround, so C is still needed for the bound.
  - (1) Replace the column with missing values instead of dropping it, to reuse `fit_model` unchanged: no mirror needed, but the dead column still takes a slot in LightGBM's 80% feature sampling, which slightly handicaps B and C.
  - (3) Score B and C on test: rejected; it would be a second look at the test set.
  - (1) Retrain all four model types without the features: much longer, and only the final model's reliance matters for the report.
- **Addition (2026-12-16), Armaan's note 1, agreed by Achintya:** a fourth refit **A′**: all 56 features with seed 6221 instead of 6220. It is compared with A in the same paired bootstrap, to measure the fitting noise from LightGBM's 80% feature and bagging sampling, which the bootstrap does not cover. Validation only, about 12 more minutes; nothing else changes.
- **Approved by:** [x] Achintya (2026-12-16) [x] Armaan (2026-12-16; notes: (1) `feature_fraction` and `bagging_fraction` are 0.8, so dropping a column changes the random draws and B − A includes fitting noise the paired bootstrap does not cover. Achintya added a fourth refit at my request, **A′: all 56 features, seed 6221**, through the same paired bootstrap, so A′ − A is logged next to B − A and C − A (about 52 min in all). (2) C bounds how much the model relies on the tail link, not how much it leaks, because it also removes delay information known at the cutoff; the prev-leg-late baseline uses the same tail link. The findings and the report say both. (3) 0.01 is about half the forest–LightGBM validation PR-AUC gap (0.018) and well above the spread across the LightGBM grid settings (0.0014).)
