# Progress

Live status ("who is doing what") lives in `timeline.md`. This file keeps the permanent record.

## Run summaries
<!-- YYYY-MM-DD | who | script | rows in -> rows out | notes -->
- 2026-12-07 | Achintya | src/utils/raw_summary.py | 18,809,412 flights (12,185,464 top-30), 1,100,569 weather rows | raw counts reproduced on Achintya's machine after the D-013 move
- 2026-12-10 | Armaan | src/utils/raw_summary.py | 18,809,412 flights (12,185,464 top-30), 1,100,569 weather rows | raw counts reproduced on Armaan's machine. Needed YEARS = [2024, 2025, 2026] in scripts/download_bts.py, and the Sep 2026 file removed by hand. The script now stops at Aug 2026 (LAST_MONTH)
- 2026-12-11 | Achintya | src/weather/manifest.py --write, src/utils/raw_summary.py | 90 weather files, 1,136,201 rows -> 1,047,026 in window | D-015 rule 7: frozen copy swapped in (old copy kept locally in data/weather_old_achintya/), manifest written and matches Armaan's SHA-256 list, raw_summary: N, M, K all match
- 2026-12-12 | Achintya | src/weather/clean.py | 1,047,026 raw in window -> 820,578 METAR -> 820,517 reports (61 duplicates) -> 701,550 hourly rows (30 x 23,385) | first full run (D-015 rev 3). 1,967 filled and 1,715 missing hours; coverage min 96.91% (FLL), median 99.93%. Output will be regenerated if D-015 revision 4 (wind group) is approved
- 2026-12-12 | Achintya | src/weather/clean.py | 1,047,026 raw in window -> 820,517 reports -> 701,550 hourly rows | final run with D-015 revision 4 (wind group). Same counts and coverage as the first run; only gust and direction changed. Log: logs/weather_clean_20261212-1529.log. Step 1 weather done-criteria met
- 2026-12-13 | Armaan | src/flights/clean.py | 18,809,412 raw -> flights_all 18,809,410 -> flights_clean 11,951,549 | dropped 1 row with no flight number (D-017) and 1 key duplicate; flights_clean drops 233,912 cancelled/diverted and 1 null ArrDel15 (12,185,462 top-30 rows in). Log: logs/flights_clean_20261213-1459.log
- 2026-12-13 | Achintya | src/build_features.py | flights_clean 11,951,549 + flights_all 18,809,410 (10 columns) + weather_hourly 701,550 -> features 11,951,549 x 61 | on `s2-weather-features` @ cfd1a3a (PR #10 merged in). Schema-valid, no never-feature columns. 4.5 min. Content hash d1b3e0ea09c37d9b63bfd794b8cbc9bd3119543b962ef326a8b4483cd61040d1 (same as the dry run). arr_del15 rate 0.2346. Missing share per feature logged (56 columns): gust 82% origin / 90% dest (no gust reported), dest weather ~44.5% (uncovered destinations), dest wind dir 52% / origin 13% (calm or variable), prev-leg numerics 9.2% (no_prev_leg), origin weather 0.18%, crs_elapsed_min 5 rows; all other columns 0. prev_leg_status % matches D-020
- 2026-12-13 | Armaan | src/build_features.py (PR #11 @ cfd1a3a, scratch copy) | flights_clean 11,951,549 + flights_all 18,809,410 (10 columns) + weather_hourly 701,550 -> features 11,951,549 x 61 | cross-machine check, content hash d1b3e0ea…40d1 matches Achintya's. Missing: prev-leg numerics 9.21%, origin weather about 0.18% (gust 82%, wind direction 13%), destination weather about 44.5% (uncovered destinations). Log: logs/build_features_20261213-2257.log

## Requests for the other owner
<!-- YYYY-MM-DD | from -> to | file | what's needed | status -->
- 2026-12-10 | Armaan -> Achintya | src/schemas.py, tests/test_schemas.py (PR #1) | Address D-014 review items 1–4 in decisions.md (PK collision in flights_all, sort-check bug in validate(), dest weather coverage note, key/meta roles) | done 2026-12-10 (fixed in PR #1, checked by Armaan)
