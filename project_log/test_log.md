# Test log

| Date | Who | Step | What was tested (command) | Result | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | Achintya | 0 | `python -m pytest -q` (tests/test_schemas.py) | 63 passed | First run. Schema structure, UTC dtypes, output folders, and validate() accept/reject cases. Python 3.9.6, pytest 8.4.2 |
| 2026-12-07 | Achintya | 0 | `python -m src.utils.raw_summary` | match | N = 18,809,412, M = 12,185,464, K = 1,100,569. All three match the targets below. Achintya's machine |
| 2026-12-08 | Achintya | 0 | `python -m pytest -q` (tests/test_schemas.py) | 65 passed | After the metric-units fix to weather columns (D-014). Added the metric-units test (2 cases) |
| 2026-12-10 | Armaan | 0 | `python -m src.utils.raw_summary` | match | N = 18,809,412, M = 12,185,464, K = 1,100,569. Armaan's machine, Python 3.9.6. Needed YEARS = [2024, 2025, 2026] in download_bts.py and Sep 2026 removed from data/clean |
| 2026-12-10 | Armaan | 0 | `python -m pytest -q` | 65 passed | Python 3.9.6 |
| 2026-12-10 | Achintya | 0 | `python -m pytest -q` | 72 passed | After the D-014 review fixes: sort check compares values (2 new tests), key-role test (5 cases) |
| 2026-12-10 | Armaan | 0 | `python -m pytest -q` | 72 passed | On `s0-repro` after merging `origin/s0-setup` (D-014 review fixes). Also checked on a copy of PR #1: the old sort-bug repro is now rejected, and only primary-key columns have role `key`. Python 3.9.6 |
| 2026-12-10 | Achintya | 0 | `python -m pytest -q` | 72 passed | On `s0-setup` after merging PR #2. Final check before closing Step 0 |
| 2026-12-11 | Achintya | 1 | `python -m pytest -q` | 77 passed | On `s1-weather-clean`. Added tests/test_weather_manifest.py (5 tests: cap matches download script, cap boundary, manifest round trip, changed/missing/extra files, committed manifest = D-015 targets). 1 warning: urllib3 NotOpenSSLWarning (macOS LibreSSL), harmless |
| 2026-12-11 | Achintya | 1 | `python -m src.utils.raw_summary` | match | N = 18,809,412, M = 12,185,464, K = 1,047,026 (in-window, D-015), manifest match. Frozen copy (Armaan's Dec 10 download) swapped in; all 90 SHA-256 match Armaan's list |
| 2026-12-12 | Achintya | 1 | `python -m pytest -q` | 114 passed | Added tests/test_weather_clean.py (37 tests): offsets and LST→UTC, duplicates, report types, window cap, value parsing, present weather (rev 3 cases), routine minute, 3h window and wx_filled, precip never forward-filled, specials ignored. Leakage: brute-force check against past-only reports, and perturbing reports after T leaves earlier hours unchanged. 1 warning (urllib3/LibreSSL) |
| 2026-12-12 | Achintya | 1 | `python -m src.weather.clean` | pass | weather_hourly validates. 701,550 rows (30 × 23,385 hours), one per airport-hour. K: 1,047,026 = manifest → 820,578 METAR → 820,517 after 61 duplicate timestamps. 1,967 filled, 1,715 missing hours. Coverage min 96.91% (FLL), median 99.93%. Snowstorm check: IAH 2025-01-21 (10 snow hours, −2.2 °C) and DCA 2025-01-06 (20 snow hours, intensity 3, 0.4 km visibility, 21.4 mm) look right |
| 2026-12-12 | Achintya | 1 | `python -m pytest -q` | 116 passed | D-015 revision 4 (wind group): 2 new tests (no gust and calm taken from the latest wind report; reports without wind skipped, 3h window respected). 1 warning (urllib3/LibreSSL) |
| 2026-12-12 | Achintya | 1 | `python -m src.weather.clean` | pass | Rerun with revision 4. Same 701,550 rows, K reconciliation and coverage as the first run. Compared with the rev 3 output only gust and direction changed: 79,539 gusts and 73,523 directions from older reports removed (as in the proposal), plus 1 gust and 4 directions changed where the latest value came from a report whose wind speed was `*`. Armaan's independent check: 79,519 and 73,517; the logged counts are to be compared when he runs clean.py |
| 2026-12-13 | Achintya | 1 | `python -m pytest -q` | 117 passed | Added the content-hash test. 1 warning (urllib3/LibreSSL) |
| 2026-12-13 | Achintya | 1 | `python -m src.weather.clean` | pass | Logging only, output unchanged: now logs the revision 4 wind-group counts (79,539 gust, 73,523 direction) and a content hash of weather_hourly (88ae7a2c…8872). Armaan reran 3206bf0 on his machine (2026-12-13): all five counts match (820,578 / 820,517 / 61 / 1,967 / 1,715), 701,550 rows, FLL 96.91%, 116 tests pass |
| 2026-12-13 | Achintya | 1 | `python -m pytest -q` and `python -m src.flights.clean` on PR #4 (`s1-flights-clean` @ d1fdae2, scratch copy, Achintya's raw BTS) | 113 passed; match | Review of Armaan's flights cleaning. flights_all 18,809,410 and flights_clean 11,951,549; every logged count equals Armaan's run (4,142 DJT→PBI, 613,048 next-day arrivals, 974 date line, 10/20 fall-back, 0/8 spring-forward, 22 invalid elapsed, 266 duration mismatches, 1 duplicate, 199,136 cancelled, 34,776 diverted, 1 null ArrDel15). cutoff_ts = sched_dep − 2h and sched_arr > sched_dep on every row. Content hashes: flights_all a5c2b8ec…ec1c06, flights_clean 8108b4bc…9d0aec. Python 3.9.6 |

## Reproducibility targets (from the proposal)

| Quantity | Expected |
|---|---|
| Total flights, Jan 2024 – Aug 2026 | 18,809,412 |
| Flights at top-30 origins | 12,185,464 |
| Weather records in window (LST `DATE` < 2026-09-01T06:00), frozen copy | 1,047,026 (2024 = 393,165, 2025 = 395,433, 2026 = 258,428). Replaced 1,100,569 (whole files, Nov 6 download) under D-015 rule 7 on 2026-12-11. Per-file checksums: `scripts/weather_manifest.csv` |
