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
| 2026-12-12 | Armaan | 1 | `python -m pytest -q` | 72 passed, 1 skipped | Added tests/test_flights_clean.py (17 tests for D-003, D-004, D-011, D-012, D-014 rules), drafted ahead of src/flights/clean.py; the module is skipped until clean.py exists. Python 3.9.6 |
| 2026-12-12 | Armaan | 1 | `python -m pytest -q -W error::FutureWarning` | 112 passed | src/flights/clean.py and src/utils/airports.py written (D-016). tests/test_flights_clean.py now runs: 17 earlier tests plus 15 D-016 tests (17 cases); new tests/test_airports.py (6). Python 3.9.6 |
| 2026-12-13 | Armaan | 1 | `python -m pytest -q` and `python -m src.weather.clean` on `origin/s1-weather-clean` @ 3206bf0 (run from a scratch copy, Armaan's data) | 116 passed; match | Cross-machine check of D-015 rev 4: manifest match; K = 1,047,026; 820,578 METAR; 61 duplicates; 820,517 reports; 1,967 filled and 1,715 missing hours; 701,550 rows; coverage min 96.91% (FLL). All equal to Achintya's run. Python 3.9.6 |
| 2026-12-13 | Armaan | 1 | `python -m pytest -q` and `python -m src.flights.clean` on s1-flights-clean (D-017 added) | 113 passed; run OK | New test: row with no flight number dropped from both files. Full run: flights_all 18,809,410, flights_clean 11,951,549 (both as D-017 expected); 1 no-flight-number row dropped (F9 MIA->ATL 2024-08-25), 1 key duplicate, 1 null ArrDel15. Python 3.9.6 |
| 2026-12-13 | Armaan | 1 | `python -m pytest -q` and `python -m src.weather.clean` on `origin/s1-weather-clean` @ cb255cc (scratch copy, Armaan's data) | 117 passed; match | Recheck after the logging commit: content hash 88ae7a2c06f5f8b500855f2e7dcb4e307d5d6ee30b4f42c0c676c1bd8af98872; wind group 79,539 gust and 73,523 direction hours; K 1,047,026 -> 820,578 METAR -> 820,517; 1,967 filled; 701,550 rows; FLL 96.91%. All equal to Achintya's run. Python 3.9.6 |

## Reproducibility targets (from the proposal)

| Quantity | Expected |
|---|---|
| Total flights, Jan 2024 – Aug 2026 | 18,809,412 |
| Flights at top-30 origins | 12,185,464 |
| Weather records | 1,100,569 |
