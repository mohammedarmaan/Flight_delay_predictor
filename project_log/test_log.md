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

## Reproducibility targets (from the proposal)

| Quantity | Expected |
|---|---|
| Total flights, Jan 2024 – Aug 2026 | 18,809,412 |
| Flights at top-30 origins | 12,185,464 |
| Weather records | 1,100,569 |
