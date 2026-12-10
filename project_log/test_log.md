# Test log

| Date | Who | Step | What was tested (command) | Result | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | Achintya | 0 | `python -m pytest -q` (tests/test_schemas.py) | 63 passed | First run. Schema structure, UTC dtypes, output folders, and validate() accept/reject cases. Python 3.9.6, pytest 8.4.2 |
| 2026-12-07 | Achintya | 0 | `python -m src.utils.raw_summary` | match | N = 18,809,412, M = 12,185,464, K = 1,100,569. All three match the targets below. Achintya's machine |
| 2026-12-08 | Achintya | 0 | `python -m pytest -q` (tests/test_schemas.py) | 65 passed | After the metric-units fix to weather columns (D-014). Added the metric-units test (2 cases) |
| 2026-12-10 | Achintya | 0 | `python -m pytest -q` | 72 passed | After the D-014 review fixes: sort check compares values (2 new tests), key-role test (5 cases) |

## Reproducibility targets (from the proposal)

| Quantity | Expected |
|---|---|
| Total flights, Jan 2024 – Aug 2026 | 18,809,412 |
| Flights at top-30 origins | 12,185,464 |
| Weather records | 1,100,569 |
