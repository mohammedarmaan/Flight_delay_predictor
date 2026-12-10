# Progress

Live status ("who is doing what") lives in `timeline.md`. This file keeps the permanent record.

## Run summaries
<!-- YYYY-MM-DD | who | script | rows in -> rows out | notes -->
- 2026-12-07 | Achintya | src/utils/raw_summary.py | 18,809,412 flights (12,185,464 top-30), 1,100,569 weather rows | raw counts reproduced on Achintya's machine after the D-013 move
- 2026-12-10 | Armaan | src/utils/raw_summary.py | 18,809,412 flights (12,185,464 top-30), 1,100,569 weather rows | raw counts reproduced on Armaan's machine. Needed YEARS = [2024, 2025, 2026] in scripts/download_bts.py, and the Sep 2026 file removed by hand. The script now stops at Aug 2026 (LAST_MONTH)

## Requests for the other owner
<!-- YYYY-MM-DD | from -> to | file | what's needed | status -->
- 2026-12-10 | Armaan -> Achintya | src/schemas.py, tests/test_schemas.py (PR #1) | Address D-014 review items 1–4 in decisions.md (PK collision in flights_all, sort-check bug in validate(), dest weather coverage note, key/meta roles) | done 2026-12-10 (fixed in PR #1, checked by Armaan)
