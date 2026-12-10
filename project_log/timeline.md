# Timeline (live sync board)

> This file is temporary. It is removed from the repo in the final commit (see CLAUDE.md rule 10).
> **Each person edits only their own section.** The "Current step" block changes only when a step closes, on the merge that closes it. This keeps merge conflicts rare.

**Last updated:** 2026-12-10 by Armaan
**Deadlines:** final report TBD · video TBD

---

## Current step: Step 0 (Setup), Week 1

**Exit gate:** schemas approved · D-010 to D-013 decided · layout applied · raw counts reproduced · `pytest` green
**Open decisions blocking this step:** D-010, D-011, D-012, D-013

---

## Achintya (weather + rule mining)

**Now:** Step 0. The `s0-setup` work is done locally (D-013 layout, `src/schemas.py`, `requirements.txt`, tests: 63 passed). In review as PR #1 (`s0-setup` into `main`). D-014 (schemas v1) needs both approvals.
**Next:** Step 1. Weather cleaning to `weather_hourly.parquet` on `s1-weather-clean`. First, confirm the LCDv2 `DATE` timezone.
**Waiting on:** Armaan to check the D-014 review fixes in PR #1 and approve D-014
**Armaan is waiting on me for:** review of his `s0-repro` PR (after PR #1 merges)

**Log**
- 2026-11-17: set up `CLAUDE.md`, `.gitignore`, and `project_log/`. D-008 and D-009 approved.
- 2026-12-07: pushed the conventions scaffold to `main` (no PR). D-010 to D-013 approved by both (D-012 revised). Step 0 has no open decisions left.
- 2026-12-07: applied the D-013 layout, drafted `src/schemas.py` (D-014 proposed), and added `requirements.txt`, `pytest.ini` and `tests/test_schemas.py`. 63 tests pass. Raw counts reproduced on my machine. Opened PR #1 for review.
- 2026-12-08: checked LCDv2 `DATE` against the data: it is LST with no DST, so D-011 holds (note added). Found that LCDv2 is metric, so the `weather_hourly` columns were renamed in PR #1 (D-014). 65 tests pass.
- 2026-12-10: fixed Armaan's four D-014 review items in PR #1 (key collision handled in Step 1, sort-check bug, dest weather coverage note, key/meta roles). 72 tests pass. Reviewed his `s0-repro` branch: looks good.

---

## Armaan (flights + prediction)

**Now:** Step 0. Raw counts reproduced on my machine (N, M, K match; 65 tests pass) and logged, in review on `s0-repro`. Reviewed `src/schemas.py` (D-014): four items for Achintya in `decisions.md`, including a primary-key collision in `flights_all` and a sort-check bug in `validate()`.
**Next:** Step 1 (once Step 0 closes), flights cleaning to `flights_all.parquet` and `flights_clean.parquet` with `cutoff_ts`, on `s1-flights-clean`.
**Waiting on:** Achintya to merge my `s0-repro` PR into `s0-setup`, then approve D-014 and merge PR #1
**Achintya is waiting on me for:** D-014 approval (Achintya's Step 2 will need my `cutoff_ts`)

**Log**
- 2026-12-10: reran the downloads (set YEARS = [2024, 2025, 2026], removed the extra Sep 2026 file). Raw counts match (18,809,412 / 12,185,464 / 1,100,569). `pytest`: 65 passed. Reviewed D-014 against the raw data and logged four review items.
- 2026-12-10: checked Achintya's D-014 fixes in PR #1 (all four resolved). Merged `origin/s0-setup` into `s0-repro` and resolved conflicts in `test_log.md` and `timeline.md`. `pytest`: 72 passed.
- 2026-12-10: approved D-014 (ticked my box in `decisions.md`).

---

## Schedule

Status legend: ⬜ not started · 🔄 in progress · 👀 in review · ✅ merged · ⛔ blocked

| Step | Target | Achintya | Armaan | Merged on |
|---|---|---|---|---|
| 0. Setup | Nov 17 – 19 | 👀 | 👀 | |
| 1. Clean | Nov 19 – 23 | ⬜ | ⬜ | |
| 2. Features | Nov 24 – 27 | ⬜ | ⬜ | |
| 3. Prep | Nov 27 – 30 | ⬜ | ⬜ | |
| 4. Mining | Dec 1 – 7 | ⬜ | ⬜ | |
| 5. Cross-check | Dec 8 – 10 | ⬜ | ⬜ | |
| 6. Report and video | Dec 10 – deadline | ⬜ | ⬜ | |
