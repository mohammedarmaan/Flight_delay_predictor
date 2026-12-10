# Timeline (live sync board)

> This file is temporary. It is removed from the repo in the final commit (see CLAUDE.md rule 10).
> **Each person edits only their own section.** The "Current step" block changes only when a step closes, on the merge that closes it. This keeps merge conflicts rare.

**Last updated:** 2026-12-10 by Achintya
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

**Now:** review and approve the `s0-conventions` PR. Then, on `s0-repro`, rerun the download scripts and check row counts against `test_log.md`.
**Next:** review the `s0-setup` PR (schemas and D-010 to D-013). Then Step 1, flights cleaning to `flights_clean.parquet` with `cutoff_ts`, on `s1-flights-clean`.
**Waiting on:** Achintya's `s0-conventions` PR
**Achintya is waiting on me for:** nothing yet (Achintya's Step 2 will need my `cutoff_ts`)

**Log**
- 

---

## Schedule

Status legend: ⬜ not started · 🔄 in progress · 👀 in review · ✅ merged · ⛔ blocked

| Step | Target | Achintya | Armaan | Merged on |
|---|---|---|---|---|
| 0. Setup | Nov 17 – 19 | 👀 | ⬜ | |
| 1. Clean | Nov 19 – 23 | ⬜ | ⬜ | |
| 2. Features | Nov 24 – 27 | ⬜ | ⬜ | |
| 3. Prep | Nov 27 – 30 | ⬜ | ⬜ | |
| 4. Mining | Dec 1 – 7 | ⬜ | ⬜ | |
| 5. Cross-check | Dec 8 – 10 | ⬜ | ⬜ | |
| 6. Report and video | Dec 10 – deadline | ⬜ | ⬜ | |
