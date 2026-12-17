# CS 6220 Project: Flight Delay Prediction and Delay-Pattern Mining

Team: **Achintya Shah** and **Mohammed Armaan**. Both use Claude Code on their own machines and share code through GitHub.

At the start of every session, if the user hasn't said who they are, ask: "Am I working with Achintya or Armaan?" Your rules about file ownership depend on the answer.

## Project summary (from the approved proposal)

- **Prediction task:** binary classification of `ArrDel15` (arrival 15+ min late).
- **Cutoff:** predictions are made at `cutoff_ts` = scheduled departure − 2 hours. The cutoff is anchored to the *scheduled* departure, not the actual one. Every feature must be computable from information available at or before `cutoff_ts`.
- **Data:** BTS Reporting Carrier On-Time Performance, Jan 2024 – Aug 2026, top-30 origin airports. NOAA LCDv2 hourly weather for the same airports.
- **Exclusions:** cancelled and diverted flights are dropped. Post-departure fields are never features: actual dep/arr times, DepDelay, taxi times, wheels off/on, ArrDelay, and all delay-cause columns.
- **Split (by time, never random):** train Jan 2024 – Dec 2025, validation Jan – Apr 2026, test May – Aug 2026. The test set is evaluated once, at the end.
- **Models:** baselines (always on-time; delayed-if-previous-leg-late) → logistic regression → decision tree → random forest → LightGBM. The decision threshold is chosen on validation.
- **Metrics:** F1, PR-AUC, ROC-AUC. Overfitting is checked with learning curves and train vs. validation gaps. Per-group test analysis by carrier, airport, season, and hour.
- **Rule mining:** each delayed flight is a transaction of discretized items. Run FP-Growth with consequents restricted to delay cause or severity. Delay-cause columns are allowed here, and only here. Rank rules by support, confidence, lift, leverage, and conviction. Prune a rule unless its lift > 1 and it beats every more general parent rule by a set margin.

## Ownership

| Track | Owner | Files |
|---|---|---|
| Weather cleaning, weather and holiday features | Achintya | `src/weather/` |
| Transactions and rule mining | Achintya | `src/mining/` |
| Flights cleaning, flight features | Armaan | `src/flights/` |
| Split, baselines, models, evaluation | Armaan | `src/model/` |
| Step 5 model analysis (per-group reports, SHAP, predictions) | Achintya | `src/analysis/` |
| Shared contract and utilities | Both (changes need a decision) | `src/schemas.py`, `src/utils/` |
| Feature assembly | Both | `src/build_features.py` |

Steps 5 and 6 (D-026 rev 1): Achintya does the Step 5 model analysis, Armaan does the Step 5 rules cross-check, and each agrees to the other's findings. Achintya drafts the whole report, which follows the course template's sections (D-029); before it is final, Armaan reviews the prediction parts of Project Overview, Input Data, Problem, Evidence of Success and Evidence of Meaningfulness, the mining Meaningfulness text with his Step 5 findings, Conclusions and the limitations (D-029 item 7; full list in `plan.md` Step 6). Both write and record the video.

Only edit files in the current user's track. If a change is needed in the other person's files, don't make it. Add it under "Requests" in `project_log/progress.md` and tell the user.

## Rules

1. **Git: read-only.** You may run `git status`, `git diff`, `git log`, and `git branch`. Never run `git add`, `commit`, `push`, `pull`, `merge`, `rebase`, `reset`, `stash`, or `checkout`. When the user asks for commit commands, print them as a code block:
   - confirm the branch,
   - `git add` with explicit paths (never `git add .` or `-A`),
   - `git commit -m "<type>(<scope>): <summary>" -m "<body>"`, using conventional commit types (feat, fix, data, test, docs, refactor, chore). Keep it short: a summary of 50 characters or fewer, and a body of one short line (or none) before the attribution line. Details belong in the PR description and the project logs, not the commit,
   - `git push origin <branch>`,
   - a one-line PR title and description.
2. **No silent decisions.** Anything that changes data handling, features, splits, metrics, schemas, folder layout, or the other person's work is a decision. Write it in `project_log/decisions.md` as PROPOSED and stop. Implement it only after the user confirms that **both** members approved. Then mark it APPROVED with the date.
   - **Exception (D-026 item 6), from Step 5 on:** Achintya's own analysis choices (e.g. the SHAP library and sample size, figures, new schemas for Achintya's own outputs) are still written in `decisions.md`, but are APPROVED when Achintya approves; the entry says `Approved by: [x] Achintya (date) — Armaan's approval not needed (D-026)`. Still both: findings or report text about Armaan's models or the flight data; anything that changes Armaan's files or outputs; any change to an existing schema, `src/utils/` or `src/build_features.py`; anything about the video.
3. **One step at a time.** Work only on the current step in `project_log/progress.md`. The tasks, done-criteria, and expected decisions for each step are in `project_log/plan.md`; read that step's section before starting. When it's done:
   - summarize what changed,
   - update `progress.md`,
   - append test results to `test_log.md`,
   - offer the commit commands.
   Don't start the next step.
4. **Schemas are the contract.** `src/schemas.py` defines every handoff file's columns and dtypes. Every pipeline script validates its output against it before writing. Changing a schema is a decision (rule 2).
5. **Leakage guard.** Any feature built from time-varying data (weather, previous legs, congestion) may only use records with timestamp ≤ `cutoff_ts`. Each such feature needs a test that proves this.
6. **Timestamps.** All stored timestamps are UTC. Convert at cleaning time and keep the original local value only if it's needed.
7. **Data.** Never modify `data/raw/` or `data/weather/`. Write outputs as parquet to `data/clean/`, `data/features/`, or `data/mining/`. Scripts must be deterministic (fixed seeds, sorted outputs) so either teammate can regenerate any file from the committed code.
8. **Tests.** Use pytest in `tests/`. After every test run, append a row to `project_log/test_log.md`.
9. **Run logs.** Pipeline scripts write full logs to `logs/<script>_<YYYYmmdd-HHMM>.log` (gitignored). Add a one-line summary with row counts to `project_log/progress.md`.
10. **Timeline.** `project_log/timeline.md` is the live sync board and the single source of "who is doing what now".
    - **Your section only.** Edit only the current user's section (Now, Next, Waiting on, their Log, and their column in the Schedule table). Never edit the other person's section.
    - **When to update it:** when a task starts, when it moves to review, when it's merged, and when a blocker appears or clears. Always refresh "Last updated".
    - **Current step block:** change it only when the user says a step is closing.
    - **Commit it with the work.** Include `timeline.md` in every set of commit commands where it changed.
    - **Final commit.** When the user says the project is finished and asks for the final commit commands, untrack the timeline but keep the local copy:
      ```
      echo "project_log/timeline.md" >> .gitignore
      git rm --cached project_log/timeline.md
      git add .gitignore
      git commit -m "chore: final submission, untrack timeline"
      git push origin main
      ```
      Warn the user that the other teammate's local copy is deleted when they pull this commit, so they should copy it elsewhere first. The file also remains visible in earlier commits.

## Layout

```
scripts/        download scripts
src/            pipeline code (see ownership)
tests/
notebooks/      exploration only; clear outputs before committing
project_log/    plan.md, timeline.md, decisions.md, test_log.md, progress.md  (committed)
reports/figures/
data/  logs/  models/   (gitignored)
```
