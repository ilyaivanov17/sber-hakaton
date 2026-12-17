# EXP-005 — Acquisition Session Integrity Audit

**Status:** implementation prepared; full run pending on the user's local raw dataset.  
**Purpose:** test whether current leave-one-calendar-date-out folds separate temporally independent acquisition groups.

## Hypothesis

One or more Pack datasets may contain continuous acquisition runs crossing midnight. If so, a calendar-date split may put nearby measurements from the same operational acquisition run into TRAIN and TEST. This is a validation-independence risk to investigate, not proof of leakage.

## Inputs

- Local raw CSV files referenced by `reports/baseline/measurement_manifest.csv`.
- `reports/baseline/fold_assignments.csv`.
- Only each raw CSV's `Timestamp` column is read. Raw channel values are not loaded.
- Unix Timestamp units are inferred from magnitude (or can be forced to seconds/milliseconds). UTC strings are absolute-time renderings; filename dates remain split metadata.

## Outputs

Created under `reports/exp005_session_integrity/`:

- `measurement_intervals.csv`: A/B start/end, duration, overlap/gap, invalid/duplicate/non-monotonic timestamp counts.
- `chronology_gaps.csv`: gaps between consecutive paired measurement intervals, sorted by actual Timestamp.
- `candidate_sessions.csv`: operational time-gap groups at 15/30/60 minutes, with date and class coverage.
- `fold_session_overlap.csv`: candidate groups represented in both TRAIN and TEST within a fold.
- `embargo_summary.csv`: per-fold training rows removed when their paired interval lies within 30/60 minutes of any TEST interval; TEST is unchanged; class coverage is reported.
- `measurement_errors.csv`: failed input files and reasons.
- `report.md`: aggregate results and caveats.

## Definitions

A paired measurement interval is the union of Sensor A and Sensor B raw timestamp spans. Consecutive rows are sorted by pair start time. A new candidate session starts only when the current paired interval begins more than the chosen threshold after the running end of the current group.

Candidate groups are time-gap constructs only. They are not asserted to be physical experiment/session identities.

Embargo distance is the minimum temporal separation between a TRAIN paired interval and all TEST paired intervals in the same fold. TRAIN samples at distance less than or equal to the threshold are marked for removal. The audit reports whether all six TRAIN classes remain; it does not train a model.

## Commands (Windows CMD)

```cmd
py -m py_compile scripts\mox_exp005_session_integrity.py
py -m unittest tests.test_exp005_session_integrity -v
py scripts\mox_exp005_session_integrity.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --out reports\exp005_session_integrity
```

The full run must report:

- 2,439 eligible measurements;
- 2,439 A/B intervals successfully extracted;
- 0 errors;
- session summary rows for 15, 30 and 60 minute thresholds;
- 12 folds represented in overlap and embargo summaries.

Do not upload raw CSV files. The audit is metadata-only.

## Decision rules

- A candidate group crossing filename dates and appearing in both TRAIN and TEST is evidence that the current fold splits that operational time-gap group.
- This is not sufficient to conclude physical session leakage. Confirm the true acquisition-session definition using device logs, experiment metadata, or organizer clarification.
- If embargo removes a class from TRAIN, that embargo setting cannot be used as a valid six-class fold without changing the protocol and explicitly documenting that limitation.
- Do not replace the primary folds until the physical session definition and organizer evaluation rules are confirmed.
