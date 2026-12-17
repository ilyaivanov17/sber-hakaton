# EXP-006 — Temporal embargo sensitivity of the baseline

**Status:** implementation prepared; full runs pending locally.  
**Purpose:** measure how baseline scores change when TRAIN samples close in time to TEST intervals are removed.

## Hypothesis

EXP-005 found that multiple calendar-date boundaries occur within seconds/minutes in actual Timestamp time. The existing date folds can therefore put temporally adjacent measurements in TRAIN and TEST. EXP-006 measures sensitivity to local temporal adjacency using 0, 30 and 60 minute TRAIN embargoes.

## Critical limitation

This is **not** session-independent validation. EXP-005 time-gap candidate groups span multiple calendar dates and are not confirmed physical session IDs. A 30/60-minute embargo only removes measurements close to any TEST interval; it does not hold out an entire multi-day campaign/session. Do not claim that it eliminates session leakage.

## Method

For each existing fold:

1. Keep all TEST samples unchanged.
2. For every TRAIN sample, calculate the minimum non-negative time distance between its paired A/B interval and any TEST paired A/B interval.
3. For embargo 30 or 60 minutes, remove TRAIN samples whose minimum distance is less than or equal to that threshold.
4. Refit the exact existing SVC RBF and Dummy_prior models. StandardScaler is fit only on remaining source TRAIN data.
5. Evaluate A→B, B→A, A→A and B→B using the same feature cache, class definitions, folds and metrics.

Run a 0-minute control first. It disables filtering and should reproduce the historical baseline metrics.

## Inputs

- data/processed/baseline_features/ — existing baseline feature cache only.
- reports/baseline/fold_assignments.csv.
- reports/exp005_session_integrity/measurement_intervals.csv.
- configs/baseline_protocol.json.

No raw CSVs are reread, and baseline features are not rebuilt.

## Commands (Windows CMD)

```cmd
py -m py_compile scripts\mox_train_embargo.py tests\test_exp006_embargo.py
py -m unittest discover -s tests -v
py scripts\mox_train_embargo.py --embargo-minutes 0 --out reports\exp006_embargo_00
py scripts\mox_train_embargo.py --embargo-minutes 30 --out reports\exp006_embargo_30
py scripts\mox_train_embargo.py --embargo-minutes 60 --out reports\exp006_embargo_60
```

Each run must produce 96 metric rows, 0 fold errors, and 12 fold sample-count rows.

## Outputs per run

- metrics_by_fold.csv, metrics_summary.csv
- fold_sample_counts.csv
- embargo_exclusions.csv
- confusion_matrix.csv, predictions.csv, fold_errors.csv
- report.md

Keep the three outputs in separate directories. Do not upload predictions or raw data.

## Interpretation

- Compare per-fold and per-Pack results across 0/30/60 minutes in both transfer directions.
- Confirm that the 0-minute control reproduces the historical baseline before interpreting embargo differences.
- A score change shows sensitivity to nearby TRAIN records; it does not prove or disprove dependence on a physical multi-day session.
- Do not change fold_assignments.csv, mox_train_baseline.py, baseline cache or production preprocessing as part of this experiment.
