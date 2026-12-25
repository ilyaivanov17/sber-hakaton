# M18 vs M20 nested Source-CV post-hoc error analysis

**Status:** COMPLETE — descriptive source-only audit; no training, model selection, or tuning.

## Protocol and integrity

- Protocol: nested_pack_date_grouped_3fold_v1; 72 outer runs/model; 16,737 outer-test source prediction rows/model.
- Exact M18/M20 prediction-key parity: PASS; exact true-class parity: PASS.
- M18 and M20 source metric run keys match predictions and each other.
- Saved per-run metrics reproduced from predictions; confusion matrices exact; maximum scalar difference 5e-07 across 1440 checks.
- Outer TEST selection flag is false for every run. Source gate audits show target unused.
- No target evaluation IDs, target features, target labels or target metric artifacts are inputs to this script.

## Overall equal-run metrics

| Model | Mean BACC | Mean accuracy | Mean macro-F1 |
|---|---:|---:|---:|
| M18 | 0.587424 | 0.579619 | 0.557488 |
| M20 | 0.590809 | 0.581826 | 0.561899 |
| Δ M20−M18 | +0.003385 | +0.002207 | +0.004412 |

M20 has higher BACC in 34/72 outer run/seed rows, lower BACC in 38/72, and ties in 0/72.

## Per Pack × direction × held-out date

| Pack | Direction | Test date | Δ BACC | Δ macro-F1 | M20-only wins | M18-only wins |
|---|---|---|---:|---:|---:|---:|
| Pack_1 | A_to_B | 2026-10-06 | +0.018731 | -0.001651 | 33 | 23 |
| Pack_1 | A_to_B | 2026-10-07 | -0.036474 | -0.021153 | 87 | 130 |
| Pack_1 | A_to_B | 2026-10-08 | +0.012229 | +0.027094 | 54 | 45 |
| Pack_1 | B_to_A | 2026-10-06 | +0.018954 | +0.018915 | 21 | 13 |
| Pack_1 | B_to_A | 2026-10-07 | -0.003825 | -0.009180 | 76 | 89 |
| Pack_1 | B_to_A | 2026-10-08 | -0.011607 | -0.001932 | 22 | 36 |
| Pack_2 | A_to_B | 2026-10-12 | +0.036355 | +0.043728 | 40 | 22 |
| Pack_2 | A_to_B | 2026-10-13 | -0.010829 | +0.009029 | 59 | 67 |
| Pack_2 | B_to_A | 2026-10-12 | -0.015860 | -0.018483 | 29 | 37 |
| Pack_2 | B_to_A | 2026-10-13 | +0.012560 | +0.012297 | 37 | 27 |
| Pack_3 | A_to_B | 2026-10-16 | +0.001512 | -0.000198 | 15 | 16 |
| Pack_3 | A_to_B | 2026-10-17 | +0.019998 | +0.021826 | 50 | 26 |
| Pack_3 | A_to_B | 2026-10-18 | -0.025212 | -0.021033 | 41 | 66 |
| Pack_3 | A_to_B | 2026-10-19 | +0.046986 | +0.047757 | 40 | 10 |
| Pack_3 | B_to_A | 2026-10-16 | -0.007181 | -0.008801 | 6 | 7 |
| Pack_3 | B_to_A | 2026-10-17 | +0.044969 | +0.052084 | 86 | 31 |
| Pack_3 | B_to_A | 2026-10-18 | -0.002897 | -0.006502 | 39 | 43 |
| Pack_3 | B_to_A | 2026-10-19 | -0.023026 | -0.011664 | 30 | 47 |
| Pack_4 | A_to_B | 2026-10-19 | -0.009637 | -0.014697 | 6 | 8 |
| Pack_4 | A_to_B | 2026-10-20 | +0.020668 | -0.003233 | 55 | 50 |
| Pack_4 | A_to_B | 2026-10-21 | +0.022913 | +0.023254 | 65 | 44 |
| Pack_4 | B_to_A | 2026-10-19 | +0.021391 | +0.017787 | 9 | 6 |
| Pack_4 | B_to_A | 2026-10-20 | -0.026906 | -0.027624 | 40 | 62 |
| Pack_4 | B_to_A | 2026-10-21 | -0.022563 | -0.021744 | 34 | 49 |

## Equal-weight mean-run class recall by direction

| Direction | True class | M18 recall | M20 recall | Δ recall |
|---|---|---:|---:|---:|
| A_to_B | air | 0.9336 | 0.9526 | +0.0190 |
| A_to_B | Analyte_1 | 0.3722 | 0.3894 | +0.0172 |
| A_to_B | Analyte_2 | 0.4495 | 0.4617 | +0.0122 |
| A_to_B | Analyte_3 | 0.7020 | 0.7029 | +0.0009 |
| A_to_B | Analyte_4 | 0.6397 | 0.6564 | +0.0167 |
| A_to_B | Analyte_5 | 0.3533 | 0.3569 | +0.0037 |
| A_to_B | Analyte_6 | 0.4595 | 0.4465 | -0.0130 |
| B_to_A | air | 0.9019 | 0.9100 | +0.0081 |
| B_to_A | Analyte_1 | 0.4686 | 0.4382 | -0.0304 |
| B_to_A | Analyte_2 | 0.5415 | 0.5273 | -0.0142 |
| B_to_A | Analyte_3 | 0.6332 | 0.6112 | -0.0220 |
| B_to_A | Analyte_4 | 0.6596 | 0.6614 | +0.0018 |
| B_to_A | Analyte_5 | 0.4645 | 0.4941 | +0.0296 |
| B_to_A | Analyte_6 | 0.6447 | 0.6626 | +0.0179 |

## Equal-weight mean-run class recall by Pack × direction

See class_recall_by_pack_direction.csv for every Pack/direction/class cell; class_recall_by_pack_direction_date.csv breaks it down by held-out date.

## Most frequent paired prediction transitions

| True class | M18 prediction | M20 prediction | Paired outcome | Rows |
|---|---|---|---|---:|
| air | air | air | both_correct | 2277 |
| Analyte_3 | Analyte_3 | Analyte_3 | both_correct | 1519 |
| Analyte_4 | Analyte_4 | Analyte_4 | both_correct | 1248 |
| Analyte_6 | Analyte_6 | Analyte_6 | both_correct | 1226 |
| Analyte_2 | Analyte_2 | Analyte_2 | both_correct | 1148 |
| Analyte_1 | Analyte_1 | Analyte_1 | both_correct | 939 |
| Analyte_5 | Analyte_5 | Analyte_5 | both_correct | 829 |
| Analyte_6 | Analyte_5 | Analyte_5 | both_wrong | 394 |
| Analyte_2 | Analyte_4 | Analyte_4 | both_wrong | 373 |
| Analyte_4 | Analyte_2 | Analyte_2 | both_wrong | 369 |
| Analyte_5 | Analyte_6 | Analyte_6 | both_wrong | 337 |
| Analyte_1 | Analyte_3 | Analyte_3 | both_wrong | 249 |
| Analyte_2 | Analyte_5 | Analyte_5 | both_wrong | 242 |
| Analyte_1 | Analyte_5 | Analyte_5 | both_wrong | 225 |
| Analyte_6 | Analyte_1 | Analyte_1 | both_wrong | 203 |
| Analyte_5 | Analyte_2 | Analyte_2 | both_wrong | 200 |
| Analyte_1 | Analyte_6 | Analyte_6 | both_wrong | 170 |
| Analyte_2 | Analyte_3 | Analyte_3 | both_wrong | 162 |

## Interpretation guard and next step

These are outer-test source-CV diagnostics of already completed experiments. They are not independent new validation data and must not be used for iterative hyperparameter/class-weight selection. Use them only to identify one broad, predeclared mechanism to test in a new source-only inner-validation protocol. Any M21 choice and all fitting/selection must be driven by source TRAIN/inner validation, not outer TEST results and never target labels. No gate sweep, M21 training, or production M0 change was performed.

Detailed outputs: source_cv_aggregate_comparison.csv, pack_direction_date_metrics.csv, class_recall_by_pack_direction_date.csv, class_recall_by_pack_direction.csv, global_class_recall_mean_run.csv, confusion_by_pack_direction_date.csv, paired_prediction_transitions.csv, and metric_reproduction_checks.csv.
