# EXP-010 — prediction-level error transition audit

- Predictions checked: **58,536**
- Prediction groups: **288**
- Integrity checks: **879**; errors: **0**
- BA rows reconciled: **288**
- Maximum |Δ Balanced Accuracy|: **0**
- Matched sample pairs per comparison: **195,120** (sum over two model/variant comparisons and folds)

## Balanced Accuracy and sample-level net changes

| Pack | Direction | Model | Variant | Folds | Mean BA | Better/worse/equal folds | Wrong→correct | Correct→wrong | Wrong→different wrong | Net correct |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| Pack_1 | A_to_A | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | A_to_A | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | A_to_A | SVC_RBF | train_top2 | 3 | 0.3565 | 1/2/0 | 51 | 64 | 114 | -13 |
| Pack_1 | A_to_A | SVC_RBF | train_all_scored | 3 | 0.3565 | 1/2/0 | 51 | 64 | 114 | -13 |
| Pack_1 | A_to_B | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | A_to_B | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | A_to_B | SVC_RBF | train_top2 | 3 | 0.1750 | 1/1/1 | 54 | 43 | 156 | +11 |
| Pack_1 | A_to_B | SVC_RBF | train_all_scored | 3 | 0.1750 | 1/1/1 | 54 | 43 | 156 | +11 |
| Pack_1 | B_to_A | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | B_to_A | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | B_to_A | SVC_RBF | train_top2 | 3 | 0.2488 | 2/1/0 | 97 | 65 | 210 | +32 |
| Pack_1 | B_to_A | SVC_RBF | train_all_scored | 3 | 0.2488 | 2/1/0 | 97 | 65 | 210 | +32 |
| Pack_1 | B_to_B | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | B_to_B | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_1 | B_to_B | SVC_RBF | train_top2 | 3 | 0.4127 | 1/2/0 | 65 | 60 | 92 | +5 |
| Pack_1 | B_to_B | SVC_RBF | train_all_scored | 3 | 0.4127 | 1/2/0 | 65 | 60 | 92 | +5 |
| Pack_2 | A_to_A | Dummy_prior | train_top2 | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | A_to_A | Dummy_prior | train_all_scored | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | A_to_A | SVC_RBF | train_top2 | 2 | 0.3016 | 0/2/0 | 19 | 28 | 54 | -9 |
| Pack_2 | A_to_A | SVC_RBF | train_all_scored | 2 | 0.3016 | 0/2/0 | 19 | 28 | 54 | -9 |
| Pack_2 | A_to_B | Dummy_prior | train_top2 | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | A_to_B | Dummy_prior | train_all_scored | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | A_to_B | SVC_RBF | train_top2 | 2 | 0.1667 | 1/0/1 | 41 | 29 | 123 | +12 |
| Pack_2 | A_to_B | SVC_RBF | train_all_scored | 2 | 0.1667 | 1/0/1 | 41 | 29 | 123 | +12 |
| Pack_2 | B_to_A | Dummy_prior | train_top2 | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | B_to_A | Dummy_prior | train_all_scored | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | B_to_A | SVC_RBF | train_top2 | 2 | 0.1777 | 2/0/0 | 32 | 27 | 99 | +5 |
| Pack_2 | B_to_A | SVC_RBF | train_all_scored | 2 | 0.1777 | 2/0/0 | 32 | 27 | 99 | +5 |
| Pack_2 | B_to_B | Dummy_prior | train_top2 | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | B_to_B | Dummy_prior | train_all_scored | 2 | 0.1667 | 0/0/2 | 0 | 0 | 0 | +0 |
| Pack_2 | B_to_B | SVC_RBF | train_top2 | 2 | 0.2462 | 1/1/0 | 20 | 16 | 48 | +4 |
| Pack_2 | B_to_B | SVC_RBF | train_all_scored | 2 | 0.2462 | 1/1/0 | 20 | 16 | 48 | +4 |
| Pack_3 | A_to_A | Dummy_prior | train_top2 | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | A_to_A | Dummy_prior | train_all_scored | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | A_to_A | SVC_RBF | train_top2 | 4 | 0.3877 | 0/4/0 | 17 | 67 | 44 | -50 |
| Pack_3 | A_to_A | SVC_RBF | train_all_scored | 4 | 0.3877 | 0/4/0 | 17 | 67 | 44 | -50 |
| Pack_3 | A_to_B | Dummy_prior | train_top2 | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | A_to_B | Dummy_prior | train_all_scored | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | A_to_B | SVC_RBF | train_top2 | 4 | 0.1806 | 3/1/0 | 85 | 77 | 350 | +8 |
| Pack_3 | A_to_B | SVC_RBF | train_all_scored | 4 | 0.1806 | 3/1/0 | 85 | 77 | 350 | +8 |
| Pack_3 | B_to_A | Dummy_prior | train_top2 | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | B_to_A | Dummy_prior | train_all_scored | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | B_to_A | SVC_RBF | train_top2 | 4 | 0.1961 | 3/1/0 | 79 | 63 | 229 | +16 |
| Pack_3 | B_to_A | SVC_RBF | train_all_scored | 4 | 0.1884 | 1/3/0 | 16 | 19 | 60 | -3 |
| Pack_3 | B_to_B | Dummy_prior | train_top2 | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | B_to_B | Dummy_prior | train_all_scored | 4 | 0.1667 | 0/0/4 | 0 | 0 | 0 | +0 |
| Pack_3 | B_to_B | SVC_RBF | train_top2 | 4 | 0.5078 | 1/3/0 | 74 | 106 | 82 | -32 |
| Pack_3 | B_to_B | SVC_RBF | train_all_scored | 4 | 0.5117 | 1/3/0 | 44 | 91 | 61 | -47 |
| Pack_4 | A_to_A | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_A | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_A | SVC_RBF | train_top2 | 3 | 0.1854 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_A | SVC_RBF | train_all_scored | 3 | 0.1854 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_B | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_B | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_B | SVC_RBF | train_top2 | 3 | 0.1624 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | A_to_B | SVC_RBF | train_all_scored | 3 | 0.1624 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_A | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_A | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_A | SVC_RBF | train_top2 | 3 | 0.1761 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_A | SVC_RBF | train_all_scored | 3 | 0.1761 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_B | Dummy_prior | train_top2 | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_B | Dummy_prior | train_all_scored | 3 | 0.1667 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_B | SVC_RBF | train_top2 | 3 | 0.3059 | 0/0/3 | 0 | 0 | 0 | +0 |
| Pack_4 | B_to_B | SVC_RBF | train_all_scored | 3 | 0.3059 | 0/0/3 | 0 | 0 | 0 | +0 |

## Fold-level Balanced Accuracy

| Pack | Date | Fold | Direction | Model | Baseline | Top-2 | All-scored | Δ Top-2 | Δ All-scored |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | A_to_A | SVC_RBF | 0.2616 | 0.2197 | 0.2197 | -0.0419 | -0.0419 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | A_to_B | SVC_RBF | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | B_to_A | SVC_RBF | 0.2377 | 0.2652 | 0.2652 | +0.0275 | +0.0275 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-06 | Pack_1_leave_date_2026-10-06 | B_to_B | SVC_RBF | 0.2248 | 0.3554 | 0.3554 | +0.1306 | +0.1306 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | A_to_A | SVC_RBF | 0.4205 | 0.4082 | 0.4082 | -0.0123 | -0.0123 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | A_to_B | SVC_RBF | 0.1667 | 0.2001 | 0.2001 | +0.0335 | +0.0335 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | B_to_A | SVC_RBF | 0.1718 | 0.2035 | 0.2035 | +0.0318 | +0.0318 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-07 | Pack_1_leave_date_2026-10-07 | B_to_B | SVC_RBF | 0.5121 | 0.4855 | 0.4855 | -0.0266 | -0.0266 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | A_to_A | SVC_RBF | 0.4398 | 0.4414 | 0.4414 | +0.0017 | +0.0017 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | A_to_B | SVC_RBF | 0.1667 | 0.1582 | 0.1582 | -0.0085 | -0.0085 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | B_to_A | SVC_RBF | 0.2926 | 0.2778 | 0.2778 | -0.0148 | -0.0148 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_1 | 2026-10-08 | Pack_1_leave_date_2026-10-08 | B_to_B | SVC_RBF | 0.4159 | 0.3971 | 0.3971 | -0.0188 | -0.0188 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | A_to_A | SVC_RBF | 0.3925 | 0.3213 | 0.3213 | -0.0712 | -0.0712 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | A_to_B | SVC_RBF | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | B_to_A | SVC_RBF | 0.1667 | 0.1887 | 0.1887 | +0.0220 | +0.0220 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-12 | Pack_2_leave_date_2026-10-12 | B_to_B | SVC_RBF | 0.2753 | 0.3090 | 0.3090 | +0.0337 | +0.0337 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | A_to_A | SVC_RBF | 0.2892 | 0.2820 | 0.2820 | -0.0072 | -0.0072 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | A_to_B | SVC_RBF | 0.1611 | 0.1667 | 0.1667 | +0.0056 | +0.0056 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | B_to_A | SVC_RBF | 0.1611 | 0.1667 | 0.1667 | +0.0056 | +0.0056 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_2 | 2026-10-13 | Pack_2_leave_date_2026-10-13 | B_to_B | SVC_RBF | 0.1937 | 0.1833 | 0.1833 | -0.0103 | -0.0103 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | A_to_A | SVC_RBF | 0.3492 | 0.2956 | 0.2956 | -0.0536 | -0.0536 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | A_to_B | SVC_RBF | 0.1667 | 0.1548 | 0.1548 | -0.0119 | -0.0119 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | B_to_A | SVC_RBF | 0.2308 | 0.2778 | 0.2817 | +0.0470 | +0.0509 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-16 | Pack_3_leave_date_2026-10-16 | B_to_B | SVC_RBF | 0.4345 | 0.3975 | 0.4808 | -0.0370 | +0.0463 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | A_to_A | SVC_RBF | 0.4281 | 0.3557 | 0.3557 | -0.0725 | -0.0725 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | A_to_B | SVC_RBF | 0.1667 | 0.1897 | 0.1897 | +0.0230 | +0.0230 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | B_to_A | SVC_RBF | 0.1943 | 0.1768 | 0.1773 | -0.0175 | -0.0170 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-17 | Pack_3_leave_date_2026-10-17 | B_to_B | SVC_RBF | 0.6764 | 0.5813 | 0.5459 | -0.0951 | -0.1305 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | A_to_A | SVC_RBF | 0.4562 | 0.4094 | 0.4094 | -0.0468 | -0.0468 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | A_to_B | SVC_RBF | 0.1667 | 0.1829 | 0.1829 | +0.0162 | +0.0162 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | B_to_A | SVC_RBF | 0.1522 | 0.1739 | 0.1494 | +0.0217 | -0.0028 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-18 | Pack_3_leave_date_2026-10-18 | B_to_B | SVC_RBF | 0.5661 | 0.5794 | 0.5386 | +0.0133 | -0.0275 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | A_to_A | SVC_RBF | 0.5195 | 0.4899 | 0.4899 | -0.0296 | -0.0296 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | A_to_B | SVC_RBF | 0.1667 | 0.1951 | 0.1951 | +0.0284 | +0.0284 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | B_to_A | SVC_RBF | 0.1543 | 0.1559 | 0.1452 | +0.0016 | -0.0091 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_3 | 2026-10-19 | Pack_3_leave_date_2026-10-19 | B_to_B | SVC_RBF | 0.5276 | 0.4729 | 0.4815 | -0.0547 | -0.0461 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | A_to_A | SVC_RBF | 0.2437 | 0.2437 | 0.2437 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | A_to_B | SVC_RBF | 0.1471 | 0.1471 | 0.1471 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | B_to_A | SVC_RBF | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-19 | Pack_4_leave_date_2026-10-19 | B_to_B | SVC_RBF | 0.2723 | 0.2723 | 0.2723 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | A_to_A | SVC_RBF | 0.1344 | 0.1344 | 0.1344 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | A_to_B | SVC_RBF | 0.1883 | 0.1883 | 0.1883 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | B_to_A | SVC_RBF | 0.1761 | 0.1761 | 0.1761 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-20 | Pack_4_leave_date_2026-10-20 | B_to_B | SVC_RBF | 0.2813 | 0.2813 | 0.2813 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | A_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | A_to_A | SVC_RBF | 0.1782 | 0.1782 | 0.1782 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | A_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | A_to_B | SVC_RBF | 0.1519 | 0.1519 | 0.1519 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | B_to_A | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | B_to_A | SVC_RBF | 0.1856 | 0.1856 | 0.1856 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | B_to_B | Dummy_prior | 0.1667 | 0.1667 | 0.1667 | +0.0000 | +0.0000 |
| Pack_4 | 2026-10-21 | Pack_4_leave_date_2026-10-21 | B_to_B | SVC_RBF | 0.3640 | 0.3640 | 0.3640 | +0.0000 | +0.0000 |

## Class distribution bias

Mean over folds of predicted_share - true_share; positive means the class is over-predicted.

| Pack | Direction | Model | Variant | Most over-predicted | Δ share | Most under-predicted | Δ share |
|---|---|---|---|---|---:|---|---:|
| Pack_1 | A_to_A | Dummy_prior | baseline_full | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | A_to_A | Dummy_prior | train_all_scored | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | A_to_A | Dummy_prior | train_top2 | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | A_to_A | SVC_RBF | baseline_full | Analyte_6 | +0.1999 | Analyte_2 | -0.0927 |
| Pack_1 | A_to_A | SVC_RBF | train_all_scored | Analyte_3 | +0.0572 | Analyte_5 | -0.0354 |
| Pack_1 | A_to_A | SVC_RBF | train_top2 | Analyte_3 | +0.0572 | Analyte_5 | -0.0354 |
| Pack_1 | A_to_B | Dummy_prior | baseline_full | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | A_to_B | Dummy_prior | train_all_scored | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | A_to_B | Dummy_prior | train_top2 | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | A_to_B | SVC_RBF | baseline_full | Analyte_6 | +0.8349 | Analyte_3 | -0.1928 |
| Pack_1 | A_to_B | SVC_RBF | train_all_scored | Analyte_6 | +0.3693 | Analyte_4 | -0.1427 |
| Pack_1 | A_to_B | SVC_RBF | train_top2 | Analyte_6 | +0.3693 | Analyte_4 | -0.1427 |
| Pack_1 | B_to_A | Dummy_prior | baseline_full | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | B_to_A | Dummy_prior | train_all_scored | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | B_to_A | Dummy_prior | train_top2 | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | B_to_A | SVC_RBF | baseline_full | Analyte_4 | +0.1375 | Analyte_3 | -0.1666 |
| Pack_1 | B_to_A | SVC_RBF | train_all_scored | Analyte_6 | +0.2912 | Analyte_3 | -0.1917 |
| Pack_1 | B_to_A | SVC_RBF | train_top2 | Analyte_6 | +0.2912 | Analyte_3 | -0.1917 |
| Pack_1 | B_to_B | Dummy_prior | baseline_full | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | B_to_B | Dummy_prior | train_all_scored | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | B_to_B | Dummy_prior | train_top2 | Analyte_6 | +0.1682 | Analyte_2 | -0.1724 |
| Pack_1 | B_to_B | SVC_RBF | baseline_full | Analyte_6 | +0.2024 | Analyte_4 | -0.1004 |
| Pack_1 | B_to_B | SVC_RBF | train_all_scored | Analyte_2 | +0.0386 | Analyte_4 | -0.0315 |
| Pack_1 | B_to_B | SVC_RBF | train_top2 | Analyte_2 | +0.0386 | Analyte_4 | -0.0315 |
| Pack_2 | A_to_A | Dummy_prior | baseline_full | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_A | Dummy_prior | train_all_scored | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_A | Dummy_prior | train_top2 | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_A | SVC_RBF | baseline_full | Analyte_5 | +0.1220 | Analyte_4 | -0.1290 |
| Pack_2 | A_to_A | SVC_RBF | train_all_scored | Analyte_5 | +0.1148 | Analyte_4 | -0.0942 |
| Pack_2 | A_to_A | SVC_RBF | train_top2 | Analyte_5 | +0.1148 | Analyte_4 | -0.0942 |
| Pack_2 | A_to_B | Dummy_prior | baseline_full | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_B | Dummy_prior | train_all_scored | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_B | Dummy_prior | train_top2 | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_B | SVC_RBF | baseline_full | Analyte_5 | +0.3694 | Analyte_2 | -0.2037 |
| Pack_2 | A_to_B | SVC_RBF | train_all_scored | Analyte_5 | +0.3694 | Analyte_4 | -0.1780 |
| Pack_2 | A_to_B | SVC_RBF | train_top2 | Analyte_5 | +0.3694 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_A | Dummy_prior | baseline_full | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_A | Dummy_prior | train_all_scored | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_A | Dummy_prior | train_top2 | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_A | SVC_RBF | baseline_full | Analyte_1 | +0.3487 | Analyte_2 | -0.2063 |
| Pack_2 | B_to_A | SVC_RBF | train_all_scored | Analyte_1 | +0.5351 | Analyte_2 | -0.2063 |
| Pack_2 | B_to_A | SVC_RBF | train_top2 | Analyte_1 | +0.5351 | Analyte_2 | -0.2063 |
| Pack_2 | B_to_B | Dummy_prior | baseline_full | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_B | Dummy_prior | train_all_scored | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_B | Dummy_prior | train_top2 | Analyte_2 | +0.7937 | Analyte_4 | -0.1780 |
| Pack_2 | B_to_B | SVC_RBF | baseline_full | Analyte_3 | +0.3099 | Analyte_2 | -0.1966 |
| Pack_2 | B_to_B | SVC_RBF | train_all_scored | Analyte_3 | +0.2911 | Analyte_2 | -0.1933 |
| Pack_2 | B_to_B | SVC_RBF | train_top2 | Analyte_3 | +0.2911 | Analyte_2 | -0.1933 |
| Pack_3 | A_to_A | Dummy_prior | baseline_full | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | A_to_A | Dummy_prior | train_all_scored | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | A_to_A | Dummy_prior | train_top2 | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | A_to_A | SVC_RBF | baseline_full | Analyte_3 | +0.1174 | Analyte_5 | -0.0603 |
| Pack_3 | A_to_A | SVC_RBF | train_all_scored | Analyte_3 | +0.1186 | Analyte_5 | -0.0716 |
| Pack_3 | A_to_A | SVC_RBF | train_top2 | Analyte_3 | +0.1186 | Analyte_5 | -0.0716 |
| Pack_3 | A_to_B | Dummy_prior | baseline_full | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | A_to_B | Dummy_prior | train_all_scored | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | A_to_B | Dummy_prior | train_top2 | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | A_to_B | SVC_RBF | baseline_full | Analyte_6 | +0.8332 | Analyte_2 | -0.1943 |
| Pack_3 | A_to_B | SVC_RBF | train_all_scored | Analyte_6 | +0.3729 | Analyte_2 | -0.1734 |
| Pack_3 | A_to_B | SVC_RBF | train_top2 | Analyte_6 | +0.3729 | Analyte_2 | -0.1734 |
| Pack_3 | B_to_A | Dummy_prior | baseline_full | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | B_to_A | Dummy_prior | train_all_scored | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | B_to_A | Dummy_prior | train_top2 | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | B_to_A | SVC_RBF | baseline_full | Analyte_1 | +0.3551 | Analyte_2 | -0.1943 |
| Pack_3 | B_to_A | SVC_RBF | train_all_scored | Analyte_1 | +0.3671 | Analyte_2 | -0.1776 |
| Pack_3 | B_to_A | SVC_RBF | train_top2 | Analyte_1 | +0.3275 | Analyte_2 | -0.1801 |
| Pack_3 | B_to_B | Dummy_prior | baseline_full | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | B_to_B | Dummy_prior | train_all_scored | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | B_to_B | Dummy_prior | train_top2 | Analyte_2 | +0.8057 | Analyte_5 | -0.1717 |
| Pack_3 | B_to_B | SVC_RBF | baseline_full | Analyte_1 | +0.0534 | Analyte_6 | -0.0649 |
| Pack_3 | B_to_B | SVC_RBF | train_all_scored | Analyte_4 | +0.0581 | Analyte_6 | -0.0866 |
| Pack_3 | B_to_B | SVC_RBF | train_top2 | Analyte_2 | +0.0333 | Analyte_6 | -0.0654 |
| Pack_4 | A_to_A | Dummy_prior | baseline_full | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | A_to_A | Dummy_prior | train_all_scored | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | A_to_A | Dummy_prior | train_top2 | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | A_to_A | SVC_RBF | baseline_full | Analyte_1 | +0.1029 | Analyte_4 | -0.0622 |
| Pack_4 | A_to_A | SVC_RBF | train_all_scored | Analyte_1 | +0.1029 | Analyte_4 | -0.0622 |
| Pack_4 | A_to_A | SVC_RBF | train_top2 | Analyte_1 | +0.1029 | Analyte_4 | -0.0622 |
| Pack_4 | A_to_B | Dummy_prior | baseline_full | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | A_to_B | Dummy_prior | train_all_scored | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | A_to_B | Dummy_prior | train_top2 | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | A_to_B | SVC_RBF | baseline_full | Analyte_5 | +0.4194 | Analyte_3 | -0.1519 |
| Pack_4 | A_to_B | SVC_RBF | train_all_scored | Analyte_5 | +0.4194 | Analyte_3 | -0.1519 |
| Pack_4 | A_to_B | SVC_RBF | train_top2 | Analyte_5 | +0.4194 | Analyte_3 | -0.1519 |
| Pack_4 | B_to_A | Dummy_prior | baseline_full | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | B_to_A | Dummy_prior | train_all_scored | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | B_to_A | Dummy_prior | train_top2 | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | B_to_A | SVC_RBF | baseline_full | Analyte_4 | +0.3341 | Analyte_5 | -0.1989 |
| Pack_4 | B_to_A | SVC_RBF | train_all_scored | Analyte_4 | +0.3341 | Analyte_5 | -0.1989 |
| Pack_4 | B_to_A | SVC_RBF | train_top2 | Analyte_4 | +0.3341 | Analyte_5 | -0.1989 |
| Pack_4 | B_to_B | Dummy_prior | baseline_full | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | B_to_B | Dummy_prior | train_all_scored | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | B_to_B | Dummy_prior | train_top2 | Analyte_6 | +0.5070 | Analyte_1 | -0.1814 |
| Pack_4 | B_to_B | SVC_RBF | baseline_full | Analyte_3 | +0.2103 | Analyte_5 | -0.1579 |
| Pack_4 | B_to_B | SVC_RBF | train_all_scored | Analyte_3 | +0.2103 | Analyte_5 | -0.1579 |
| Pack_4 | B_to_B | SVC_RBF | train_top2 | Analyte_3 | +0.2103 | Analyte_5 | -0.1579 |

## Confusion-pair changes (cross-sensor SVC_RBF)

Pooled OOF counts sum samples across folds; they are not fold means.

### Pack_1 A_to_B

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_1→Analyte_6 (130); Analyte_3→Analyte_6 (128); Analyte_2→Analyte_6 (119); Analyte_5→Analyte_6 (97); Analyte_4→Analyte_6 (96).
- Most frequent variant pairs: Analyte_2→Analyte_6 (80); Analyte_1→Analyte_6 (77); Analyte_4→Analyte_6 (69); Analyte_3→Analyte_6 (68); Analyte_5→Analyte_6 (66).
- New error pairs: Analyte_3→Analyte_2 (34); Analyte_6→Analyte_2 (25); Analyte_1→Analyte_2 (22); Analyte_4→Analyte_2 (20); Analyte_5→Analyte_2 (20).
- Reduced error pairs: Analyte_3→Analyte_6 (-60); Analyte_1→Analyte_6 (-53); Analyte_2→Analyte_6 (-39); Analyte_5→Analyte_6 (-31); Analyte_4→Analyte_6 (-27).
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_1_leave_date_2026-10-06/2026-10-06: reduced=2, new=5, disappeared=3, increased=0; Pack_1_leave_date_2026-10-07/2026-10-07: reduced=5, new=5, disappeared=0, increased=0; Pack_1_leave_date_2026-10-08/2026-10-08: reduced=5, new=5, disappeared=0, increased=0.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_1→Analyte_6 (130); Analyte_3→Analyte_6 (128); Analyte_2→Analyte_6 (119); Analyte_5→Analyte_6 (97); Analyte_4→Analyte_6 (96).
- Most frequent variant pairs: Analyte_2→Analyte_6 (80); Analyte_1→Analyte_6 (77); Analyte_4→Analyte_6 (69); Analyte_3→Analyte_6 (68); Analyte_5→Analyte_6 (66).
- New error pairs: Analyte_3→Analyte_2 (34); Analyte_6→Analyte_2 (25); Analyte_1→Analyte_2 (22); Analyte_4→Analyte_2 (20); Analyte_5→Analyte_2 (20).
- Reduced error pairs: Analyte_3→Analyte_6 (-60); Analyte_1→Analyte_6 (-53); Analyte_2→Analyte_6 (-39); Analyte_5→Analyte_6 (-31); Analyte_4→Analyte_6 (-27).
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_1_leave_date_2026-10-06/2026-10-06: reduced=2, new=5, disappeared=3, increased=0; Pack_1_leave_date_2026-10-07/2026-10-07: reduced=5, new=5, disappeared=0, increased=0; Pack_1_leave_date_2026-10-08/2026-10-08: reduced=5, new=5, disappeared=0, increased=0.

### Pack_1 B_to_A

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_3→Analyte_1 (59); Analyte_6→Analyte_5 (53); Analyte_1→Analyte_4 (52); Analyte_3→Analyte_4 (46); Analyte_2→Analyte_5 (44).
- Most frequent variant pairs: Analyte_3→Analyte_1 (68); Analyte_5→Analyte_6 (60); Analyte_4→Analyte_6 (54); Analyte_1→Analyte_6 (42); Analyte_2→Analyte_6 (41).
- New error pairs: Analyte_5→Analyte_2 (11).
- Reduced error pairs: Analyte_3→Analyte_4 (-45); Analyte_6→Analyte_5 (-35); Analyte_1→Analyte_4 (-28); Analyte_2→Analyte_5 (-20); Analyte_2→Analyte_4 (-19).
- Disappeared error pairs: Analyte_1→Analyte_3 (5); Analyte_2→Analyte_3 (4).
- Increased error pairs: Analyte_5→Analyte_6 (39); Analyte_1→Analyte_6 (29); Analyte_2→Analyte_6 (27); Analyte_4→Analyte_6 (27); Analyte_3→Analyte_6 (21).
- Fold changes: Pack_1_leave_date_2026-10-06/2026-10-06: reduced=3, new=0, disappeared=12, increased=7; Pack_1_leave_date_2026-10-07/2026-10-07: reduced=10, new=1, disappeared=3, increased=7; Pack_1_leave_date_2026-10-08/2026-10-08: reduced=7, new=6, disappeared=1, increased=3.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_3→Analyte_1 (59); Analyte_6→Analyte_5 (53); Analyte_1→Analyte_4 (52); Analyte_3→Analyte_4 (46); Analyte_2→Analyte_5 (44).
- Most frequent variant pairs: Analyte_3→Analyte_1 (68); Analyte_5→Analyte_6 (60); Analyte_4→Analyte_6 (54); Analyte_1→Analyte_6 (42); Analyte_2→Analyte_6 (41).
- New error pairs: Analyte_5→Analyte_2 (11).
- Reduced error pairs: Analyte_3→Analyte_4 (-45); Analyte_6→Analyte_5 (-35); Analyte_1→Analyte_4 (-28); Analyte_2→Analyte_5 (-20); Analyte_2→Analyte_4 (-19).
- Disappeared error pairs: Analyte_1→Analyte_3 (5); Analyte_2→Analyte_3 (4).
- Increased error pairs: Analyte_5→Analyte_6 (39); Analyte_1→Analyte_6 (29); Analyte_2→Analyte_6 (27); Analyte_4→Analyte_6 (27); Analyte_3→Analyte_6 (21).
- Fold changes: Pack_1_leave_date_2026-10-06/2026-10-06: reduced=3, new=0, disappeared=12, increased=7; Pack_1_leave_date_2026-10-07/2026-10-07: reduced=10, new=1, disappeared=3, increased=7; Pack_1_leave_date_2026-10-08/2026-10-08: reduced=7, new=6, disappeared=1, increased=3.

### Pack_2 A_to_B

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_1 (41); Analyte_6→Analyte_1 (34); Analyte_4→Analyte_5 (31); Analyte_2→Analyte_5 (31); Analyte_3→Analyte_1 (30).
- Most frequent variant pairs: Analyte_6→Analyte_2 (35); Analyte_2→Analyte_5 (31); Analyte_4→Analyte_5 (31); Analyte_4→Analyte_2 (30); Analyte_3→Analyte_2 (30).
- New error pairs: Analyte_6→Analyte_2 (35); Analyte_3→Analyte_2 (30); Analyte_4→Analyte_2 (30); Analyte_5→Analyte_2 (28).
- Reduced error pairs: none.
- Disappeared error pairs: Analyte_2→Analyte_1 (41); Analyte_6→Analyte_1 (34); Analyte_3→Analyte_1 (30); Analyte_4→Analyte_1 (30); Analyte_5→Analyte_1 (28).
- Increased error pairs: Analyte_1→Analyte_2 (29).
- Fold changes: Pack_2_leave_date_2026-10-12/2026-10-12: reduced=0, new=0, disappeared=0, increased=0; Pack_2_leave_date_2026-10-13/2026-10-13: reduced=0, new=4, disappeared=6, increased=1.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_1 (41); Analyte_6→Analyte_1 (34); Analyte_4→Analyte_5 (31); Analyte_2→Analyte_5 (31); Analyte_3→Analyte_1 (30).
- Most frequent variant pairs: Analyte_6→Analyte_2 (35); Analyte_2→Analyte_5 (31); Analyte_4→Analyte_5 (31); Analyte_4→Analyte_2 (30); Analyte_3→Analyte_2 (30).
- New error pairs: Analyte_6→Analyte_2 (35); Analyte_3→Analyte_2 (30); Analyte_4→Analyte_2 (30); Analyte_5→Analyte_2 (28).
- Reduced error pairs: none.
- Disappeared error pairs: Analyte_2→Analyte_1 (41); Analyte_6→Analyte_1 (34); Analyte_3→Analyte_1 (30); Analyte_4→Analyte_1 (30); Analyte_5→Analyte_1 (28).
- Increased error pairs: Analyte_1→Analyte_2 (29).
- Fold changes: Pack_2_leave_date_2026-10-12/2026-10-12: reduced=0, new=0, disappeared=0, increased=0; Pack_2_leave_date_2026-10-13/2026-10-13: reduced=0, new=4, disappeared=6, increased=1.

### Pack_2 B_to_A

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_1 (41); Analyte_6→Analyte_1 (35); Analyte_4→Analyte_6 (31); Analyte_2→Analyte_6 (31); Analyte_3→Analyte_1 (30).
- Most frequent variant pairs: Analyte_2→Analyte_1 (54); Analyte_6→Analyte_1 (44); Analyte_4→Analyte_1 (40); Analyte_3→Analyte_1 (40); Analyte_5→Analyte_1 (32).
- New error pairs: Analyte_6→Analyte_4 (18); Analyte_2→Analyte_4 (16); Analyte_3→Analyte_4 (15); Analyte_5→Analyte_4 (13); Analyte_1→Analyte_4 (12).
- Reduced error pairs: Analyte_2→Analyte_6 (-29); Analyte_5→Analyte_6 (-17).
- Disappeared error pairs: Analyte_4→Analyte_6 (31); Analyte_3→Analyte_6 (25); Analyte_1→Analyte_6 (22); Analyte_1→Analyte_3 (1).
- Increased error pairs: Analyte_2→Analyte_1 (13); Analyte_3→Analyte_1 (10); Analyte_4→Analyte_1 (10); Analyte_6→Analyte_1 (9); Analyte_5→Analyte_1 (4).
- Fold changes: Pack_2_leave_date_2026-10-12/2026-10-12: reduced=0, new=10, disappeared=5, increased=0; Pack_2_leave_date_2026-10-13/2026-10-13: reduced=2, new=2, disappeared=1, increased=0.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_1 (41); Analyte_6→Analyte_1 (35); Analyte_4→Analyte_6 (31); Analyte_2→Analyte_6 (31); Analyte_3→Analyte_1 (30).
- Most frequent variant pairs: Analyte_2→Analyte_1 (54); Analyte_6→Analyte_1 (44); Analyte_4→Analyte_1 (40); Analyte_3→Analyte_1 (40); Analyte_5→Analyte_1 (32).
- New error pairs: Analyte_6→Analyte_4 (18); Analyte_2→Analyte_4 (16); Analyte_3→Analyte_4 (15); Analyte_5→Analyte_4 (13); Analyte_1→Analyte_4 (12).
- Reduced error pairs: Analyte_2→Analyte_6 (-29); Analyte_5→Analyte_6 (-17).
- Disappeared error pairs: Analyte_4→Analyte_6 (31); Analyte_3→Analyte_6 (25); Analyte_1→Analyte_6 (22); Analyte_1→Analyte_3 (1).
- Increased error pairs: Analyte_2→Analyte_1 (13); Analyte_3→Analyte_1 (10); Analyte_4→Analyte_1 (10); Analyte_6→Analyte_1 (9); Analyte_5→Analyte_1 (4).
- Fold changes: Pack_2_leave_date_2026-10-12/2026-10-12: reduced=0, new=10, disappeared=5, increased=0; Pack_2_leave_date_2026-10-13/2026-10-13: reduced=2, new=2, disappeared=1, increased=0.

### Pack_3 A_to_B

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_6 (173); Analyte_5→Analyte_6 (143); Analyte_4→Analyte_6 (141); Analyte_1→Analyte_6 (136); Analyte_3→Analyte_6 (130).
- Most frequent variant pairs: Analyte_1→Analyte_5 (75); Analyte_2→Analyte_6 (75); Analyte_3→Analyte_5 (71); Analyte_5→Analyte_6 (64); Analyte_4→Analyte_6 (54).
- New error pairs: Analyte_1→Analyte_5 (75); Analyte_3→Analyte_5 (71); Analyte_2→Analyte_5 (48); Analyte_4→Analyte_5 (47); Analyte_2→Analyte_4 (44).
- Reduced error pairs: Analyte_2→Analyte_6 (-98); Analyte_1→Analyte_6 (-90); Analyte_4→Analyte_6 (-87); Analyte_3→Analyte_6 (-81); Analyte_5→Analyte_6 (-79).
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_3_leave_date_2026-10-16/2026-10-16: reduced=2, new=2, disappeared=0, increased=0; Pack_3_leave_date_2026-10-17/2026-10-17: reduced=5, new=15, disappeared=0, increased=0; Pack_3_leave_date_2026-10-18/2026-10-18: reduced=5, new=12, disappeared=0, increased=0; Pack_3_leave_date_2026-10-19/2026-10-19: reduced=5, new=11, disappeared=0, increased=0.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_6 (173); Analyte_5→Analyte_6 (143); Analyte_4→Analyte_6 (141); Analyte_1→Analyte_6 (136); Analyte_3→Analyte_6 (130).
- Most frequent variant pairs: Analyte_1→Analyte_5 (75); Analyte_2→Analyte_6 (75); Analyte_3→Analyte_5 (71); Analyte_5→Analyte_6 (64); Analyte_4→Analyte_6 (54).
- New error pairs: Analyte_1→Analyte_5 (75); Analyte_3→Analyte_5 (71); Analyte_2→Analyte_5 (48); Analyte_4→Analyte_5 (47); Analyte_2→Analyte_4 (44).
- Reduced error pairs: Analyte_2→Analyte_6 (-98); Analyte_1→Analyte_6 (-90); Analyte_4→Analyte_6 (-87); Analyte_3→Analyte_6 (-81); Analyte_5→Analyte_6 (-79).
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_3_leave_date_2026-10-16/2026-10-16: reduced=2, new=2, disappeared=0, increased=0; Pack_3_leave_date_2026-10-17/2026-10-17: reduced=5, new=15, disappeared=0, increased=0; Pack_3_leave_date_2026-10-18/2026-10-18: reduced=5, new=12, disappeared=0, increased=0; Pack_3_leave_date_2026-10-19/2026-10-19: reduced=5, new=11, disappeared=0, increased=0.

### Pack_3 B_to_A

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_1 (89); Analyte_6→Analyte_1 (76); Analyte_5→Analyte_1 (75); Analyte_4→Analyte_1 (69); Analyte_6→Analyte_5 (57).
- Most frequent variant pairs: Analyte_2→Analyte_1 (97); Analyte_5→Analyte_1 (72); Analyte_4→Analyte_1 (70); Analyte_6→Analyte_1 (70); Analyte_5→Analyte_6 (59).
- New error pairs: Analyte_3→Analyte_2 (3); Analyte_5→Analyte_2 (1); Analyte_6→Analyte_2 (1); Analyte_6→Analyte_3 (1).
- Reduced error pairs: Analyte_6→Analyte_5 (-54); Analyte_1→Analyte_5 (-41); Analyte_4→Analyte_5 (-39); Analyte_2→Analyte_5 (-38); Analyte_3→Analyte_5 (-37).
- Disappeared error pairs: Analyte_1→Analyte_3 (6).
- Increased error pairs: Analyte_4→Analyte_6 (48); Analyte_5→Analyte_6 (47); Analyte_1→Analyte_6 (43); Analyte_3→Analyte_6 (41); Analyte_2→Analyte_6 (39).
- Fold changes: Pack_3_leave_date_2026-10-16/2026-10-16: reduced=5, new=7, disappeared=6, increased=4; Pack_3_leave_date_2026-10-17/2026-10-17: reduced=6, new=1, disappeared=2, increased=6; Pack_3_leave_date_2026-10-18/2026-10-18: reduced=3, new=2, disappeared=4, increased=5; Pack_3_leave_date_2026-10-19/2026-10-19: reduced=1, new=0, disappeared=2, increased=1.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_2→Analyte_1 (89); Analyte_6→Analyte_1 (76); Analyte_5→Analyte_1 (75); Analyte_4→Analyte_1 (69); Analyte_6→Analyte_5 (57).
- Most frequent variant pairs: Analyte_2→Analyte_1 (89); Analyte_5→Analyte_1 (76); Analyte_6→Analyte_1 (72); Analyte_4→Analyte_1 (69); Analyte_2→Analyte_5 (60).
- New error pairs: Analyte_3→Analyte_2 (6); Analyte_6→Analyte_3 (4); Analyte_4→Analyte_3 (2); Analyte_2→Analyte_3 (1); Analyte_5→Analyte_2 (1).
- Reduced error pairs: Analyte_3→Analyte_4 (-13); Analyte_2→Analyte_4 (-13); Analyte_5→Analyte_4 (-6); Analyte_1→Analyte_3 (-5); Analyte_6→Analyte_1 (-4).
- Disappeared error pairs: none.
- Increased error pairs: Analyte_2→Analyte_5 (12); Analyte_3→Analyte_5 (12); Analyte_4→Analyte_5 (6); Analyte_3→Analyte_1 (3); Analyte_1→Analyte_6 (2).
- Fold changes: Pack_3_leave_date_2026-10-16/2026-10-16: reduced=6, new=6, disappeared=5, increased=2; Pack_3_leave_date_2026-10-17/2026-10-17: reduced=6, new=2, disappeared=0, increased=8; Pack_3_leave_date_2026-10-18/2026-10-18: reduced=5, new=6, disappeared=4, increased=2; Pack_3_leave_date_2026-10-19/2026-10-19: reduced=0, new=0, disappeared=2, increased=1.

### Pack_4 A_to_B

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_1→Analyte_5 (51); Analyte_2→Analyte_5 (44); Analyte_3→Analyte_5 (41); Analyte_1→Analyte_6 (40); Analyte_6→Analyte_5 (39).
- Most frequent variant pairs: Analyte_1→Analyte_5 (51); Analyte_2→Analyte_5 (44); Analyte_3→Analyte_5 (41); Analyte_1→Analyte_6 (40); Analyte_6→Analyte_5 (39).
- New error pairs: none.
- Reduced error pairs: none.
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_4_leave_date_2026-10-19/2026-10-19: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-20/2026-10-20: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-21/2026-10-21: reduced=0, new=0, disappeared=0, increased=0.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_1→Analyte_5 (51); Analyte_2→Analyte_5 (44); Analyte_3→Analyte_5 (41); Analyte_1→Analyte_6 (40); Analyte_6→Analyte_5 (39).
- Most frequent variant pairs: Analyte_1→Analyte_5 (51); Analyte_2→Analyte_5 (44); Analyte_3→Analyte_5 (41); Analyte_1→Analyte_6 (40); Analyte_6→Analyte_5 (39).
- New error pairs: none.
- Reduced error pairs: none.
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_4_leave_date_2026-10-19/2026-10-19: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-20/2026-10-20: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-21/2026-10-21: reduced=0, new=0, disappeared=0, increased=0.

### Pack_4 B_to_A

**train_top2 vs baseline_full**
- Most frequent baseline pairs: Analyte_1→Analyte_4 (60); Analyte_6→Analyte_4 (59); Analyte_3→Analyte_4 (56); Analyte_5→Analyte_4 (55); Analyte_2→Analyte_4 (52).
- Most frequent variant pairs: Analyte_1→Analyte_4 (60); Analyte_6→Analyte_4 (59); Analyte_3→Analyte_4 (56); Analyte_5→Analyte_4 (55); Analyte_2→Analyte_4 (52).
- New error pairs: none.
- Reduced error pairs: none.
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_4_leave_date_2026-10-19/2026-10-19: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-20/2026-10-20: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-21/2026-10-21: reduced=0, new=0, disappeared=0, increased=0.

**train_all_scored vs baseline_full**
- Most frequent baseline pairs: Analyte_1→Analyte_4 (60); Analyte_6→Analyte_4 (59); Analyte_3→Analyte_4 (56); Analyte_5→Analyte_4 (55); Analyte_2→Analyte_4 (52).
- Most frequent variant pairs: Analyte_1→Analyte_4 (60); Analyte_6→Analyte_4 (59); Analyte_3→Analyte_4 (56); Analyte_5→Analyte_4 (55); Analyte_2→Analyte_4 (52).
- New error pairs: none.
- Reduced error pairs: none.
- Disappeared error pairs: none.
- Increased error pairs: none.
- Fold changes: Pack_4_leave_date_2026-10-19/2026-10-19: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-20/2026-10-20: reduced=0, new=0, disappeared=0, increased=0; Pack_4_leave_date_2026-10-21/2026-10-21: reduced=0, new=0, disappeared=0, increased=0.

## Проверка ранее замеченных сценариев

Считаются только off-diagonal ошибки; истинные/предсказанные классы разных Pack не смешиваются.

- Pack_3 A→B, train_top2: ошибочные predictions в Analyte_6 723→288; в Analyte_5 0→279.
- Pack_3 B→A, train_top2: true Analyte_6→predicted Analyte_5 57→3; true Analyte_4→predicted Analyte_6 8→56.
- Pack_2 A→B, train_top2: pooled support/correct Analyte_1 52/0, Analyte_2 72/41; доли и recall по каждому fold находятся в per_fold_class_recall.csv.
- Pack_3 A→B, train_all_scored: ошибочные predictions в Analyte_6 723→288; в Analyte_5 0→279.
- Pack_3 B→A, train_all_scored: true Analyte_6→predicted Analyte_5 57→57; true Analyte_4→predicted Analyte_6 8→10.
- Pack_2 A→B, train_all_scored: pooled support/correct Analyte_1 52/0, Analyte_2 72/41; доли и recall по каждому fold находятся в per_fold_class_recall.csv.


## Ограничения

- Pooled OOF recall/counts — суммы по sample, а не средние per-fold recall.
- На Pack приходится только 2–4 date folds; устойчивость остаётся exploratory.
- Пространства классов Pack не объединяются; A→A/B→B — диагностические controls.
- wrong_to_different_wrong остаётся ошибкой, а не исправлением.
- Скрипт не обучает модель и не меняет preprocessing/cache/baseline.

## Локальные файлы

- per_fold_class_recall.csv; class_distribution.csv; error_transitions.csv; confusion_pair_changes.csv; integrity_checks.csv; balanced_accuracy_reconciliation.csv.
