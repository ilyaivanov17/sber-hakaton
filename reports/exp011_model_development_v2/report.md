# EXP-011 — date-aware model development

- Metric rows: **384**
- Prediction rows: **saved locally; not included in this report**
- Fold errors: **0**
- Tuning rows: **144**

## Protocol

- Outer evaluation reuses the 12 EXP-001/009 leave-one-acquisition-date-out folds within each Pack.
- A_to_B and B_to_A are evaluated separately; A_to_A and B_to_B remain diagnostic controls.
- Candidate feature variants are baseline_full (3,600 features) and train_top2 (600 features).
- train_top2 is selected only from labeled source TRAIN. During inner CV, selection is recomputed using the inner TRAIN only.
- Inner validation leaves one acquisition date out from the outer TRAIN. Acquisition dates are parsed from the timestamp suffix in sample_id.
- If fewer than two dates or a valid six-class inner split are available, tuned estimators use their declared fallback parameters and record the reason.
- StandardScaler is fitted inside each Pipeline on the relevant training partition only.
- No target TEST samples or labels participate in inner tuning, channel selection, scaling or model fitting.

## Models

- SVC_RBF_baseline: unchanged EXP-001 parameters; parity control.
- SVC_RBF_tuned: C in {0.1, 1, 10, 100} plus the baseline C; gamma in {scale, 1e-4, 1e-3, 1e-2} plus baseline gamma.
- LinearSVC_fixed: C=1, fixed a priori; no inner search. The linear model is retained as a reference while avoiding repeated expensive liblinear fits.
- ExtraTrees: 300 trees, sqrt feature sampling, min_samples_leaf=2, balanced class weights.

SVC_RBF_tuned is selected by inner-fold macro recall over the six Pack-scoped classes. LinearSVC_fixed and ExtraTrees use predeclared settings.

## Mean outer-fold Balanced Accuracy

| Pack | Direction | Variant | Model | Folds | Mean BA | SD BA |
|---|---|---|---|---:|---:|---:|
| Pack_1 | A_to_A | baseline_full | ExtraTrees | 3 | 0.3576 | 0.0679 |
| Pack_1 | A_to_A | baseline_full | LinearSVC_fixed | 3 | 0.4526 | 0.1191 |
| Pack_1 | A_to_A | baseline_full | SVC_RBF_baseline | 3 | 0.3739 | 0.0978 |
| Pack_1 | A_to_A | baseline_full | SVC_RBF_tuned | 3 | 0.4531 | 0.1722 |
| Pack_1 | A_to_A | train_top2 | ExtraTrees | 3 | 0.3554 | 0.0620 |
| Pack_1 | A_to_A | train_top2 | LinearSVC_fixed | 3 | 0.4492 | 0.1296 |
| Pack_1 | A_to_A | train_top2 | SVC_RBF_baseline | 3 | 0.3565 | 0.1196 |
| Pack_1 | A_to_A | train_top2 | SVC_RBF_tuned | 3 | 0.4498 | 0.1162 |
| Pack_1 | A_to_B | baseline_full | ExtraTrees | 3 | 0.2606 | 0.0348 |
| Pack_1 | A_to_B | baseline_full | LinearSVC_fixed | 3 | 0.1781 | 0.0033 |
| Pack_1 | A_to_B | baseline_full | SVC_RBF_baseline | 3 | 0.1667 | 0.0000 |
| Pack_1 | A_to_B | baseline_full | SVC_RBF_tuned | 3 | 0.1667 | 0.0000 |
| Pack_1 | A_to_B | train_top2 | ExtraTrees | 3 | 0.2597 | 0.0512 |
| Pack_1 | A_to_B | train_top2 | LinearSVC_fixed | 3 | 0.1916 | 0.0250 |
| Pack_1 | A_to_B | train_top2 | SVC_RBF_baseline | 3 | 0.1750 | 0.0222 |
| Pack_1 | A_to_B | train_top2 | SVC_RBF_tuned | 3 | 0.1629 | 0.0419 |
| Pack_1 | B_to_A | baseline_full | ExtraTrees | 3 | 0.2360 | 0.0134 |
| Pack_1 | B_to_A | baseline_full | LinearSVC_fixed | 3 | 0.2529 | 0.0311 |
| Pack_1 | B_to_A | baseline_full | SVC_RBF_baseline | 3 | 0.2340 | 0.0605 |
| Pack_1 | B_to_A | baseline_full | SVC_RBF_tuned | 3 | 0.2131 | 0.0109 |
| Pack_1 | B_to_A | train_top2 | ExtraTrees | 3 | 0.2525 | 0.0195 |
| Pack_1 | B_to_A | train_top2 | LinearSVC_fixed | 3 | 0.1735 | 0.0190 |
| Pack_1 | B_to_A | train_top2 | SVC_RBF_baseline | 3 | 0.2488 | 0.0397 |
| Pack_1 | B_to_A | train_top2 | SVC_RBF_tuned | 3 | 0.1826 | 0.0151 |
| Pack_1 | B_to_B | baseline_full | ExtraTrees | 3 | 0.2887 | 0.0270 |
| Pack_1 | B_to_B | baseline_full | LinearSVC_fixed | 3 | 0.4807 | 0.1382 |
| Pack_1 | B_to_B | baseline_full | SVC_RBF_baseline | 3 | 0.3843 | 0.1462 |
| Pack_1 | B_to_B | baseline_full | SVC_RBF_tuned | 3 | 0.4869 | 0.2054 |
| Pack_1 | B_to_B | train_top2 | ExtraTrees | 3 | 0.2816 | 0.0302 |
| Pack_1 | B_to_B | train_top2 | LinearSVC_fixed | 3 | 0.5681 | 0.0735 |
| Pack_1 | B_to_B | train_top2 | SVC_RBF_baseline | 3 | 0.4127 | 0.0664 |
| Pack_1 | B_to_B | train_top2 | SVC_RBF_tuned | 3 | 0.5652 | 0.0729 |
| Pack_2 | A_to_A | baseline_full | ExtraTrees | 2 | 0.2735 | 0.0025 |
| Pack_2 | A_to_A | baseline_full | LinearSVC_fixed | 2 | 0.4022 | 0.0239 |
| Pack_2 | A_to_A | baseline_full | SVC_RBF_baseline | 2 | 0.3408 | 0.0730 |
| Pack_2 | A_to_A | baseline_full | SVC_RBF_tuned | 2 | 0.3408 | 0.0730 |
| Pack_2 | A_to_A | train_top2 | ExtraTrees | 2 | 0.2863 | 0.0176 |
| Pack_2 | A_to_A | train_top2 | LinearSVC_fixed | 2 | 0.4616 | 0.0063 |
| Pack_2 | A_to_A | train_top2 | SVC_RBF_baseline | 2 | 0.3016 | 0.0278 |
| Pack_2 | A_to_A | train_top2 | SVC_RBF_tuned | 2 | 0.3016 | 0.0278 |
| Pack_2 | A_to_B | baseline_full | ExtraTrees | 2 | 0.2070 | 0.0185 |
| Pack_2 | A_to_B | baseline_full | LinearSVC_fixed | 2 | 0.1562 | 0.0191 |
| Pack_2 | A_to_B | baseline_full | SVC_RBF_baseline | 2 | 0.1639 | 0.0039 |
| Pack_2 | A_to_B | baseline_full | SVC_RBF_tuned | 2 | 0.1639 | 0.0039 |
| Pack_2 | A_to_B | train_top2 | ExtraTrees | 2 | 0.1933 | 0.0284 |
| Pack_2 | A_to_B | train_top2 | LinearSVC_fixed | 2 | 0.1784 | 0.0180 |
| Pack_2 | A_to_B | train_top2 | SVC_RBF_baseline | 2 | 0.1667 | 0.0000 |
| Pack_2 | A_to_B | train_top2 | SVC_RBF_tuned | 2 | 0.1667 | 0.0000 |
| Pack_2 | B_to_A | baseline_full | ExtraTrees | 2 | 0.1457 | 0.0209 |
| Pack_2 | B_to_A | baseline_full | LinearSVC_fixed | 2 | 0.1865 | 0.0131 |
| Pack_2 | B_to_A | baseline_full | SVC_RBF_baseline | 2 | 0.1639 | 0.0039 |
| Pack_2 | B_to_A | baseline_full | SVC_RBF_tuned | 2 | 0.1639 | 0.0039 |
| Pack_2 | B_to_A | train_top2 | ExtraTrees | 2 | 0.1667 | 0.0000 |
| Pack_2 | B_to_A | train_top2 | LinearSVC_fixed | 2 | 0.1699 | 0.0050 |
| Pack_2 | B_to_A | train_top2 | SVC_RBF_baseline | 2 | 0.1777 | 0.0156 |
| Pack_2 | B_to_A | train_top2 | SVC_RBF_tuned | 2 | 0.1777 | 0.0156 |
| Pack_2 | B_to_B | baseline_full | ExtraTrees | 2 | 0.3242 | 0.0564 |
| Pack_2 | B_to_B | baseline_full | LinearSVC_fixed | 2 | 0.3608 | 0.0310 |
| Pack_2 | B_to_B | baseline_full | SVC_RBF_baseline | 2 | 0.2345 | 0.0578 |
| Pack_2 | B_to_B | baseline_full | SVC_RBF_tuned | 2 | 0.2345 | 0.0578 |
| Pack_2 | B_to_B | train_top2 | ExtraTrees | 2 | 0.3533 | 0.0318 |
| Pack_2 | B_to_B | train_top2 | LinearSVC_fixed | 2 | 0.3696 | 0.0561 |
| Pack_2 | B_to_B | train_top2 | SVC_RBF_baseline | 2 | 0.2462 | 0.0889 |
| Pack_2 | B_to_B | train_top2 | SVC_RBF_tuned | 2 | 0.2462 | 0.0889 |
| Pack_3 | A_to_A | baseline_full | ExtraTrees | 4 | 0.4091 | 0.0955 |
| Pack_3 | A_to_A | baseline_full | LinearSVC_fixed | 4 | 0.5652 | 0.0965 |
| Pack_3 | A_to_A | baseline_full | SVC_RBF_baseline | 4 | 0.4383 | 0.0706 |
| Pack_3 | A_to_A | baseline_full | SVC_RBF_tuned | 4 | 0.6327 | 0.0680 |
| Pack_3 | A_to_A | train_top2 | ExtraTrees | 4 | 0.4410 | 0.0813 |
| Pack_3 | A_to_A | train_top2 | LinearSVC_fixed | 4 | 0.5895 | 0.0499 |
| Pack_3 | A_to_A | train_top2 | SVC_RBF_baseline | 4 | 0.3877 | 0.0825 |
| Pack_3 | A_to_A | train_top2 | SVC_RBF_tuned | 4 | 0.5820 | 0.0400 |
| Pack_3 | A_to_B | baseline_full | ExtraTrees | 4 | 0.2659 | 0.0767 |
| Pack_3 | A_to_B | baseline_full | LinearSVC_fixed | 4 | 0.1748 | 0.0142 |
| Pack_3 | A_to_B | baseline_full | SVC_RBF_baseline | 4 | 0.1667 | 0.0000 |
| Pack_3 | A_to_B | baseline_full | SVC_RBF_tuned | 4 | 0.1667 | 0.0000 |
| Pack_3 | A_to_B | train_top2 | ExtraTrees | 4 | 0.2839 | 0.0576 |
| Pack_3 | A_to_B | train_top2 | LinearSVC_fixed | 4 | 0.2701 | 0.0768 |
| Pack_3 | A_to_B | train_top2 | SVC_RBF_baseline | 4 | 0.1806 | 0.0179 |
| Pack_3 | A_to_B | train_top2 | SVC_RBF_tuned | 4 | 0.1739 | 0.0090 |
| Pack_3 | B_to_A | baseline_full | ExtraTrees | 4 | 0.2473 | 0.0312 |
| Pack_3 | B_to_A | baseline_full | LinearSVC_fixed | 4 | 0.2651 | 0.1015 |
| Pack_3 | B_to_A | baseline_full | SVC_RBF_baseline | 4 | 0.1829 | 0.0374 |
| Pack_3 | B_to_A | baseline_full | SVC_RBF_tuned | 4 | 0.2190 | 0.0738 |
| Pack_3 | B_to_A | train_top2 | ExtraTrees | 4 | 0.2371 | 0.0289 |
| Pack_3 | B_to_A | train_top2 | LinearSVC_fixed | 4 | 0.2297 | 0.0309 |
| Pack_3 | B_to_A | train_top2 | SVC_RBF_baseline | 4 | 0.1961 | 0.0552 |
| Pack_3 | B_to_A | train_top2 | SVC_RBF_tuned | 4 | 0.2260 | 0.0818 |
| Pack_3 | B_to_B | baseline_full | ExtraTrees | 4 | 0.5052 | 0.0718 |
| Pack_3 | B_to_B | baseline_full | LinearSVC_fixed | 4 | 0.5756 | 0.1318 |
| Pack_3 | B_to_B | baseline_full | SVC_RBF_baseline | 4 | 0.5512 | 0.1001 |
| Pack_3 | B_to_B | baseline_full | SVC_RBF_tuned | 4 | 0.6555 | 0.1132 |
| Pack_3 | B_to_B | train_top2 | ExtraTrees | 4 | 0.5120 | 0.0863 |
| Pack_3 | B_to_B | train_top2 | LinearSVC_fixed | 4 | 0.5496 | 0.0963 |
| Pack_3 | B_to_B | train_top2 | SVC_RBF_baseline | 4 | 0.5078 | 0.0893 |
| Pack_3 | B_to_B | train_top2 | SVC_RBF_tuned | 4 | 0.6363 | 0.1366 |
| Pack_4 | A_to_A | baseline_full | ExtraTrees | 3 | 0.1902 | 0.0164 |
| Pack_4 | A_to_A | baseline_full | LinearSVC_fixed | 3 | 0.2139 | 0.0457 |
| Pack_4 | A_to_A | baseline_full | SVC_RBF_baseline | 3 | 0.1854 | 0.0551 |
| Pack_4 | A_to_A | baseline_full | SVC_RBF_tuned | 3 | 0.1906 | 0.0707 |
| Pack_4 | A_to_A | train_top2 | ExtraTrees | 3 | 0.1983 | 0.0268 |
| Pack_4 | A_to_A | train_top2 | LinearSVC_fixed | 3 | 0.2139 | 0.0457 |
| Pack_4 | A_to_A | train_top2 | SVC_RBF_baseline | 3 | 0.1854 | 0.0551 |
| Pack_4 | A_to_A | train_top2 | SVC_RBF_tuned | 3 | 0.1941 | 0.0692 |
| Pack_4 | A_to_B | baseline_full | ExtraTrees | 3 | 0.1822 | 0.0245 |
| Pack_4 | A_to_B | baseline_full | LinearSVC_fixed | 3 | 0.2044 | 0.0426 |
| Pack_4 | A_to_B | baseline_full | SVC_RBF_baseline | 3 | 0.1624 | 0.0225 |
| Pack_4 | A_to_B | baseline_full | SVC_RBF_tuned | 3 | 0.1716 | 0.0333 |
| Pack_4 | A_to_B | train_top2 | ExtraTrees | 3 | 0.1664 | 0.0161 |
| Pack_4 | A_to_B | train_top2 | LinearSVC_fixed | 3 | 0.2044 | 0.0426 |
| Pack_4 | A_to_B | train_top2 | SVC_RBF_baseline | 3 | 0.1624 | 0.0225 |
| Pack_4 | A_to_B | train_top2 | SVC_RBF_tuned | 3 | 0.1778 | 0.0226 |
| Pack_4 | B_to_A | baseline_full | ExtraTrees | 3 | 0.1781 | 0.0278 |
| Pack_4 | B_to_A | baseline_full | LinearSVC_fixed | 3 | 0.1803 | 0.0089 |
| Pack_4 | B_to_A | baseline_full | SVC_RBF_baseline | 3 | 0.1761 | 0.0095 |
| Pack_4 | B_to_A | baseline_full | SVC_RBF_tuned | 3 | 0.1722 | 0.0061 |
| Pack_4 | B_to_A | train_top2 | ExtraTrees | 3 | 0.1698 | 0.0237 |
| Pack_4 | B_to_A | train_top2 | LinearSVC_fixed | 3 | 0.1803 | 0.0089 |
| Pack_4 | B_to_A | train_top2 | SVC_RBF_baseline | 3 | 0.1761 | 0.0095 |
| Pack_4 | B_to_A | train_top2 | SVC_RBF_tuned | 3 | 0.1756 | 0.0102 |
| Pack_4 | B_to_B | baseline_full | ExtraTrees | 3 | 0.3132 | 0.0732 |
| Pack_4 | B_to_B | baseline_full | LinearSVC_fixed | 3 | 0.2914 | 0.0349 |
| Pack_4 | B_to_B | baseline_full | SVC_RBF_baseline | 3 | 0.3059 | 0.0505 |
| Pack_4 | B_to_B | baseline_full | SVC_RBF_tuned | 3 | 0.2641 | 0.1154 |
| Pack_4 | B_to_B | train_top2 | ExtraTrees | 3 | 0.3197 | 0.0657 |
| Pack_4 | B_to_B | train_top2 | LinearSVC_fixed | 3 | 0.2914 | 0.0349 |
| Pack_4 | B_to_B | train_top2 | SVC_RBF_baseline | 3 | 0.3059 | 0.0505 |
| Pack_4 | B_to_B | train_top2 | SVC_RBF_tuned | 3 | 0.2637 | 0.1101 |

## Baseline parity

Compared **48** baseline_full/SVC_RBF_baseline rows with EXP-001; maximum absolute BA difference = **0**.

## Interpretation limits

- The number of independent acquisition dates is small; outer-fold means are exploratory.
- Hyperparameter selection is nested within outer TRAIN, but a small number of TRAIN dates may force fallback parameters.
- Physical A/B pairing, analyte semantics and the official inference-time data availability remain unconfirmed.
- Preprocessing remains a reconstruction pending comparison with the organizers' original notebook.
- Do not select a final model solely from pooled metrics; inspect each Pack, direction and outer date.
- Same-sensor controls are not transfer scores.

## Local outputs

- metrics_summary.csv; metrics_by_fold.csv; predictions.csv; confusion_matrix.csv; tuning_by_fold.csv; selected_channels_by_fold.csv; fold_errors.csv.
- Keep predictions.csv and all raw/cache files local; publish only compact reports and approved aggregate tables.
