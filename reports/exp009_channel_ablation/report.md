# EXP-009 - fold-local source-TRAIN channel ablation

- Folds processed: **12**
- Metric rows: **288**
- Prediction rows: **58536**
- Confusion-matrix cells: **10368**
- Selected-channel audit rows: **400**
- Fold/variant errors: **0**

## Protocol

- baseline_full uses the unchanged 36x100 tensor flattened to 3,600 features.
- train_top2 selects the two strongest channels; train_all_scored retains every channel with a finite score (at least two per phase). Both are selected independently for cooling/heating from source-sensor TRAIN labels only within each fold.
- Selection score is range of six class medians divided by median within-class IQR of per-measurement channel medians; each class needs at least five valid TRAIN measurements.
- Selected physical channel IDs are applied unchanged to source TRAIN and target TEST; one phase validity-mask row is retained for each phase.
- StandardScaler and SVC are fitted only on source TRAIN. A_to_B/B_to_A are transfer tasks; A_to_A/B_to_B are controls.
- Dummy_prior is included as a feature-independent control.
- No production preprocessing, feature cache or baseline file is modified.

## Metrics summary

| Pack | Direction | Variant | Model | Folds | Mean BA | SD BA | Features |
|---|---|---|---|---:|---:|---:|---:|
| Pack_1 | A_to_A | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_1 | A_to_A | baseline_full | SVC_RBF | 3 | 0.3739 | 0.0978 | 3600 |
| Pack_1 | A_to_A | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | A_to_A | train_all_scored | SVC_RBF | 3 | 0.3565 | 0.1196 | 600 |
| Pack_1 | A_to_A | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | A_to_A | train_top2 | SVC_RBF | 3 | 0.3565 | 0.1196 | 600 |
| Pack_1 | A_to_B | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_1 | A_to_B | baseline_full | SVC_RBF | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_1 | A_to_B | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | A_to_B | train_all_scored | SVC_RBF | 3 | 0.1750 | 0.0222 | 600 |
| Pack_1 | A_to_B | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | A_to_B | train_top2 | SVC_RBF | 3 | 0.1750 | 0.0222 | 600 |
| Pack_1 | B_to_A | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_1 | B_to_A | baseline_full | SVC_RBF | 3 | 0.2340 | 0.0605 | 3600 |
| Pack_1 | B_to_A | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | B_to_A | train_all_scored | SVC_RBF | 3 | 0.2488 | 0.0397 | 600 |
| Pack_1 | B_to_A | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | B_to_A | train_top2 | SVC_RBF | 3 | 0.2488 | 0.0397 | 600 |
| Pack_1 | B_to_B | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_1 | B_to_B | baseline_full | SVC_RBF | 3 | 0.3843 | 0.1462 | 3600 |
| Pack_1 | B_to_B | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | B_to_B | train_all_scored | SVC_RBF | 3 | 0.4127 | 0.0664 | 600 |
| Pack_1 | B_to_B | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_1 | B_to_B | train_top2 | SVC_RBF | 3 | 0.4127 | 0.0664 | 600 |
| Pack_2 | A_to_A | baseline_full | Dummy_prior | 2 | 0.1667 | 0.0000 | 3600 |
| Pack_2 | A_to_A | baseline_full | SVC_RBF | 2 | 0.3408 | 0.0730 | 3600 |
| Pack_2 | A_to_A | train_all_scored | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | A_to_A | train_all_scored | SVC_RBF | 2 | 0.3016 | 0.0278 | 600 |
| Pack_2 | A_to_A | train_top2 | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | A_to_A | train_top2 | SVC_RBF | 2 | 0.3016 | 0.0278 | 600 |
| Pack_2 | A_to_B | baseline_full | Dummy_prior | 2 | 0.1667 | 0.0000 | 3600 |
| Pack_2 | A_to_B | baseline_full | SVC_RBF | 2 | 0.1639 | 0.0039 | 3600 |
| Pack_2 | A_to_B | train_all_scored | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | A_to_B | train_all_scored | SVC_RBF | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | A_to_B | train_top2 | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | A_to_B | train_top2 | SVC_RBF | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | B_to_A | baseline_full | Dummy_prior | 2 | 0.1667 | 0.0000 | 3600 |
| Pack_2 | B_to_A | baseline_full | SVC_RBF | 2 | 0.1639 | 0.0039 | 3600 |
| Pack_2 | B_to_A | train_all_scored | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | B_to_A | train_all_scored | SVC_RBF | 2 | 0.1777 | 0.0156 | 600 |
| Pack_2 | B_to_A | train_top2 | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | B_to_A | train_top2 | SVC_RBF | 2 | 0.1777 | 0.0156 | 600 |
| Pack_2 | B_to_B | baseline_full | Dummy_prior | 2 | 0.1667 | 0.0000 | 3600 |
| Pack_2 | B_to_B | baseline_full | SVC_RBF | 2 | 0.2345 | 0.0578 | 3600 |
| Pack_2 | B_to_B | train_all_scored | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | B_to_B | train_all_scored | SVC_RBF | 2 | 0.2462 | 0.0889 | 600 |
| Pack_2 | B_to_B | train_top2 | Dummy_prior | 2 | 0.1667 | 0.0000 | 600 |
| Pack_2 | B_to_B | train_top2 | SVC_RBF | 2 | 0.2462 | 0.0889 | 600 |
| Pack_3 | A_to_A | baseline_full | Dummy_prior | 4 | 0.1667 | 0.0000 | 3600 |
| Pack_3 | A_to_A | baseline_full | SVC_RBF | 4 | 0.4383 | 0.0706 | 3600 |
| Pack_3 | A_to_A | train_all_scored | Dummy_prior | 4 | 0.1667 | 0.0000 | 600 |
| Pack_3 | A_to_A | train_all_scored | SVC_RBF | 4 | 0.3877 | 0.0825 | 600 |
| Pack_3 | A_to_A | train_top2 | Dummy_prior | 4 | 0.1667 | 0.0000 | 600 |
| Pack_3 | A_to_A | train_top2 | SVC_RBF | 4 | 0.3877 | 0.0825 | 600 |
| Pack_3 | A_to_B | baseline_full | Dummy_prior | 4 | 0.1667 | 0.0000 | 3600 |
| Pack_3 | A_to_B | baseline_full | SVC_RBF | 4 | 0.1667 | 0.0000 | 3600 |
| Pack_3 | A_to_B | train_all_scored | Dummy_prior | 4 | 0.1667 | 0.0000 | 600 |
| Pack_3 | A_to_B | train_all_scored | SVC_RBF | 4 | 0.1806 | 0.0179 | 600 |
| Pack_3 | A_to_B | train_top2 | Dummy_prior | 4 | 0.1667 | 0.0000 | 600 |
| Pack_3 | A_to_B | train_top2 | SVC_RBF | 4 | 0.1806 | 0.0179 | 600 |
| Pack_3 | B_to_A | baseline_full | Dummy_prior | 4 | 0.1667 | 0.0000 | 3600 |
| Pack_3 | B_to_A | baseline_full | SVC_RBF | 4 | 0.1829 | 0.0374 | 3600 |
| Pack_3 | B_to_A | train_all_scored | Dummy_prior | 4 | 0.1667 | 0.0000 | 800 |
| Pack_3 | B_to_A | train_all_scored | SVC_RBF | 4 | 0.1884 | 0.0638 | 800 |
| Pack_3 | B_to_A | train_top2 | Dummy_prior | 4 | 0.1667 | 0.0000 | 600 |
| Pack_3 | B_to_A | train_top2 | SVC_RBF | 4 | 0.1961 | 0.0552 | 600 |
| Pack_3 | B_to_B | baseline_full | Dummy_prior | 4 | 0.1667 | 0.0000 | 3600 |
| Pack_3 | B_to_B | baseline_full | SVC_RBF | 4 | 0.5512 | 0.1001 | 3600 |
| Pack_3 | B_to_B | train_all_scored | Dummy_prior | 4 | 0.1667 | 0.0000 | 800 |
| Pack_3 | B_to_B | train_all_scored | SVC_RBF | 4 | 0.5117 | 0.0354 | 800 |
| Pack_3 | B_to_B | train_top2 | Dummy_prior | 4 | 0.1667 | 0.0000 | 600 |
| Pack_3 | B_to_B | train_top2 | SVC_RBF | 4 | 0.5078 | 0.0893 | 600 |
| Pack_4 | A_to_A | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_4 | A_to_A | baseline_full | SVC_RBF | 3 | 0.1854 | 0.0551 | 3600 |
| Pack_4 | A_to_A | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | A_to_A | train_all_scored | SVC_RBF | 3 | 0.1854 | 0.0551 | 600 |
| Pack_4 | A_to_A | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | A_to_A | train_top2 | SVC_RBF | 3 | 0.1854 | 0.0551 | 600 |
| Pack_4 | A_to_B | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_4 | A_to_B | baseline_full | SVC_RBF | 3 | 0.1624 | 0.0225 | 3600 |
| Pack_4 | A_to_B | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | A_to_B | train_all_scored | SVC_RBF | 3 | 0.1624 | 0.0225 | 600 |
| Pack_4 | A_to_B | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | A_to_B | train_top2 | SVC_RBF | 3 | 0.1624 | 0.0225 | 600 |
| Pack_4 | B_to_A | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_4 | B_to_A | baseline_full | SVC_RBF | 3 | 0.1761 | 0.0095 | 3600 |
| Pack_4 | B_to_A | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | B_to_A | train_all_scored | SVC_RBF | 3 | 0.1761 | 0.0095 | 600 |
| Pack_4 | B_to_A | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | B_to_A | train_top2 | SVC_RBF | 3 | 0.1761 | 0.0095 | 600 |
| Pack_4 | B_to_B | baseline_full | Dummy_prior | 3 | 0.1667 | 0.0000 | 3600 |
| Pack_4 | B_to_B | baseline_full | SVC_RBF | 3 | 0.3059 | 0.0505 | 3600 |
| Pack_4 | B_to_B | train_all_scored | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | B_to_B | train_all_scored | SVC_RBF | 3 | 0.3059 | 0.0505 | 600 |
| Pack_4 | B_to_B | train_top2 | Dummy_prior | 3 | 0.1667 | 0.0000 | 600 |
| Pack_4 | B_to_B | train_top2 | SVC_RBF | 3 | 0.3059 | 0.0505 | 600 |

## Baseline parity check

Compared **96** baseline_full rows with saved EXP-001 metrics; maximum absolute BA difference = **0**.
Zero difference confirms the unchanged full-feature branch reproduces saved baseline on matched folds.

## Interpretation limits

- Selection is fold-local and source-sensor TRAIN-only; target TEST labels and target TRAIN features do not determine selected channels.
- A higher mean alone is insufficient: inspect every fold, both transfer directions and Pack-specific results.
- The univariate selection score can be unstable when within-class IQR is small; review selected_channels_by_fold.csv.
- Each Pack has only 2-4 date folds; fold means are not precise population estimates.
- Physical A/B pairings, class semantics and inference-time sensor availability remain unconfirmed.
- The reconstructed preprocessing still requires comparison with the organizers' original notebook.
- No raw CSV, NPZ cache or feature tensor is written to the report directory.
