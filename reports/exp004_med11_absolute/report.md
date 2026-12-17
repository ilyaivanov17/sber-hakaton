# Cross-sensor baseline results

- Fold results: **96**
- Prediction rows: **19512**
- Fold errors: **0**

The same date-blocked folds were used in both transfer directions. StandardScaler is fitted only on the source-side TRAIN fold.

| Pack | Direction | Model | Folds | Mean BA | Std BA | Macro precision | Macro recall |
|---|---|---|---:|---:|---:|---:|---:|
| Pack_1 | A_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_A | SVC_RBF | 3 | 0.4212 | 0.1235 | 0.5054 | 0.4212 |
| Pack_1 | A_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_B | SVC_RBF | 3 | 0.1667 | 0.0000 | 0.0242 | 0.1667 |
| Pack_1 | B_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_A | SVC_RBF | 3 | 0.1928 | 0.0452 | 0.0991 | 0.1928 |
| Pack_1 | B_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_B | SVC_RBF | 3 | 0.3746 | 0.1380 | 0.4437 | 0.3746 |
| Pack_2 | A_to_A | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_A | SVC_RBF | 2 | 0.3750 | 0.0905 | 0.3726 | 0.3750 |
| Pack_2 | A_to_B | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_B | SVC_RBF | 2 | 0.1878 | 0.0299 | 0.0707 | 0.1878 |
| Pack_2 | B_to_A | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_A | SVC_RBF | 2 | 0.1694 | 0.0039 | 0.0577 | 0.1694 |
| Pack_2 | B_to_B | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_B | SVC_RBF | 2 | 0.2477 | 0.0663 | 0.2077 | 0.2477 |
| Pack_3 | A_to_A | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_A | SVC_RBF | 4 | 0.5518 | 0.0639 | 0.5717 | 0.5518 |
| Pack_3 | A_to_B | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_B | SVC_RBF | 4 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_A | SVC_RBF | 4 | 0.1635 | 0.0066 | 0.1614 | 0.1635 |
| Pack_3 | B_to_B | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_B | SVC_RBF | 4 | 0.6043 | 0.0991 | 0.6637 | 0.6043 |
| Pack_4 | A_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_A | SVC_RBF | 3 | 0.3079 | 0.0451 | 0.2617 | 0.3079 |
| Pack_4 | A_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_B | SVC_RBF | 3 | 0.1844 | 0.0208 | 0.0892 | 0.1844 |
| Pack_4 | B_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_A | SVC_RBF | 3 | 0.1640 | 0.0025 | 0.0264 | 0.1640 |
| Pack_4 | B_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_B | SVC_RBF | 3 | 0.2954 | 0.0532 | 0.2330 | 0.2954 |

## Interpretation notes

- A_to_B and B_to_A are the cross-sensor transfer tasks; compare SVC_RBF against Dummy_prior.
- A_to_A and B_to_B are same-sensor diagnostic controls, not cross-sensor transfer scores.
- If same-sensor BA is high but cross-sensor BA is low, domain shift is the main suspect. If both are low, inspect labels, features and preprocessing first.
- Inspect per-fold metrics, predictions and confusion_matrix.csv before drawing conclusions.
- Results are exploratory until the reconstructed feature pipeline is checked against the organizers' original notebook and the exp-pair map is confirmed.
- Do not pool class labels across Packs.