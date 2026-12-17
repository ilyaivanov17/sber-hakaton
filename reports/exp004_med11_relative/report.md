# Cross-sensor baseline results

- Fold results: **96**
- Prediction rows: **19512**
- Fold errors: **0**

The same date-blocked folds were used in both transfer directions. StandardScaler is fitted only on the source-side TRAIN fold.

| Pack | Direction | Model | Folds | Mean BA | Std BA | Macro precision | Macro recall |
|---|---|---|---:|---:|---:|---:|---:|
| Pack_1 | A_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_A | SVC_RBF | 3 | 0.3760 | 0.0920 | 0.3959 | 0.3760 |
| Pack_1 | A_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_B | SVC_RBF | 3 | 0.1667 | 0.0000 | 0.0242 | 0.1667 |
| Pack_1 | B_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_A | SVC_RBF | 3 | 0.1418 | 0.0152 | 0.1341 | 0.1418 |
| Pack_1 | B_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_B | SVC_RBF | 3 | 0.3740 | 0.0821 | 0.4524 | 0.3740 |
| Pack_2 | A_to_A | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_A | SVC_RBF | 2 | 0.2745 | 0.0197 | 0.2905 | 0.2745 |
| Pack_2 | A_to_B | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_B | SVC_RBF | 2 | 0.1798 | 0.0138 | 0.1716 | 0.1798 |
| Pack_2 | B_to_A | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_A | SVC_RBF | 2 | 0.1602 | 0.0092 | 0.0709 | 0.1602 |
| Pack_2 | B_to_B | Dummy_prior | 2 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_B | SVC_RBF | 2 | 0.2482 | 0.0412 | 0.2994 | 0.2482 |
| Pack_3 | A_to_A | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_A | SVC_RBF | 4 | 0.4467 | 0.0784 | 0.4638 | 0.4467 |
| Pack_3 | A_to_B | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_B | SVC_RBF | 4 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_A | SVC_RBF | 4 | 0.2008 | 0.0564 | 0.2992 | 0.2008 |
| Pack_3 | B_to_B | Dummy_prior | 4 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_B | SVC_RBF | 4 | 0.4972 | 0.0814 | 0.5589 | 0.4972 |
| Pack_4 | A_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_A | SVC_RBF | 3 | 0.1530 | 0.0181 | 0.1573 | 0.1530 |
| Pack_4 | A_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_B | SVC_RBF | 3 | 0.1537 | 0.0470 | 0.1553 | 0.1537 |
| Pack_4 | B_to_A | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_A | SVC_RBF | 3 | 0.1756 | 0.0075 | 0.1256 | 0.1756 |
| Pack_4 | B_to_B | Dummy_prior | 3 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_B | SVC_RBF | 3 | 0.1917 | 0.0538 | 0.2367 | 0.1917 |

## Interpretation notes

- A_to_B and B_to_A are the cross-sensor transfer tasks; compare SVC_RBF against Dummy_prior.
- A_to_A and B_to_B are same-sensor diagnostic controls, not cross-sensor transfer scores.
- If same-sensor BA is high but cross-sensor BA is low, domain shift is the main suspect. If both are low, inspect labels, features and preprocessing first.
- Inspect per-fold metrics, predictions and confusion_matrix.csv before drawing conclusions.
- Results are exploratory until the reconstructed feature pipeline is checked against the organizers' original notebook and the exp-pair map is confirmed.
- Do not pool class labels across Packs.