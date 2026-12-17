# Temperature-calibrated cross-sensor classification

- Selected paired measurements: **2439**
- Successfully loaded paired temperature records: **2439**
- Metric rows: **144**
- Prediction rows: **29268**
- Fold/feature/model errors: **0**
- Timestamp alignment tolerance: **1.000 sec**

## Protocol and leakage control

The existing date-blocked folds are reused. For each fold and transfer direction,
temperature mappings are fitted only on paired, unlabeled TRAIN measurements.
The source-side TRAIN features are rebuilt with that mapping. The target-side
TEST features are taken from the unchanged, native-temperature feature cache.
No TEST temperature pair or TEST label is used to fit calibration. The scaler
and classifier are fitted only on source TRAIN features.

Direction runs are selected using the original sensor temperature trace before
the optional coordinate mapping. The mapping changes only the temperature
coordinate used for interpolation onto the canonical grid.

Variants: identity, direction-specific affine, and direction-specific isotonic.
Models: the configured RBF SVC and Dummy prior baseline.

IMPORTANT: this is a paired-unlabeled TRAIN calibration protocol. It is valid
for the competition only if the organizers permit using paired target-sensor
TRAIN measurements without analyte labels for calibration.

## Results

| Pack | Direction | Variant | Model | Folds | Predictions | Mean BA | Std BA | Macro precision | Macro recall |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Pack_1 | A_to_B | affine_direction | Dummy_prior | 3 | 687 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_B | affine_direction | SVC_RBF | 3 | 687 | 0.1667 | 0.0000 | 0.0297 | 0.1667 |
| Pack_1 | A_to_B | identity | Dummy_prior | 3 | 687 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_B | identity | SVC_RBF | 3 | 687 | 0.1667 | 0.0000 | 0.0275 | 0.1667 |
| Pack_1 | A_to_B | isotonic_direction | Dummy_prior | 3 | 687 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | A_to_B | isotonic_direction | SVC_RBF | 3 | 687 | 0.1667 | 0.0000 | 0.0282 | 0.1667 |
| Pack_1 | B_to_A | affine_direction | Dummy_prior | 3 | 687 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_A | affine_direction | SVC_RBF | 3 | 687 | 0.1926 | 0.0242 | 0.1845 | 0.1926 |
| Pack_1 | B_to_A | identity | Dummy_prior | 3 | 687 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_A | identity | SVC_RBF | 3 | 687 | 0.2340 | 0.0605 | 0.2778 | 0.2340 |
| Pack_1 | B_to_A | isotonic_direction | Dummy_prior | 3 | 687 | 0.1667 | 0.0000 | 0.0246 | 0.1667 |
| Pack_1 | B_to_A | isotonic_direction | SVC_RBF | 3 | 687 | 0.1996 | 0.0343 | 0.1326 | 0.1996 |
| Pack_2 | A_to_B | affine_direction | Dummy_prior | 2 | 348 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_B | affine_direction | SVC_RBF | 2 | 348 | 0.1903 | 0.0335 | 0.1163 | 0.1903 |
| Pack_2 | A_to_B | identity | Dummy_prior | 2 | 348 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_B | identity | SVC_RBF | 2 | 348 | 0.1639 | 0.0039 | 0.0223 | 0.1639 |
| Pack_2 | A_to_B | isotonic_direction | Dummy_prior | 2 | 348 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | A_to_B | isotonic_direction | SVC_RBF | 2 | 348 | 0.1768 | 0.0144 | 0.0850 | 0.1768 |
| Pack_2 | B_to_A | affine_direction | Dummy_prior | 2 | 348 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_A | affine_direction | SVC_RBF | 2 | 348 | 0.1667 | 0.0000 | 0.0275 | 0.1667 |
| Pack_2 | B_to_A | identity | Dummy_prior | 2 | 348 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_A | identity | SVC_RBF | 2 | 348 | 0.1639 | 0.0039 | 0.0271 | 0.1639 |
| Pack_2 | B_to_A | isotonic_direction | Dummy_prior | 2 | 348 | 0.1667 | 0.0000 | 0.0344 | 0.1667 |
| Pack_2 | B_to_A | isotonic_direction | SVC_RBF | 2 | 348 | 0.1667 | 0.0000 | 0.0297 | 0.1667 |
| Pack_3 | A_to_B | affine_direction | Dummy_prior | 4 | 869 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_B | affine_direction | SVC_RBF | 4 | 869 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | identity | Dummy_prior | 4 | 869 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_B | identity | SVC_RBF | 4 | 869 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | isotonic_direction | Dummy_prior | 4 | 869 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | A_to_B | isotonic_direction | SVC_RBF | 4 | 869 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | affine_direction | Dummy_prior | 4 | 869 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_A | affine_direction | SVC_RBF | 4 | 869 | 0.1784 | 0.0209 | 0.1358 | 0.1784 |
| Pack_3 | B_to_A | identity | Dummy_prior | 4 | 869 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_A | identity | SVC_RBF | 4 | 869 | 0.1829 | 0.0374 | 0.1955 | 0.1829 |
| Pack_3 | B_to_A | isotonic_direction | Dummy_prior | 4 | 869 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_3 | B_to_A | isotonic_direction | SVC_RBF | 4 | 869 | 0.1632 | 0.0070 | 0.0529 | 0.1632 |
| Pack_4 | A_to_B | affine_direction | Dummy_prior | 3 | 535 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_B | affine_direction | SVC_RBF | 3 | 535 | 0.1713 | 0.0081 | 0.1309 | 0.1713 |
| Pack_4 | A_to_B | identity | Dummy_prior | 3 | 535 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_B | identity | SVC_RBF | 3 | 535 | 0.1624 | 0.0225 | 0.1008 | 0.1624 |
| Pack_4 | A_to_B | isotonic_direction | Dummy_prior | 3 | 535 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | A_to_B | isotonic_direction | SVC_RBF | 3 | 535 | 0.1632 | 0.0146 | 0.0891 | 0.1632 |
| Pack_4 | B_to_A | affine_direction | Dummy_prior | 3 | 535 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_A | affine_direction | SVC_RBF | 3 | 535 | 0.1705 | 0.0049 | 0.0756 | 0.1705 |
| Pack_4 | B_to_A | identity | Dummy_prior | 3 | 535 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_A | identity | SVC_RBF | 3 | 535 | 0.1761 | 0.0095 | 0.0646 | 0.1761 |
| Pack_4 | B_to_A | isotonic_direction | Dummy_prior | 3 | 535 | 0.1667 | 0.0000 | 0.0223 | 0.1667 |
| Pack_4 | B_to_A | isotonic_direction | SVC_RBF | 3 | 535 | 0.1760 | 0.0270 | 0.0689 | 0.1760 |

## Interpretation cautions

- These are exploratory classification results using reconstructed preprocessing.
- Compare each calibrated variant with identity using the same Pack/date folds.
- Compare with same-sensor controls from EXP-001; do not treat them as transfer scores.
- Temperature MAE improvement does not guarantee class-separation improvement.
- Confirm experimental pair mapping, class semantics and organizer permission for
  paired unlabeled TRAIN calibration before promoting this approach.
- No raw CSV or feature cache is written to the repository by this script.
