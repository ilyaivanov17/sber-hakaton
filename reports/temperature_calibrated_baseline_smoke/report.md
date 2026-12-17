# Temperature-calibrated cross-sensor classification

- Selected paired measurements: **72**
- Successfully loaded paired temperature records: **72**
- Metric rows: **144**
- Prediction rows: **864**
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
| Pack_1 | A_to_B | affine_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | A_to_B | affine_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | A_to_B | identity | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | A_to_B | identity | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | A_to_B | isotonic_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | A_to_B | isotonic_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | B_to_A | affine_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | B_to_A | affine_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0944 | 0.1667 |
| Pack_1 | B_to_A | identity | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | B_to_A | identity | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0944 | 0.1667 |
| Pack_1 | B_to_A | isotonic_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_1 | B_to_A | isotonic_direction | SVC_RBF | 3 | 18 | 0.2222 | 0.0962 | 0.1056 | 0.2222 |
| Pack_2 | A_to_B | affine_direction | Dummy_prior | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_2 | A_to_B | affine_direction | SVC_RBF | 2 | 12 | 0.3333 | 0.2357 | 0.1667 | 0.3333 |
| Pack_2 | A_to_B | identity | Dummy_prior | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_2 | A_to_B | identity | SVC_RBF | 2 | 12 | 0.2500 | 0.1179 | 0.1181 | 0.2500 |
| Pack_2 | A_to_B | isotonic_direction | Dummy_prior | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_2 | A_to_B | isotonic_direction | SVC_RBF | 2 | 12 | 0.3333 | 0.2357 | 0.1667 | 0.3333 |
| Pack_2 | B_to_A | affine_direction | Dummy_prior | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_2 | B_to_A | affine_direction | SVC_RBF | 2 | 12 | 0.0833 | 0.1179 | 0.0139 | 0.0833 |
| Pack_2 | B_to_A | identity | Dummy_prior | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_2 | B_to_A | identity | SVC_RBF | 2 | 12 | 0.0833 | 0.1179 | 0.0139 | 0.0833 |
| Pack_2 | B_to_A | isotonic_direction | Dummy_prior | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_2 | B_to_A | isotonic_direction | SVC_RBF | 2 | 12 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | affine_direction | Dummy_prior | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | affine_direction | SVC_RBF | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | identity | Dummy_prior | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | identity | SVC_RBF | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | isotonic_direction | Dummy_prior | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | A_to_B | isotonic_direction | SVC_RBF | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | affine_direction | Dummy_prior | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | affine_direction | SVC_RBF | 4 | 24 | 0.1667 | 0.0000 | 0.0326 | 0.1667 |
| Pack_3 | B_to_A | identity | Dummy_prior | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | identity | SVC_RBF | 4 | 24 | 0.2083 | 0.0833 | 0.0569 | 0.2083 |
| Pack_3 | B_to_A | isotonic_direction | Dummy_prior | 4 | 24 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_3 | B_to_A | isotonic_direction | SVC_RBF | 4 | 24 | 0.2083 | 0.0833 | 0.0569 | 0.2083 |
| Pack_4 | A_to_B | affine_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | A_to_B | affine_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_4 | A_to_B | identity | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | A_to_B | identity | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_4 | A_to_B | isotonic_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | A_to_B | isotonic_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0324 | 0.1667 |
| Pack_4 | B_to_A | affine_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | B_to_A | affine_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | B_to_A | identity | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | B_to_A | identity | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | B_to_A | isotonic_direction | Dummy_prior | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |
| Pack_4 | B_to_A | isotonic_direction | SVC_RBF | 3 | 18 | 0.1667 | 0.0000 | 0.0278 | 0.1667 |

## Interpretation cautions

- These are exploratory classification results using reconstructed preprocessing.
- Compare each calibrated variant with identity using the same Pack/date folds.
- Compare with same-sensor controls from EXP-001; do not treat them as transfer scores.
- Temperature MAE improvement does not guarantee class-separation improvement.
- Confirm experimental pair mapping, class semantics and organizer permission for
  paired unlabeled TRAIN calibration before promoting this approach.
- No raw CSV or feature cache is written to the repository by this script.
