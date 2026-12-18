# EXP-012 — PyTorch source-only MLP

- Metric rows: **48**
- Fold errors: **0**
- Tuning records: **96**
- Device: **cuda**
- PyTorch: **2.16.0+cu135**
- NumPy: **2.5.5**

## Protocol

- Source-only: target TEST features are transformed with source TRAIN statistics; they are never used to fit normalization or model weights.
- No target TRAIN measurements, target calibration, or target labels are used for fitting.
- Normalization is fitted per signal channel on valid source TRAIN grid points only; mask rows 17 and 35 remain binary and unscaled.
- Inner validation leaves one acquisition date out from outer TRAIN; it is disabled when any inner split lacks one or more classes.
- Dropout is selected from two predeclared candidates by mean inner-date macro recall. Final training uses the median inner best epoch.
- Fallback uses the first predeclared candidate and the fixed configured epoch count; it does not split samples randomly.
- A_to_B and B_to_A are transfer metrics. A_to_A and B_to_B are diagnostic same-sensor controls.
- Outer TEST labels are read for metrics only after model fitting and prediction.
- Inputs are reconstructed local 36x100 features. Official preprocessing/notebook and hidden-test rules remain unconfirmed; results are exploratory.

## Aggregate Balanced Accuracy

| Pack | Direction | Folds | Mean BA | SD BA |
|---|---|---:|---:|---:|
| Pack_1 | A_to_A | 3 | 0.3292 | 0.0480 |
| Pack_1 | A_to_B | 3 | 0.1982 | 0.0658 |
| Pack_1 | B_to_A | 3 | 0.2232 | 0.0471 |
| Pack_1 | B_to_B | 3 | 0.2905 | 0.0464 |
| Pack_2 | A_to_A | 2 | 0.2913 | 0.0026 |
| Pack_2 | A_to_B | 2 | 0.1863 | 0.0103 |
| Pack_2 | B_to_A | 2 | 0.2003 | 0.0388 |
| Pack_2 | B_to_B | 2 | 0.2981 | 0.0075 |
| Pack_3 | A_to_A | 4 | 0.4471 | 0.1158 |
| Pack_3 | A_to_B | 4 | 0.2581 | 0.0568 |
| Pack_3 | B_to_A | 4 | 0.2309 | 0.0601 |
| Pack_3 | B_to_B | 4 | 0.4643 | 0.0093 |
| Pack_4 | A_to_A | 3 | 0.2109 | 0.0195 |
| Pack_4 | A_to_B | 3 | 0.1832 | 0.0238 |
| Pack_4 | B_to_A | 3 | 0.1755 | 0.0292 |
| Pack_4 | B_to_B | 3 | 0.3466 | 0.0547 |

## Interpretation limits

- This is an internal research evaluation, not the organizer's official score.
- Packs and their six class labels remain separate; do not pool classes across Packs.
- Transfer directions are reported separately. Same-sensor controls are not transfer results.
- A model that improves one direction or Pack is not automatically a universal transfer solution.
- Raw CSVs, NPZ feature cache, sample-level predictions, and checkpoints must remain local.
