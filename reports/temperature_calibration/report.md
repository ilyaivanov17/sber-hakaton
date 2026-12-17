# Paired temperature calibration diagnostics

- Selected measurements: **2439**
- Successfully loaded measurements: **2439**
- Segment/variant result rows: **58536**
- Errors: **0**
- Timestamp tolerance: **1.000 sec**
- Direction smoothing: median window **11 rows**
- Direction threshold: **0.050 °C/sample**

## Protocol and leakage control

Each acquisition date is held out in turn within its Pack. The mapping is fitted
only on paired, unlabeled measurements from the other dates. Held-out A/B
temperatures are used only for evaluation. Calibration is fitted separately
for A→B and B→A. No analyte labels are used by the calibration.

The tested mappings are identity, global affine, direction-specific affine,
and direction-specific monotone isotonic regression. At inference, a mapping
uses only the source sensor's temperature trace and the calibration learned
from TRAIN pairs. This is a diagnostic assumption; confirm that paired
unlabeled calibration data are permitted by the organizers before deployment.

## Summary

| Pack | Direction | Variant | Segments | Median MAE °C | MAE improvement % | Median temporal IoU % | Median range overlap % | Zero temporal overlap % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Pack_1 | A_to_B | affine_all | 2061 | 8.451 | 1.01 | 76.00 | 82.43 | 0.00 |
| Pack_1 | A_to_B | affine_direction | 2061 | 7.116 | 12.87 | 76.00 | 82.43 | 0.00 |
| Pack_1 | A_to_B | identity | 2061 | 8.413 | 0.00 | 76.00 | 82.45 | 0.00 |
| Pack_1 | A_to_B | isotonic_direction | 2061 | 2.574 | 67.42 | 76.00 | 80.47 | 0.00 |
| Pack_1 | B_to_A | affine_all | 2061 | 8.408 | 0.63 | 76.00 | 85.43 | 0.00 |
| Pack_1 | B_to_A | affine_direction | 2061 | 4.931 | 34.10 | 76.00 | 78.02 | 0.00 |
| Pack_1 | B_to_A | identity | 2061 | 8.413 | 0.00 | 76.00 | 82.45 | 0.00 |
| Pack_1 | B_to_A | isotonic_direction | 2061 | 3.409 | 56.61 | 76.00 | 76.18 | 0.00 |
| Pack_2 | A_to_B | affine_all | 1044 | 8.079 | 1.77 | 80.12 | 84.75 | 0.00 |
| Pack_2 | A_to_B | affine_direction | 1044 | 4.778 | 39.25 | 80.12 | 76.68 | 0.00 |
| Pack_2 | A_to_B | identity | 1044 | 8.202 | 0.00 | 80.12 | 81.31 | 0.00 |
| Pack_2 | A_to_B | isotonic_direction | 1044 | 2.543 | 69.34 | 80.12 | 77.79 | 0.00 |
| Pack_2 | B_to_A | affine_all | 1044 | 7.824 | 4.58 | 80.12 | 79.36 | 0.00 |
| Pack_2 | B_to_A | affine_direction | 1044 | 6.527 | 20.04 | 80.12 | 79.36 | 0.00 |
| Pack_2 | B_to_A | identity | 1044 | 8.202 | 0.00 | 80.12 | 81.31 | 0.00 |
| Pack_2 | B_to_A | isotonic_direction | 1044 | 1.729 | 78.86 | 80.12 | 80.31 | 0.00 |
| Pack_3 | A_to_B | affine_all | 2607 | 6.114 | -1.50 | 81.56 | 88.57 | 0.00 |
| Pack_3 | A_to_B | affine_direction | 2607 | 5.749 | 12.95 | 81.56 | 89.91 | 0.00 |
| Pack_3 | A_to_B | identity | 2607 | 6.018 | 0.00 | 81.56 | 88.72 | 0.00 |
| Pack_3 | A_to_B | isotonic_direction | 2607 | 5.635 | 13.70 | 81.56 | 89.07 | 0.00 |
| Pack_3 | B_to_A | affine_all | 2607 | 6.396 | -5.96 | 81.56 | 88.55 | 0.00 |
| Pack_3 | B_to_A | affine_direction | 2607 | 5.586 | 14.50 | 81.56 | 83.75 | 0.00 |
| Pack_3 | B_to_A | identity | 2607 | 6.018 | 0.00 | 81.56 | 88.72 | 0.00 |
| Pack_3 | B_to_A | isotonic_direction | 2607 | 5.660 | 14.30 | 81.56 | 87.41 | 0.00 |
| Pack_4 | A_to_B | affine_all | 1605 | 5.133 | -2.38 | 44.16 | 42.30 | 8.47 |
| Pack_4 | A_to_B | affine_direction | 1605 | 2.129 | 56.84 | 44.16 | 39.29 | 8.47 |
| Pack_4 | A_to_B | identity | 1605 | 4.998 | 0.00 | 44.16 | 42.63 | 8.47 |
| Pack_4 | A_to_B | isotonic_direction | 1605 | 1.231 | 75.64 | 44.16 | 39.65 | 8.47 |
| Pack_4 | B_to_A | affine_all | 1605 | 5.004 | -0.01 | 44.16 | 42.62 | 8.47 |
| Pack_4 | B_to_A | affine_direction | 1605 | 2.285 | 53.96 | 44.16 | 43.30 | 8.47 |
| Pack_4 | B_to_A | identity | 1605 | 4.998 | 0.00 | 44.16 | 42.63 | 8.47 |
| Pack_4 | B_to_A | isotonic_direction | 1605 | 1.257 | 75.14 | 44.16 | 43.18 | 8.47 |

## Interpretation cautions

- These are temperature-alignment diagnostics, not classification scores.
- Heating/cooling time windows are selected from the original source and target traces before calibration; mapping changes temperature values/range metrics but cannot change the selected time indices.
- Results are summarized over held-out measurement segments; samples from the
  same acquisition date never appear on both sides of a fold.
- The calibration uses paired A/B temperature traces from TRAIN measurements.
  It is not a valid single-sensor-only protocol if such paired calibration
  records are unavailable or disallowed.
- No production preprocessing or feature cache is modified.
