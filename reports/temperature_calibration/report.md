# Paired temperature calibration diagnostics

- Selected measurements: **48**
- Successfully loaded measurements: **48**
- Segment/variant result rows: **1152**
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
| Pack_1 | A_to_B | affine_all | 36 | 8.700 | 0.98 | 76.87 | 82.43 | 0.00 |
| Pack_1 | A_to_B | affine_direction | 36 | 7.193 | 15.31 | 80.01 | 82.46 | 0.00 |
| Pack_1 | A_to_B | identity | 36 | 8.539 | 0.00 | 75.84 | 82.45 | 0.00 |
| Pack_1 | A_to_B | isotonic_direction | 36 | 2.669 | 67.19 | 13.38 | 14.72 | 0.00 |
| Pack_1 | B_to_A | affine_all | 36 | 8.640 | 0.73 | 75.84 | 85.53 | 0.00 |
| Pack_1 | B_to_A | affine_direction | 36 | 5.055 | 34.33 | 78.20 | 87.19 | 0.00 |
| Pack_1 | B_to_A | identity | 36 | 8.539 | 0.00 | 75.84 | 82.45 | 0.00 |
| Pack_1 | B_to_A | isotonic_direction | 36 | 3.463 | 55.53 | 10.91 | 12.57 | 0.00 |
| Pack_2 | A_to_B | affine_all | 36 | 8.349 | 1.58 | 80.00 | 84.77 | 0.00 |
| Pack_2 | A_to_B | affine_direction | 36 | 5.107 | 39.10 | 81.47 | 85.32 | 0.00 |
| Pack_2 | A_to_B | identity | 36 | 8.440 | 0.00 | 80.00 | 80.95 | 0.00 |
| Pack_2 | A_to_B | isotonic_direction | 36 | 2.984 | 65.18 | 28.88 | 33.32 | 0.00 |
| Pack_2 | B_to_A | affine_all | 36 | 8.136 | 4.61 | 80.00 | 78.89 | 0.00 |
| Pack_2 | B_to_A | affine_direction | 36 | 6.996 | 19.27 | 83.08 | 78.89 | 0.00 |
| Pack_2 | B_to_A | identity | 36 | 8.440 | 0.00 | 80.00 | 80.95 | 0.00 |
| Pack_2 | B_to_A | isotonic_direction | 36 | 2.192 | 74.33 | 42.57 | 35.24 | 0.00 |
| Pack_3 | A_to_B | affine_all | 36 | 5.799 | -1.55 | 80.56 | 89.49 | 0.00 |
| Pack_3 | A_to_B | affine_direction | 36 | 6.265 | 0.48 | 88.75 | 92.78 | 0.00 |
| Pack_3 | A_to_B | identity | 36 | 5.664 | 0.00 | 84.76 | 91.12 | 0.00 |
| Pack_3 | A_to_B | isotonic_direction | 36 | 6.191 | 1.65 | 3.59 | 5.28 | 33.33 |
| Pack_3 | B_to_A | affine_all | 36 | 6.114 | -7.65 | 84.76 | 90.87 | 0.00 |
| Pack_3 | B_to_A | affine_direction | 36 | 5.876 | 5.74 | 87.48 | 91.06 | 0.00 |
| Pack_3 | B_to_A | identity | 36 | 5.664 | 0.00 | 84.76 | 91.12 | 0.00 |
| Pack_3 | B_to_A | isotonic_direction | 36 | 6.127 | -0.52 | 3.80 | 4.58 | 22.22 |
| Pack_4 | A_to_B | affine_all | 36 | 5.104 | -2.35 | 45.01 | 42.95 | 11.11 |
| Pack_4 | A_to_B | affine_direction | 36 | 2.154 | 56.13 | 48.52 | 43.32 | 11.11 |
| Pack_4 | A_to_B | identity | 36 | 4.967 | 0.00 | 45.01 | 43.40 | 11.11 |
| Pack_4 | A_to_B | isotonic_direction | 36 | 1.345 | 73.87 | 0.00 | 4.01 | 66.67 |
| Pack_4 | B_to_A | affine_all | 36 | 4.965 | -0.05 | 45.01 | 43.38 | 11.11 |
| Pack_4 | B_to_A | affine_direction | 36 | 2.354 | 54.36 | 47.94 | 43.38 | 11.11 |
| Pack_4 | B_to_A | identity | 36 | 4.967 | 0.00 | 45.01 | 43.40 | 11.11 |
| Pack_4 | B_to_A | isotonic_direction | 36 | 1.332 | 73.09 | 4.54 | 6.80 | 41.67 |

## Interpretation cautions

- These are temperature-alignment diagnostics, not classification scores.
- Results are summarized over held-out measurement segments; samples from the
  same acquisition date never appear on both sides of a fold.
- The calibration uses paired A/B temperature traces from TRAIN measurements.
  It is not a valid single-sensor-only protocol if such paired calibration
  records are unavailable or disallowed.
- No production preprocessing or feature cache is modified.
