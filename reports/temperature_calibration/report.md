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
| Pack_1 | A_to_B | affine_all | 36 | 8.700 | 0.98 | 75.84 | 82.43 | 0.00 |
| Pack_1 | A_to_B | affine_direction | 36 | 7.193 | 15.31 | 75.84 | 82.43 | 0.00 |
| Pack_1 | A_to_B | identity | 36 | 8.539 | 0.00 | 75.84 | 82.45 | 0.00 |
| Pack_1 | A_to_B | isotonic_direction | 36 | 2.669 | 67.19 | 75.84 | 80.75 | 0.00 |
| Pack_1 | B_to_A | affine_all | 36 | 8.640 | 0.73 | 75.84 | 85.53 | 0.00 |
| Pack_1 | B_to_A | affine_direction | 36 | 5.055 | 34.33 | 75.84 | 78.07 | 0.00 |
| Pack_1 | B_to_A | identity | 36 | 8.539 | 0.00 | 75.84 | 82.45 | 0.00 |
| Pack_1 | B_to_A | isotonic_direction | 36 | 3.463 | 55.53 | 75.84 | 77.54 | 0.00 |
| Pack_2 | A_to_B | affine_all | 36 | 8.349 | 1.58 | 80.00 | 84.77 | 0.00 |
| Pack_2 | A_to_B | affine_direction | 36 | 5.107 | 39.10 | 80.00 | 76.36 | 0.00 |
| Pack_2 | A_to_B | identity | 36 | 8.440 | 0.00 | 80.00 | 80.95 | 0.00 |
| Pack_2 | A_to_B | isotonic_direction | 36 | 2.984 | 65.18 | 80.00 | 77.83 | 0.00 |
| Pack_2 | B_to_A | affine_all | 36 | 8.136 | 4.61 | 80.00 | 78.89 | 0.00 |
| Pack_2 | B_to_A | affine_direction | 36 | 6.996 | 19.27 | 80.00 | 78.89 | 0.00 |
| Pack_2 | B_to_A | identity | 36 | 8.440 | 0.00 | 80.00 | 80.95 | 0.00 |
| Pack_2 | B_to_A | isotonic_direction | 36 | 2.192 | 74.33 | 80.00 | 79.13 | 0.00 |
| Pack_3 | A_to_B | affine_all | 36 | 5.799 | -1.55 | 84.76 | 89.49 | 0.00 |
| Pack_3 | A_to_B | affine_direction | 36 | 6.265 | 0.48 | 84.76 | 91.88 | 0.00 |
| Pack_3 | A_to_B | identity | 36 | 5.664 | 0.00 | 84.76 | 91.12 | 0.00 |
| Pack_3 | A_to_B | isotonic_direction | 36 | 6.191 | 1.65 | 84.76 | 90.26 | 0.00 |
| Pack_3 | B_to_A | affine_all | 36 | 6.114 | -7.65 | 84.76 | 90.87 | 0.00 |
| Pack_3 | B_to_A | affine_direction | 36 | 5.876 | 5.74 | 84.76 | 84.75 | 0.00 |
| Pack_3 | B_to_A | identity | 36 | 5.664 | 0.00 | 84.76 | 91.12 | 0.00 |
| Pack_3 | B_to_A | isotonic_direction | 36 | 6.127 | -0.52 | 84.76 | 86.26 | 0.00 |
| Pack_4 | A_to_B | affine_all | 36 | 5.104 | -2.35 | 45.01 | 42.95 | 11.11 |
| Pack_4 | A_to_B | affine_direction | 36 | 2.154 | 56.13 | 45.01 | 39.17 | 11.11 |
| Pack_4 | A_to_B | identity | 36 | 4.967 | 0.00 | 45.01 | 43.40 | 11.11 |
| Pack_4 | A_to_B | isotonic_direction | 36 | 1.345 | 73.87 | 45.01 | 39.32 | 11.11 |
| Pack_4 | B_to_A | affine_all | 36 | 4.965 | -0.05 | 45.01 | 43.38 | 11.11 |
| Pack_4 | B_to_A | affine_direction | 36 | 2.354 | 54.36 | 45.01 | 43.43 | 11.11 |
| Pack_4 | B_to_A | identity | 36 | 4.967 | 0.00 | 45.01 | 43.40 | 11.11 |
| Pack_4 | B_to_A | isotonic_direction | 36 | 1.332 | 73.09 | 45.01 | 43.61 | 11.11 |

## Interpretation cautions

- These are temperature-alignment diagnostics, not classification scores.
- Heating/cooling time windows are selected from the original source and target traces before calibration; mapping changes temperature values/range metrics but cannot change the selected time indices.
- Results are summarized over held-out measurement segments; samples from the
  same acquisition date never appear on both sides of a fold.
- The calibration uses paired A/B temperature traces from TRAIN measurements.
  It is not a valid single-sensor-only protocol if such paired calibration
  records are unavailable or disallowed.
- No production preprocessing or feature cache is modified.
