# Paired feature-shift diagnostic

- Manifest rows selected: **2439**
- Feature pairs loaded successfully: **2439**
- Cache read errors: **0**
- Compared tensors: **(36, 100)** per sensor; R1–R17, cooling/heating blocks.
- Comparisons use only temperature points where both sensors' validity masks are true.
- This script does not read class labels, fit models, learn calibration, or modify the cache.

## Validity masks

| Pack | Phase | Pairs | Median A coverage | Median B coverage | Median common coverage | Median mask disagreement |
|---|---|---:|---:|---:|---:|---:|
| Pack_1 | cooling | 687 | 83.00% | 72.00% | 71.00% | 14.00% |
| Pack_1 | heating | 687 | 93.00% | 78.00% | 78.00% | 15.00% |
| Pack_2 | cooling | 348 | 72.00% | 78.00% | 66.00% | 18.00% |
| Pack_2 | heating | 348 | 75.00% | 90.00% | 74.00% | 17.00% |
| Pack_3 | cooling | 869 | 77.00% | 87.00% | 77.00% | 10.00% |
| Pack_3 | heating | 869 | 87.00% | 92.00% | 73.00% | 19.00% |
| Pack_4 | cooling | 535 | 8.00% | 19.00% | 0.00% | 18.00% |
| Pack_4 | heating | 535 | 13.00% | 15.00% | 0.00% | 24.00% |

## Largest relative channel differences

Top five channels are ranked by median relative MAE independently for each Pack and phase.
Each measurement contributes one MAE per channel, regardless of its raw row count.

### Pack_1 — cooling

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R11 | 687 | 5.77216e-09 | 577216.0% | 0 | 0.278 |
| R12 | 687 | 9.89522e-10 | 98952.2% | 0 | 0.337 |
| R1 | 687 | 4.39837e-08 | 48.7% | 2.6452e-08 | 0.952 |
| R2 | 687 | 3.0449e-08 | 29.4% | -4.415e-09 | 0.932 |
| R17 | 687 | 7.70741e-14 | 7.7% | 0 | n/a |

### Pack_1 — heating

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R11 | 687 | 4.93584e-09 | 487348.6% | 0 | 0.631 |
| R12 | 687 | 5.70074e-10 | 57007.4% | 0 | 0.354 |
| R1 | 687 | 3.80196e-08 | 47.6% | 2.74088e-08 | 0.995 |
| R2 | 687 | 2.01996e-08 | 23.5% | -3.111e-10 | 0.994 |
| R3 | 687 | 0 | 0.0% | 0 | n/a |

### Pack_2 — cooling

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R11 | 348 | 6.50324e-09 | 649243.8% | 0 | 0.213 |
| R12 | 348 | 1.61925e-09 | 160989.0% | 0 | 0.257 |
| R1 | 348 | 2.93504e-08 | 71.1% | -1.84572e-08 | 0.956 |
| R2 | 348 | 2.06348e-08 | 51.1% | -4.71339e-09 | 0.952 |
| R3 | 348 | 0 | 0.0% | 0 | n/a |

### Pack_2 — heating

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R11 | 348 | 6.27198e-09 | 623005.4% | 0 | 0.394 |
| R12 | 348 | 1.43403e-09 | 142946.7% | 0 | 0.495 |
| R1 | 348 | 2.34394e-08 | 62.6% | -1.67106e-08 | 0.991 |
| R2 | 348 | 1.72478e-08 | 43.9% | -2.24897e-09 | 0.988 |
| R3 | 348 | 0 | 0.0% | 0 | n/a |

### Pack_3 — cooling

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R11 | 868 | 1.65308e-08 | 580292.4% | -1.61076e-08 | 0.442 |
| R12 | 868 | 2.63959e-09 | 262393.2% | 0 | 0.711 |
| R1 | 868 | 8.75676e-08 | 77.0% | 7.93493e-08 | 0.917 |
| R2 | 868 | 5.26063e-08 | 43.5% | 3.72249e-08 | 0.914 |
| R3 | 868 | 0 | 0.0% | 0 | n/a |

### Pack_3 — heating

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R11 | 867 | 1.26123e-08 | 589830.1% | -4.53416e-09 | 0.536 |
| R12 | 867 | 1.95312e-09 | 152161.8% | 0 | 0.864 |
| R1 | 867 | 7.51011e-08 | 62.9% | 7.36705e-08 | 0.992 |
| R2 | 867 | 4.24227e-08 | 34.4% | 3.51905e-08 | 0.993 |
| R3 | 867 | 0 | 0.0% | 0 | n/a |

### Pack_4 — cooling

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R1 | 157 | 2.64912e-07 | 171.2% | -2.47983e-07 | 0.254 |
| R2 | 157 | 2.41881e-07 | 166.5% | -2.26082e-07 | 0.208 |
| R3 | 157 | 0 | 0.0% | 0 | n/a |
| R4 | 157 | 0 | 0.0% | 0 | n/a |
| R5 | 157 | 0 | 0.0% | 0 | n/a |

### Pack_4 — heating

| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |
|---|---:|---:|---:|---:|---:|
| R1 | 2 | 2.17841e-07 | 133.4% | -7.05508e-08 | 0.421 |
| R2 | 2 | 1.70479e-07 | 111.6% | -1.33083e-07 | -0.307 |
| R3 | 2 | 0 | 0.0% | 0 | n/a |
| R4 | 2 | 0 | 0.0% | 0 | n/a |
| R5 | 2 | 0 | 0.0% | 0 | n/a |

## How to read the results

- median_sample_mae: median across measurements of the average absolute A−B difference over jointly valid temperature points for one channel.
- median_relative_mae_pct: each measurement's MAE divided by the median absolute signal magnitude of A and B together; a scale indicator, not a model score.
- median_sample_bias_A_minus_B: direction of the paired offset.
- median_within_sample_pearson_r: curve-shape similarity over temperature points within a measurement; it may be high because both curves follow temperature and is not class-transfer performance.
- The temperature-profile CSV shows how the paired median difference changes over the canonical temperature grid.
- Descriptive diagnostics only: do not use these differences to calibrate or tune held-out TEST samples. Fit any calibration on each fold's TRAIN portion only and respect organizer rules for paired target data.

Raw CSV data and NPZ feature tensors were not copied into this output directory.
