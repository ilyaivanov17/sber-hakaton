# 7-class competition transfer evaluation

- Created: 2026-12-20T19:28:08.272967+00:00
- Device: cpu; torch threads: 8
- Training: max_epochs=30, batch_size=128, lr=0.001, weight_decay=0.0001, dropout=0.2, base_seed=42
- Models: mask-aware MLP 7000->128->64->7 GELU and compact mask-aware 1D CNN 70->32->16->7 with mean+max pooling; dropout and class-weighted cross-entropy.
- Protocol: source-only fit; target features opened only after fit; target labels only for scoring; primary paired and explicitly marked source-only variants are reported separately.
- Pack aggregation is not combined; each Pack and direction is reported separately.

## Strict zero-shot transfer (paired target TEST)

| Pack | Direction | Variant | Model | n_source | n_target | Balanced Accuracy | Macro Precision | Macro Recall |
|---|---|---|---|---:|---:|---:|---:|---:|
| Pack_1 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 793/793 | 793 | 0.2947 | 0.3469 | 0.2947 |
| Pack_1 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 793/793 | 793 | 0.2947 | 0.3469 | 0.2947 |
| Pack_1 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 793/793 | 793 | 0.3780 | 0.3163 | 0.3780 |
| Pack_1 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 793/793 | 793 | 0.3780 | 0.3163 | 0.3780 |
| Pack_1 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 793/793 | 793 | 0.3323 | 0.3224 | 0.3323 |
| Pack_1 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 793/793 | 793 | 0.3323 | 0.3224 | 0.3323 |
| Pack_1 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 793/793 | 793 | 0.2824 | 0.2587 | 0.2824 |
| Pack_1 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 793/793 | 793 | 0.2824 | 0.2587 | 0.2824 |
| Pack_2 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 415/415 | 415 | 0.3177 | 0.2619 | 0.3177 |
| Pack_2 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 415/415 | 415 | 0.3177 | 0.2619 | 0.3177 |
| Pack_2 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 415/415 | 415 | 0.3142 | 0.2359 | 0.3142 |
| Pack_2 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 415/415 | 415 | 0.3142 | 0.2359 | 0.3142 |
| Pack_2 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 415/415 | 415 | 0.1429 | 0.0231 | 0.1429 |
| Pack_2 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 415/415 | 415 | 0.1429 | 0.0231 | 0.1429 |
| Pack_2 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 415/415 | 415 | 0.1892 | 0.0798 | 0.1892 |
| Pack_2 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 415/415 | 415 | 0.1892 | 0.0798 | 0.1892 |
| Pack_3 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 1024/1024 | 1024 | 0.2738 | 0.2171 | 0.2738 |
| Pack_3 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 1025/1025 | 1024 | 0.3131 | 0.1987 | 0.3131 |
| Pack_3 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 1024/1024 | 1024 | 0.2425 | 0.1647 | 0.2425 |
| Pack_3 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 1025/1025 | 1024 | 0.1450 | 0.0493 | 0.1450 |
| Pack_3 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 1024/1024 | 1024 | 0.3355 | 0.4072 | 0.3355 |
| Pack_3 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 1024/1025 | 1024 | 0.3355 | 0.4072 | 0.3355 |
| Pack_3 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 1024/1024 | 1024 | 0.2213 | 0.1860 | 0.2213 |
| Pack_3 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 1024/1025 | 1024 | 0.2213 | 0.1860 | 0.2213 |
| Pack_4 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 485/485 | 485 | 0.1877 | 0.2389 | 0.1877 |
| Pack_4 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 497/635 | 485 | 0.2250 | 0.2295 | 0.2250 |
| Pack_4 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 485/485 | 485 | 0.2340 | 0.3218 | 0.2340 |
| Pack_4 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 497/635 | 485 | 0.2394 | 0.3190 | 0.2394 |
| Pack_4 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 485/485 | 485 | 0.1805 | 0.1899 | 0.1805 |
| Pack_4 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 617/635 | 485 | 0.1751 | 0.1585 | 0.1751 |
| Pack_4 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 485/485 | 485 | 0.1713 | 0.0812 | 0.1713 |
| Pack_4 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 617/635 | 485 | 0.1791 | 0.0793 | 0.1791 |

### Per-class recall

| Pack | Direction | Variant | Model | air | Analyte_1 | Analyte_2 | Analyte_3 | Analyte_4 | Analyte_5 | Analyte_6 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pack_1 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 0.991 | 0.954 | 0.000 | 0.016 | 0.000 | 0.000 | 0.103 |
| Pack_1 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 0.991 | 0.954 | 0.000 | 0.016 | 0.000 | 0.000 | 0.103 |
| Pack_1 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 0.991 | 0.908 | 0.000 | 0.102 | 0.000 | 0.031 | 0.615 |
| Pack_1 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 0.991 | 0.908 | 0.000 | 0.102 | 0.000 | 0.031 | 0.615 |
| Pack_1 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 1.000 | 0.254 | 0.076 | 0.078 | 0.062 | 0.856 | 0.000 |
| Pack_1 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 1.000 | 0.254 | 0.076 | 0.078 | 0.062 | 0.856 | 0.000 |
| Pack_1 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 0.906 | 0.246 | 0.000 | 0.000 | 0.719 | 0.072 | 0.034 |
| Pack_1 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 0.906 | 0.246 | 0.000 | 0.000 | 0.719 | 0.072 | 0.034 |
| Pack_2 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 0.940 | 0.212 | 0.069 | 0.291 | 0.016 | 0.696 | 0.000 |
| Pack_2 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 0.940 | 0.212 | 0.069 | 0.291 | 0.016 | 0.696 | 0.000 |
| Pack_2 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 0.821 | 0.250 | 0.000 | 0.182 | 0.164 | 0.783 | 0.000 |
| Pack_2 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 0.821 | 0.250 | 0.000 | 0.182 | 0.164 | 0.783 | 0.000 |
| Pack_2 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Pack_2 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Pack_2 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 1.000 | 0.000 | 0.000 | 0.018 | 0.000 | 0.000 | 0.306 |
| Pack_2 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 1.000 | 0.000 | 0.000 | 0.018 | 0.000 | 0.000 | 0.306 |
| Pack_3 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 0.987 | 0.743 | 0.000 | 0.000 | 0.000 | 0.105 | 0.082 |
| Pack_3 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 1.000 | 0.529 | 0.040 | 0.000 | 0.007 | 0.594 | 0.021 |
| Pack_3 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 1.000 | 0.169 | 0.000 | 0.508 | 0.000 | 0.021 | 0.000 |
| Pack_3 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 1.000 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Pack_3 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 0.981 | 0.088 | 0.098 | 0.092 | 0.064 | 0.196 | 0.829 |
| Pack_3 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 0.981 | 0.088 | 0.098 | 0.092 | 0.064 | 0.196 | 0.829 |
| Pack_3 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 0.545 | 0.007 | 0.000 | 0.031 | 0.014 | 0.000 | 0.952 |
| Pack_3 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 0.545 | 0.007 | 0.000 | 0.031 | 0.014 | 0.000 | 0.952 |
| Pack_4 | A_to_B | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 0.231 | 0.016 | 0.179 | 0.147 | 0.055 | 0.500 | 0.188 |
| Pack_4 | A_to_B | source_only | mask_aware_mlp_7000_128_64_7_gelu | 0.282 | 0.000 | 0.036 | 0.147 | 0.127 | 0.333 | 0.650 |
| Pack_4 | A_to_B | primary_paired | cnn1d_70_32_16_7_gelu | 0.372 | 0.000 | 0.018 | 0.040 | 0.036 | 0.872 | 0.300 |
| Pack_4 | A_to_B | source_only | cnn1d_70_32_16_7_gelu | 0.385 | 0.000 | 0.018 | 0.040 | 0.036 | 0.872 | 0.325 |
| Pack_4 | B_to_A | primary_paired | mask_aware_mlp_7000_128_64_7_gelu | 0.423 | 0.000 | 0.018 | 0.333 | 0.364 | 0.026 | 0.100 |
| Pack_4 | B_to_A | source_only | mask_aware_mlp_7000_128_64_7_gelu | 0.436 | 0.000 | 0.000 | 0.240 | 0.436 | 0.026 | 0.087 |
| Pack_4 | B_to_A | primary_paired | cnn1d_70_32_16_7_gelu | 0.923 | 0.000 | 0.000 | 0.213 | 0.000 | 0.000 | 0.062 |
| Pack_4 | B_to_A | source_only | cnn1d_70_32_16_7_gelu | 0.923 | 0.000 | 0.000 | 0.293 | 0.000 | 0.000 | 0.037 |

### Confusion matrices

**Pack_1_A_to_B_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          105 0 0 0 0 0 1
Analyte_1    3 124 0 0 0 0 3
Analyte_2    0 112 0 0 0 0 7
Analyte_3    1 125 0 2 0 0 0
Analyte_4    1 88 0 0 0 0 7
Analyte_5    0 84 0 0 0 0 13
Analyte_6    0 105 0 0 0 0 12
```

**Pack_1_A_to_B_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          105 0 0 0 0 0 1
Analyte_1    3 124 0 0 0 0 3
Analyte_2    0 112 0 0 0 0 7
Analyte_3    1 125 0 2 0 0 0
Analyte_4    1 88 0 0 0 0 7
Analyte_5    0 84 0 0 0 0 13
Analyte_6    0 105 0 0 0 0 12
```

**Pack_1_A_to_B_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          105 0 0 0 0 1 0
Analyte_1    5 118 0 0 0 1 6
Analyte_2    0 57 0 10 0 0 52
Analyte_3    12 102 0 13 0 0 1
Analyte_4    1 39 0 16 0 0 40
Analyte_5    0 35 0 10 0 3 49
Analyte_6    0 36 0 8 0 1 72
```

**Pack_1_A_to_B_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          105 0 0 0 0 1 0
Analyte_1    5 118 0 0 0 1 6
Analyte_2    0 57 0 10 0 0 52
Analyte_3    12 102 0 13 0 0 1
Analyte_4    1 39 0 16 0 0 40
Analyte_5    0 35 0 10 0 3 49
Analyte_6    0 36 0 8 0 1 72
```

**Pack_1_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          106 0 0 0 0 0 0
Analyte_1    1 33 19 2 2 72 1
Analyte_2    0 21 9 4 5 80 0
Analyte_3    0 72 12 10 8 25 1
Analyte_4    0 2 0 4 6 83 1
Analyte_5    0 1 5 0 8 83 0
Analyte_6    0 7 4 1 5 100 0
```

**Pack_1_B_to_A_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          106 0 0 0 0 0 0
Analyte_1    1 33 19 2 2 72 1
Analyte_2    0 21 9 4 5 80 0
Analyte_3    0 72 12 10 8 25 1
Analyte_4    0 2 0 4 6 83 1
Analyte_5    0 1 5 0 8 83 0
Analyte_6    0 7 4 1 5 100 0
```

**Pack_1_B_to_A_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          96 6 0 4 0 0 0
Analyte_1    1 32 0 3 83 8 3
Analyte_2    0 34 0 0 77 8 0
Analyte_3    0 63 0 0 53 10 2
Analyte_4    0 16 0 0 69 11 0
Analyte_5    0 14 0 0 74 7 2
Analyte_6    0 28 0 0 76 9 4
```

**Pack_1_B_to_A_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          96 6 0 4 0 0 0
Analyte_1    1 32 0 3 83 8 3
Analyte_2    0 34 0 0 77 8 0
Analyte_3    0 63 0 0 53 10 2
Analyte_4    0 16 0 0 69 11 0
Analyte_5    0 14 0 0 74 7 2
Analyte_6    0 28 0 0 76 9 4
```

**Pack_2_A_to_B_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          63 0 4 0 0 0 0
Analyte_1    2 11 5 7 1 26 0
Analyte_2    0 21 5 16 1 29 0
Analyte_3    0 12 14 16 0 13 0
Analyte_4    1 11 13 0 1 35 0
Analyte_5    1 5 7 0 1 32 0
Analyte_6    10 8 11 12 0 21 0
```

**Pack_2_A_to_B_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          63 0 4 0 0 0 0
Analyte_1    2 11 5 7 1 26 0
Analyte_2    0 21 5 16 1 29 0
Analyte_3    0 12 14 16 0 13 0
Analyte_4    1 11 13 0 1 35 0
Analyte_5    1 5 7 0 1 32 0
Analyte_6    10 8 11 12 0 21 0
```

**Pack_2_A_to_B_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          55 0 0 12 0 0 0
Analyte_1    1 13 0 5 6 27 0
Analyte_2    0 30 0 5 3 34 0
Analyte_3    0 14 0 10 14 17 0
Analyte_4    1 9 0 1 10 40 0
Analyte_5    1 4 0 1 4 36 0
Analyte_6    7 12 0 12 7 24 0
```

**Pack_2_A_to_B_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          55 0 0 12 0 0 0
Analyte_1    1 13 0 5 6 27 0
Analyte_2    0 30 0 5 3 34 0
Analyte_3    0 14 0 10 14 17 0
Analyte_4    1 9 0 1 10 40 0
Analyte_5    1 4 0 1 4 36 0
Analyte_6    7 12 0 12 7 24 0
```

**Pack_2_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          67 0 0 0 0 0 0
Analyte_1    52 0 0 0 0 0 0
Analyte_2    72 0 0 0 0 0 0
Analyte_3    55 0 0 0 0 0 0
Analyte_4    61 0 0 0 0 0 0
Analyte_5    45 0 0 0 0 0 1
Analyte_6    62 0 0 0 0 0 0
```

**Pack_2_B_to_A_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          67 0 0 0 0 0 0
Analyte_1    52 0 0 0 0 0 0
Analyte_2    72 0 0 0 0 0 0
Analyte_3    55 0 0 0 0 0 0
Analyte_4    61 0 0 0 0 0 0
Analyte_5    45 0 0 0 0 0 1
Analyte_6    62 0 0 0 0 0 0
```

**Pack_2_B_to_A_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          67 0 0 0 0 0 0
Analyte_1    25 0 0 14 0 0 13
Analyte_2    25 0 0 25 0 0 22
Analyte_3    52 0 0 1 0 0 2
Analyte_4    10 0 0 32 0 0 19
Analyte_5    7 0 0 28 0 0 11
Analyte_6    17 0 0 26 0 0 19
```

**Pack_2_B_to_A_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          67 0 0 0 0 0 0
Analyte_1    25 0 0 14 0 0 13
Analyte_2    25 0 0 25 0 0 22
Analyte_3    52 0 0 1 0 0 2
Analyte_4    10 0 0 32 0 0 19
Analyte_5    7 0 0 28 0 0 11
Analyte_6    17 0 0 26 0 0 19
```

**Pack_3_A_to_B_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          154 0 0 0 0 0 2
Analyte_1    4 101 0 0 0 0 31
Analyte_2    1 126 0 0 0 7 39
Analyte_3    2 96 0 0 0 1 31
Analyte_4    0 107 0 0 0 9 24
Analyte_5    0 108 1 0 1 15 18
Analyte_6    0 120 0 0 1 13 12
```

**Pack_3_A_to_B_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          156 0 0 0 0 0 0
Analyte_1    27 72 2 0 0 2 33
Analyte_2    1 71 7 0 1 76 17
Analyte_3    91 10 0 0 1 0 28
Analyte_4    0 73 12 0 1 49 5
Analyte_5    0 40 7 0 8 85 3
Analyte_6    0 36 2 0 21 84 3
```

**Pack_3_A_to_B_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          156 0 0 0 0 0 0
Analyte_1    12 23 0 101 0 0 0
Analyte_2    2 23 0 148 0 0 0
Analyte_3    36 27 0 66 0 1 0
Analyte_4    0 26 0 114 0 0 0
Analyte_5    0 28 0 112 0 3 0
Analyte_6    0 20 5 103 0 18 0
```

**Pack_3_A_to_B_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          156 0 0 0 0 0 0
Analyte_1    112 2 0 22 0 0 0
Analyte_2    27 24 0 122 0 0 0
Analyte_3    129 1 0 0 0 0 0
Analyte_4    28 22 0 90 0 0 0
Analyte_5    12 36 0 95 0 0 0
Analyte_6    10 38 0 98 0 0 0
```

**Pack_3_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          153 0 0 3 0 0 0
Analyte_1    2 12 6 2 5 17 92
Analyte_2    0 3 17 0 7 40 106
Analyte_3    0 19 13 12 21 49 16
Analyte_4    0 0 5 0 9 27 99
Analyte_5    0 1 12 0 2 28 100
Analyte_6    1 2 6 1 0 15 121
```

**Pack_3_B_to_A_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          153 0 0 3 0 0 0
Analyte_1    2 12 6 2 5 17 92
Analyte_2    0 3 17 0 7 40 106
Analyte_3    0 19 13 12 21 49 16
Analyte_4    0 0 5 0 9 27 99
Analyte_5    0 1 12 0 2 28 100
Analyte_6    1 2 6 1 0 15 121
```

**Pack_3_B_to_A_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          85 22 0 49 0 0 0
Analyte_1    1 1 0 3 12 1 118
Analyte_2    0 0 0 0 2 0 171
Analyte_3    0 0 0 4 14 2 110
Analyte_4    0 0 0 0 2 0 138
Analyte_5    0 0 0 0 4 0 139
Analyte_6    2 2 0 1 2 0 139
```

**Pack_3_B_to_A_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          85 22 0 49 0 0 0
Analyte_1    1 1 0 3 12 1 118
Analyte_2    0 0 0 0 2 0 171
Analyte_3    0 0 0 4 14 2 110
Analyte_4    0 0 0 0 2 0 138
Analyte_5    0 0 0 0 4 0 139
Analyte_6    2 2 0 1 2 0 139
```

**Pack_4_A_to_B_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          18 0 5 34 4 13 4
Analyte_1    1 1 11 2 3 39 6
Analyte_2    1 0 10 5 3 30 7
Analyte_3    4 1 12 11 3 41 3
Analyte_4    2 0 13 5 3 26 6
Analyte_5    2 1 17 8 0 39 11
Analyte_6    2 2 9 13 6 33 15
```

**Pack_4_A_to_B_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          22 0 3 33 2 10 8
Analyte_1    1 0 1 2 9 27 23
Analyte_2    0 1 2 5 3 23 22
Analyte_3    4 0 7 11 8 32 13
Analyte_4    2 2 1 5 7 18 20
Analyte_5    3 0 4 7 10 26 28
Analyte_6    0 0 0 16 0 12 52
```

**Pack_4_A_to_B_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          29 4 1 8 3 27 6
Analyte_1    1 0 0 1 0 60 1
Analyte_2    0 0 1 1 3 50 1
Analyte_3    3 2 0 3 1 63 3
Analyte_4    1 0 0 3 2 49 0
Analyte_5    3 0 1 3 3 68 0
Analyte_6    2 4 0 3 0 47 24
```

**Pack_4_A_to_B_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          30 5 0 6 3 27 7
Analyte_1    1 0 0 0 1 60 1
Analyte_2    0 0 1 1 2 51 1
Analyte_3    3 2 1 3 0 62 4
Analyte_4    1 0 0 3 2 49 0
Analyte_5    3 1 2 1 3 68 0
Analyte_6    1 7 0 3 0 43 26
```

**Pack_4_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          33 0 0 15 25 0 5
Analyte_1    18 0 0 16 28 0 1
Analyte_2    11 0 1 23 17 0 4
Analyte_3    18 1 1 25 26 0 4
Analyte_4    9 0 1 21 20 1 3
Analyte_5    10 1 3 27 26 2 9
Analyte_6    10 1 3 25 31 2 8
```

**Pack_4_B_to_A_source_only_mask_aware_mlp_7000_128_64_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          34 0 0 11 30 0 3
Analyte_1    17 0 0 11 33 0 2
Analyte_2    11 0 0 19 22 0 4
Analyte_3    19 0 0 18 32 1 5
Analyte_4    6 0 0 18 24 2 5
Analyte_5    10 0 2 22 33 2 9
Analyte_6    12 0 2 20 38 1 7
```

**Pack_4_B_to_A_primary_paired_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          72 0 0 0 0 0 6
Analyte_1    53 0 0 8 0 0 2
Analyte_2    34 0 0 19 0 0 3
Analyte_3    56 0 0 16 0 0 3
Analyte_4    38 0 0 16 0 0 1
Analyte_5    54 0 0 19 0 0 5
Analyte_6    60 0 0 15 0 0 5
```

**Pack_4_B_to_A_source_only_cnn1d_70_32_16_7_gelu**

```text
true\pred air Analyte_1 Analyte_2 Analyte_3 Analyte_4 Analyte_5 Analyte_6
air          72 0 0 1 0 0 5
Analyte_1    51 0 0 10 0 0 2
Analyte_2    34 0 0 19 0 0 3
Analyte_3    51 0 0 22 0 0 2
Analyte_4    37 0 0 17 0 0 1
Analyte_5    54 0 0 20 0 0 4
Analyte_6    58 0 0 19 0 0 3
```

## Source-domain date-blocked CV (source sensor only)

| Pack | Sensor | Model | Fold | Test date | n_train | n_test | Balanced Accuracy |
|---|---|---|---|---|---:|---:|---:|
| Pack_1 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_1_leave_date_2026-10-06 | 2026-10-06 | 624/624 | 169/169 | 0.3764 |
| Pack_1 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_1_leave_date_2026-10-06 | 2026-10-06 | 624/624 | 169/169 | 0.4049 |
| Pack_1 | A | cnn1d_70_32_16_7_gelu | Pack_1_leave_date_2026-10-06 | 2026-10-06 | 624/624 | 169/169 | 0.3329 |
| Pack_1 | B | cnn1d_70_32_16_7_gelu | Pack_1_leave_date_2026-10-06 | 2026-10-06 | 624/624 | 169/169 | 0.3925 |
| Pack_1 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_1_leave_date_2026-10-07 | 2026-10-07 | 426/426 | 367/367 | 0.5393 |
| Pack_1 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_1_leave_date_2026-10-07 | 2026-10-07 | 426/426 | 367/367 | 0.5675 |
| Pack_1 | A | cnn1d_70_32_16_7_gelu | Pack_1_leave_date_2026-10-07 | 2026-10-07 | 426/426 | 367/367 | 0.4696 |
| Pack_1 | B | cnn1d_70_32_16_7_gelu | Pack_1_leave_date_2026-10-07 | 2026-10-07 | 426/426 | 367/367 | 0.4400 |
| Pack_1 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_1_leave_date_2026-10-08 | 2026-10-08 | 536/536 | 257/257 | 0.4280 |
| Pack_1 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_1_leave_date_2026-10-08 | 2026-10-08 | 536/536 | 257/257 | 0.4438 |
| Pack_1 | A | cnn1d_70_32_16_7_gelu | Pack_1_leave_date_2026-10-08 | 2026-10-08 | 536/536 | 257/257 | 0.4041 |
| Pack_1 | B | cnn1d_70_32_16_7_gelu | Pack_1_leave_date_2026-10-08 | 2026-10-08 | 536/536 | 257/257 | 0.4572 |
| Pack_2 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_2_leave_date_2026-10-12 | 2026-10-12 | 228/228 | 187/187 | 0.5157 |
| Pack_2 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_2_leave_date_2026-10-12 | 2026-10-12 | 228/228 | 187/187 | 0.4434 |
| Pack_2 | A | cnn1d_70_32_16_7_gelu | Pack_2_leave_date_2026-10-12 | 2026-10-12 | 228/228 | 187/187 | 0.3958 |
| Pack_2 | B | cnn1d_70_32_16_7_gelu | Pack_2_leave_date_2026-10-12 | 2026-10-12 | 228/228 | 187/187 | 0.4069 |
| Pack_2 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_2_leave_date_2026-10-13 | 2026-10-13 | 187/187 | 228/228 | 0.4127 |
| Pack_2 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_2_leave_date_2026-10-13 | 2026-10-13 | 187/187 | 228/228 | 0.3454 |
| Pack_2 | A | cnn1d_70_32_16_7_gelu | Pack_2_leave_date_2026-10-13 | 2026-10-13 | 187/187 | 228/228 | 0.4211 |
| Pack_2 | B | cnn1d_70_32_16_7_gelu | Pack_2_leave_date_2026-10-13 | 2026-10-13 | 187/187 | 228/228 | 0.3020 |
| Pack_3 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-16 | 2026-10-16 | 933/933 | 92/92 | 0.4127 |
| Pack_3 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-16 | 2026-10-16 | 932/933 | 92/92 | 0.4739 |
| Pack_3 | A | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-16 | 2026-10-16 | 933/933 | 92/92 | 0.3027 |
| Pack_3 | B | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-16 | 2026-10-16 | 932/933 | 92/92 | 0.4785 |
| Pack_3 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-17 | 2026-10-17 | 662/662 | 363/363 | 0.4715 |
| Pack_3 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-17 | 2026-10-17 | 661/662 | 363/363 | 0.6337 |
| Pack_3 | A | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-17 | 2026-10-17 | 662/662 | 363/363 | 0.4048 |
| Pack_3 | B | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-17 | 2026-10-17 | 661/662 | 363/363 | 0.5740 |
| Pack_3 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-18 | 2026-10-18 | 675/675 | 350/350 | 0.5674 |
| Pack_3 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-18 | 2026-10-18 | 674/675 | 350/350 | 0.6317 |
| Pack_3 | A | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-18 | 2026-10-18 | 675/675 | 350/350 | 0.4974 |
| Pack_3 | B | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-18 | 2026-10-18 | 674/675 | 350/350 | 0.5462 |
| Pack_3 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-19 | 2026-10-19 | 805/805 | 220/220 | 0.5790 |
| Pack_3 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_3_leave_date_2026-10-19 | 2026-10-19 | 805/805 | 219/220 | 0.5492 |
| Pack_3 | A | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-19 | 2026-10-19 | 805/805 | 220/220 | 0.5596 |
| Pack_3 | B | cnn1d_70_32_16_7_gelu | Pack_3_leave_date_2026-10-19 | 2026-10-19 | 805/805 | 219/220 | 0.5268 |
| Pack_4 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_4_leave_date_2026-10-19 | 2026-10-19 | 447/560 | 50/75 | 0.2585 |
| Pack_4 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_4_leave_date_2026-10-19 | 2026-10-19 | 549/560 | 68/75 | 0.2521 |
| Pack_4 | A | cnn1d_70_32_16_7_gelu | Pack_4_leave_date_2026-10-19 | 2026-10-19 | 447/560 | 50/75 | 0.3265 |
| Pack_4 | B | cnn1d_70_32_16_7_gelu | Pack_4_leave_date_2026-10-19 | 2026-10-19 | 549/560 | 68/75 | 0.3283 |
| Pack_4 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_4_leave_date_2026-10-20 | 2026-10-20 | 263/332 | 234/303 | 0.2675 |
| Pack_4 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_4_leave_date_2026-10-20 | 2026-10-20 | 324/332 | 293/303 | 0.3694 |
| Pack_4 | A | cnn1d_70_32_16_7_gelu | Pack_4_leave_date_2026-10-20 | 2026-10-20 | 263/332 | 234/303 | 0.2618 |
| Pack_4 | B | cnn1d_70_32_16_7_gelu | Pack_4_leave_date_2026-10-20 | 2026-10-20 | 324/332 | 293/303 | 0.3577 |
| Pack_4 | A | mask_aware_mlp_7000_128_64_7_gelu | Pack_4_leave_date_2026-10-21 | 2026-10-21 | 284/378 | 213/257 | 0.2484 |
| Pack_4 | B | mask_aware_mlp_7000_128_64_7_gelu | Pack_4_leave_date_2026-10-21 | 2026-10-21 | 361/378 | 256/257 | 0.3926 |
| Pack_4 | A | cnn1d_70_32_16_7_gelu | Pack_4_leave_date_2026-10-21 | 2026-10-21 | 284/378 | 213/257 | 0.3217 |
| Pack_4 | B | cnn1d_70_32_16_7_gelu | Pack_4_leave_date_2026-10-21 | 2026-10-21 | 361/378 | 256/257 | 0.3558 |

| Pack | Sensor | Model | Folds | Mean BA | SD BA |
|---|---|---|---:|---:|---:|
| Pack_1 | A | cnn1d_70_32_16_7_gelu | 3 | 0.4022 | 0.0684 |
| Pack_1 | A | mask_aware_mlp_7000_128_64_7_gelu | 3 | 0.4479 | 0.0832 |
| Pack_1 | B | cnn1d_70_32_16_7_gelu | 3 | 0.4299 | 0.0335 |
| Pack_1 | B | mask_aware_mlp_7000_128_64_7_gelu | 3 | 0.4721 | 0.0849 |
| Pack_2 | A | cnn1d_70_32_16_7_gelu | 2 | 0.4084 | 0.0179 |
| Pack_2 | A | mask_aware_mlp_7000_128_64_7_gelu | 2 | 0.4642 | 0.0729 |
| Pack_2 | B | cnn1d_70_32_16_7_gelu | 2 | 0.3545 | 0.0741 |
| Pack_2 | B | mask_aware_mlp_7000_128_64_7_gelu | 2 | 0.3944 | 0.0693 |
| Pack_3 | A | cnn1d_70_32_16_7_gelu | 4 | 0.4411 | 0.1120 |
| Pack_3 | A | mask_aware_mlp_7000_128_64_7_gelu | 4 | 0.5076 | 0.0796 |
| Pack_3 | B | cnn1d_70_32_16_7_gelu | 4 | 0.5314 | 0.0403 |
| Pack_3 | B | mask_aware_mlp_7000_128_64_7_gelu | 4 | 0.5721 | 0.0764 |
| Pack_4 | A | cnn1d_70_32_16_7_gelu | 3 | 0.3034 | 0.0361 |
| Pack_4 | A | mask_aware_mlp_7000_128_64_7_gelu | 3 | 0.2581 | 0.0096 |
| Pack_4 | B | cnn1d_70_32_16_7_gelu | 3 | 0.3473 | 0.0164 |
| Pack_4 | B | mask_aware_mlp_7000_128_64_7_gelu | 3 | 0.3381 | 0.0753 |

## Run notes and limitations

- Source-domain CV evaluates source sensor only; it is not competitive transfer TEST.
- Fold TEST dates are never used for fitting; no target sensor features are used in source-domain CV.
- Target predictions are scored against the paired source labels after inference is fixed.
- Source-only variant includes eligible unpaired source records; primary_paired uses only paired source-side rows.
- Preprocessing remains provisional; no organizer parity claim; official aggregation rule remains pending.

- Runs recorded: 80; errors: 0
