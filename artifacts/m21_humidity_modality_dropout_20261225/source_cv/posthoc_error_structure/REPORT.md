# M18 / M20 / M21 source outer-fold error-structure diagnosis

**Scope:** source data only; paired outer-fold predictions; descriptive diagnosis, not M21 tuning.
**Target access:** none. No target features or labels were read.

## Aggregate results

| Model | Mean outer BACC | Mean outer macro-F1 |
|---|---:|---:|
| M18 | 0.587424 | 0.557488 |
| M20 | 0.590809 | 0.561899 |
| M21 | 0.582499 | 0.553692 |

## Paired correctness transitions

- M21 vs M18: both correct 9,043; M21-only correct 958; M18-only correct 1,097; both wrong 5,639; net M21 correct-row difference -139.
- M21 vs M20: both correct 9,116; M21-only correct 885; M20-only correct 1,044; both wrong 5,692; net M21 correct-row difference -159.

## Lowest M21 Pack-by-direction contexts

| Pack | Direction | M21 BACC | M18 BACC | M20 BACC | Delta vs M18 | Delta vs M20 |
|---|---|---:|---:|---:|---:|---:|
| Pack_4 | A_to_B | 0.403464 | 0.417509 | 0.428823 | -0.014045 | -0.025360 |
| Pack_2 | B_to_A | 0.430523 | 0.440097 | 0.438447 | -0.009575 | -0.007925 |
| Pack_4 | B_to_A | 0.477750 | 0.494306 | 0.484947 | -0.016556 | -0.007196 |
| Pack_1 | A_to_B | 0.565961 | 0.574109 | 0.572271 | -0.008149 | -0.006311 |
| Pack_2 | A_to_B | 0.571554 | 0.543904 | 0.556667 | +0.027650 | +0.014887 |
| Pack_1 | B_to_A | 0.646218 | 0.643558 | 0.644732 | +0.002660 | +0.001486 |
| Pack_3 | A_to_B | 0.672354 | 0.659947 | 0.670768 | +0.012407 | +0.001586 |
| Pack_3 | B_to_A | 0.751557 | 0.775483 | 0.778449 | -0.023926 | -0.026892 |

## Mean-run class recall

| Class | M18 | M20 | M21 | Delta M21−M18 |
|---|---:|---:|---:|---:|
| air | 0.917764 | 0.931301 | 0.921470 | +0.003707 |
| Analyte_1 | 0.420376 | 0.413805 | 0.402104 | -0.018273 |
| Analyte_2 | 0.495542 | 0.494521 | 0.461512 | -0.034030 |
| Analyte_3 | 0.667579 | 0.657037 | 0.668142 | +0.000563 |
| Analyte_4 | 0.649686 | 0.658919 | 0.640713 | -0.008972 |
| Analyte_5 | 0.408913 | 0.425525 | 0.445377 | +0.036464 |
| Analyte_6 | 0.552107 | 0.554556 | 0.538176 | -0.013931 |

## Inner-validation vs outer source-test alignment

- Paired outer runs with three inner-fold metrics: 72.
- Pearson correlation: -0.25682810289079927.
- Spearman correlation: -0.2859347868030098.
- This is descriptive only: inner validation BACC participated in the registered epoch-selection process, so it is not an independent holdout.

## Interpretation boundary

The tables describe where M21 source errors occur relative to frozen M18 and M20 predictions. They are not used to retune M21. Any M22 proposal must be a new preregistered source-only hypothesis, retain strict target isolation, and be evaluated on the frozen nested split policy. This diagnostic alone does not establish a causal mechanism or authorize target inference.
