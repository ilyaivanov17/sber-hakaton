# M22 source-only inner-validation post-hoc analysis

**Status:** PASS
**Scope:** source inner-validation only. No target features, labels, predictions or target metrics were read during these analyses.

## Integrity and comparability

- 216 inner folds each for M20, M21 and M22.
- Exact fold-key parity: direction, outer fold/date, inner fold and seed.
- Exact validation-group parity across all three models.
- 184,107 inner-validation prediction rows each for M21 and M22, with unique keys, exact prediction-key parity and exact true-class parity.
- All 216 folds have complete validation predictions.
- Recomputed M21/M22 BACC and Macro-F1 match saved metric vectors within 2e-6.
- No outer TEST was used for model selection.

## Overall paired inner-validation results

| Model | Mean inner BACC | Mean inner Macro-F1 |
|---|---:|---:|
| M20 | 0.618851 | not saved |
| M21 | 0.612614 | 0.606091 |
| M22 | 0.616706 | 0.610563 |

- M22 minus M20 inner BACC: **-0.002144**.
- M22 minus M21 inner BACC: **+0.004092**.
- M22 minus M21 inner Macro-F1: **+0.004472**.

These are selected inner-validation metrics used by the frozen best-epoch policy. They are descriptive and must not be represented as an unbiased independent test estimate. In particular, M22's preregistered outer Source CV gate passed even though the descriptive mean inner BACC is 0.002144 below M20; this difference is a reason to require paired outer evaluation and avoid claiming that inner metrics predict transfer.

## Paired M21/M22 correctness transitions

Across 184,107 paired inner-validation prediction decisions:

| Outcome | Count |
|---|---:|
| Both correct | 102,515 |
| M22 corrected an M21 error | 10,533 |
| M22 broke an M21 correct answer | 9,656 |
| Both wrong | 61,403 |
| Net M22 correct-decision gain | **+877** |

Per true class:

| Class | M22 fixes M21 | M22 breaks M21 | Net correct decisions |
|---|---:|---:|---:|
| air | 371 | 245 | +126 |
| Analyte_1 | 1,731 | 1,696 | +35 |
| Analyte_2 | 2,604 | 1,773 | **+831** |
| Analyte_3 | 983 | 1,477 | **-494** |
| Analyte_4 | 1,199 | 1,144 | +55 |
| Analyte_5 | 1,912 | 2,085 | **-173** |
| Analyte_6 | 1,733 | 1,236 | **+497** |

The dominant class trade-off is clear: M22 improves Analyte_2 and Analyte_6, while losing correct decisions on Analyte_3 and Analyte_5.

### Mean per-fold class recall

| Class | M21 | M22 | Delta M22−M21 |
|---|---:|---:|---:|
| air | 0.935823 | 0.939716 | +0.003893 |
| Analyte_1 | 0.497821 | 0.499250 | +0.001429 |
| Analyte_2 | 0.523055 | 0.550279 | +0.027224 |
| Analyte_3 | 0.726673 | 0.708122 | **-0.018551** |
| Analyte_4 | 0.622820 | 0.623625 | +0.000805 |
| Analyte_5 | 0.435341 | 0.428241 | **-0.007100** |
| Analyte_6 | 0.546765 | 0.567711 | +0.020946 |

M20 did not persist inner per-class vectors/predictions, so an M20 inner per-class comparison cannot be reconstructed.

## Pack × direction stability

| Context | Inner folds | M20 BACC | M21 BACC | M22 BACC | M22−M20 |
|---|---:|---:|---:|---:|---:|
| Pack_1 A→B | 27 | 0.599320 | 0.591685 | 0.595663 | -0.003657 |
| Pack_1 B→A | 27 | 0.646417 | 0.641269 | 0.643124 | -0.003294 |
| Pack_2 A→B | 18 | 0.579662 | 0.580337 | 0.576830 | -0.002832 |
| Pack_2 B→A | 18 | 0.682694 | 0.666655 | 0.678223 | -0.004471 |
| Pack_3 A→B | 36 | 0.571672 | 0.575097 | 0.574010 | **+0.002338** |
| Pack_3 B→A | 36 | 0.631507 | 0.620945 | 0.630839 | -0.000668 |
| Pack_4 A→B | 27 | 0.607990 | 0.604970 | 0.601212 | -0.006779 |
| Pack_4 B→A | 27 | 0.651268 | 0.636938 | 0.650485 | -0.000783 |

Only **1/8** contexts is above M20 on mean inner BACC. Relative to M21, M22 is higher in 5/8 contexts. Direction means versus M20 are both slightly lower: A→B −0.002302 and B→A −0.001987. M22's relative gain versus M21 is concentrated in B→A (+0.009077), while A→B is −0.000892.

### M21/M22 paired correctness by context

| Context | Net M22 correct decisions | Net per 1,000 decisions |
|---|---:|---:|
| Pack_1 A→B | +94 | +4.24 |
| Pack_1 B→A | -6 | -0.26 |
| Pack_2 A→B | -32 | -2.11 |
| Pack_2 B→A | +165 | +10.41 |
| Pack_3 A→B | -9 | -0.30 |
| Pack_3 B→A | +341 | +10.96 |
| Pack_4 A→B | -71 | -3.08 |
| Pack_4 B→A | +395 | +16.60 |

This reinforces direction asymmetry: M22's net paired-correctness gains over M21 are predominantly in B→A, not A→B.

## Weight and epoch diagnostics

- Mean M22 validation gate: **0.931840**.
- Mean TRAIN weight max/min ratio: **2.423666**.
- Maximum TRAIN weight max/min ratio: **6.237130**.
- Maximum equal-class weight-mass error: **2.899e-12**.
- Mean best epochs: M20 22.09, M21 20.49, M22 21.33; maximum 30 in all three models.

Weights are computed only from each training partition. The observed ratio spread provides a source-side reason to test whether a weaker weighting exponent can reduce class trade-offs; it does not prove that the weights caused target failure.

## Largest paired prediction shifts

The most frequent single shift is true Analyte_2: M21 predicts Analyte_4, while M22 predicts Analyte_2 (1,136 decisions). The reverse shift, true Analyte_2: M21 predicts Analyte_2, M22 predicts Analyte_4, occurs 946 times. This shows that reweighting moves the decision boundary in both directions rather than uniformly improving one class.

## Research interpretation and M23 candidate

The source-only evidence supports one bounded hypothesis for M23:

**Reduce the fixed Pack×class weighting exponent from α=0.50 to α=0.25**, leaving architecture, humidity features, preprocessing, optimizer, schedule, seeds, splits and epoch-selection unchanged.

Rationale:
- M22's α=0.50 gains over M21 are concentrated in Analyte_2 and Analyte_6.
- M22 loses recall/correct decisions on Analyte_3 and Analyte_5.
- M22 TRAIN weight max/min ratio averages 2.42 and reaches 6.24.
- M22 mean inner BACC remains below M20 and above M21, with uneven Pack×direction context performance.

M23 would test whether a milder correction preserves useful Pack balancing while reducing class-level trade-offs. This is a single preregistered value, **not an alpha sweep**. The hypothesis is unproven and M23 must be stopped at the source gate if it fails. No M23 training was started by this analysis.

## Interpretation limits

- Inner validation participates in selecting best epochs; it is descriptive, not an independent unbiased test.
- M20 has no saved inner predictions/per-class metrics; no fabricated M20 class comparison is made.
- The 184,107 paired decisions are fold/seed-level predictions, not 184,107 independent physical samples.
- Source outer TEST metrics remain reserved for the preregistered source gate, not parameter tuning.
- No target data were read by these source-only analysis scripts. M22 target outcomes must not be used to choose M23.
