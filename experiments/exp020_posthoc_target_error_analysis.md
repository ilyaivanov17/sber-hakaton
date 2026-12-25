# M20 post-hoc target error analysis

**Date:** 2026-12-25
**Stage:** descriptive analysis of frozen strict-zero-shot target predictions
**Status:** COMPLETE — no model selection, target tuning, or production change

## Purpose and restrictions

M20 passed nested source CV but failed the predeclared target Research GO criteria. This analysis tests whether the recorded per-sample residual humidity gate is descriptively associated with M20 errors or with relative improvements/regressions against the M18 target reference.

Only existing, fixed prediction files and recorded gate values were used. M18 and M20 predictions were not regenerated. No model was trained, no parameter or threshold was selected, and no prediction was changed. Target labels were opened only after input hashes, evaluation IDs, and exact prediction/gate key parity were checked, using the existing `read_eval_labels_posthash` scoring reader. The analysis is strictly post-hoc and is not evidence of causality.

## Frozen inputs and integrity

- M18 fixed target predictions: 15,462 rows; SHA-256 `303cbf559ceed2543e647e336edffca53a43636c2eb86c447c00944ed99bcf6a`.
- M20 fixed target predictions: 15,462 rows; SHA-256 `120393b529bf31ed3ceae560cebfda57af7ebefa3db9f9227d62ec1aeaef9698`.
- M20 sample gate values: 15,462 rows; SHA-256 `203d4eb34e9eaca0c436aa36c28bd50a981ae496dc4e8baba54691be8526dd15`.
- P5 evaluation ID file SHA-256: `c91078354a05a5b9eeb3fed97238648a410dd90eb9179c7fd0f59dc16f40b743`.
- 5,154 unique target sample keys × three checkpoint seeds; M18/M20/gate key parity exact, duplicate/missing/extra keys = 0.
- 5,154 labels read after prediction hashes and key coverage passed.
- Recomputed metrics compared to saved M18/M20 target metric files: 48 run rows and 480 scalar values (BACC, accuracy, macro-F1 and seven class recalls); maximum absolute difference (4.97\times10^{-7}), all within (10^{-6}).
- `py_compile scripts/analyze_m20_target_posthoc.py` and `git diff --check`: PASS.

## Overall target metrics reproduced

| Model | Mean BACC | Mean accuracy | Mean macro-F1 |
|---|---:|---:|---:|
| M18 | 0.406282 | 0.404818 | 0.365621 |
| M20 | 0.404075 | 0.403617 | 0.364652 |
| Δ M20−M18 | −0.002207 | −0.001200 | −0.000969 |

M20 remains Target Research NO-GO. M18 remains the stronger target research reference. Production GO remains false.

## Paired prediction outcomes

The following counts are seed-level prediction rows (three checkpoints per each target sample), not independent samples:

| Outcome | Rows |
|---|---:|
| Both models correct | 5,985 |
| M20 correct, M18 wrong | 681 |
| M18 correct, M20 wrong | 765 |
| Both models wrong | 8,031 |
| Net M20 correct-row balance | −84 |

The largest aggregate net class regressions (M20-only correct minus M18-only correct) are Analyte_5 (−71), Analyte_3 (−57) and Analyte_1 (−46). M20 has net improvements on Analyte_6 (+44), Analyte_4 (+34) and Analyte_2 (+10).

## Gate association

- Mean gate for M20-correct rows: 0.859001; M20-incorrect rows: 0.815045.
- Sample-level Spearman(mean gate over the three seeds, M20 correct rate): 0.144520.
- Sample-level Spearman(mean gate, paired correctness delta M20−M18): **0.040412**.
- Relative-benefit correlations change sign across Pack×direction contexts; there is no consistent monotonic relationship.
- Gate bands do not isolate a useful relative-benefit region: overall mean correctness delta M20−M18 is −0.0124 for gate <0.50, −0.0155 for 0.50–0.80, +0.0016 for 0.80–0.95 and −0.0018 for ≥0.95.

The gate does not explain the relative M20-vs-M18 gains in a consistent way. A threshold sweep or gate-based post-hoc selection would be unjustified and would constitute target tuning.

## Pack × direction target deltas

| Pack | Direction | Δ BACC M20−M18 | Mean gate | Gate ≥0.95 |
|---|---|---:|---:|---:|
| Pack_1 | A→B | −0.020561 | 0.9908 | 97.8% |
| Pack_1 | B→A | −0.008330 | 0.6846 | 4.7% |
| Pack_2 | A→B | +0.039446 | 0.9882 | 93.9% |
| Pack_2 | B→A | +0.002026 | 0.9922 | 99.6% |
| Pack_3 | A→B | −0.010390 | 0.9965 | 98.8% |
| Pack_3 | B→A | −0.010425 | 0.6352 | 6.1% |
| Pack_4 | A→B | +0.002368 | 0.9229 | 66.4% |
| Pack_4 | B→A | −0.011792 | 0.5483 | 0.2% |

Contexts with similarly saturated gates have both positive and negative outcomes. Gate saturation is therefore not a sufficient explanation of target performance.

## Pooled per-class recall deltas (all 15,462 seed-level rows)

| True class | M18 recall | M20 recall | Δ recall |
|---|---:|---:|---:|
| air | 0.8583 | 0.8592 | +0.0009 |
| Analyte_1 | 0.3647 | 0.3435 | −0.0212 |
| Analyte_2 | 0.3329 | 0.3371 | +0.0042 |
| Analyte_3 | 0.3034 | 0.2776 | −0.0258 |
| Analyte_4 | 0.4372 | 0.4543 | +0.0171 |
| Analyte_5 | 0.4990 | 0.4646 | −0.0344 |
| Analyte_6 | 0.2584 | 0.2775 | +0.0190 |

This table pools all seed-level prediction rows (three per target sample), so classes/contexts are weighted by their number of sample occurrences. It is not the equal-weight mean used by the M20 per-run class-recall guard.

## Mean per-run recall (24 Pack × direction × seed runs equally weighted)

| True class | M18 mean-run | M20 mean-run | Δ mean-run |
|---|---:|---:|---:|
| air | 0.8188 | 0.8203 | +0.0015 |
| Analyte_1 | 0.3523 | 0.3406 | −0.0116 |
| Analyte_2 | 0.3053 | 0.3079 | +0.0026 |
| Analyte_3 | 0.3336 | 0.3083 | −0.0253 |
| Analyte_4 | 0.3803 | 0.4001 | +0.0198 |
| Analyte_5 | 0.4203 | 0.3975 | −0.0228 |
| Analyte_6 | 0.2335 | 0.2538 | +0.0203 |

This equal-weight mean across the 24 runs is the class-recall aggregation used by the M20 GO/NO-GO guard. All class-recall deltas remain within the predeclared 0.05 maximum-drop guard; this does not change the overall target Research NO-GO.

Largest localized regressions include Pack_3 A→B Analyte_5 (net −56 paired rows), Pack_1 A→B Analyte_3 (−33), Pack_1 A→B Analyte_1 (−30), and Pack_3 B→A Analyte_2 (−30). Largest localized improvements include Pack_2 A→B Analyte_2 (+37), Pack_3 A→B Analyte_2 (+31), and Pack_3 A→B Analyte_6 (+28).

## Conclusion and next research step

The M20 failure is not explained by a simple high-gate/low-gate rule. M20 makes a heterogeneous set of class substitutions: it recovers some Analyte_2/4/6 observations but loses more Analyte_1/3/5 observations overall. The largest common remaining both-wrong confusions include Analyte_6→Analyte_5, Analyte_2→Analyte_4, Analyte_3→Analyte_5 and Analyte_1→Analyte_5; these are error-pattern descriptions, not evidence that target labels may guide tuning.

**Do not run a gate threshold sweep and do not promote M20.** The next step is protocol design, not model execution: inspect already-frozen M18/M20 nested Source-CV confusion and per-class recall by Pack/date/direction, then formulate at most one source-only M21 hypothesis with predeclared splits, controls, metrics and stopping criteria. Target labels must not enter M21 fitting or selection. Keep M18 as the target research reference and keep production M0 unchanged.

## Reproduction

Run from the repository root with the clean P5 Python environment:

```powershell
$python = Join-Path $env:LOCALAPPDATA "sber-hakaton-p5-clean-20261220\Scripts\python.exe"
& $python -m py_compile scripts/analyze_m20_target_posthoc.py
& $python scripts/analyze_m20_target_posthoc.py
```

Script: `scripts/analyze_m20_target_posthoc.py`
Outputs: `artifacts/m20_residual_humidity_gating_20261225/posthoc_target_error_analysis_20261225/`

The prediction CSVs, gate values, target labels, checkpoints and all other sample-level artifacts remain local. Nothing was staged, committed, pushed or merged.
