# M18/M20 source-CV post-hoc diagnostics

**Date:** 2026-12-25
**Status:** COMPLETE — source-only descriptive analysis. No training, hyperparameter selection, threshold tuning, or target access.

## Scope

This diagnostic follows M20 Target Research NO-GO. It compares already-frozen M18 and M20 nested Source-CV outer-test predictions and existing nested inner-validation metrics. Outer predictions are analyzed only descriptively after both CV experiments were completed; they are not reused as a tuning set. Inner-validation metrics are also descriptive here because the original epoch-selection protocol already used them.

Target features, target labels, P5 evaluation IDs, target metrics and M20 target predictions are not inputs to these source-only scripts.

## Outer Source-CV: integrity and reproduction

Protocol: `nested_pack_date_grouped_3fold_v1`.

- M18 and M20 each have 72 outer run/seed metric rows and 16,737 source outer-test prediction rows.
- Prediction key is `(direction, fold_id, seed, sample_id)`; exact M18/M20 key parity and true-class parity passed.
- There are 5,579 unique source sample identifiers in the paired outer prediction set.
- Both source gates passed; M18 legacy audit has `TargetUsed=false`, M20 independent source audit has status PASS and `target_used=false`.
- Outer-test selection flags are false for all 144 saved M18/M20 run metric rows.
- Recomputed metrics from predictions matched saved metric rows: 1,440 scalar values checked (BACC, accuracy, macro-F1 and seven recalls per run); confusion matrices matched exactly; maximum scalar difference (5.0\times10^{-7}).

Input SHA-256:

| Input | SHA-256 |
|---|---|
| M18 source predictions | `194022d907d6ef2b754a2effa00e9b08f014a35ea21bb5df347d8633b0e25c5b` |
| M20 source predictions | `a395780a02ef2b8cfbad8cc88267e9c044959f1b5501ae13e1ff41584045c7b8` |
| M18 source metrics | `0d7ece48fc8c0e9abc641cafe7ce38ab768c0cbbf0beef5cd6a9948c6e2933b4` |
| M20 source metrics | `8e3ccfc7aa61dcb630070f0c58bd856a32157a2e1f8b2dd2ef50d6be3d6334f3` |
| M18 source audit | `5b971ee674794dc32f5a5394ed970cc7abdf0e22b2501fe7372616b3d28436ae` |
| M20 source audit | `78c6547af2182a02705069afb26272ef047ae783325b7f5378a7ec032a9b7963` |

The exact input hashes are retained in `source_cv_posthoc_summary.json`.

## Outer Source-CV: overall metrics

| Model | Mean BACC | Mean accuracy | Mean macro-F1 |
|---|---:|---:|---:|
| M18 | 0.587424 | 0.579619 | 0.557488 |
| M20 | 0.590809 | 0.581826 | 0.561899 |
| Δ M20−M18 | +0.003385 | +0.002207 | +0.004412 |

M20 had a higher BACC in 34/72 run/seed rows and a lower BACC in 38/72; there were no ties. Paired sample-level correctness over the 16,737 seed-level rows was nearly neutral:

| Paired outcome | Rows |
|---|---:|
| Both correct | 9,186 |
| M20-only correct | 974 |
| M18-only correct | 954 |
| Both wrong | 5,623 |
| Net M20 correct-row balance | +20 |

The modest aggregate source gain is therefore not a uniform improvement across folds or individual predictions.

## Direction and Pack effects

| Context | Δ BACC M20−M18 |
|---|---:|
| A→B | +0.008103 |
| B→A | −0.001333 |
| Pack_1 | −0.000332 |
| Pack_2 | +0.005556 |
| Pack_3 | +0.006894 |
| Pack_4 | +0.000978 |
| Pack_1 A→B | −0.001838 |
| Pack_1 B→A | +0.001174 |
| Pack_2 A→B | +0.012763 |
| Pack_2 B→A | −0.001650 |
| Pack_3 A→B | +0.010821 |
| Pack_3 B→A | +0.002966 |
| Pack_4 A→B | +0.011315 |
| Pack_4 B→A | −0.009359 |

A→B carries most of the average BACC improvement. B→A is slightly negative on outer folds despite positive inner-validation gains in that direction.

## Class effects

Equal-weight mean-run recall changes by direction:

| Class | A→B Δ recall | B→A Δ recall |
|---|---:|---:|
| air | +0.0190 | +0.0081 |
| Analyte_1 | +0.0172 | −0.0304 |
| Analyte_2 | +0.0122 | −0.0142 |
| Analyte_3 | +0.0009 | −0.0220 |
| Analyte_4 | +0.0167 | +0.0018 |
| Analyte_5 | +0.0037 | +0.0296 |
| Analyte_6 | −0.0130 | +0.0179 |

Across all 72 runs, the largest mean-run class-recall drop was Analyte_3 (−0.010542), followed by Analyte_1 (−0.006572). M20 improved mean-run recall for air (+0.013537), Analyte_4 (+0.009233), Analyte_5 (+0.016612) and Analyte_6 (+0.002450); Analyte_2 was almost unchanged (−0.001021).

Pack×direction effects are heterogeneous. For example:
- Pack_1 B→A: Analyte_1 −0.097; Analyte_4 +0.088.
- Pack_2 A→B: Analyte_1 +0.180; Analyte_6 −0.071.
- Pack_2 B→A: Analyte_1 −0.081; Analyte_6 +0.096.
- Pack_3 B→A: Analyte_4 −0.057; Analyte_5 +0.038.
- Pack_4 A→B: Analyte_6 −0.058; air +0.076.
- Pack_4 B→A: Analyte_3 −0.071; air +0.039.

Common M20-only corrections included Analyte_4 predicted as Analyte_2 by M18 and corrected to Analyte_4 by M20 (104 rows), and Analyte_2 predicted as Analyte_4 by M18 and corrected by M20 (98 rows). Common M18-only corrections show the reverse substitutions (112 and 84 rows respectively). This illustrates a two-way class-boundary trade-off, not a single class-independent gain.

## Date sensitivity

Outer test-date effects vary substantially within the same Pack and direction:
- Pack_1 A→B: 2026-10-07 Δ BACC −0.036474, while 2026-10-06 and 2026-10-08 were positive.
- Pack_2 A→B: 2026-10-12 +0.036355, 2026-10-13 −0.010829.
- Pack_3 A→B: 2026-10-19 +0.046986, 2026-10-18 −0.025212.
- Pack_3 B→A: 2026-10-17 +0.044969, 2026-10-19 −0.023026.
- Pack_4 B→A: 2026-10-19 +0.021391, 2026-10-20 −0.026906, 2026-10-21 −0.022563.

The broad direction/Pack effects are therefore not sufficient summaries; held-out date can reverse the sign.

## Existing inner-validation results

A separate paired analysis checked the already-saved 216 inner-validation rows per model:
- Exact key parity and exact validation-group assignment parity passed.
- 72 outer run/seed groups were formed, each with three paired inner folds.
- Mean best inner-validation BACC: M18 0.610834; M20 0.618851; Δ +0.008017.
- M20 had higher inner BACC in 140/216 individual inner folds and in 57/72 means of three inner folds per outer run/seed.
- By direction, inner validation deltas were A→B +0.008134 and B→A +0.007900.
- Correlation between mean inner delta and outer-test delta across 72 matched run/seed groups was weak: Pearson 0.1780; Spearman 0.2298.

Important limitation: the inner-validation metrics were already used in the original epoch-selection protocol. They are not an independent holdout and cannot be treated as evidence for iterative post-hoc tuning.
Artifact inventory limitation: M18 and M20 retain only inner BACC/best-epoch/validation-group metric rows; no inner sample-level predictions or class-level confusion matrices were saved. Inner class-specific error patterns cannot be reconstructed from current artifacts. New M21 runs should record their own inner per-class outputs, but those outputs must remain within the predeclared source-only model-selection process. Their weak association with outer deltas is descriptive evidence that inner gains transferred only partially.

## Conclusion

M20 has a small aggregate source-CV gain but not a uniform one: it wins only 34/72 outer run/seed BACC comparisons, its paired correctness net is only +20, and performance changes by direction, Pack, date and class. Inner-validation metrics are more consistently positive than outer results, with only weak correlation between the two.

This does not overturn M20's Target Research NO-GO. It also does not justify a target-derived correction, per-class thresholding, or another humidity gate sweep. M18 remains the stronger target research reference; Production M0 remains unchanged.

## Next step

Do not start M21 training in this diagnostic stage. The next step is to formulate at most one predeclared source-only M21 hypothesis from the directional/class trade-off, with a specific mechanism, controls, exact nested splits, seed policy, inner-validation success criteria and stop criteria. Do not select or tune on the already-consumed outer-test results, and never use target labels for fitting or selection.

## Reproduction

From the repository root with the clean P5 Python environment:

```powershell
$python = Join-Path $env:LOCALAPPDATA "sber-hakaton-p5-clean-20261220\Scripts\python.exe"
& $python -m py_compile scripts/analyze_m18_m20_source_cv.py (SHA-256: 1F9DE6DB99AAC3988419F30872D64B068609DFE0DA706AE1DB6A93A89A87EF82)
& $python scripts/analyze_m18_m20_source_cv.py (SHA-256: 1F9DE6DB99AAC3988419F30872D64B068609DFE0DA706AE1DB6A93A89A87EF82)
& $python -m py_compile scripts/analyze_m18_m20_inner_validation.py
& $python scripts/analyze_m18_m20_inner_validation.py
```

Scripts:
- `scripts/analyze_m18_m20_source_cv.py (SHA-256: 1F9DE6DB99AAC3988419F30872D64B068609DFE0DA706AE1DB6A93A89A87EF82)`
- `scripts/analyze_m18_m20_inner_validation.py`

Outputs:
- `artifacts/m20_residual_humidity_gating_20261225/source_cv_comparison_M18_M20_20261225/`
- `artifacts/m20_residual_humidity_gating_20261225/source_cv_comparison_M18_M20_20261225/inner_validation/`

No model was trained, no target data or labels were accessed, no M0/P8 defaults were modified, and no files were staged, committed, pushed or merged.
