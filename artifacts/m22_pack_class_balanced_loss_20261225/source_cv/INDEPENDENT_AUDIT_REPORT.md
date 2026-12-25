# M22 independent nested Source CV audit

**Status:** PASS
**Scope:** source-only; target data not used.

## Results

| Metric | M18 | M20 | M22 |
|---|---:|---:|---:|
| Source BACC | 0.587424 | 0.590809 | 0.599583 |
| Source Macro-F1 | 0.557488 | 0.561899 | 0.571029 |

- Δ M22−M20 BACC: +0.008774.
- Δ M22−M20 Macro-F1: +0.009130.
- Contexts above M20: 7/8; non-inferior: 7/8.
- Seed means above M20: 3/3.
- Maximum mean class-recall drop vs M18: 0.010562.

## Integrity checks

- [x] full_72_run_metric_matrix
- [x] M13_M18_M20_M22_metric_key_parity
- [x] outer_prediction_coverage_and_true_class_parity
- [x] outer_test_never_used_for_selection
- [x] 216_inner_metrics_and_split_parity
- [x] inner_predictions_unique_and_full
- [x] 288_train_only_weight_diagnostics_valid
- [x] outer_metrics_recomputed_from_predictions
- [x] BACC_at_least_M20
- [x] MacroF1_at_least_M20
- [x] at_least_5_of_8_contexts_above_M20
- [x] at_least_6_of_8_contexts_noninferior
- [x] at_least_2_of_3_seed_means_above_M20
- [x] maximum_class_recall_drop_vs_M18_at_most_0p05
- [x] H_signal_at_least_6_of_12_in_both_directions
- [x] runner_source_gate_pass
- [x] runner_gate_target_not_used
- [x] input_manifest_target_not_used

Maximum metric recomputation error: BACC 4.988e-07; Macro-F1 4.840e-07.

The audit uses only saved source artifacts and source baselines. Target features and labels remain unopened.
