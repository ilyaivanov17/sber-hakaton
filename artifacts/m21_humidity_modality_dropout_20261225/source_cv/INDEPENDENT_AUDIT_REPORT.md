# M21 independent Source CV integrity audit

**Audit result:** PASS
**Model decision:** Research NO-GO

## Independently reproduced source metrics

- M21 BACC: 0.582499 (threshold 0.585809)
- M21 macro-F1: 0.553692 (threshold 0.556899)
- vs M18: BACC -0.004925; macro-F1 -0.003796
- vs M20: BACC -0.008310; macro-F1 -0.008207
- max mean class-recall drop vs M18: 0.034030 (Analyte_2)
- Pack×direction contexts meeting M18−0.01: 5/8

## Integrity checks

- [x] outer_run_json_count_72
- [x] outer_metrics_rows_72
- [x] inner_metrics_rows_216
- [x] run_json_metric_key_parity
- [x] every_run_three_inner_folds
- [x] outer_test_never_used_for_selection_run_json
- [x] every_inner_run_has_history_predictions_metrics
- [x] outer_predictions_reproduce_all_saved_metrics
- [x] outer_prediction_keys_match_M18_M20
- [x] outer_true_classes_match_M18_M20
- [x] inner_fold_keys_match_M20
- [x] inner_validation_groups_match_M20
- [x] inner_outer_test_selection_all_false
- [x] inner_prediction_keys_unique
- [x] inner_prediction_coverage_matches_n
- [x] inner_prediction_group_count_216
- [x] inner_predictions_reproduce_saved_metrics
- [x] inner_predictions_reproduce_saved_gate_mean
- [x] inner_gate_history_row_coverage
- [x] inner_gate_history_216_groups
- [x] inner_gate_history_values_finite_and_bounded
- [x] inner_gate_history_epochs_complete
- [x] source_gate_is_NO_GO
- [x] target_not_used_or_authorized
- [x] candidate_metrics_match_source_gate
- [x] candidate_below_frozen_source_thresholds
- [x] candidate_not_better_than_M18
- [x] h_signal_gate_12_of_12_each_direction

## Decision

M21 is Research NO-GO because both pre-registered primary source thresholds fail. Class-recall, context, H-signal, inner/outer parity and artifact-integrity criteria are reported separately; passing those criteria does not override the primary metric gates.

Target data/labels were not accessed. target_used=false and target_inference_authorized=false. No final M21 target checkpoints were trained and no target inference was run.
