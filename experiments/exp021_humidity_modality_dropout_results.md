# exp021 — M21 humidity modality dropout: Source CV results

**Decision:** Research NO-GO. Production unchanged. Target stage not authorized.

## Registered protocol and execution

- One intervention only: sample-wise whole-humidity-modality dropout p=0.20 during training; inference uses the complete humidity branch.
- Source-only nested protocol: nested_pack_date_grouped_3fold_v1; 72 outer run/seed rows; 216 inner folds; seeds 42/43/44.
- All 72 outer fits completed. The runner was resumed only to rebuild summary artifacts from saved run JSONs; no completed fit was repeated.
- Target features and labels were not opened. No final M21 target checkpoints or target predictions were produced.

## Primary source metrics

| Metric | M21 | Frozen threshold | M18 | M20 |
|---|---:|---:|---:|---:|
| Balanced accuracy | 0.582499 | 0.585809 | 0.587424 | 0.590809 |
| Macro-F1 | 0.553692 | 0.556899 | 0.557488 | 0.561899 |

- Delta vs M18: BACC -0.004925; macro-F1 -0.003796.
- Delta vs M20: BACC -0.008310; macro-F1 -0.008207.
- Maximum mean class-recall drop vs M18: 0.034030 (Analyte_2).
- Pack-by-direction contexts meeting M18 minus 0.01: 5/8.
- H-signal train folds: A-to-B 12/12; B-to-A 12/12.

Both primary source thresholds failed. Other passing gates do not override these failures. M21 is Research NO-GO and the target stage is blocked.

## Independent integrity audit

- Audit result: PASS.
- Outer: 72 run JSON, 72 metric rows, 16737 predictions; all outer metrics independently reproduced from sample-level predictions.
- Inner: 216 metric rows, 184107 validation predictions, 5479 gate-history rows; keys and validation groups match M20, confusion matrices and class metrics independently reproduced.
- Outer prediction sample keys and true classes match M18/M20.
- Target flags: target_used=false; target_inference_authorized=false.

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

M21 is Research NO-GO because both pre-registered primary source thresholds failed. Class-recall, context, H-signal, inner/outer parity and artifact-integrity criteria are reported separately; passing those criteria does not override the primary metric gates.

Target data/labels were not accessed. No final M21 target checkpoints were trained and no target inference was run.
