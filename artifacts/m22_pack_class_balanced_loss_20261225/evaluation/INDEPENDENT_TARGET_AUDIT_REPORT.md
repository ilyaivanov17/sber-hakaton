# M22 independent strict zero-shot target audit

**Audit:** PASS
**Research verdict:** NO-GO

## Target results

| Model | Target BACC | Macro-F1 |
|---|---:|---:|
| M13 | 0.297723 | 0.243322 |
| M18 | 0.406282 | 0.365621 |
| M22 | 0.403021 | 0.361270 |

- M22 minus M18 BACC: -0.003261.
- Gap to BACC 0.80: 0.396979; gap to BACC 0.90: 0.496979.
- Maximum mean class-recall drop vs M18: 0.048029.

## Recomputed preregistered target criteria

- [ ] mean_target_bacc_gain_vs_M18
- [ ] positive_pack_direction_contexts
- [ ] positive_packs
- [ ] positive_both_directions
- [ ] positive_seeds
- [ ] macro_f1_not_below_M18
- [x] no_mean_class_recall_drop_gt_0_05
- [x] full_prediction_key_coverage
- [x] fallback_integrity_all_missing_variants

## Pack and direction comparison

| Context | M18 BACC | M22 BACC | Delta |
|---|---:|---:|---:|
| Pack_1|A_to_B | 0.529355 | 0.503822 | -0.025534 |
| Pack_1|B_to_A | 0.412242 | 0.400153 | -0.012088 |
| Pack_2|A_to_B | 0.330960 | 0.329368 | -0.001592 |
| Pack_2|B_to_A | 0.288491 | 0.291408 | +0.002918 |
| Pack_3|A_to_B | 0.582451 | 0.640745 | +0.058294 |
| Pack_3|B_to_A | 0.436928 | 0.416896 | -0.020032 |
| Pack_4|A_to_B | 0.331760 | 0.315040 | -0.016719 |
| Pack_4|B_to_A | 0.338069 | 0.326735 | -0.011334 |

## Integrity checks

- [x] 24_M22_M18_M13_target_metric_rows_and_exact_keys
- [x] 15462_unique_rows_and_exact_prediction_key_parity
- [x] prediction_artifact_hashes_match
- [x] all_six_checkpoint_hashes_match
- [x] target_labels_loaded_only_after_hash_and_coverage
- [x] source_integrity_audit_pass
- [x] final_robustness_checks_all_pass
- [x] leakage_checks_pass
- [x] target_decision_matches_recomputed_metrics
- [x] audit_summary_matches_target_metrics

All six checkpoint hashes, target prediction hashes, exact key coverage, label-access order, checkpoint reload inference, and fallback tests were independently checked.
Production M0, preprocessing and P8 defaults remain unchanged.
