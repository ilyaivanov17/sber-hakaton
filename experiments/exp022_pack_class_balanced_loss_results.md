# EXP-022 — M22 square-root Pack×class-balanced loss: Source CV results

**Date:** 2026-12-25
**Decision:** **Source Research GO**
**Target:** not run; no target features or labels accessed.
**Production:** unchanged; M22 is not promoted to Production.

## 1. Frozen experiment

M22 tests one preregistered source-only intervention: square-root inverse Pack×class frequency weights with fixed alpha=0.5. Weights are computed independently from the current inner/outer TRAIN labels and Pack IDs; Pack is not a predictive input.

All other components remain M20: residual-humidity architecture/inference, M18 14-feature humidity contract, MOX features/preprocessing, optimizer, seeds, grouped nested splits and epoch-selection policy.

Protocol: nested_pack_date_grouped_3fold_v1; 72 outer run/seed rows; 216 inner folds; seeds 42/43/44; four Packs; directions A→B and B→A.

## 2. Source CV results

| Model | Source BACC | Source Macro-F1 |
|---|---:|---:|
| M13 | 0.437603 | 0.397099 |
| M18 | 0.587424 | 0.557488 |
| M20 | 0.590809 | 0.561899 |
| **M22** | **0.599583** | **0.571029** |

M22 − M20:
- BACC: **+0.008774**
- Macro-F1: **+0.009130**

M22 − M18:
- BACC: **+0.012159**
- Macro-F1: **+0.013541**

Additional registered gates:
- Pack×direction contexts above M20: **7/8** (minimum 5/8).
- Contexts no worse than M20−0.01: **7/8** (minimum 6/8).
- Seed means above M20: **3/3** (minimum 2/3).
- Maximum mean per-class recall drop versus M18: **0.010562**, class Analyte_3 (maximum allowed 0.05).
- H-signal outer-TRAIN gate: **12/12** in A→B and **12/12** in B→A.
- Weakest remaining context relative to M20 is Pack_3 A→B: −0.017667 BACC. This context is not hidden by the overall average; it is recorded for follow-up.

**Source Research GO:** all frozen numerical and integrity criteria passed. The runner source_gate/source_gate.json records pass=true and target_inference_authorized=true. This authorizes a separate M22 Final/target stage; it is not itself a target result or a production decision.

## 3. Integrity audit

Independent audit: scripts/audit_m22_source_cv_outputs.py
Report: artifacts/m22_pack_class_balanced_loss_20261225/source_cv/INDEPENDENT_AUDIT_REPORT.md
Machine-readable result: artifacts/m22_pack_class_balanced_loss_20261225/source_cv/INDEPENDENT_AUDIT.json

Counts and checks:
- 72/72 outer metric rows; no duplicate run keys.
- 16,737 outer prediction rows; exact prediction-key and true-class parity with M20.
- 216/216 inner-fold metrics; exact inner fold/group parity with M20.
- 184,107 inner validation predictions; unique keys and full coverage.
- 288 TRAIN-only weight diagnostics (216 inner TRAIN + 72 outer TRAIN); alpha=0.5, finite positive weights, mean weight=1 and equal per-class mass.
- outer_test_used_for_selection=false for all 72 outer rows.
- Outer BACC and Macro-F1 recomputed from saved predictions; maximum absolute differences are below 5×10⁻⁷.
- H-signal gates and frozen source criteria pass.
- target_data_used=false in both the runner gate and input manifest.

Independent audit result: **PASS**.

## 4. Runner finalization defect and recovery

The 72/72 nested model runs completed and were persisted locally. The first runner invocation then stopped during final aggregation with UnboundLocalError: train_weight_diagnostic_rows was referenced by the integrity check before its initialization/aggregation block.

The runner was corrected by moving TRAIN-weight aggregation before the weight-integrity check. The stale M22 runner docstring was also corrected. The existing 72 run JSON files were reloaded (existing=72); the finalization rerun skipped already completed run keys and did not retrain the models.

Post-fix checks:
- py_compile: PASS.
- M22 unit tests: 13/13 PASS.
- M20 regression tests: 6/6 PASS.
- M21 regression tests: 9/9 PASS.
- Static M22 runner contract audit: 16/16 PASS.
- git diff --check: PASS.

The preregistration validator is a pre-start validator and asserts no_full_nested_training_started=true; it is not applicable after the registered training has run. The preregistration and input hashes were validated before launch and recorded in W0013–W0015. The configuration was not reset or rewritten to make the pre-start validator pass retrospectively.

## 5. Output inventory

Aggregated outputs are stored under artifacts/m22_pack_class_balanced_loss_20261225/:
- source_cv/m22_source_cv_metrics.csv
- source_cv/m22_source_cv_predictions.csv
- source_cv/m22_nested_inner_metrics.csv
- source_cv/m22_inner_validation_predictions.csv
- source_cv/m22_inner_gate_history.csv
- source_cv/m22_train_weight_diagnostics.csv
- source_gate/outer_train_h_signal_gates.csv
- source_gate/source_gate.json
- source_gate/h_signal_gate.json
- source_cv/INDEPENDENT_AUDIT.json
- source_cv/INDEPENDENT_AUDIT_REPORT.md

Run-level JSONs and sample-level predictions remain local and are not to be committed to GitHub.

## 6. M22 Final and strict zero-shot Target results

**Decision: Source Research GO; Target Research NO-GO; Production GO=false.** The source-side gain did not transfer to the held-out target set. M18 remains the best validated strict-zero-shot target reference.

| Model | Target BACC | Target Macro-F1 |
|---|---:|---:|
| M13 | 0.297723 | 0.243322 |
| M18 | **0.406282** | **0.365621** |
| M22 | 0.403021 | 0.361270 |

- M22 minus M18 BACC: **-0.003261**.
- M22 minus M18 Macro-F1: **-0.004351**.
- M22 mean Accuracy: 0.400431; M18 mean Accuracy: 0.404818.
- Positive Pack-by-direction contexts: **2/8** (required 5/8); positive Packs: **2/4** (required 3/4).
- A-to-B delta vs M18: +0.003612; B-to-A: -0.010134. Only seed 44 was positive (1/3 required at least 2/3).
- Maximum mean class-recall drop vs M18: **0.048030** for Analyte_1, within the 0.05 guard.
- Research criteria that failed: target BACC gain >=0.02, positive Pack-by-direction contexts, positive Packs, both directions, positive seeds, and Macro-F1 non-inferiority. Class-recall, full-coverage and fallback criteria passed.

### Pack-by-direction comparison

| Context | M18 BACC | M22 BACC | Delta |
|---|---:|---:|---:|
| Pack_1 A-to-B | 0.529355 | 0.503822 | -0.025534 |
| Pack_1 B-to-A | 0.412242 | 0.400153 | -0.012088 |
| Pack_2 A-to-B | 0.330960 | 0.329368 | -0.001592 |
| Pack_2 B-to-A | 0.288491 | 0.291408 | +0.002918 |
| Pack_3 A-to-B | 0.582451 | 0.640745 | +0.058294 |
| Pack_3 B-to-A | 0.436928 | 0.416896 | -0.020032 |
| Pack_4 A-to-B | 0.331760 | 0.315040 | -0.016719 |
| Pack_4 B-to-A | 0.338069 | 0.326735 | -0.011334 |

The improvement is concentrated in Pack_3 A-to-B and is not consistent across other contexts. Do not tune against these target results; retain them only as the final held-out evaluation of M22.

### Final-stage integrity and execution recovery

- M22 Final preflight: PASS; 72 source metric rows, 24 M18 target reference rows, 5,154 label-free evaluation IDs; no target features or labels opened during preflight.
- Six full-source checkpoints created: two directions x three seeds. All six SHA-256 values matched the checkpoint hash manifest before target features were opened.
- Fixed zero-shot prediction sets: 15,462 rows each for M22, M13 baseline and M22 fallback; no missing, extra or duplicate keys; predictions contain no target labels.
- 5,154 target labels were read only after the fixed prediction artifacts were hashed and exact key coverage was verified.
- Reloaded checkpoint inference reproduced the saved predictions exactly (0 differing predictions).
- Fallback robustness: all_missing, all_zero, coverage_025 and coverage_075 each passed 15,462 rows with 0 mismatches. Target humidity was usable for 100% of rows; fallback frequency was 0 on the primary target set.
- Leakage checks: source-only fitting; no target statistics, target adaptation, few-shot calibration or other target-file usage. Production M0 unchanged.
- Independent target audit: **10/10 integrity checks PASS**. Machine report: artifacts/m22_pack_class_balanced_loss_20261225/evaluation/INDEPENDENT_TARGET_AUDIT.json; human report: evaluation/INDEPENDENT_TARGET_AUDIT_REPORT.md.

The first final-run attempt completed the six fits and target scoring but hit a post-scoring NameError in checkpoint-reload validation (ResidualHumidityGateMLP instead of M22Model). The runner was corrected and given a hash/metadata-gated checkpoint reuse path. The recovery run reused all six verified checkpoints without retraining and completed with exit code 0. Target scoring was repeated only after prediction hashes and coverage were checked again.

### Absolute project KPI gap

The primary target KPI is Target BACC **0.80** and the stretch goal is **0.90**. M22 achieved 0.403021 on target:
- Gap to 0.80: **0.396979** (39.70 percentage points).
- Gap to 0.90: **0.496979** (49.70 percentage points).

M22 Source BACC 0.599583 is not a target score and must not be used to calculate this gap. The latest strict-zero-shot target reference remains M18 at 0.406282.

## 7. What remains

1. Close M22 as Target Research NO-GO; do not promote it to Production and do not retune its thresholds or weights against target outcomes.
2. Keep M18 as the strongest validated strict-zero-shot target research reference; keep Production M0, preprocessing and P8 unchanged.
3. For the next experiment, use only source-side nested validation evidence and the chronological worklog to formulate one new source-only hypothesis (M23), preregister its split, metrics and stop rules before implementation/training. Treat the M22 target result as sealed final evaluation, not a tuning signal.
4. After a future independently passing source gate, perform its own frozen target evaluation under the label-hash/coverage protocol.

The number of further experiments required to reach 0.80 or 0.90 cannot be estimated honestly from current results. The next valid milestone is a new source-only hypothesis with demonstrable, stable cross-Pack/direction performance, not another target-tuned parameter sweep.
