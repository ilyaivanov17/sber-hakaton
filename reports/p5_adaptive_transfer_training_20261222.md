# P5 — Train & Adapt: Quality Cross-Sensor Transfer (M0–M3)

**Date:** 22.12.2026
**Repo:** `C:\Users\User\Desktop\гит хакатон\sber-hakaton-git`
**Status:** research evaluation `COMPLETE`; no production changes; no commit/push; target BACC 0.90 **not reached**.
**Script:** [scripts/run_p5_adaptive_transfer_training.py](../scripts/run_p5_adaptive_transfer_training.py)
**Artifacts:** `artifacts/p5_adaptive_transfer_training_20261222/`
**Protocol:** paired synchronous transfer (target TEST counterpart shares `sample_id` with source TRAIN); fixed shared post-calibration evaluation cohort; 4 Packs × A→B/B→A × 7 classes × 3 checkpoint seeds; source-only checkpoints selected by source-only CV; no target labels in fit; no target data in source training; target labels only for scoring (and M3 reserved calibration rows).
**P4 diagnostic:** kept separate; P4's disjoint source/target cohorts are not the official paired protocol and are not used as the primary P5 result.

> **Source-of-truth note:** `MOX_PROJECT_SOURCE_OF_TRUTH_2026-12-21.md` is not present in this repository checkout. P5 used the existing organizer confirmations Q3/Q7/Q12 (`docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md`), `configs/competition_transfer_protocol.json`, and `configs/p7_adaptation_protocol.json`. This limitation is recorded in `metrics/p5_checks.json`.

## Decision

**P5: NO-GO for production; BACC 0.90 target not met.** Best mean transfer is **M2 target-batch z-score, full evaluation cohort: BACC .2924** (+.0319 over M0 .2606), followed by **M3 one-analyte K=5: .2832**; **M1 cross-Pack affine fails (.1262)**. The best single context is only .4311; worst is .1665. A2/A5 remain collapsed; Pack_2 A→B and Pack_4 do not benefit from M2. No mode is close to 0.90, and M2 is transductive while M3 uses target labels. M0 remains the safe strict-zero-shot baseline; M2/M3 are research fallbacks only.

---

## 1. Protocol correction and architecture choice

- **Paired protocol:** source sensor sample contributes to source training; the synchronized target sensor counterpart with the same `sample_id` is used only for target evaluation; target features never enter source model fit; target labels are used only for final metrics (and M3 calibration rows, which are excluded from metrics). Same `sample_id` across sensors is expected and is **not** leakage (organizer Q3).
- **P4** remains a separate diagnostic (disjoint source/target cohorts); not used here.
- **Source training:** existing **source-only, 3-seed MLP checkpoints** (seeds 42/43/44; source-only variant) were reused; no repeated training was performed. The source-only variant includes eligible unpaired source records where available (P3/P4 differ between primary and source-only checkpoints; P1/P2 have no extra unpaired source). Source counts confirm this (`evaluation/source_and_target_counts.csv`): P1 793, P2 415, P3 1024–1025 loaded, P4 **497 (A→B) / 617 (B→A)** loaded vs 635 plan and 485 target pairs.
- **Architecture selected on source-only validation:** source-only date-grouped CV mean BACC **MLP .4318 vs CNN .4023** (MLP better in 6/8 source contexts; Pack_4 A is one exception). Selected main architecture: `mask_aware_mlp_7000_128_64_7_gelu`; target scores were not used for this choice. Existing MLP source-only checkpoints were reused (`checkpoints/p5_checkpoint_manifest.csv`, SHA-256).
- **No new training** was run: P5 forbids repeating completed trainings, and the existing 3-seed source-only checkpoints already satisfy full allowed source training. This is a limitation for any claim about a new training recipe; the next training experiment is proposed in §7.

## 2. Shared cohort and modes

For each Pack × direction, one predeclared split reserves **5 calibration rows per class** (35 rows) and evaluates on the complement. All modes share the same evaluation IDs; calibration rows are excluded from every mode's metrics.

- **M0:** strict zero-shot; source normalizer only; no target statistics.
- **M1:** label-free per-channel target→source affine map fitted from paired features of the **other three Packs only**; evaluated Pack excluded; no labels; budgets **2, 5, 10, 20 pairs per other Pack** (6, 15, 30, 60 pairs total). Budget 2 is the minimum feasible for the affine fit (`min_pairs=5`); budget 10 is the P7 reference.
- **M2:** target-batch z-score from **unlabeled target features/masks only** (full evaluation cohort plus batch-size/composition sensitivity: random 16/32/64/128, support-low 64, support-high 64). Transductive/batch-dependent; not strict zero-shot.
- **M3:** target-batch statistics from labeled calibration rows of one predeclared analyte **Analyte_1**; **K=1, 3, 5**; calibration rows excluded from evaluation; M0/M1/M2 are evaluated on the same post-calibration cohort.
- **M3 analyte limitation:** Analyte_1 was predeclared by the P7 protocol/config. No valid target-independent adaptation meta-validation for analyte choice was available; no target-score selection was performed. This is an explicit limitation, not a claim that A1 is the best analyte.

Evaluation cohort sizes per Pack/direction: **Pack_1 758, Pack_2 380, Pack_3 989, Pack_4 450** (35-row pool excluded; total 5,154 rows per setting/seed across 8 contexts). M3 calibration IDs are disjoint from evaluation IDs (0 overlap); pool/eval overlap 0; predictions were written and fixed before scoring.

## 3. Main results — M0/M1/M2/M3

Means over **3 checkpoint seeds** (42/43/44), one shared split; M1 shown at reference budget 10 pairs/other Pack; M2 at full evaluation cohort; M3 at K=5. 24 runs per cell.

| Pack | Direction | M0 strict | M1 cross-Pack affine (b10) | **M2 target-batch z-score (full)** | M3 one-analyte (K5) |
|---|---|---:|---:|---:|---:|
| Pack_1 | A→B | .3015 | .1401 | **.3654** | .3620 |
| Pack_1 | B→A | .3316 | .1226 | **.4161** | .3954 |
| Pack_2 | A→B | **.3064** | .1236 | .2012 | .2363 |
| Pack_2 | B→A | .1429 | .1418 | **.2721** | .2714 |
| Pack_3 | A→B | .2885 | .1434 | **.3377** | .3111 |
| Pack_3 | B→A | .3365 | .0572 | **.3922** | .3565 |
| Pack_4 | A→B | **.2019** | .1328 | .1764 | .1705 |
| Pack_4 | B→A | .1755 | .1478 | **.1783** | .1626 |
| **Mean (8 contexts)** | | **.2606** | **.1262** | **.2924** | **.2832** |
| Worst context | | Pack_2 B→A .1429 | Pack_3 B→A .0572 | Pack_4 A→B .1764 | Pack_4 B→A .1626 |
| Best context | | Pack_3 B→A .3365 | Pack_1 A→B .1401 | Pack_1 B→A .4161 | Pack_1 B→A .3954 |

**Accuracy / macro-F1 (means over 24 runs):**

| Mode | Accuracy | Macro-F1 | Macro-precision | Macro-recall |
|---|---:|---:|---:|---:|
| M0 | .2644 | .1958 | .2466 | .2606 |
| M1 (b10) | .1231 | .0514 | .0694 | .1262 |
| **M2 (full)** | **.2975** | **.2312** | .2573 | .2924 |
| M3 (K5) | .2913 | .2224 | .2385 | .2832 |

**Seed variability:** mean per-context seed std: M0 .0069 (max .0178), M1 b10 .0057 (max .0120), M2 full .0136 (max .0281), M3 K5 .0104 (max .0143). Per-seed/context values: `metrics/p5_seed_metrics.csv`.

### Directional / context findings

- **M2 improves 6/8 contexts** vs M0: Pack_1 A→B +.064, B→A +.085; Pack_2 B→A +.129; Pack_3 A→B +.049, B→A +.056; Pack_4 B→A +.003. It **degrades** Pack_2 A→B (−.105) and Pack_4 A→B (−.026).
- **Direction means (M2 full):** A→B **.2702**, B→A **.3147**; M0: A→B .2746, B→A .2466. M2 mainly repairs B→A; A→B does not improve overall and Pack_2 A→B collapses.
- **Pack_4** remains low in both directions (M2 .1764/.1783), despite adaptation; this is consistent with the P7 support/channel-loss diagnosis, not a calibration-tuning issue.
- **Pack_2 A→B** is the explicit warning against universal M2; M0 is best there. Per-context M0 and M3 numbers are in `metrics/p5_pack_direction_mode_means.csv`.

## 4. Calibration budgets and batch sensitivity

**M1 cross-Pack affine (no labels):**

| Pairs per other Pack | Total pairs | Mean BACC | Min / max context |
|---:|---:|---:|---|
| 2 | 6 | .1414 | .0614 / .2463 |
| 5 | 15 | .1410 | .0965 / .2361 |
| 10 | 30 | .1262 | .0492 / .1523 |
| 20 | 60 | .1245 | .0365 / .1616 |

M1 is not viable at any tested budget; more cross-Pack pairs slightly worsen mean. Minimum feasible budget 2 pairs/other Pack (6 pairs) is already near chance; M1 rejected.

**M3 one-analyte K:**

| K (Analyte_1 rows) | Mean BACC | Min / max context | Mean seed std |
|---:|---:|---|---:|
| 1 | .2749 | .1315 / .3867 | .0120 |
| 3 | .2828 | .1473 / .3898 | .0114 |
| 5 | .2832 | .1487 / .3967 | .0104 |

K=3 is the practical knee (K3→K5 +.0004); K=1 is weaker. If labels are used, **3 labeled rows of one analyte** is the minimal budget that nearly saturates this simple M3; it does not approach 0.90.

**M2 batch size/composition (all unlabeled):**

| Batch | Mean BACC | Min / max context | Mean seed std |
|---|---:|---|---:|
| Full evaluation cohort | .2924 | .1665 / .4311 | .0136 |
| Random 16 | **.3066** | .1656 / .3986 | .0111 |
| Random 32 | .2961 | .1522 / .4320 | .0107 |
| Random 64 | .2911 | .1667 / .4340 | .0123 |
| Random 128 | .2906 | .1564 / .4278 | .0149 |
| Support-low 64 | .2930 | .1585 / .3915 | .0107 |
| Support-high 64 | .2666 | .1654 / .4068 | .0172 |

- Random small batches can match/beat the full batch on mean (random 16 .3066), but this is a transductive batch-composition effect with higher context variance; it is not a labeled-calibration result and cannot be assumed stable for new batches.
- **Composition matters:** support-high 64 loses ~.026 mean BACC vs full batch; support-low is near full. Batch statistics must not be assumed composition-neutral.
- Full-eval M2 remains the predeclared primary M2 setting; random-16 is sensitivity evidence only.

## 5. Per-class behavior (pooled over contexts/seeds; canonical order air, A1…A6)

| Mode | air | A1 | A2 | A3 | A4 | A5 | A6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 recall | .864 | .376 | .049 | .086 | .066 | .281 | .226 |
| M2 full recall | .804 | .428 | **.052** | .379 | .196 | **.086** | .306 |
| M3 K5 recall | .846 | .385 | **.008** | .300 | .142 | **.112** | .369 |
| M2 full precision | .801 | .257 | .183 | .264 | .189 | .167 | .277 |
| M2 full F1 | .803 | .321 | .081 | .311 | .192 | .114 | .291 |

- **Air** is strong in M0 (.864) and remains high in M2 (.804) and M3 (.846); M0 over-predicts air (predicted share .221 vs true .151), M2 calibrates predicted air share to .151, M3 to .199.
- **A2 is collapsed in every mode** (M0 .049, M2 .052, M3 .008) — M2/M3 do not repair it; it is mostly confused with A3/A6/A5.
- **A5 drops under M2/M3** (M0 .281 → M2 .086, M3 .112), despite M0's high air recall; adaptation trades A5 for A3/A6/A1. M3 improves A6 (.369) and air, but A2/A5 remain weak.
- **A3/A4/A6** improve under M2 (A3 .086→.379; A4 .066→.196; A6 .226→.306), but A3 is still only .379. **A1** improves .376→.428.
- M2 pooled confusion (rows true air,A1…A6; columns predicted):

```
[1868,   8,  10, 322,  87,   6,  21]
[  74, 927,  79, 430, 227, 141, 288]
[  49, 615, 124, 523, 433, 198, 458]
[ 185, 784,  54, 837, 140,  85, 123]
[  40, 425, 156, 357, 391, 188, 435]
[  63, 406, 137, 367, 394, 178, 519]
[  52, 436, 116, 330, 401, 268, 707]
```

Full per-run metrics/per-class precision/recall/F1/support/confusion and prediction distributions are in `metrics/p5_run_metrics.csv`, `metrics/p5_prediction_distribution.csv`, `metrics/p5_pooled_summary.csv`, `metrics/p5_pooled_confusion.csv`.

## 6. Leakage / protocol checks

- No target labels or target features in any source-model fit; no P5 training at all (pretrained source-only checkpoints reused).
- Target evaluation labels used only after `predictions/p5_predictions_fixed.csv` was written (SHA-256 recorded in checks); predictions contain no true-label column.
- M1 uses only other-Pack paired features; evaluated Pack excluded; no labels; budget/pair IDs in `calibration/p5_m1_fit_pairs.csv`.
- M2 uses only unlabeled target features/masks and label-free coverage for batch selection; no labels/IDs/dates/metadata in statistics.
- M3 uses labels only to select reserved calibration rows; calibration pool IDs and subsets saved; calibration/evaluation overlap **0**; M0/M1/M2 evaluated on the same post-calibration cohort.
- Source training uses only source-sensor files; paired source/target same-ID is allowed; unpaired target records are not in paired evaluation; no duplicate IDs within feature/sensor manifests (verified 0 duplicates).
- Fixed files: existing folds copied/hashed (`folds/`); split rule deterministic; checkpoint SHA-256 manifest; source/target counts; environment (`configs/environment.json`); execution log.
- No production `src/`, configs, caches, models, manifests, P1–P4 or M12 artifacts changed; no cache rebuild; no raw audit; no commit/push.

## 7. Answers to P5 final questions

1. **Best transfer mode?** **M2 target-batch z-score (full evaluation cohort): mean BACC .2924** (accuracy .2975, macro-F1 .2312); M3 K5 .2832; M0 .2606; M1 .1262. M2 is best on mean but degrades Pack_2 A→B and Pack_4 A→B and is transductive; M0 remains best for Pack_2 A→B and Pack_4 A→B.
2. **Minimum calibration budget?** For one-analyte M3, **K=3 rows of Analyte_1** is the knee (.2828 vs K5 .2832; K1 .2749). M2 needs **zero labeled rows** but requires the unlabeled target batch and is transductive. M1's minimum feasible 2 pairs/other Pack (6 pairs) already fails (.1414); M1 is rejected. No budget is near 0.90.
3. **Approached BACC 0.90?** **No.** Best mean .2924 (gap .6076); best context mean .4311; worst context mean .1764 (minimum single run .1665). M2/M3 improve average over M0 modestly but the ceiling remains far below 0.90, and A2/A5 remain collapsed.
4. **Classes still poorly recognized?** **A2** (M2 .052, M3 .008, M0 .049) and **A5** (M2 .086, M3 .112, M0 .281) are the main failures; A4 (M2 .196), A6 (M2 .306), A3 (M2 .379) remain weak; air and A1 are comparatively better.
5. **Quality in both directions?** **No strong both-direction quality.** M2 improves B→A mean to .3147 and A→B only to .2702; Pack_2 A→B drops .306→.201; Pack_4 stays .176/.178. M3 is similarly direction/asymmetric; no direction is near target.
6. **Basis to move selected mode to production?** **No.** M0 remains the production-compatible strict-zero-shot baseline; M2 is transductive and degrades specific contexts; M3 uses target labels and is far from 0.90; M1 fails. Production pipeline and preprocessing must not change on this evidence.

## 8. Next limited training experiment (proposal; not run in P5)

**Single next experiment: multi-Pack source-only MLP training.** Train the same existing MLP architecture, with the same preprocessing/features, on **source-sensor labeled data pooled across all four Packs** (A sensors for A→B models, B sensors for B→A models; target Pack's source sensor is allowed source training; no target-sensor data, no target labels), 3 seeds, fixed source date-grouped folds; evaluate per Pack/direction with the same paired target cohort, M0 and M2; select only on source-only validation. Rationale: P5/P7 show adaptation (M1–M3) cannot repair cross-sensor domain shift; M1 cross-Pack affine fails, and per-Pack source models remain data-limited (P1 793, P2 415, P4 497–617 source rows); pooling source-sensor diversity is the single remaining training-side lever before data/preprocessing intervention. It directly tests whether more sensor/stand diversity improves cross-sensor invariance without target data. If per-Pack-only training is a hard protocol constraint, fallback single change is class-balanced CE on the same per-Pack MLP; do not change cache/preprocessing in this experiment. Success criterion: source-only CV improvement plus higher M0/M2 on fixed paired folds (not a target-tuned threshold); stop if source-only validation does not improve.

---

## Artifacts

```
artifacts/p5_adaptive_transfer_training_20261222/
  audit_summary.json
  experiment_manifest.json
  configs/p5_config.json
  configs/environment.json
  folds/{fold_assignments.sha256,fold_assignments.source_path.txt,source_cv_summary.csv,source_cv_metrics.csv}
  checkpoints/p5_checkpoint_manifest.{csv,json}
  calibration/{p5_calibration_eval_ids.csv,p5_calibration_budget_ids.csv,p5_m1_fit_pairs.csv}
  evaluation/source_and_target_counts.csv
  predictions/p5_predictions_fixed.csv
  metrics/{p5_run_metrics.csv,p5_mode_summary.csv,p5_seed_metrics.csv,p5_prediction_distribution.csv,p5_pack_direction_mode_means.csv,p5_mode_headline.csv,p5_pooled_summary.csv,p5_pooled_confusion.csv,p5_m0_pooled_summary.json,p5_m1_b10_pooled_summary.json,p5_m2_full_pooled_summary.json,p5_m3_k5_pooled_summary.json,p5_setting_sensitivity_summary.csv,p5_checks.json}
  diagnostics/execution.log
```

- Source checkpoints: existing `data/processed/p4_transfer_checkpoints_20261221/`, `p6_transfer_checkpoints_seed43_20261221/`, `p6_transfer_checkpoints_seed44_20261221/` (MLP source-only entries; manifests/hashes in `checkpoints/`).
- Smoke test: one Pack/direction, one seed, all M0–M3 and budget/batch settings succeeded before the full run; smoke output preserved as `artifacts/p5_adaptive_transfer_training_20261222_smoke/` (failed attempts preserved under `..._smoke_failed1/2`, `..._failed1/`).
- Full run: 63.0 s; 360 run-level metrics (8 contexts × 3 seeds × 15 settings); 139,158 fixed prediction rows; 31 artifact files.
- No production code, caches, models, manifests, old artifacts, P1–P4 or M12 changes; no commit/push. `py_compile` OK; `git diff --check` OK.

**Stage:** P5 (Train & Adapt, M0–M3), complete. **Target 0.90 not achieved; production NO-GO; M2 research fallback only; next limited training experiment proposed in §8.**
