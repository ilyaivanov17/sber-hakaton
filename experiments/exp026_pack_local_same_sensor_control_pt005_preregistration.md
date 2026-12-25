# EXP-026 — Pack-local same-sensor, date-held-out Source control

**Status:** preregistered before the registered prediction run  
**Registration date:** 2026-12-25  
**Protocol version:** exp026_pack_local_same_sensor_date_holdout_pt005_v1  
**Purpose:** matched within-sensor control for EXP-025; not official competition Target evaluation.

## 1. Research question

What is the date-held-out seven-class Source classification performance when the model is trained and tested on the same file side, using the same PT-005 cache, fixed mask-aware MLP, source-only normalizer, outer date folds and seeds as EXP-025?

This experiment provides the same-sensor counterfactual needed to interpret EXP-025's cross-sensor results. It does not estimate official Target BACC.

## 2. Scope and data

- Use only the 2,868 IDs in the M13 primary SourceTrainPlan across Pack_1..Pack_4, with all labels kept Pack-local.
- Use the independently audited PT-005 v2 Source cache with run fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Current feature readiness is 5,731/5,736; five selector rejections (Pack_2 A=4; Pack_4 A=1). No gate relaxation or recovery by imputation.
- Use all 1,025 Pack_3 SourcePlan IDs. Keep the 1,024-ID historical P5 repeat-0 ID cohort separate; it is not an authoritative per-ID exclusion list.
- Do not pool any Analyte_i suffix across Packs. Each Pack has its own seven-class label space.

## 3. Outer validation and same-sensor directions

Use the unchanged reports/competition_transfer_7class/fold_assignments.csv and exact 12 outer date folds from EXP-025: Pack_1=3, Pack_2=2, Pack_3=4, Pack_4=3.

- TRAIN consists only of rows assigned TRAIN in the selected Pack/date outer fold.
- TEST consists only of IDs assigned TEST in that fold.
- Every Source ID is outer TEST exactly once within its Pack; each held-out acquisition date is excluded from fitting and normalization.
- Evaluate two same-side directions:
  1. A_to_A: fit on Source TRAIN A files, predict held-out TEST A files.
  2. B_to_B: fit on Source TRAIN B files, predict held-out TEST B files.
- A/B are file-side labels; physical chip/bench identity remains unconfirmed.

## 4. Model and fixed training budget

Exactly match EXP-025:
- Existing PyTorch mask-aware MLP via train_source_model, PT-005 features and feature masks.
- Seeds 42, 43, 44.
- Fixed 30 epochs for every run; no early stopping or epoch selection.
- Batch size 128; learning rate 0.001; weight decay 0.0001; dropout 0.20.
- CPU; P5 clean Python 3.12.1 / PyTorch 2.16.0+cpu.
- No humidity branch, pack-balanced loss, domain adaptation, calibration, ensemble, PDS or pseudo-labels.

The training configuration and source TRAIN IDs/labels are identical to the corresponding EXP-025 run for the same Pack, test date, source sensor and seed. Only the destination feature side changes (A→A vs A→B; B→B vs B→A).

## 5. Leakage controls

- Normalizer fitted only on the current fold's same-side Source TRAIN features.
- Class weights, if any, derived only from Source TRAIN labels; no outer TEST statistics enter fitting.
- Fold reader accesses class labels only on TRAIN rows; TEST is read as IDs only.
- Cache tensor loader uses features and feature masks; it does not use class-label metadata from cache records.
- Prediction CSVs contain identifiers, direction, seed and predicted class index only.
- All 72 predictions must be written, integrity-checked and SHA-256 locked before Source TEST labels are read for scoring.
- No Target raw files, labels, predictions or statistics are accessed.

## 6. Run matrix and metrics

- 12 outer folds × 2 same-sensor sides × 3 seeds = **72 independent fits**.
- Primary metric: seven-class Balanced Accuracy per Pack/fold/side/seed.
- Secondary metrics: macro-F1, macro-precision, macro-recall, per-class support/recall/precision/F1 and confusion matrix.
- A run is included in the primary seven-class summary only if all seven true classes occur in that TEST partition. Missing-class runs remain in the artifact set and are marked unscorable.
- Report equal-weight Pack×side context means. They are descriptive Source metrics, not competition aggregates.

## 7. Predeclared paired analysis with EXP-025

For every exact (Pack, test_date, seed) key:
- Compare EXP-026 A_to_A against EXP-025 A_to_B. Training source side, Source TRAIN IDs/labels, model, seed, fixed epochs and fold are identical; only held-out destination file side changes from A to B.
- Compare EXP-026 B_to_B against EXP-025 B_to_A similarly.
- Report paired BACC delta (cross-side minus same-side), its mean/median/stdev, and the per-Pack/direction differences.
- Also report the paired sample-count difference caused by PT-005 feature eligibility. Never silently compare runs with different test ID sets; explicitly retain row counts and test-ID digests for every run.
- This paired difference is a source-derived sensor-side penalty estimate under the chosen model/preprocessing; it is not a causal estimate of physical sensor identity or a Target score.

## 8. Interpretation limits

- Higher same-sensor than cross-sensor BACC would support an A/B file-side distribution-shift explanation for EXP-025's poor transfer proxy.
- Low same-sensor and cross-sensor performance would instead implicate limited within-side representation, fixed model budget or PT-005 feature semantics.
- These results cannot resolve whether UserLabel phases are official physical thermocycles, identify the physical sensor behind A/B, establish Pack analyte chemical equivalence, or estimate official Target performance.
- Q40 remains unresolved. Q58 prohibits cross-Pack local-analyte pooling. No production PT-005 promotion or Target inference is authorized.
