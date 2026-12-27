# EXP-025 — Pack-local, date-held-out A/B cross-sensor Source validation

**Status:** preregistered before the registered prediction run  
**Registration date:** 2026-12-25  
**Protocol version:** exp025_pack_local_cross_sensor_date_holdout_pt005_v1  
**Purpose:** research diagnostic only; not an official competition Target evaluation.

## 1. Research question

Does a model trained on one file side (A or B) of a Pack generalize to the opposite file side on measurements from an entirely held-out acquisition date, using PT-005 features and no adaptation to the destination side?

This experiment estimates source-derived cross-sensor generalization under temporal holdout. It does not estimate the official competition Target score and cannot establish a 0.80 or 0.90 Target BACC.

## 2. Scope and data

- Use only the 2,868 sample IDs in the existing M13 primary SourceTrainPlan across Pack_1..Pack_4.
- The paired sensor-side cohort contains 5,736 raw CSV records (A/B per Source ID).
- Use only the completed, independently verified PT-005 v2 Source cache with run fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Current cache status: 5,731 feature-ready/classification-eligible files; five selector rejections (Pack_2 A=4; Pack_4 A=1); zero no_feature_support, zero processing exceptions and zero preflight errors.
- Class identities remain Pack-local: Pack::air, Pack::Analyte_1 ... Pack::Analyte_6. No local analyte suffix is pooled across Packs.
- Include all 1,025 Pack_3 SourcePlan IDs. The historical P5 repeat-0 ID cohort has 1,024 IDs per direction and omits one SourcePlan-eligible, strict-sync-paired candidate; no organizer-approved per-ID exclusion is present in the inspected local artifacts. The candidate is not removed from Source-only folds.
- Pack_3 pair/source cohort caveat and exact ID comparison are in reports/pt005_source_pilot_20261225/pack3_pair_cohort_reconciliation.json.

## 3. Outer validation design

Use the existing reports/competition_transfer_7class/fold_assignments.csv without changing any split.

- There are 12 outer folds, grouped by Pack and measurement_date: Pack_1=3, Pack_2=2, Pack_3=4, Pack_4=3.
- For each outer fold, all rows assigned to the held-out date are TEST; all other IDs in the same Pack are TRAIN.
- Each Source ID appears as outer TEST exactly once within its Pack. TRAIN/TEST are disjoint within each fold.
- No row from the held-out date may enter the model's training set, normalizer fit, class-weight calculation, early stopping or model selection.

Two directions are evaluated independently within every Pack/fold:

1. **A_to_B:** fit using A-side PT-005 features and TRAIN labels; predict B-side features for the held-out TEST IDs.
2. **B_to_A:** fit using B-side PT-005 features and TRAIN labels; predict A-side features for the held-out TEST IDs.

A/B are file-side names. Do not infer the physical chip/bench identity from these labels; the physical mapping has not been organizer-confirmed.

## 4. Model and fixed training budget

One independent model is fitted for each outer fold × direction × seed:

- Model: existing PyTorch mask-aware MLP from train_source_model with default model factory, using PT-005 feature tensor and M_feature mask.
- Architecture contract remains the project MLP baseline (mask-aware 7-class MLP); no new architecture is searched.
- Seeds: 42, 43, 44.
- Epochs: fixed 30 for every Pack/fold/direction/seed; no early stopping.
- Batch size: 128.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Dropout: 0.20.
- Device/runtime: P5 clean Python 3.12.1, PyTorch 2.16.0+cpu; CPU execution.
- No hyperparameter search, ensembling, calibration, pseudo-labeling, PDS, humidity gating, domain adaptation or target-batch normalization is introduced.

The 30-epoch budget is fixed across all Packs because most Pack outer folds have too few acquisition-date groups to support the registered three-fold inner epoch-selection procedure. This matches the established fixed-epoch fallback and avoids giving the Pack with more dates a different model-selection advantage. The outer TEST data never selects the number of epochs.

## 5. Leakage controls

- The source normalizer is fitted only on the current fold's feature-ready Source TRAIN tensor batch.
- Class weights, if used by the existing trainer, are derived only from that fold's Source TRAIN labels.
- Destination-side TEST features are used only for one-pass prediction after fitting. No target-batch statistics or adaptation are fitted.
- The fold reader accesses class_label only in TRAIN rows. It returns TEST sample IDs without reading their class-label field.
- Cache tensor loading removes the label-bearing cache metadata field and consumes only features and feature_mask. It does not use cache record class labels.
- Prediction CSVs contain identifiers, direction, seed and predicted class index only; no true TEST labels.
- All 72 predictions runs must be complete before a prediction lock is written. Every prediction file is SHA-256 hashed and then verified before scoring.
- Only after the prediction lock is complete and verified may the scoring phase read Source run_type values for the TEST IDs and compute metrics.
- In ordinary date-based cross-validation, an ID held out in one fold is a TRAIN ID in other folds. Its label may therefore be used in those other folds' TRAIN partitions, but never in the fold in which it is TEST. This is standard fold-local use, not leakage into that ID's held-out prediction.
- Do not use any Target labels or Target raw measurements.

## 6. Missing and rejected features

Use the PT-005 cache eligibility status without changing thresholds.

- A file is used only when it is feature_ready and classification_eligible.
- The five existing selector rejections are not silently restored or imputed.
- Training and TEST denominators are reported separately for every fold/direction.
- The preflight confirmed that all seven Pack-local classes remain represented in every Source TRAIN set after feature-readiness filtering, in both source directions.
- For scoring, a run is fully scorable only when all seven true classes occur in its outer TEST subset. If any class has zero support, preserve the run and its diagnostic confusion matrix, mark it unscorable for the primary seven-class summary, and do not silently average over fewer classes.

## 7. Planned run matrix and metrics

- 12 outer folds × 2 directions × 3 seeds = **72 independent fits**.
- Primary metric: seven-class Balanced Accuracy, reported for every Pack/fold/direction/seed.
- Secondary metrics: macro-F1, macro-precision, macro-recall, per-class support/recall/precision/F1 and 7×7 confusion matrix.
- Report all seeds and folds; do not select the best seed or direction.
- Report per-Pack × direction means (eight contexts) as descriptive summaries. The equal-weight mean of these eight context means is a research-only summary; it is not an organizer-approved competition aggregate.
- Include counts of TRAIN IDs used/excluded and TEST IDs predicted/excluded for each run.

## 8. Interpretation and decision limits

This experiment asks whether PT-005 plus the fixed MLP can learn a representation from one source file side that transfers to the opposite side on unseen acquisition dates within the same Pack. It can help separate within-Pack chemistry learnability from date and A/B file-side shift.

It cannot by itself prove:
- official Target transfer performance;
- equivalence between Pack-local Analyte_i labels across Packs;
- physical sensor identity for A/B file sides;
- official Q40 compliance or numeric preprocessing parity;
- that a given result will reproduce on the competition Target cohort.

No result from EXP-025 authorizes production promotion, Target inference, changing M0/P8 defaults, or cross-Pack pooled training. Q40 physical phase mapping and official numeric limits remain unresolved. Q58 prevents cross-Pack analyte pooling.

## 9. Engineering smoke run (excluded from registered analysis)

Before this written registration, one engineering-only fit was run on Pack_1, held-out date 2026-10-06, A_to_B, seed 42. The purpose was to verify cache loading, tensor validation, normalizer/trainer integration, prediction serialization and process logging. It produced 169 predictions after 30 epochs. No true TEST labels were read, no metric was calculated and no model selection was performed. These smoke artifacts are excluded from the registered analysis. The registered run uses a separate output directory and a fingerprint that includes this preregistration file's SHA-256.
