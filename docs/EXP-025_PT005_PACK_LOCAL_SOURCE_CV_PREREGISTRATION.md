# EXP-025 — PT-005 pack-local paired source cross-sensor CV

**Preregistration frozen:** 2026-12-25  
**Status:** protocol fixed before EXP-025 model fitting; preflight must pass before any training.  
**Preprocessing:** PT-005 paired V-cycle v2, fingerprint 87451a925e42f75970a051b335374fa020c36ae4ae60ddc45356eb99765c0d8d.  
**Full cache run:** 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.  
**Integrity:** reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json (success=true, exact parity with the prior 5,736-row Source audit).  
**Training:** none has been performed under this preregistration at the time of writing.

## 1. Research question and scope

Does PT-005 Source-only training produce a useful representation for transfer between the two sensor sides within the same Pack, under acquisition-date holdout?

This experiment estimates **Source-domain cross-sensor generalization only**. It does not estimate official Target BACC, cannot establish Q40 physical-cycle compliance, and cannot establish the 0.90 Target KPI.

Every Pack is analysed independently. Pack_1::Analyte_1 and Pack_2::Analyte_1 are different class identities for this experiment. No cross-Pack chemical equivalence is assumed, no Pack ID is passed to the model as a feature, and no data, labels, normalization statistics, or model weights are pooled across Packs.

No Target raw file, Target label, Target feature, Target prediction, target-derived statistic, or target checkpoint may be accessed.

## 2. Source cohort and fixed exclusions

The starting cohort is the M13 primary SourceTrainPlan (primary_cv_eligible=true) from reports/competition_transfer_7class/measurement_manifest.csv, selected independently for each Pack with the dates in configs/competition_transfer_protocol.json excluded.

The paired roster is the local 1:1 A/B file-pair manifest reports/strict_sync/row_alignment_1to1.csv. The Source cohort must be a subset of this roster. Both sensor files are evaluated by sample_id; the pair manifest contributes pairing identity only, not class labels.

**Predeclared disputed Pack_3 ID exclusion:** Pack_3__Analyte_4__20261019_184001 is excluded from all EXP-025 training and evaluation partitions. The reason is the unresolved 1,025-vs-1,024 Pack_3 official paired-core discrepancy. Although the local Source manifest and local 1:1 roster contain this ID, official membership has not been confirmed. Excluding this one ID makes the EXP-025 Pack_3 cohort 1,024 and prevents this unresolved record from influencing either fitting or scoring. This is a research safeguard, not a claim that the record is invalid.

No additional sample exclusions may be introduced after viewing model results. Feature-readiness exclusions are determined by the frozen PT-005 cache statuses only.

## 3. Outer validation design

Use leave-one-acquisition-date-out outer CV separately within each Pack, based on the measurement_date metadata for the selected Source cohort after the fixed exclusions above.

Expected outer groups: 12 total:
- Pack_1: 2026-10-06, 2026-10-07, 2026-10-08.
- Pack_2: 2026-10-12, 2026-10-13.
- Pack_3: 2026-10-16, 2026-10-17, 2026-10-18, 2026-10-19.
- Pack_4: 2026-10-19, 2026-10-20, 2026-10-21.

For a held-out date:
- outer TRAIN consists only of other dates in the same Pack;
- outer TEST consists only of the held-out date in the same Pack;
- no sample_id may occur in both partitions;
- the outer TEST scoring cohort is the intersection of PT-005-ready A and B IDs on that date and the strict-sync 1:1 roster. The exact same paired IDs are used for A->A, A->B, B->B and B->A comparisons;
- training uses all PT-005-ready rows for the selected training sensor on the other dates. Sensor readiness is independent: a valid B row is not discarded merely because the corresponding A row was rejected, and vice versa;
- every outer TRAIN partition and every paired outer TEST partition must contain all seven classes. If any fold fails this requirement, the experiment is blocked; do not silently merge dates, relax the test or alter the cohort.

The folds are formed directly from Source acquisition dates, not by pooling historical Pack/date folds from M13. The existing fold files may be used for diagnostics only. The Pack/date group is the unit of holdout; individual files or rows are never randomly split.

## 4. Model, directions and training controls

Architecture: existing mask-aware MLPClassifier, hidden dimensions 128 and 64, GELU, dropout 0.20.

Fixed training configuration for every fit:
- maximum epochs: exactly 30; no early stopping and no validation split;
- batch size: 128;
- AdamW learning rate: 0.001;
- weight decay: 0.0001;
- existing class-weighted cross entropy, with weights computed from outer TRAIN only;
- seeds: 42, 43, 44;
- CPU execution and existing PyTorch-only runtime.

The fixed 30-epoch rule is selected uniformly for EXP-025 because the Packs have different numbers of acquisition dates (Pack_2 has only two outer groups). It is the already-declared M13 fixed-epoch fallback, applied uniformly as a new independent Source-CV protocol. It is not claimed to reproduce M13 nested CV. No hyperparameter search, architecture selection, epoch selection, early stopping, or result-dependent exclusion is permitted inside outer folds.

For each Pack/date/seed, fit two independent models:
1. train on sensor A only; evaluate the same frozen paired TEST IDs on sensor A (same-sensor control) and sensor B (cross-sensor A->B);
2. train on sensor B only; evaluate the same frozen paired TEST IDs on sensor B (same-sensor control) and sensor A (cross-sensor B->A).

Total planned fits: 12 outer folds × 2 training sensors × 3 seeds = **72 fits**. Each fitted model produces two test-side prediction sets. No A/B sensor feature mixing is allowed during fitting.

The normalizer is fitted inside train_source_model on that fit's outer TRAIN features and mask only. Outer TEST is only passed to prediction after the fit is complete. Test features never contribute to normalization, class weights, training, or epoch selection.

## 5. Primary and secondary metrics

Primary:
- cross-sensor Source OOF Balanced Accuracy for A->B and B->A separately;
- report by Pack and seed, plus the equal-weight mean across Packs/directions/seeds. Do not weight the overall mean by Pack sample count.

Controls:
- same-sensor Source OOF BACC A->A and B->B using exactly the same paired IDs;
- per-class recall, accuracy, macro precision, macro F1 if implemented consistently, and 7×7 confusion matrices;
- per-date/fold BACC, support, and prediction coverage;
- direction asymmetry and Pack heterogeneity.

Predictions must be strictly out-of-fold: each scored sample_id is held out by its acquisition date. Aggregate metrics are computed from concatenated OOF predictions for each Pack × direction × seed × evaluation mode. The report must include the complete fold/seed/direction matrix and class support. Missing or incomplete matrix cells are a hard failure.

No single Source CV number is to be described as Target BACC. No result from this experiment may update M0, P8, production, M18/M22 history, or any official submission setting.

## 6. Preflight gates before model fitting

scripts/preflight_exp025_pt005_source_cv.py must verify and report:
1. the full PT-005 cache is complete and its integrity audit is successful for the exact cache fingerprint;
2. Source tasks match the selected M13 primary SourceTrainPlan and carry pack-scoped labels;
3. the local strict-sync 1:1 roster has unique (pack, sample_id) rows and covers the selected Source cohort after the predeclared disputed-ID exclusion;
4. expected Pack/date groups are exactly 3/2/4/3;
5. all 12 outer folds have non-empty train/test and all seven classes in both train sensors and paired test sensors;
6. train/test ID disjointness and exact A/B paired TEST identity;
7. the 12 fold definitions and per-sensor eligibility/exclusion counts are written before training;
8. there is no Target access and no training during preflight.

A failed gate blocks EXP-025. The report and this preregistration must be hashed before training begins.

## 7. Interpretation and stop criteria

EXP-025 is a feasibility/diagnostic milestone, not a promise of BACC 0.90. A high Source same-sensor score with materially lower cross-sensor scores indicates residual domain shift. Good Source cross-sensor OOF performance is necessary evidence for a transfer hypothesis but does not demonstrate Target generalization.

The five PT-005 sensor-file rejections (four Pack_2 A files and one Pack_4 A file) remain excluded as dictated by PT-005. Do not lower selector thresholds to inflate coverage in this experiment.

If the preflight or subsequent audit reveals leakage, incomplete folds, missing classes, non-deterministic predictions, invalid tensor/mask contracts, or any read of Target data, stop and mark the experiment invalid. Do not repair an invalid result by selecting parameters on its outer TEST metrics.

## 8. Provenance

- PT-005 config: configs/pt005_paired_vcycle_pipeline.json.
- PT-005 cache run manifest and ledger: local AppData cache folder identified by the run fingerprint above.
- Source manifest: reports/competition_transfer_7class/measurement_manifest.csv.
- Pair roster: reports/strict_sync/row_alignment_1to1.csv.
- Cache integrity report: reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json.
- Cache reader batch audit: reports/pt005_source_pilot_20261225/pt005_source_cache_batch_audit.json.
- Full protocol and outcomes will be recorded in docs/RESEARCH_WORKLOG.md before the run is considered complete.

