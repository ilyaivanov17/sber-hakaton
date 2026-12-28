# W0052 — six-stage model development and training roadmap

**Date:** 2026-12-28  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`  
**Status:** EXECUTION ROADMAP — no new real-data run is authorized by this document  
**Owner direction:** execute the six-stage development sequence; do not make further organizer clarification a prerequisite for engineering design.  
**Repository:** `ilyaivanov17/sber-hakaton`

## 1. Decision

Adopt the owner's six-stage plan as the single development sequence:

1. Baseline — MLP and 1D-CNN.
2. Physical features — heating/cooling, phase aggregates, temperature derivatives, hysteresis and inter-channel relations.
3. Domain adaptation — CORAL, MMD, adversarial domain adaptation and paired contrastive learning.
4. Few-shot — class prototypes, linear calibration and small calibration budgets.
5. Ensemble — combine only individually validated models and compare both transfer directions.
6. Finalization — one offline inference pipeline, reproducible training, artifacts and final report.

The goal is not to maximize model complexity. It is to identify which physical information and transfer mechanism improve cross-sensor generalization, and to retain only changes that survive Pack- and direction-level validation.

This roadmap supersedes the earlier *next-action* suggestion to wait for broad organizer Q40 follow-up. It does **not** silently change official competition rules, grant access to Target labels, or waive the current W0036 research hold.

## 2. Current implementation inventory — reuse before adding code

The PR #9 base already contains the following PyTorch infrastructure:

- `src/torch_native/model.py`: `MLPClassifier` and `MaskedCNN1D`.
- `src/torch_native/training.py`: `TrainingConfig`, `train_source_model`, Source-TRAIN-only normalization/class weights and optional inner-validation early stopping.
- `src/torch_native/contracts.py`: seven-class Pack-scoped label contract, feature/mask shape validation.
- `src/torch_native/dataset.py`: leakage-aware Source TRAIN and Target TEST batches; Target batch deliberately has no labels.
- `src/torch_native/folds.py`, `source_plan.py`, `nested_source_cv.py`: split and source-only validation infrastructure.
- `src/torch_native/normalization.py`: train-only feature normalization.
- Existing tests: `tests/torch_native/test_model.py`, `test_training.py`, `test_nested_source_cv.py`, `test_source_only_workflow.py`, and related contract tests.
- Existing physical-feature and transfer studies include M8/M10–M22. They are evidence and code to audit, not a reason to rerun completed experiments.

Baseline tensor contract currently uses `X[N,36,100]` and optional `M_feature[N,2,17,100]`. The existing MLP's flattened model input is 7,000 values; the CNN is mask-aware. The baseline MLP topology is 7,000 → 128 → 64 → 7, with GELU and dropout 0.20. Preserve the existing seven-class contract and do not silently change the input schema.

**Implementation rule:** inspect the existing implementation and tests before adding a new module. Do not fork a second trainer, normalizer, checkpoint format or inference API when the existing one can be extended through a versioned contract.

## 3. Shared evaluation contract

Every experiment must record:

- Pack and Pack-local class ontology: `air`, `Analyte_1` … `Analyte_6`; never pool identical Analyte suffixes across Packs.
- Transfer direction: A→B and B→A separately.
- Mode: M0 strict zero-shot, M1 cross-Pack unlabeled calibration, M2 target-batch unsupervised adaptation, M3/M4 few-shot, or M5 synchronized-pair calibration. Never mix their metrics.
- Fold/date split, sample IDs, seed, preprocessing/schema version, model config, package versions and hashes.
- BACC, Macro-F1, per-class recall, confusion matrix, coverage and uncertainty across seeds/folds.
- Training and inference wall time, peak memory and model artifact size.

Use chronological/date-grouped splits rather than random row/sample shuffles across the same chronology. All scalers, feature transforms, model weights, feature selection and learned adaptation parameters must be fit only on the permitted TRAIN/calibration partition. Evaluation labels are never used for fit, adaptation, hyperparameter selection, thresholding or regime selection. Calibration IDs and scored evaluation IDs must be disjoint.

The main reference remains M0 strict zero-shot. Adaptation regimes are separate research tracks and must be reported with their calibration budget. Report Pack × direction contexts before any aggregate. Do not call an internal aggregate the official competition score until the official BA1/BA2 aggregation rule is established.

Data contract: preserve masks and missingness; ADC-censored values are missing, not physical measurements; use measured temperature support only and never extrapolate; retain the valid informative V-shaped cooling/heating sweep and exclude gas-replacement, service holds, short transition loops and unstable segments from target-feature eligibility. Ordinary monotonic V-sweep crossings near 300 °C remain eligible. BME688 is optional and the model must work when BME is absent or all-zero.

## 4. Stage specifications and acceptance criteria

### Stage 1 — baseline MLP and 1D-CNN

**Question:** how much transfer performance is available from the current common feature contract without additional physical feature engineering?

**Variants**
- S1-MLP: existing `MLPClassifier`.
- S1-CNN: existing `MaskedCNN1D`, with explicit feature mask.
- Same eligible cohort, class mapping, split plan, seed set, normalizer boundary and training budget for both variants.

**Work**
1. Audit the current trainer, normalizer, class weighting, checkpoint and prediction paths.
2. Confirm MLP/CNN consume equivalent source observations and masks.
3. Reuse existing completed M13/M18/M22 and Source OOF artifacts; do not rerun them merely to populate a new table.
4. Prepare one immutable experiment manifest before any newly authorized real-data run.

**Acceptance**
- Both variants train on synthetic fixtures with finite loss/gradients and deterministic initialization for fixed seeds.
- No leakage from validation/TEST into normalizer or class weights.
- Exact seven-class Pack-scoped output contract.
- Results, if a new run is later authorized, reported for all four Packs and both directions, with per-class diagnostics.

**Current status:** baseline architecture and trainer already exist on the PR #9 base. A new matched comparison has not been run as part of W0052.

### Stage 2 — physical feature engineering

**Question:** which physically interpretable signals add information beyond the current compensated feature tensor?

Candidate feature families:
- Heating and cooling curves retained separately.
- Phase-level summaries for purge, analyte and post-air.
- Response residual: analyte minus purge.
- Recovery residual: post-air minus purge.
- Temperature derivatives (for example dG/dT) computed only on contiguous, valid, measured support.
- Hysteresis descriptors comparing cooling and heating at common measured temperature bins.
- Inter-channel relations, with pairwise masks and no fabricated values for absent channels.
- Optional BME phase summaries/deltas with a complete no-BME fallback.

**Primary phase-residual candidate**
- Reference: `X_ref = X_purge`.
- Response: `X_response = X_analyte - X_purge`.
- Recovery: `X_recovery = X_postair - X_purge`.
- Masks: `M_ref = M_purge`; `M_response = M_purge AND M_analyte`; `M_recovery = M_purge AND M_postair`.
- Keep the three blocks separate; do not average purge and post-air into a single reference.
- Compare against PT-005 recomputed from the same raw observations, IDs and eligibility masks. Never invert the PT-005 cache to reconstruct discarded phase information.

**Acceptance**
- Versioned feature schema and tensor-shape contract.
- Unit tests for mask propagation, missing channels, finite derivatives, contiguous support, no extrapolation and phase-order validation.
- Synthetic fixtures cover ordinary V sweeps, missing support, phase gaps and ambiguous service events.
- Feature computation is deterministic and auditable.
- No claim of Q40 compliance until event-level eligibility is independently validated.

### Stage 3 — domain adaptation

**Question:** can source-trained representations be made less sensor-specific without erasing class information?

Compare as separate controlled variants:
- CORAL covariance alignment.
- MMD distribution alignment.
- Adversarial domain adaptation (gradient-reversal/domain discriminator).
- Paired contrastive learning using only verified synchronized source-side pairs and permitted training labels.

**Rules**
- First benchmark M0 unchanged.
- M1/M2 use only explicitly permitted unlabeled target features and must be labelled as adaptation, not zero-shot.
- Paired losses must use verified pair identities; never infer pairing from filename order.
- Adaptation transforms are fit only on the declared training/calibration pool; held-out evaluation Pack pairs are excluded from cross-Pack calibration.
- Keep a source-only fallback and report class separability alongside domain alignment.

**Acceptance**
- Each method has a separate config, loss trace, artifact and protocol entry.
- Ablation shows the contribution of the alignment term.
- No evaluation labels or evaluation IDs enter adaptation.
- Report both directions and each Pack; reject a method that improves a pooled mean while collapsing a Pack or class.

### Stage 4 — few-shot calibration

**Question:** what is the smallest labeled target calibration budget that provides a useful gain?

Compare:
- Class prototypes in the frozen source embedding space.
- Linear probe / regularized linear calibration on frozen embeddings.
- Small-budget fine-tuning only as a separate higher-risk variant.

**Protocol**
- Predeclare calibration budgets as experimental settings; do not present any unconfirmed count as an organizer rule.
- Calibration IDs must be synchronized/known-label and disjoint from scored evaluation IDs.
- Compare budgets on the same held-out evaluation cohort.
- Keep M0, M3, M4 and M5 results separate; log every calibration ID and class.
- Never select calibration examples using evaluation performance.

**Acceptance**
- Calibration budget, sample-selection rule and IDs are recorded.
- Calibration does not access scored evaluation labels.
- Report performance-versus-label-budget curves and the zero-shot baseline.

### Stage 5 — ensemble

**Question:** does combining independently useful models improve robust transfer?

Candidate combination:
- probability averaging with weights fixed on source inner validation;
- calibrated logit averaging if calibration is source-only and predeclared;
- optional gating only if the gate is trained without target evaluation information.

**Acceptance**
- Include only models that passed their own validation gates.
- Freeze weights before evaluation.
- Compare ensemble against every member on identical IDs and masks.
- Require no severe Pack × direction × class regression; report calibration and uncertainty.

### Stage 6 — finalization

Deliver:
- one offline PyTorch inference API accepting one measurement at a time and optionally a whole Pack batch;
- versioned preprocessing/model contracts and explicit missing-channel/BME fallback;
- reproducible local training command, fixed seeds and dependency versions;
- checkpoint metadata, SHA-256 manifests and model-card-style limitations;
- confusion matrices, per-Pack/per-direction/per-class metrics, uncertainty and runtime;
- concise technical report and 1–3 slide PDF according to competition deliverables.

Final validation must run locally on the supported Windows environment, without network services. No raw CSV, cache tensors, private sample-level predictions or Target labels are committed to GitHub.

## 5. W0036 boundary and work that can proceed now

W0036 remains an explicit project research hold. Until its required gates are closed, do not:
- preprocess/rebuild caches from real data for a new candidate;
- train or infer on real data for a new candidate;
- access Target labels or fit Target transforms/calibration;
- launch new Source OOF or Target experiments;
- claim a new BACC/competition score.

Work that can proceed without violating the hold:
- code and protocol review of already committed baseline components;
- architecture/interface design and implementation against synthetic fixtures only, if kept isolated from real-data paths;
- unit tests on synthetic data;
- experiment manifests, configuration schemas and report templates;
- compute/runtime benchmarking on synthetic tensors only, clearly labelled as synthetic and not a measured real-data budget.

The hold is not a request to wait for more organizer questions. It is a protection against invalid data eligibility, leakage and unsupported KPI claims. Any change to this authorization boundary must be an explicit owner decision and documented separately; this roadmap does not imply such an override.

## 6. Execution order

1. Close Stage 1 with a read-only implementation audit and synthetic contract checks; reuse prior completed evidence.
2. Build and validate the isolated Stage 2 phase-residual/physical-feature path on synthetic fixtures.
3. Prepare independent Stage 3 adapters for CORAL, MMD, adversarial and paired-contrastive objectives; do not run on real data until authorized.
4. Implement Stage 4 prototype and linear-calibration utilities with synthetic disjoint calibration/evaluation fixtures.
5. Implement Stage 5 source-validation-only ensemble selection.
6. Package Stage 6 only after the winning variant and official evaluation protocol are fixed.

At each stage: record exact changed files, commands, test counts, skipped tests, hashes, decision and one next action in `docs/RESEARCH_WORKLOG.md`. A test is not a model experiment; a synthetic benchmark is not real-data evidence.

## 7. Provenance

This document is an owner-directed development roadmap based on the six stages explicitly requested on 2026-12-28, the current PyTorch implementation on PR #9 base, W0043 data contract, W0045 phase-residual strategy review, W0046 organizer transcript supplement and the current W0036 hold. It is not an organizer amendment, official preregistration, completed experiment or claim of improved model quality.


## Update 28.12.2026 — W0068/W0069 Stage 4–6 integration

- **Stage 3:** generic multi-kernel MMD loss and legacy baseline-MLP \`train_mmd\` adapter are implemented and synthetic-tested; paired sensor InfoNCE loss is implemented with explicit pair-ID set alignment. No authoritative pair-manifest loader or real-data paired training.
- **Stage 4:** sparse few-shot head fitting/prediction exists; head can now be saved as a safe, checkpoint-SHA-bound artifact. Artifact metadata retains only calibration-roster digest, sample count, aggregate seven-class counts and M6Config; no raw calibration IDs or labels.
- **Stage 5:** baseline/few-shot probability outputs share \`ProbabilityPrediction\`; weighted soft-vote fusion aligns by sample ID and checks Pack, class order, preprocessing, inference sensor and probability-status consistency. Softmax scores are explicitly \`softmax_uncalibrated\`; no calibration claim, no selected weights and no deployable ensemble winner.
- **Stage 6:** release manifest can include both the base checkpoint and few-shot head artifact; \`OfflinePredictor\` loads and applies the checkpoint-bound head. Existing class-index prediction API remains compatible.
- **Validation:** Python 3.12.16 / PyTorch 2.16.0+cpu; \`compileall\` PASS; full unfiltered suite **553 passed, 10 skipped, 16 warnings, 45 subtests**, no failures or collection errors (CI run 52255295051).
- **Execution boundary:** synthetic tests only. No real-data preprocessing/cache rebuild, real training/inference, Source OOF, Target access, calibration fitting or BACC computation. W0036/W0045 unchanged; Phase-Residual/Q40 integration remains blocked.
