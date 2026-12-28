# W0056 — Stage 3 domain-adaptation implementation inventory and design gate

**Date:** 2026-12-28  
**Status:** STATIC CODE INVENTORY + DESIGN — no training, tests, target access or experiment.  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`  
**Scope:** inspect the committed Stage 3-adjacent modules on the PR #9 base and define what can be reused versus what must be developed for the Phase-Residual input contract.

## 1. Decision

Stage 3 is **partially implemented for the legacy 36×100 feature contract**, but it is not implemented for the new Phase-Residual representation.

Existing code provides:
- Deep CORAL embedding alignment;
- DANN / gradient-reversal domain adversarial training;
- label-free calibration split selection and disjointness checks;
- M2-style target alignment using calibration-only statistics;
- paired transfer infrastructure and PDS mappings;
- a supervised hard-pair class-centroid loss.

Not found in the inspected modules:
- an MMD loss or MMD training adapter;
- a paired sensor-contrastive objective using synchronized A/B measurement identities;
- Phase-Residual-specific CORAL, MMD, DANN or paired-contrastive adapters.

Do not label existing paired inference, PDS or M16 class-hard-pair loss as paired contrastive learning. Do not copy the legacy UDA trainer into the new path without adapting its tensor, mask, normalizer and model contracts.

## 2. Existing implementation inventory

### 2.1 M9.2 — CORAL and DANN

File: `src/torch_native/m9_uda.py`

- `UDAConfig` defines calibration size, epochs, batch size, learning rate, weight decay, CORAL/DANN weights, DANN warmup, discriminator width and seed.
- `select_label_free_calibration` chooses rows by SHA-256 of measurement keys (timestamps), not labels or feature values; evaluation is the complement and IDs must be unique.
- `validate_uda_split` rejects empty or overlapping calibration/evaluation sets.
- `coral_loss` computes a Deep CORAL covariance discrepancy on [N,D] embeddings.
- `train_coral` optimizes source classification loss plus CORAL against unlabeled target calibration embeddings.
- `train_dann` uses gradient reversal and a domain discriminator with source labels plus unlabeled target calibration features.
- `m2_align_eval` estimates target statistics from the declared calibration subset and applies those statistics to evaluation features; evaluation features are not used to fit the target statistics.

These are real code paths in the legacy MLP feature space. Their existence does not authorize running them now and does not mean they are wired to PhaseResidualMLP.

### 2.2 Paired transfer infrastructure

File: `src/torch_native/paired_transfer.py`

- Builds Pack-local paired zero-shot plans from a paired feature manifest.
- Requires paired sensor references, validates Pack-local seven-class coverage and explicit A→B/B→A identity.
- Loads Source TRAIN labels only from the source side; target inference batch has no target-label field.
- Fits on Source before loading target tensors; target truth is accessed only by the post-prediction evaluator.

This is paired transfer evaluation/inference infrastructure. It is not a contrastive loss and it does not by itself train a representation to align synchronized pairs.

### 2.3 M11 — PDS

File: `src/torch_native/m11_pds.py`

- Fits local ridge mappings from target-sensor curves to source-sensor curves using paired curve observations.
- Has explicit leave-one-Pack-out helper and deterministic label-free pair-block selection.
- Uses no labels in its fit/transform functions.

PDS is a curve-space calibration/mapping method, not MMD or a learned paired-contrastive objective. Its fallback and mask semantics need separate review before any reuse in a new protocol.

### 2.4 M16 — hard-pair class margin

File: `src/torch_native/m16_hard_pair.py`

- Adds a source-supervised centroid margin term for selected confusing class pairs.
- It uses class labels and within-batch class centroids.
- It does not use synchronized cross-sensor pair identities.

This is a supervised class-separation loss, not paired sensor contrastive learning. It must not be reported as Stage 3 paired alignment.

### 2.5 MMD and paired contrastive status

No MMD kernel/discrepancy implementation was found in the inspected M9.2, adaptation protocol, paired-transfer, M11 or M16 modules. No explicit InfoNCE/SupCon/paired-view contrastive loss keyed by verified synchronized A/B measurement IDs was found in those modules.

This is a bounded static inventory of the inspected files, not a claim that no similar code exists anywhere else in the repository.

## 3. Compatibility gap with Phase-Residual

Legacy M9.2 expects the baseline input contract:
- features `[N,36,100]`;
- masks `[N,2,17,100]`;
- legacy mask-aware MLP and its 7,000-wide flattened input.

Phase-Residual expects:
- features `[N,3,2,17,100]`;
- masks `[N,3,2,17,100]`;
- PhaseResidualMLP and its 20,400-wide flattened value+mask input;
- a separate Phase-Residual normalizer.

Therefore, the legacy MLPFeatureClassifier, baseline normalizer and current M9.2 training adapters cannot be connected to PhaseResidualMLP by passing tensors through unchanged. A future adapter must preserve the phase masks, source-only fit boundary and exact representation fingerprint.

## 4. Stage 3 protocol design

Keep the six-stage roadmap's regimes separate:

- **M0:** strict zero-shot source fit, no target-derived adaptation.
- **M1:** cross-Pack unlabeled synchronized calibration using permitted non-held-out Packs; no labels.
- **M2:** target-batch unsupervised adaptation using only the explicitly declared calibration batch; report calibration budget and disjoint evaluation IDs.
- **M5:** synchronized-pair calibration using verified pair identities under the organizer's permitted regime.

Never pool M0/M1/M2/M5 results into one score. Keep A→B and B→A separate, and report each Pack and class.

Candidate order after authorization:
1. Preserve and benchmark unchanged Phase-Residual M0 first.
2. Port Deep CORAL as the lowest-complexity distribution-alignment baseline.
3. Add MMD as a separately configured kernel-alignment baseline (predeclare kernel/bandwidth and batch estimator).
4. Add DANN only after CORAL/MMD, with a source-only fallback and class-separability diagnostics.
5. Add paired contrastive learning only with a verified synchronized pair manifest; positives are the two sensor views of the same physical measurement, negatives and sampling rules must be predeclared. Exclude the held-out Pack from cross-Pack mapping/calibration.
6. Compare each method against the same M0 baseline on identical eligible IDs, masks, folds and seeds. Keep target calibration IDs disjoint from scored evaluation IDs.

All alignment methods must be ablated against source classification loss alone. Domain confusion is not a success metric if class information or a Pack/direction collapses.

## 5. Stage 3 acceptance criteria

Before a method can be considered:
- typed input contract and feature fingerprint match Phase-Residual;
- no target labels enter any fit or selection path;
- calibration and evaluation IDs are disjoint and logged;
- paired identities are verified from an authoritative manifest, never inferred from row order or filename proximity;
- all transforms and learned parameters fit only on allowed TRAIN/calibration data;
- source-only fallback remains available;
- metrics include BACC, Macro-F1, per-class recall, confusion matrix, coverage, uncertainty, runtime and memory;
- no severe Pack × direction × class regression;
- compute budget and preregistration are frozen before outer evaluation.

## 6. W0036 boundary

This document does not authorize running any existing UDA method. Target calibration features, target batch statistics, PDS fitting on real pairs, training, inference, Source OOF and Target evaluation remain blocked by W0036 until the relevant gates are closed and an explicit run authorization exists.

No tests were run. No raw files, caches, Target labels or Target features were accessed. No model was fitted. No experiment number was assigned.

## 7. Conclusion and next step

**Stage 3 status: LEGACY CORAL/DANN/M2 INVENTORIED; MMD AND PAIRED CONTRASTIVE ABSENT IN INSPECTED MODULES; PHASE-RESIDUAL ADAPTERS NOT IMPLEMENTED.**

Next action: prepare the Phase-Residual domain-adaptation interface specification (inputs, masks, calibration/evaluation partition objects, loss interfaces and provenance) without implementing or running candidate methods until W0036 authorizes them.


## W0061 amendment — generic MMD loss primitive (28.12.2026)

The earlier static-inventory statement that no MMD implementation was found remains correct for the inspected historical modules at the time of W0056. W0061 now adds a separate generic primitive:

- File: \`src/torch_native/domain_losses.py\`
- API: \`multi_kernel_mmd_loss(source_features, target_features, ...)\`
- Estimator: biased multi-kernel Gaussian/RBF MMD² (V-statistic).
- Bandwidth: detached mean off-diagonal squared distance by default; optional fixed positive bandwidth for a preregistered comparison.
- Input: finite floating embeddings \`[N,D]\` only; no labels, sample IDs, Pack IDs, calibration/evaluation manifests or raw sensor tensors.
- Precision: half/bfloat16 promoted to float32; float64 retained.

Synthetic-only tests: \`tests/torch_native/test_domain_losses.py\`, 8 tests covering identity, shifted distributions, permutation invariance, gradients, fixed-bandwidth determinism, low-precision stability and invalid inputs. Executed with PyTorch CPU; 8/8 passed.

**Scope correction:** this is a reusable loss primitive, not a complete MMD training adapter. It is not connected to M9.2, Phase-Residual, a trainer, Source OOF, Target calibration or inference. No real data or model was accessed. The W0036 hold remains unchanged.

Updated Stage 3 status: CORAL/DANN/M2 exist in the legacy path; generic MMD loss and a legacy baseline-MLP train_mmd adapter now exist and are synthetic-tested; Phase-Residual-specific adapters and paired sensor-contrastive objective remain unimplemented.


### W0061 implementation follow-up

The generic MMD loss is now wired to a legacy baseline-MLP training adapter, \`train_mmd\`, in \`src/torch_native/m9_uda.py\`. The adapter uses source cross-entropy plus configured MMD weight, kernel multiplier/count and optional fixed bandwidth. It receives Source labels and unlabeled target calibration features/masks only; it has no target-label or evaluation-feature parameter.

A synthetic one-epoch smoke run completed with finite total, classification and MMD losses and seven-class logits. The M9 protocol test suite now includes an automated synthetic trainer test and a signature-level leakage guard. This integration is legacy-contract-only (\`[N,36,100]\` + masks), not a Phase-Residual adapter. It is not connected to real-data scripts or invoked on project data. W0036 remains unchanged.


## W0062 amendment — pair-ID-aligned InfoNCE primitive (28.12.2026)

Added \`paired_sensor_info_nce_loss\` to \`src/torch_native/domain_losses.py\`:
- symmetric source→target and target→source InfoNCE;
- exact unique non-empty pair-ID set equality across domains;
- target embedding rows reordered to source pair-ID order before positive pairs are formed;
- finite floating embedding and positive temperature validation.

Three synthetic CPU checks passed: pair-ID reordering invariance, mismatch penalty, finite gradients to both domains, and fail-closed invalid-ID/temperature cases (3/3 tests).

**Important boundary:** this helper verifies ID-set consistency only. It does not authenticate an authoritative synchronized-pair manifest. No pair-manifest loader, paired-contrastive trainer, Phase-Residual adapter or real-data run was added. A future caller must provide organizer/project-verified pair identities; filename proximity or row order is insufficient. W0036 remains unchanged.

Updated Stage 3 inventory: generic MMD and paired InfoNCE loss primitives now exist; MMD has a legacy baseline-MLP trainer. Verified-manifest integration, paired-contrastive training and all Phase-Residual adapters remain outstanding.
