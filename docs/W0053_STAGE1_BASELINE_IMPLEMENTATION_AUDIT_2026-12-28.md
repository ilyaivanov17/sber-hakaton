# W0053 — Stage 1 baseline implementation audit (2026-12-28)

**Status:** READ-ONLY CODE REVIEW COMPLETE; no new fit or test execution  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`  
**Parent:** W0052 / draft PR #10  
**Scope:** inspect committed PyTorch model, trainer, contracts, normalizer, checkpoint and existing synthetic tests.

## 1. Baseline code found

### MLP

File: `src/torch_native/model.py`

- Legacy MLP: 3,600 flattened values → 128 → 64 → 7.
- Mask-aware MLP: 7,000 inputs (3,600 feature values + 3,400 per-channel mask values) → 128 → 64 → 7.
- GELU activations; dropout default 0.20.
- Seven logits; no paired-sensor input, no normalization inside the model.
- The model's default constructor is legacy/non-mask-aware. The source trainer switches to mask-aware MLP when a feature mask is supplied.

### 1D-CNN

File: `src/torch_native/model.py`

- Input contract: `X[N,36,100]` plus `M_feature[N,2,17,100]`.
- Masked signal cells are zeroed; the two 17×100 masks are appended as channels: 70 channels total.
- Conv1d 70→32 (kernel 5) → Conv1d 32→16 (kernel 5), GELU/dropout, global average + max pooling, Linear 32→7.
- Requires a feature mask and returns seven logits.

### Shared training

File: `src/torch_native/training.py`

- `TrainingConfig` defaults: 30 epochs, batch size 32, AdamW learning rate 1e-3, weight decay 1e-4, dropout 0.20, patience 6, seed 42.
- `train_source_model` validates Pack-scoped seven-class labels and requires all seven classes in Source TRAIN.
- Normalizer and class weights are fit from Source TRAIN only.
- Inner validation is optional and used only for early stopping via seven-class Balanced Accuracy; no validation means fixed `max_epochs`.
- Seed controls model initialization, dropout and a dedicated CPU batch-order generator.
- With a feature mask, the same mask is passed to the model for training and validation.
- Model factory is restricted to the committed MLP/CNN model classes.

### Contracts, data and checkpoint

- `contracts.py`: canonical seven-class order and strict feature/mask tensor validation.
- `dataset.py`: Target TEST batch deliberately omits labels.
- `normalization.py`: feature statistics are fit on the supplied TRAIN tensor; invalid signal cells are excluded when a mask is supplied.
- `checkpoint.py`: schema-versioned model/normalizer/config/history metadata; supported architecture IDs include legacy MLP, mask-aware MLP and CNN.

## 2. Fair-comparison requirements

The matched MLP-vs-CNN comparison must:

1. Supply the same `X`, `M_feature`, labels, sample IDs and fold assignments to both models.
2. Always pass `feature_mask` to the MLP trainer so it uses the 7,000-input mask-aware architecture; comparing legacy 3,600-input MLP against the 70-channel masked CNN would change both model family and missingness representation.
3. Reuse exactly the same Source TRAIN / inner VALIDATION / outer TEST IDs for both models.
4. Fit normalization and class weights independently inside each Source TRAIN fold; never fit them on validation or TEST.
5. Keep optimizer, seeds, early-stopping rule and validation metric fixed. Record actual wall-clock and peak memory because equal epochs do not imply equal compute between MLP and CNN.
6. Report A→B and B→A separately, each Pack separately, and per-class metrics. Same-sensor runs are diagnostic controls only.
7. Save predictions/checkpoints and manifests locally; publish only aggregate reports and hashes, never sample-level data or predictions.

## 3. Existing tests observed (not rerun in W0053)

- `tests/torch_native/test_model.py` covers finite seven-class MLP/CNN forward passes, shape/mask rejection, deterministic initialization, synthetic training gradients and prediction mode restoration.
- `tests/torch_native/test_training.py` covers fixed-epoch training, CNN factory training, TRAIN-only normalizer fitting, validation early stopping, seven-class requirements, repeatability and invalid configs.
- Existing historical full regression recorded in project history: 431 collected, 421 executed, 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA-only SKIP. This is a prior checkpoint, not a test result from W0053.

No test command was run and no test result is claimed for this audit.

## 4. Findings and decision

**Finding A — baseline models already exist.** Do not create another MLP, CNN or trainer for Stage 1.

**Finding B — mask parity is essential.** The MLP's default constructor is not mask-aware, while CNN always requires the feature mask. The matched comparison must use the mask-aware MLP path.

**Finding C — shared split/normalizer boundary is supported.** The trainer already has a Source-TRAIN-only normalization path and accepts the same validation tensors for both architectures.

**Finding D — compute fairness is not yet established.** Record measured fit time, inference time and peak memory for both variants; do not assume equal epochs are equal compute.

**Stage 1 decision:** implementation inventory PASS; fair matched comparison protocol defined; new comparative model fit NOT RUN. Existing historical results must not be relabelled as a new W0053 experiment.

## 5. W0036 boundary

This review read committed source and tests only. No raw CSV, cache tensors, Source/Target data, labels, sample-level features or predictions were opened. No preprocessing, cache build, training, inference, calibration, transform fitting, Source OOF, Target evaluation or BACC computation was performed. No code or test files changed.

The W0036 hold remains in force. W0053 does not authorize a new real-data comparison. The next permissible implementation work is isolated synthetic-only validation or design review; real-data Stage 1 fitting remains gated.

## 6. Next action

Audit the existing phase-feature/Phase-Residual implementation against W0043/W0045 contracts and the current local W0047/W0048 worktree before duplicating or integrating any module. Keep the existing baseline and production M0/PT-004/P8 unchanged.
