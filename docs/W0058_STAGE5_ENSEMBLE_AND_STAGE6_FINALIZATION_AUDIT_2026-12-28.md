# W0058 — Stage 5 ensemble and Stage 6 offline finalization inventory

**Date:** 2026-12-28  
**Status:** STATIC CODE/DOCUMENT INVENTORY — no models fitted, no tests run, no real data accessed.  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`

## 1. Stage 5 — ensemble inventory

### Existing M12 implementation

The ensemble workflow is implemented in `scripts/run_m12_ensemble.py` (with tests in `tests/torch_native/test_m12_ensemble.py`), not as a reusable `src/torch_native/m12_ensemble.py` module.

The script is a historical, strict-zero-shot diagnostic combining:
- M0 mask-aware MLP;
- M7 compact representation;
- M10 physics-aware R1/R2 shrinkage LDA.

It computes common evaluation IDs by sample ID, supports hard and soft voting, validates probability matrices, rejects duplicate sample-index keys, constructs complete date-grouped OOF scores for LDA, and includes nested date-held-out temperature calibration.

Important limitations documented in the script:
- no backbone retraining;
- equal soft-vote weights because comparable source OOF probabilities were unavailable for M0/M7;
- M7 enters soft voting as one-hot pseudo-probabilities, which are uncalibrated;
- M10 uses source-OOF temperature-scaled LDA probabilities;
- hard/soft vote comparisons are diagnostic, not a learned, production-frozen gating model.

The `hard_prediction_selector_oracle` is explicitly an oracle/upper-bound diagnostic that has access to truth when constructing its selection result. It must never be used as an inference-time selector or represented as a deployable ensemble.

### Stage 5 decision

M12 is useful historical evidence and reusable voting/validation logic, but it is not a ready-made Phase-Residual ensemble. A future Phase-Residual ensemble should:
1. include only individually validated models;
2. align predictions by exact sample ID and Pack-local class order;
3. require probability calibration on Source inner validation/OOF only;
4. freeze weights before any outer evaluation;
5. compare against every member on identical IDs;
6. reject gains that cause severe Pack × direction × class regressions;
7. never use target evaluation labels, oracle selectors or post-hoc per-Pack weights.

No ensemble training or scoring is authorized now.

## 2. Stage 6 — offline inference and artifact inventory

### Existing baseline path

The inspected baseline files include:
- `src/torch_native/checkpoint.py`: versioned inference checkpoint, model/normalizer/task identity checks, safe `weights_only=True` loading, atomic save and overwrite refusal by default.
- `src/torch_native/checkpoint_inference.py`: label-free checkpoint inference; applies frozen normalization and model; requires masks for mask-aware checkpoints; validates sample IDs; switches to eval/inference mode and restores the caller's previous model mode.
- `src/torch_native/inference.py`: source-only fit followed by target-TEST-only inference; target batch is loaded only after source fit.

These establish useful offline packaging patterns for the baseline 36×100 contract.

### Phase-Residual path

W0047 also provides a separate checkpoint and single-file inference API. However, W0055 identified that Phase-Residual inference accepts plain tensors without a Q40 eligibility proof, while its raw builder always emits `Q40_UNVERIFIED` and `target_feature_eligible=False`. This path must not be used for competition inference until a typed, provenance-bound eligibility contract is integrated and independently validated.

### Final deliverable contract

The eventual release should contain:
- one offline PyTorch inference API for one measurement and optional Pack batch;
- a versioned preprocessing/feature/model contract with Pack-local seven-class ontology;
- explicit channel/ADC/missingness masks and no-BME fallback;
- source-trained normalizer and model checkpoint with task identity;
- SHA-256 manifest for source/config/artifact versions;
- reproducible local training command, fixed seeds and dependency versions;
- runtime, memory and artifact-size measurements;
- model card/limitations and a compact 1–3 slide PDF report.

No raw CSV, cache tensors, private sample-level predictions or Target labels are to be published.

## 3. Combined stage status

| Stage | Static inventory status | Main blocker |
|---|---|---|
| 1 — baseline | Existing MLP/CNN/trainer audited in W0053 | No new matched comparison authorized |
| 2 — physical features | Phase-Residual contract and local implementation audited in W0054/W0055 | Q40 integration/provenance gap; derivatives/hysteresis/inter-channel/BME schemas absent |
| 3 — domain adaptation | Legacy CORAL/DANN/M2/PDS inventoried in W0056 | No MMD or paired-contrastive implementation found in inspected files; no Phase-Residual adapters |
| 4 — few-shot | Legacy M6 methods inventoried in W0057 | Prototype requires all 7 target calibration classes; no ID-bound calibration manifest; no Phase-Residual adapter |
| 5 — ensemble | M12 diagnostic workflow inventoried here | No calibrated, frozen Phase-Residual ensemble |
| 6 — finalization | Baseline checkpoint/inference and isolated Phase-Residual artifacts inventoried here | Q40 eligibility gate and winning authorized model/protocol not resolved |

## 4. W0036 boundary

This document is documentation-only. No tests were run. No model was fitted. No real Source/Target data, labels, caches or predictions were accessed. No checkpoint was created. W0036 remains active; no new OOF, adaptation, calibration, ensemble or Target inference is authorized.

## 5. Conclusion and next step

**Stages 5–6: BASELINE TOOLING EXISTS; PHASE-RESIDUAL DEPLOYMENT IS BLOCKED BY THE Q40 ELIGIBILITY/PROVENANCE GAP.**

The next action is to consolidate W0053–W0058 into a single engineering decision register, then preserve the work as a draft PR. Do not start implementation or real-data experiments until the specific W0036 gates authorize them.


## W0064 implementation amendment — reusable fusion API (28.12.2026)

Stage 5 is no longer documentation-only at the reusable tooling level. Added \`src/torch_native/ensemble.py\` and \`tests/torch_native/test_ensemble.py\`.

The module provides:
- strict probability validation;
- exact sample-ID roster alignment with duplicate/missing/extra ID rejection;
- weighted soft voting with externally frozen weights (exact model/weight key match; finite non-negative weights summing to one);
- deterministic hard voting with explicit tie priority.

Seven isolated CPU synthetic tests passed (7/7). This is an inference-time fusion primitive, not a learned ensemble: it does not fit weights, calibrate members, inspect labels, choose models or train a backbone. Its callers must supply comparable calibrated probabilities and weights frozen by a preregistered Source inner-validation/OOF procedure.

M12 remains a historical diagnostic, not a selected winner: the best reported soft ensemble M0+M10 gained +0.0255 mean BACC versus M0, below the +0.03 criterion, and reduced A5 recall; M7 soft probabilities were one-hot placeholders and are not calibrated. The oracle selector is label-aware and non-deployable.

**Updated Stage 5 status:** reusable label-free fusion API = implemented and synthetic-tested; winning composition, comparable Source OOF probabilities, frozen weights and Phase-Residual integration = outstanding. No real-data scoring or weight fitting was performed. W0036 unchanged.


## W0065 implementation amendment — Stage 6 offline release API (28.12.2026)

Stage 6 now has an implementation increment beyond the earlier static inventory. Added \`src/torch_native/deployment.py\` and \`tests/torch_native/test_deployment.py\`.

The new API creates and verifies a hash-bound release manifest, records task identity and Python/PyTorch/platform fingerprint, checks artifact sizes and SHA-256 digests before loading, then delegates to the existing safe versioned checkpoint loader and label-free predictor. It also exposes repeatable batch-latency measurement and reports CUDA peak allocated memory only when applicable.

Seven synthetic test cases were authored; they were **not executed** in this session. No test pass claim is made. The implementation is baseline \`[N,36,100]\` only and does not close Q40 or W0036. Stage 6 remains incomplete pending execution of regression tests, clean offline reproduction, dependency pinning, and an authorized final model/protocol.


## W0066 — Stage 4–6 repository validation

- Stage 4 sparse few-shot: 5/5 tests pass after correcting a misplaced device check in \`validate_sparse_fewshot_split\`; the validator now compares only the Source and calibration label tensors it actually receives.
- Stage 5 ensemble: 7/7 tests pass. Runtime module is now PyTorch-only and complies with the dependency-policy guard.
- Stage 6 deployment: 7/7 tests pass; compileall passes; synthetic CLI manifest creation and verification pass.
- Full regression: 538 passed, 10 skipped, 16 warnings, 45 subtests passed when excluding the stale EXP-025 test module whose import target is absent from the current repository tree.
- The unfiltered suite currently stops during collection on that orphan import. No real-data training, inference, calibration, Source OOF or Target access was performed. W0036 remains unchanged.


## W0068 amendment — shared inference composition

Stage 5 fusion is now connected to the Stage 6 inference result contract. Source-checkpoint and already-fitted sparse few-shot heads emit a common probability-bearing \`ProbabilityPrediction\`; \`fuse_probability_predictions\` aligns rows by exact sample IDs and rejects Pack, class-order, preprocessing or physical inference-sensor mismatches before frozen-weight soft voting. The existing M12 historical diagnostic remains unchanged and is not promoted to a winner. No weight selection or real-data scoring was performed.


### Probability calibration status clarification

The common inference contract labels model softmax outputs as \`softmax_uncalibrated\`. Softmax normalization is not evidence of statistical calibration. Ensemble composition now rejects members whose calibration-status metadata differs and propagates the status; it does not convert uncalibrated scores into calibrated probabilities. Weighted fusion remains a research/inference primitive only until a separate, leakage-safe calibration protocol and artifact provenance are supplied. Do not interpret these scores as calibrated probabilities or as a selected ensemble.
