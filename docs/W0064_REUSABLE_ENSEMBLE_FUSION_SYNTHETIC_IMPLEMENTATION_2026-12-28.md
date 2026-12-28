# W0064 — reusable frozen-weight ensemble fusion API (synthetic-only)

**Date:** 2026-12-28  
**Stage:** 5 — ensemble  
**Status:** IMPLEMENTED; 7/7 SYNTHETIC UNIT TESTS PASS  
**Scope:** generic inference-time fusion only; no weight fitting, model training or real-data scoring.

## Objective

Turn the safe reusable parts of the historical M12 diagnostic into a small library API. Keep model-weight selection outside inference: this implementation accepts already-frozen weights and cannot optimize them against evaluation labels.

## Implementation

Added \`src/torch_native/ensemble.py\`:

- \`validate_probability_matrix\`: finite, non-negative, normalized probability contract with configurable class/row counts.
- \`align_probability_roster\`: align each member's probability rows to a canonical sample-ID roster; reject duplicate IDs and any missing/extra ID rather than silently shrinking the cohort.
- \`weighted_soft_vote\`: weighted probability fusion; selected model names must exactly match weight keys; weights must be finite, non-negative and sum to one; returns fused probabilities and argmax predictions.
- \`deterministic_hard_vote\`: majority voting with caller-declared tie priority and class-index validation.

No training, calibration, gating, weight fitting, target-label input or automatic model selection is implemented. The caller must calibrate member probabilities and freeze weights using a preregistered Source inner-validation/OOF procedure. The API validates the frozen configuration; it does not prove its provenance.

## Synthetic validation

Added \`tests/torch_native/test_ensemble.py\`, seven tests:
1. exact sample-ID alignment across differently ordered member rosters;
2. fail-closed duplicate/missing/extra ID handling;
3. weighted soft-vote arithmetic and normalized output;
4. invalid/missing/negative/non-finite/non-unit-sum weight rejection;
5. probability shape/normalization validation;
6. deterministic hard-vote tie priority;
7. invalid class index and incomplete tie-priority rejection.

Executed the isolated module and tests on CPU: **7/7 PASS**. No project dataset, model checkpoint, cache, labels, predictions or Target material was accessed.

## Relationship to M12

M12 remains a historical seed-42 strict-zero-shot diagnostic, not a production ensemble. Its reported best soft-vote gain (+0.0255 mean BACC over M0) missed the predeclared +0.03 criterion and reduced A5 recall; its M7 one-hot pseudo-probabilities are not calibrated and must not be used as if they were real probabilities. The M12 oracle is label-aware and non-deployable.

The new API is model-agnostic and does not inherit M12's equal-weight assumption. It enables a later, separately preregistered comparison when comparable Source OOF probabilities exist for all candidate members.

## Decision and boundary

Stage 5 reusable fusion primitives are implemented and synthetically tested. A winning ensemble is **not selected**. No member weights are fitted, no real-data metrics are computed, and no Phase-Residual ensemble is built. W0036 remains unchanged.


## W0066 validation follow-up

The initial repository regression exposed two contract violations in the first implementation: a NumPy runtime import conflicted with the PyTorch-only dependency policy, and \`torch.bincount\` was forbidden by the project's tensor-operation guard. Replaced the runtime implementation with PyTorch-only tensor operations and converted the unit tests from NumPy arrays to tensors. The hard-vote class counts now use explicit tensor equality/reduction.

Validation on the corrected branch:
- dedicated ensemble tests: 7/7 PASS;
- complete test suite excluding one stale EXP-025 test module with an unresolved import: 538 passed, 10 skipped, 16 warnings, 45 subtests passed;
- dependency-policy test passes in that suite.

The single excluded module, \`tests/torch_native/test_exp025_pack_local_cross_sensor.py\`, imports \`scripts.run_exp025_pack_local_cross_sensor\`, which is absent from the repository tree. The current implementation is named \`scripts/run_exp025_pt005_pack_local_source_cv.py\` and does not expose the imported helper API. This is a pre-existing stale test/module reference, not a failure in the ensemble changes; it remains a repository cleanup item.
