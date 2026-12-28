# W0071 — Few-shot fit provenance and ensemble weight contract

**Date:** 2026-12-28  
**Stages:** 4–6  
**Status:** implementation added; synthetic tests added; cross-platform CI PASS (Ubuntu + Windows)  
**Data scope:** synthetic fixtures only. No project data, Target data, Source OOF or real calibration.

## 1. Few-shot fit provenance

Extended the sparse few-shot release artifact with a required fit_provenance record. The helper build_fewshot_fit_provenance fingerprints:

- exact base checkpoint SHA-256;
- canonical calibration roster SHA-256;
- ordered calibration-label-vector SHA-256 (digest only; labels are not serialized);
- fitted linear-head state SHA-256;
- M6Config SHA-256;
- trainer source SHA-256 supplied by the caller;
- fit method and seed.

save_fewshot_head_artifact recomputes and compares the provenance against the supplied checkpoint, calibration IDs, calibration labels, config and head weights. load_fewshot_head_artifact checks the checkpoint/roster binding and independently recomputes head-state and M6Config hashes.

The artifact still stores no raw sample IDs, labels, embeddings, predictions or optimizer state.

**Trust boundary:** this is a caller-attested fit record. The code can detect accidental or subsequent mismatch between the declared fit inputs and the released artifact, but cannot cryptographically prove that the declared trainer process actually generated the weights. A signed execution attestation or trusted training service would be needed for that stronger claim.

## 2. Ensemble weight manifest

Added to src/torch_native/ensemble.py:

- build_ensemble_weight_manifest
- validate_ensemble_weight_manifest
- save_ensemble_weight_manifest
- load_ensemble_weight_manifest

The frozen manifest binds:
- exact Pack-local task identity and seven-class order;
- exact selected member names and model artifact SHA-256 hashes;
- normalized, non-negative weights summing to one;
- Source validation roster, fold-manifest and OOF-prediction SHA-256 digests;
- explicit selection method, objective, seed and code revision;
- hard assertions that Target data and evaluation labels were not used.

The manifest builder records weights selected by an upstream protocol. Added select_source_oof_weights as a deterministic simplex-grid selector over explicitly supplied Source OOF probabilities, labels, sample IDs and fold IDs. It maximizes mean fold BACC, breaks score ties in favor of fewer active members, then the more balanced weights. It returns an explicit warning that the score is a selection objective, not an unbiased estimate, and requires an outer evaluation. The selector does not read data or run itself. The manifest loader fails closed on identity/hash mismatch, malformed digests, non-normalized weights, changed model roster, or any Target/evaluation leakage declaration. JSON output refuses silent overwrite.

## 3. Selection protocol

No ensemble weights are selected or frozen in this change. A future selection run must use only predeclared Source inner-validation/OOF predictions, preserve fold and roster manifests, compare against individual members, and freeze weights before any Target evaluation. M12 diagnostic numbers and softmax outputs are not sufficient evidence to populate a production manifest.

## 4. Tests added

- Deterministic Source OOF selector chooses a perfect synthetic member, is repeatable and marks its score as biased selection objective.
- Ensemble manifest round-trip and exact model-artifact hash binding.
- Rejection of single-fold/roster-mismatched selector inputs, Target-use/evaluation-leakage claims and malformed OOF digest.
- Few-shot provenance mismatch rejection when head weights differ from the recorded fit.
- Existing artifact round-trip now exercises the new fit provenance field.

Tests are added but are not claimed as executed in this document until CI reports a result.

## 5. Boundaries

W0036/W0045 remain unchanged. No real-data preprocessing, training, calibration, Source OOF, Target access, model selection or competition scoring was performed. Phase-Residual/Q40 remains separate and unsupported by this work.


## CI result

GitHub Actions run 52279747208 completed successfully for both ubuntu-latest and windows-latest on commit 595a3fd35755d105b946dab945d999e8688a09e6. Dependency consistency, compileall and the unfiltered full test suite passed on both platforms. No failures or collection errors were reported.
