# W0069 — checkpoint-bound sparse few-shot release artifact

**Date:** 2026-12-28  
**Stage:** 4–6 deployment integration  
**Status:** IMPLEMENTED; synthetic tests added; full CI pending.

## Objective

Make the already-fitted sparse M6 head a verifiable offline release artifact, rather than requiring an untracked in-memory linear layer.

## Artifact contract

Added \`save_fewshot_head_artifact\` and \`load_fewshot_head_artifact\` in \`src/torch_native/deployment.py\`.

The artifact binds the head to:
- SHA-256 of the exact base inference checkpoint;
- Pack-local class order, source training sensor and preprocessing version;
- physical inference sensor for which the head was calibrated;
- base model architecture and expected head dimensions;
- sparse calibration roster SHA-256, sample count and seven aggregate class counts;
- serialized M6Config.

Only the linear head tensors and non-identifying metadata are serialized. Raw calibration/evaluation sample IDs, target labels, embeddings, predictions and optimizer state are not stored. The save function validates that calibration/evaluation rosters are non-empty, unique, disjoint and exact complements of the supplied target roster.

## Offline release integration

The existing release manifest already supports multiple named artifacts. A release can now include both \`checkpoint\` and \`fewshot_head\`. \`load_offline_predictor\` verifies every artifact's manifest SHA/size; \`OfflinePredictor.load_fewshot_head\` then validates the head's binding to the loaded base checkpoint and task identity. The returned \`FewShotHeadArtifact\` can be passed directly to \`predict_with_fewshot_head\`, which also checks the physical inference sensor.

## Synthetic validation

Added tests for:
1. head artifact round-trip and exact weight/bias equality;
2. calibration metadata and absence of raw sample IDs/labels in the artifact;
3. release manifest verification of both checkpoint and few-shot head;
4. refusal when the base checkpoint SHA changes;
5. refusal of overlapping calibration/evaluation IDs and wrong inference sensor;
6. end-to-end offline load → artifact load → few-shot probability inference.

All fixtures use synthetic tensors and IDs. No project data, cache, real Target labels or model fitting was performed. CI result is pending.

## Provenance limitation

The artifact cryptographically binds to the supplied base checkpoint and records calibration-roster provenance, but it cannot independently prove that the caller-provided head weights were actually produced by fitting that checkpoint on that roster. The fitting workflow must preserve that lineage; this helper does not authenticate a training process. No real few-shot calibration has been run.

W0036/W0045 remain unchanged. No Phase-Residual/Q40 support is introduced.


## Final CI verification

GitHub Actions run **52255295051** on the W0069 code/test tree completed successfully.

Environment: Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.5.4, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0.

- \`python -m compileall -q src scripts\`: PASS.
- Unfiltered \`python -m pytest -q tests\`: **553 passed, 10 skipped, 16 warnings, 45 subtests passed** in 12.90 seconds.
- No failures and no collection errors.
