# W0068 — shared Stage 4–6 inference composition

**Date:** 2026-12-28  
**Stage:** 4–6 integration  
**Status:** IMPLEMENTED; synthetic tests added; full CI rerun pending.

## Objective

Connect the sparse few-shot head and reusable ensemble fusion to the same label-free, identity-bound inference path used by the offline baseline predictor.

## Implementation

### Probability-bearing checkpoint inference

Added \`ProbabilityPrediction\` and \`predict_probabilities_with_loaded_checkpoint\` to \`src/torch_native/checkpoint_inference.py\`.

The result carries:
- exact sample ID roster;
- seven-class probability matrix and predicted class indices;
- Pack-local class order;
- checkpoint training sensor and explicit physical inference sensor;
- architecture, preprocessing version and adapter provenance.

The probability API requires explicit unique sample IDs and \`inference_sensor\` (\`A\` or \`B\`). It applies the checkpoint's Source-fitted normalizer, runs eval/inference mode, softmaxes logits, checks finite values and restores the model's original training state.

### Few-shot inference adapter

Added \`predict_probabilities_with_fewshot_head\`. It applies an already fitted \`nn.Linear\` sparse few-shot head to embeddings extracted from the checkpoint model. It:
- reuses the exact checkpoint normalizer and backbone;
- verifies model/head device and head dimensions;
- requires explicit sample IDs and physical inference sensor;
- accepts no Target labels and performs no fitting;
- returns the same \`ProbabilityPrediction\` contract as the source checkpoint.

\`OfflinePredictor\` now exposes \`predict_probabilities\` and \`predict_with_fewshot_head\`, while preserving the original class-index-only \`predict\` API.

### Ensemble composition

Added \`src/torch_native/inference_pipeline.py::fuse_probability_predictions\`:
- requires all members to use the same Pack, class order, preprocessing version and physical inference sensor;
- permits different source training sensors;
- aligns member probability rows by exact sample IDs and rejects missing/extra/duplicate IDs;
- delegates to the existing frozen-weight soft-vote implementation;
- returns the same probability-bearing result type.

Weights remain caller-supplied and must be fixed by a separately authorized Source-only validation protocol. This API does not fit or select weights and does not include oracle selection.

## Synthetic tests

Added:
- baseline probability output and softmax normalization;
- few-shot-head application equivalence to the source head when the same linear layer is supplied;
- explicit inference-sensor validation;
- ensemble row reordering by sample ID;
- same-sensor/Pack/class-order/preprocessing constraints;
- roster and weight mismatch rejection.

No real data, cache, labels, Target features or checkpoints were accessed. The few-shot head in these tests is an in-memory synthetic model component.

## Remaining release boundary

The current release manifest and loader still package/load the baseline checkpoint. This increment wires a pre-fitted few-shot head into the common inference API, but does not yet serialize or bind few-shot head weights into a release artifact. A subsequent release-format change must bind the head to the exact base-checkpoint SHA-256, Pack/class order, preprocessing version and a non-identifying calibration-roster digest before few-shot deployment can be considered reproducible.

No Phase-Residual adapter or Q40 eligibility provenance is added. W0036/W0045 remain unchanged; no real-data execution is authorized by this increment.


### Probability calibration status clarification

The common inference contract labels model softmax outputs as \`softmax_uncalibrated\`. Softmax normalization is not evidence of statistical calibration. Ensemble composition now rejects members whose calibration-status metadata differs and propagates the status; it does not convert uncalibrated scores into calibrated probabilities. Weighted fusion remains a research/inference primitive only until a separate, leakage-safe calibration protocol and artifact provenance are supplied. Do not interpret these scores as calibrated probabilities or as a selected ensemble.


## Final CI verification

GitHub Actions run **52254477590** on commit \`c390a96a42e4900ab8518c18f6f7d863d58fad50\` completed successfully.

Environment: Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.5.4, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0.

- \`python -m compileall -q src scripts\`: PASS.
- Unfiltered \`python -m pytest -q tests\`: **549 passed, 10 skipped, 16 warnings, 45 subtests passed** in 19.63 seconds.
- No failures and no collection errors.

The 16 warnings are the existing scikit-learn warnings in \`tests/test_exp010_prediction_error_audit.py\`; they are not failures and were not suppressed.


## W0069 amendment — sparse few-shot release packaging

The W0068 packaging limitation is now addressed by W0069. A sparse few-shot linear head can be serialized as a separate artifact bound to the exact base checkpoint SHA-256, Pack/class order/source sensor/preprocessing, inference sensor and non-identifying calibration roster digest. The release manifest can include both checkpoint and head; \`OfflinePredictor.load_fewshot_head\` verifies the manifest artifact and rechecks the checkpoint/task/sensor binding before use.

The artifact does not store raw calibration IDs or labels. The serializer cannot independently authenticate the fitting lineage; the caller must preserve the association between the fitted head, base checkpoint and calibration roster.
