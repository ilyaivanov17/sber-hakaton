# W0080 — probability-bearing paired-transfer predictions

**Date:** 2026-12-28  
**Scope:** additive inference output; synthetic validation only. No real Pack, cache, Target, or competition evaluation.

## Organizer requirement addressed

The 25.12 organizer answer accepted the train/predict interface and said class probabilities may be retained. W0079 recorded this as an allowed output enhancement. The existing paired-transfer runner already evaluates both A→B and B→A directions; W0080 adds probability-bearing predictions to that path.

## Changes

- PairedTransferInferenceResult now carries a CPU float32 probability matrix in addition to predicted class indices.
- The paired inference path performs one evaluation-mode forward pass, computes softmax probabilities, and derives class indices from the probability argmax.
- Runtime guards validate the exact N×7 shape, finite values, and row sums equal to one within tolerance.
- scripts/run_7class_transfer_eval.py adds one probability_<class> column per Pack-local class to transfer_predictions.csv.
- The output probabilities are raw softmax values, not calibrated posterior probabilities. Do not interpret them as calibrated confidence without a separate calibration protocol.
- The existing required fields (run, Pack, direction, sample ID, true class for internal labeled evaluation, predicted class) are preserved.

## Tests

The existing synthetic bidirectional paired-transfer test now verifies both A→B and B→A probability matrices, finiteness, normalization, shape, and exact consistency between argmax and predicted class indices.

## Safety and limitations

- No training/inference was executed against real data. Only existing synthetic unit-test fixtures are used by CI.
- This change does not add calibration, alter training, modify the split, or change scoring.
- Target labels remain excluded from inference inputs; they are used only by the existing post-inference evaluator.
- The official one-Pack boundary, unresolved BA1-on-sensor-1 scoring question, and W0036/W0045 gates remain unchanged.
