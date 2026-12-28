

## W0080 — probability-bearing paired-transfer outputs (28.12.2026)

- Extended PairedTransferInferenceResult with a CPU float32 class-probability matrix while preserving predicted class indices.
- Paired inference now performs one evaluation-mode forward pass, computes softmax probabilities, validates N×7 shape, finiteness and per-row normalization, and derives predicted classes from argmax.
- Updated scripts/run_7class_transfer_eval.py to include probability_<class> columns in transfer_predictions.csv. These are uncalibrated softmax values, not calibrated confidence estimates.
- Extended the synthetic bidirectional A→B/B→A test to validate probability shape, finite values, row sums and argmax consistency.
- No real data, cache, training, inference, calibration, evaluation or metrics were run. W0036/W0045 unchanged.
