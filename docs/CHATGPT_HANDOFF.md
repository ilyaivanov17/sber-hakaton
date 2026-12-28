

## W0080 — probability-bearing transfer output

- PairedTransferInferenceResult includes a CPU float32 N×7 probability matrix.
- The paired inference runner computes softmax once in eval mode, validates shape/finiteness/row normalization, and uses argmax for predicted classes.
- transfer_predictions.csv now carries probability_<class> columns. Values are uncalibrated softmax outputs.
- Synthetic bidirectional A→B/B→A test extended. CI pending at commit creation; no real data/model operations. W0036/W0045 unchanged.
