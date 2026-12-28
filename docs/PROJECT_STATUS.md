

## W0080 — prediction probabilities

Paired-transfer predictions now retain per-class softmax probabilities in the inference result and transfer_predictions.csv, while preserving predicted_class. Both A→B and B→A paths are covered by the synthetic regression test. Probabilities are uncalibrated and must not be reported as calibrated confidence. No real data or model operations were run; W0036/W0045 remain OPEN.
