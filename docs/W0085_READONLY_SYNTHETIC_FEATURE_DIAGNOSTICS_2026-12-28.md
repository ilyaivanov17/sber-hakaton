# W0085 — read-only synthetic feature diagnostics

**Date:** 2026-12-28  
**Status:** implementation added; CI validation pending.

## Objective

Provide an explicit diagnostic report for one already-constructed feature tensor and its per-channel validity mask. The helper is deliberately separate from preprocessing, cache building, training, inference, and evaluation.

## Contract

- Input X: float32[36,100].
- Input M_feature: bool[2,17,100] in cooling/heating × R1..R17 × grid order.
- Shared temperature-support rows are X[17] and X[35]; signal rows are X[0:17] and X[18:35].
- Per-channel support counts/fractions and finite-value min/max/mean/population-standard-deviation are computed only on positions selected by M_feature.
- Diagnostic threshold min_support_points defaults to 10 and is a warning threshold, not a feature-eligibility rule.
- Empty and low-support channels are reported; they do not automatically reject the entire measurement.
- Constant channels are warnings. Non-finite features, invalid shapes/dtypes, mask values outside shared support, and nonzero masked sentinels are invalid-contract errors.
- Output schema is feature_diagnostics_v1, with stable diagnostic codes and per-channel details.

## Validation

Nine synthetic tests cover valid tensors, no support, low support, constant channels, shared/per-channel mask disagreement, nonzero masked values, non-finite values, shape/dtype failures, serialization, and input immutability.

## Safety boundaries

- Read-only: no interpolation, imputation, normalization, clipping, zero-filling, or mutation.
- No raw CSV, Pack, Target, feature cache, Q40 labels, or experiment data is opened.
- No training, inference, calibration, evaluation, or metric computation.
- This is not a new eligibility policy and does not resolve W0036/W0045.
- W0036 and W0045 remain OPEN; no Phase-Residual/Q40 integration is authorized.
