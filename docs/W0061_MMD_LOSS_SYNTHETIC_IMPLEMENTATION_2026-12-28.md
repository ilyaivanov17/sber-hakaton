# W0061 — generic multi-kernel MMD loss implementation (synthetic-only)

**Date:** 2026-12-28  
**Stage:** 3 — domain adaptation  
**Branch:** research/w0052-six-stage-training-roadmap-20261228  
**Status:** IMPLEMENTED AS A GENERIC LOSS PRIMITIVE; SYNTHETIC UNIT TESTS ONLY  
**Scope:** no Phase-Residual adapter, no model trainer, no real-data run.

## Objective

Add the missing MMD kernel-discrepancy primitive identified in W0056, without connecting it to a real-data pipeline or changing the W0036 execution boundary.

## Implementation

Added src/torch_native/domain_losses.py with multi_kernel_mmd_loss:
- multi-kernel Gaussian/RBF MMD² using a biased V-statistic;
- geometrically spaced kernel bandwidths;
- detached batch-mean off-diagonal squared-distance bandwidth by default;
- optional fixed positive bandwidth for preregistered comparisons;
- validation of tensor rank, non-empty batches, feature dimension, dtype/device, finite values and kernel parameters;
- float16/bfloat16 promotion to float32 for distance stability; float64 retained;
- differentiable loss with gradients to both domains.

The primitive deliberately accepts embeddings only. It does not accept labels, sample IDs, calibration/evaluation partitions, Packs or raw sensor tensors; it cannot select a target cohort or initiate adaptation.

## Synthetic test coverage

Added tests/torch_native/test_domain_losses.py covering:
1. identical domains → zero MMD;
2. shifted domains → positive MMD;
3. permutation invariance;
4. finite gradients to both domains;
5. fixed-bandwidth determinism;
6. low-precision promotion;
7. invalid shapes/empty batches;
8. non-finite/integer inputs and invalid kernel parameters.

## Validation

Tests were executed against deterministic synthetic tensors with PyTorch CPU. No project data, raw CSV, cache, checkpoint, Target feature or label was read. No training, inference, calibration, OOF, preprocessing, experiment or Phase-Residual code path was executed.

## Decision and boundary

The MMD loss primitive is ready for later integration behind a separately reviewed adaptation protocol. It is not a complete MMD adaptation method and provides no evidence of improved sensor transfer. Bandwidth selection and kernel count remain experiment parameters that must be frozen before any authorized comparison.

W0036 remains unchanged. No real-data execution is authorized by this change.
