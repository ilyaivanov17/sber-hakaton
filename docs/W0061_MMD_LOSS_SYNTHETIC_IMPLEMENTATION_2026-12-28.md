# W0061 — generic multi-kernel MMD loss implementation (synthetic-only)

**Date:** 2026-12-28  
**Stage:** 3 — domain adaptation  
**Branch:** research/w0052-six-stage-training-roadmap-20261228  
**Status:** LEGACY MLP ADAPTER IMPLEMENTED; SYNTHETIC TESTS/SMOKE ONLY  
**Scope:** legacy baseline contract only; no Phase-Residual adapter or real-data run.

## Objective

Add the missing MMD kernel-discrepancy primitive identified in W0056, without connecting it to a real-data pipeline or changing the W0036 execution boundary.

## Implementation

Added src/torch_native/domain_losses.py with multi_kernel_mmd_loss and connected it to the legacy M9.2 MLP adaptation path through train_mmd in src/torch_native/m9_uda.py:
- multi-kernel Gaussian/RBF MMD² using a biased V-statistic;
- geometrically spaced kernel bandwidths;
- detached batch-mean off-diagonal squared-distance bandwidth by default;
- optional fixed positive bandwidth for preregistered comparisons;
- validation of tensor rank, non-empty batches, feature dimension, dtype/device, finite values and kernel parameters;
- float16/bfloat16 promotion to float32 for distance stability; float64 retained;
- differentiable loss with gradients to both domains.

The loss primitive accepts embeddings only. The legacy train_mmd adapter accepts Source labels plus unlabeled target calibration features/masks; it has no target-label or evaluation-feature argument. It reuses the existing MLPFeatureClassifier and does not implement a Phase-Residual adapter.

## Synthetic test coverage

Added tests/torch_native/test_domain_losses.py covering the standalone loss. Extended tests/torch_native/test_m9_protocol.py to cover train_mmd on a tiny synthetic baseline batch and verify the adapter signature excludes target labels/evaluation features. Coverage includes:
1. identical domains → zero MMD;
2. shifted domains → positive MMD;
3. permutation invariance;
4. finite gradients to both domains;
5. fixed-bandwidth determinism;
6. low-precision promotion;
7. invalid shapes/empty batches;
8. non-finite/integer inputs and invalid kernel parameters.

## Validation

Eight standalone MMD loss tests passed (8/8) on PyTorch CPU. The synthetic train_mmd path was also executed for one epoch with finite total/class/MMD losses and seven-class logits. No project data, raw CSV, cache, checkpoint, Target feature or label was read. No real-data training, inference, calibration, OOF, preprocessing or experiment was executed; the only training smoke test used synthetic tensors.

## Decision and boundary

The generic MMD loss and legacy baseline-MLP train_mmd adapter are implemented and synthetic-smoke-tested. This is not a Phase-Residual adapter and provides no evidence of improved sensor transfer. Bandwidth selection and kernel count remain experiment parameters that must be frozen before any authorized comparison.

W0036 remains unchanged. No real-data execution is authorized by this change.
