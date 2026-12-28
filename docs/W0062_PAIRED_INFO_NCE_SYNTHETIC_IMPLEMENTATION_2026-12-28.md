# W0062 — pair-ID-aligned sensor InfoNCE primitive (synthetic-only)

**Date:** 2026-12-28  
**Stage:** 3 — domain adaptation  
**Status:** GENERIC LOSS PRIMITIVE IMPLEMENTED; SYNTHETIC TESTS ONLY  
**Scope:** no authoritative pair manifest, no trainer integration, no real-data run.

## Objective

Implement the mathematical paired-view contrastive loss required by the Stage 3 roadmap while ensuring that source and target embeddings are aligned by explicit pair IDs rather than row order.

## Implementation

Added paired_sensor_info_nce_loss to src/torch_native/domain_losses.py:
- symmetric cross-view InfoNCE (source→target and target→source);
- L2-normalized embeddings and configurable positive temperature;
- exact set equality between source_pair_ids and target_pair_ids;
- rejects duplicate/empty IDs, unequal shapes, non-finite embeddings and invalid temperature;
- reorders target embeddings to source ID order before constructing positive pairs.

The helper validates ID alignment only. It cannot certify that IDs originate from an organizer-approved synchronization manifest. The caller must provide an independently verified pair roster; row order or filename proximity is not an acceptable substitute.

## Synthetic validation

Added three tests to tests/torch_native/test_domain_losses.py:
1. exact pair-ID reordering preserves the loss, while deliberately mismatched pairings increase it;
2. finite non-zero gradients reach both embedding domains;
3. mismatched/duplicate IDs, one-pair batches and invalid temperature are rejected.

Executed the three checks against deterministic synthetic tensors with PyTorch CPU: 3/3 PASS. No project pair manifest, data, labels, cache, checkpoint or predictions were accessed.

## Decision and boundary

The paired InfoNCE loss primitive is implemented. No paired-contrastive trainer, verified-manifest loader, Phase-Residual adapter or synchronized real-data run exists yet. The loss is not evidence of improved transfer.

W0036 remains unchanged. This change does not authorize real-data preprocessing, training, inference, calibration, OOF or Target access.
