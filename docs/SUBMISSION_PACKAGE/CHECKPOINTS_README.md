# Future checkpoint directory contract (W0089)

**No trained checkpoint is included.** This directory describes where an owner-authorized run may place artifacts. Never commit `.pt`/`.pth` or sidecars unless the owner explicitly approves the release contents.

## Expected layout after authorized training

```
artifacts/checkpoints/<run_id>/
  manifest.json                    # run identity, config, dataset digest, environment
  checkpoint.pt                    # weights_only PyTorch artifact
  checkpoint.pt.provenance.json    # W0083 sidecar: checkpoint SHA-256 + dataset provenance digest
  README.md                        # run-specific provenance/usage notes
  evaluation/                      # aggregate-only reports; no raw/sample-level predictions
```

## Required checkpoint invariants
- Checkpoint loads via `load_provenanced_checkpoint`; sidecar `checkpoint_sha256` matches actual file.
- `dataset_provenance_digest` equals the verified Source TRAIN dataset digest.
- Pack/sensor/class order/preprocessing version match requested identity.
- `target_feature_eligible` is false; Q40 status is `Q40_ANNOTATION_CONSISTENT`; H1 real evidence verified.
- Inference uses `predict_provenanced_phase_residual_sample`; legacy `predict_phase_residual_file` is research-only.
- No Target labels/target statistics in training; no production M0/PT-004/P8 mutation.

## Placeholder

`artifacts/checkpoints/PLACEHOLDER/` must not contain fake weights or fake metrics.
