# Inference usage (future protected path)

> **Not available yet for real submission:** no real trained weights exist, H1/Q40 real evidence is open, and Target use requires separate owner authorization. This describes the protected contract only.

## Protected path

1. Obtain a Q40 aggregate attestation for the raw file (two independent reviews or resolved adjudication + governance evidence).
2. Build a `Q40ProvenanceBoundPhaseResidualSample` with `build_q40_aware_phase_residual_sample` (Q40 masks applied before filtering/interpolation; exact grid mapping; provenance digest).
3. Load a `ProvenancedPhaseResidualModel` with `load_provenanced_checkpoint` and the exact dataset provenance digest/identity.
4. Call `predict_provenanced_phase_residual_sample(model, sample, target_sensor=..., preprocessing_version=...)`.

The protected path rejects:
- naked tensors / legacy `PhaseResidualBuildResult`;
- missing/tampered provenance or attestation;
- wrong Pack/sensor/class order/preprocessing version;
- legacy PT-005 builder output;
- checkpoint hash or sidecar mismatch;
- target labels or target statistics in fit (no such argument exists).

## Legacy research API

`predict_phase_residual_file` remains for synthetic/research tests only and is **not** the protected Q40 submission path. Do not present legacy predictions as Q40-compliant.

## Expected config example

See `configs/example_inference_config.json`; fill real checkpoint paths only after an authorized training run. Never ship raw CSV, caches, sample-level predictions or checkpoints unless the owner explicitly approves the release contents.
