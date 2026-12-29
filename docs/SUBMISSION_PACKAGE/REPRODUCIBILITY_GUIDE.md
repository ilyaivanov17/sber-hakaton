# Reproducibility guide (W0089)

## Environment
- Python 3.12.1 x64; torch 2.16.0+cpu; NumPy canonical pin per W0085; CPU-only execution; no external services/cloud.
- Use an isolated venv from `requirements-ci.txt`; record `pip check`, `compileall`, full pytest and versions.
- Current evidence: W0080 P5 clean venv 128 focused tests PASS; W0085 clean-install/CI status must be read from the W0082–W0090 report; do not claim CI PASS unless it ran.

## Determinism and provenance
- Fixed seeds 42/43/44 (PROJECT PROPOSAL), fixed folds, identical candidate/control cohort/folds/masks/metrics.
- Raw SHA-256, Timestamp axes, Q40 aggregate digest, feature config digest, selected sweep bounds, exact grid mapping digest, tensor digests and provenance digest are bound (W0079/W0082/W0084).
- Checkpoint provenance sidecar binds checkpoint SHA-256 and dataset provenance digest (W0083).
- Normalizer fit only on Source TRAIN; outer TEST untouched; Target labels only via post-hash path and only in an authorized evaluation.

## Reproduction steps (after authorization)
1. Verify environment and record versions/hashes.
2. Verify Q40 real annotation/governance package and aggregate attestation.
3. Build Q40-aware samples with exact grid mapping; verify provenance.
4. Construct `VerifiedPhaseResidualDataset`; train via protected trainer; save protected checkpoint + sidecar.
5. Evaluate Source folds/directions/seeds; report aggregate metrics and uncertainty.
6. Any Target/official evaluation follows its separate authorized path; reused holdout is not an independent test.

## Non-negotiables
- No raw CSV/cache/checkpoint/sample-level predictions in git/public reports.
- No production M0/PT-004/P8 changes for metric gain.
- No claim of H1/Q40 real validity, official Target score, or final readiness before evidence exists.
