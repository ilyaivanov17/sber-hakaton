# W0066 — PR #10 validation, regression and defect correction

**Date:** 2026-12-28  
**Branch:** \`research/w0052-six-stage-training-roadmap-20261228\`  
**Validated commit:** \`230dcd08f72e4fe7a17f2db0b0a61f0708fdaf1a\`  
**Environment:** Windows x64, Python 3.12.1, PyTorch 2.16.0+cpu, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0.

## Defects found and corrected

1. **Stage 4 sparse few-shot:** \`validate_sparse_fewshot_split\` contained a misplaced check referencing undefined embedding variables. Replaced it with a device-consistency check between the Source and calibration label tensors actually passed to the function.
2. **Stage 5 ensemble dependency policy:** initial \`ensemble.py\` imported NumPy, violating the repository's PyTorch-only runtime policy. Rewrote the implementation to use \`torch.Tensor\` throughout and converted the ensemble tests to PyTorch tensors.
3. **Stage 5 hard-vote policy:** replaced forbidden \`torch.bincount\` with explicit equality/reduction over the fixed class axis. Adjusted the float32 sum assertion to use an appropriate six-decimal tolerance.

## Test results

### Focused Stage 3–6 suite

Command:
\`\`\`powershell
python -m pytest -q tests/torch_native/test_m6_sparse_fewshot.py tests/torch_native/test_ensemble.py tests/torch_native/test_deployment.py tests/torch_native/test_domain_losses.py tests/torch_native/test_m9_protocol.py
\`\`\`

**40 passed, 5 subtests passed.**

### Full repository regression

Unfiltered \`pytest -q tests\` stops during collection because \`tests/torch_native/test_exp025_pack_local_cross_sensor.py\` imports the missing module \`scripts.run_exp025_pack_local_cross_sensor\`. The current repository tree contains \`scripts/run_exp025_pt005_pack_local_source_cv.py\`, which does not expose the old imported API.

Reran the complete test suite excluding only that stale test module:

\`\`\`powershell
python -m pytest -q tests --ignore=tests/torch_native/test_exp025_pack_local_cross_sensor.py
\`\`\`

**538 passed, 10 skipped, 16 warnings, 45 subtests passed.** The dependency-policy test passed after the PyTorch-only ensemble correction. The 10 skips are existing conditional skips; the 16 warnings originate from the historical EXP-010 sklearn metric tests.

### Additional checks

- \`python -m compileall -q src scripts\`: PASS.
- \`scripts.build_offline_release\` synthetic CLI smoke: PASS.
- Generated a temporary synthetic checkpoint payload, created a release manifest, verified its SHA-256 and task identity, then removed the temporary smoke files.
- Deployment tests cover checkpoint round-trip prediction stability, tamper rejection, identity mismatch, manifest membership and latency schema.

## Scope and reproducibility boundary

All execution occurred in a separate temporary clone of the exact PR branch, not in the user's dirty local working tree. A fresh Python 3.12.1 virtual environment was created for the validation. The project checkout and existing uncommitted local worktree were not modified.

No raw sensor data, Target data/labels, cache rebuild, real-data preprocessing, real-data training/inference, calibration, transform fitting, Source OOF or experiment was performed. Unit tests use synthetic fixtures and existing tracked project artifacts only. W0036/W0045 remain unchanged.

## Remaining item

The only suite-wide blocker is the stale EXP-025 test import described above. It should be reconciled with the current EXP-025 implementation in a separate change; it was not silently deleted or bypassed in the test sources. The full suite result is therefore reported with the exact exclusion, not as an unqualified green run.
