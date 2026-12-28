# W0067 — EXP-025 stale test replacement and CI bootstrap

**Date:** 2026-12-28  
**Branch:** research/w0052-six-stage-training-roadmap-20261228  
**Status:** obsolete test import removed; replacement tests and PR CI workflow committed; CI result pending.

## Root cause

The unfiltered test collection failure was not caused by a missing import in the current EXP-025 runner. The stale test module \`tests/torch_native/test_exp025_pack_local_cross_sensor.py\` imported \`scripts.run_exp025_pack_local_cross_sensor\` and expected the legacy API \`EXPERIMENT_ID\`, \`make_run_id\`, and \`read_outer_folds\`.

The current frozen protocol and implementation are different:
- preregistration: \`docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md\`;
- runner: \`scripts/run_exp025_pt005_pack_local_source_cv.py\`;
- outer folds are consumed from a preflight artifact and validated before fitting; the current runner does not expose the retired CSV-reader API.

Restoring the old module would create a second, obsolete experiment entry point and risk confusing two distinct EXP-025 designs. The stale test was therefore replaced rather than masking the collection error or resurrecting the retired runner.

## Replacement coverage

Removed the stale module and added \`tests/torch_native/test_exp025_pt005_pack_local_source_cv.py\`, which exercises the current runner's public pure functions:
1. seven-class metric payload and confusion-matrix shape;
2. same-sensor and cross-sensor OOF aggregation;
3. strict duplicate OOF sample-ID rejection;
4. strict incomplete OOF coverage rejection.

All fixtures are synthetic tensors and metadata. No project data, cache, labels, checkpoints or Target content is accessed.

## CI bootstrap

Added \`.github/workflows/pr-validation.yml\` to the PR branch. It installs the declared project requirements, CPU PyTorch and pytest under Python 3.12, records the actual runtime versions, compiles \`src\` and \`scripts\`, and runs the unfiltered \`python -m pytest -q tests\`.

The workflow is configured for pushes to this feature branch and pull requests targeting \`main\`. Its first run has not yet been observed; no CI PASS is claimed in this document.

## Safety and scope

This change only corrects obsolete test coverage and adds automated validation. It does not execute EXP-025, read the PT-005 cache, train a model, access Target, or alter W0036/W0045. No experiment ID or performance result is created.


## First CI execution and correction

The first automated run used Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.5.4, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0 and pytest 9.2.0.

- \`compileall -q src scripts\`: PASS.
- Full test suite: **541 passed, 1 failed, 10 skipped, 16 warnings, 45 subtests passed**.
- The only failure was in the newly added incomplete-OOF-coverage test itself. Its fixture accidentally shared one mutable sample-ID list between the expected preflight roster and prediction roster, so the deliberate mutation changed both sides and did not create a mismatch.

Corrected the fixture to use independent list copies. No production implementation defect was identified by this first run. The workflow is expected to rerun on the corrective commit; final full-suite status remains pending until that run completes.


## Final verification

The corrected code/test tree passed GitHub Actions run **52253325428** at commit \`8e23fbb5a6e1c7cdbf1a00e4725142d84d25ee47\`.

Environment:
- Python 3.12.16
- PyTorch 2.16.0+cpu
- NumPy 2.5.4
- pandas 3.1.2
- SciPy 1.18.1
- scikit-learn 1.10.0
- pytest 9.2.0

Results:
- \`python -m compileall -q src scripts\`: PASS.
- Unfiltered \`python -m pytest -q tests\`: **542 passed, 10 skipped, 16 warnings, 45 subtests passed** in 18.40 seconds.
- No failures or collection errors.

The later commits on the branch after the validated code commit changed only documentation/worklog and CI scheduling; no runtime source or test code changed after this passing run. The final branch-head workflow is also configured to run and remains the last status to observe.
