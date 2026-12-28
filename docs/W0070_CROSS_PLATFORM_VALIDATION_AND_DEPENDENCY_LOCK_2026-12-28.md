# W0070 — pinned dependencies and cross-platform regression

**Date:** 2026-12-28  
**Status:** IMPLEMENTED; Linux and Windows CI PASS.

## Reproducible dependency set

- Pinned \`scipy==1.18.1\` and \`scikit-learn==1.10.0\` in \`requirements.txt\`.
- Added \`requirements-ci.txt\` with the project requirements plus \`pytest==9.2.0\` and CPU \`torch==2.16.0+cpu\`.
- CI records actual interpreter and package versions, runs \`pip check\`, \`compileall\`, and the complete unfiltered test suite.
- CI matrix runs on \`ubuntu-latest\` and \`windows-latest\`. Python patch level is selected from the supported 3.12 line per runner (Ubuntu 3.12.16; Windows 3.12.10).

## Cross-platform results

GitHub Actions run **52256159106** completed successfully on both operating systems.

| Check | Ubuntu | Windows |
|---|---:|---:|
| Python | 3.12.16 | 3.12.10 |
| PyTorch CPU | 2.16.0+cpu | 2.16.0+cpu |
| Dependency installation | PASS | PASS |
| \`pip check\` | PASS | PASS |
| \`compileall -q src scripts\` | PASS | PASS |
| Full \`pytest -q tests\` | 553 passed | 553 passed |
| Skipped | 10 | 10 |
| Warnings | 16 | 16 |
| Subtests | 45 passed | 45 passed |

Test runtime: Ubuntu 14.39s; Windows 19.31s. No failures or collection errors.

The first matrix attempt exposed that Python 3.12.16 was not published for the Windows 2025 runner. The workflow now requests the 3.12 line and records the actual patch version; the corrected matrix is green on both OSes.

## Scope

All tests use synthetic fixtures/unit-test data. No real dataset/cache, Target labels/features, Source OOF, calibration fit or competition evaluation was run. W0036/W0045 remain unchanged.
