# W0080 — Python 3.12 environment reproducibility (28.12.2026)

**Status:** COMPLETE for local Python 3.12.1 verification on the existing clean venv; **clean-install/CI rerun is pending** (not claimed). No dependencies were installed, upgraded or downgraded.
**Scope:** verify Python 3.12 / PyTorch / NumPy / imports / tests / CI configuration / requirements / README; no real data, Target, training or inference.

## 1. Actual environment facts

| Environment | Python | Arch | torch | numpy | pip | Result |
|---|---|---|---|---|---|---|
| Base `py -3.12` | 3.12.1 | AMD64/x64 | **absent** (`ModuleNotFoundError`) | 2.3.4 | 23.2.1 | python/pip OK; torch import blocked |
| P5 clean venv `sber-hakaton-p5-clean-20261220` | **3.12.1** | AMD64/x64 | **2.16.0+cpu** | **2.5.5** | 23.2.1 | `pip check`: no broken requirements; core imports OK |
| CI workflow `pr-validation.yml` | `"3.12"` → changed to **`"3.12.1"`** | Ubuntu/Windows | `torch==2.16.0+cpu` | from `requirements.txt` (2.5.4) | n/a | **not rerun after pin change** |
| W0070 recorded CI | 3.12.16 (Ubuntu) / 3.12.10 (Windows) | both | 2.16.0+cpu | 2.5.4 | n/a | historical PASS; not 3.12.1 |

- Owner-confirmed interpreter family: **Python 3.12**; target patch **3.12.1**; architecture **x64**.
- The clean P5 venv is the only local environment with PyTorch; it has torch 2.16.0+cpu and NumPy 2.5.5. It does **not** contain pandas, scipy, scikit-learn or pytest — it is not a full CI environment.
- No dependency installation or environment mutation was performed.

## 2. Imports and compilation

Under Python 3.12.1 clean venv:

    q40_attestation, q40_annotation_review, q40_protocol, q40_eligibility,
    phase_residual_builder, phase_residual_adaptation, phase_residual_provenance
    -> core imports OK

- `py_compile` under base `py -3.12`: **PASS** for changed W0079/W0078 modules/tests.
- `py_compile` under clean Python 3.12.1 venv: **PASS**.
- `pip check` in clean venv: **No broken requirements found**.

## 3. Tests actually run under Python 3.12.1

Command (clean P5 venv, synthetic tests only):

    & $py -m unittest \
      tests.torch_native.test_q40_protocol \
      tests.torch_native.test_q40_eligibility \
      tests.torch_native.test_q40_annotation_review \
      tests.torch_native.test_q40_annotation_review_io \
      tests.torch_native.test_q40_attestation \
      tests.torch_native.test_phase_residual \
      tests.torch_native.test_phase_residual_builder \
      tests.torch_native.test_phase_residual_provenance \
      tests.torch_native.test_phase_residual_adaptation -v

**Result: `Ran 128 tests in 178.347s` — OK; 128 passed, 0 failed, 0 skipped.**

Modules include Q40 protocol/eligibility/review/attestation, Phase-Residual representation/builder, Stage-3 adaptation, and W0079 provenance binding. No real-data test was run.

**Not run / why:**
- Full repository suite under the clean venv was **not run**: `pandas`, `scipy`, `scikit-learn` and `pytest` are absent there; installing them would mutate the environment without owner approval. CI remains the place for the full suite after a clean install.
- Full suite under base `py -3.12` is impossible: torch is absent.
- No test is claimed passed where it was not executed.

## 4. Requirements / CI / README audit and fixes

- `requirements.txt` (current pin): `numpy==2.5.4`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`; `requirements-ci.txt` adds `pytest==9.2.0`, `torch==2.16.0+cpu` and inherits `requirements.txt`.
- **NumPy inconsistency found:** CI lock pins **2.5.4**, while `requirements-competition.txt` and the P5 clean inference venv recorded **2.5.5**. Per the task rule ("2.5.5 if it corresponds to the current lock/requirements"): it does **not** match the current lock. The lock was **not** changed. `requirements-competition.txt` comments were corrected to distinguish the P5 inference venv (2.5.5) from the CI lock (2.5.4) and to state that canonical CI lock remains 2.5.4 pending a clean-install/CI rerun.
- **CI Python pin:** workflow previously used `python-version: "3.12"` (latest patch: W0070 ran 3.12.16/3.12.10), not the owner's target 3.12.1. Changed `.github/workflows/pr-validation.yml` to **`python-version: "3.12.1"`**. This is a code/config change only; **CI has not been rerun**, so no new CI PASS is claimed.
- `README.md`: added explicit `py -3.12`/clean-venv commands, environment facts and the NumPy divergence warning. Existing test-tier commands retained.
- No requirements versions were upgraded/downgraded; no clean install was performed.

## 5. Blockers / unresolved

1. Clean-install reproducibility (`pip install -r requirements-ci.txt` in a fresh Python 3.12.1 venv) was **not executed**; no network/user-environment mutation.
2. CI has not rerun with pinned 3.12.1; previous W0070 PASS was on 3.12.16/3.12.10 and NumPy 2.5.4.
3. Full test suite not run in the clean P5 venv due missing test dependencies.
4. NumPy 2.5.4 (CI lock) vs 2.5.5 (P5 clean venv / competition comments) must be resolved before a release: either pin `requirements.txt` to 2.5.5 and rerun clean install/CI, or keep 2.5.4 as canonical and revise owner-facing claims. No choice was made without validation.
5. CI only runs on `main`-target PRs and the old W0052 branch; current branch `research/exp026-aggregate-review-20261226` has no workflow trigger for its push path. Trigger coverage remains a repo/CI ownership decision.

**Next concrete step:** on a separate authorized release/CI pass, create a fresh Python 3.12.1 x64 venv, install pinned CI requirements (`requirements-ci.txt` + CPU PyTorch index), run `pip check`, `compileall`, full pytest, and the W0079/W0078 focused tests; then resolve the NumPy 2.5.4/2.5.5 pin in one canonical direction. Until then, W0080 is locally verified on Python 3.12.1 but not clean-install/CI-revalidated.
