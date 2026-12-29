# W0098 — source release and M43 audit handoff (29.12.2026)

**Status:** source-only release prepared; W0036 remains ACTIVE / NOT PASSED. No new real-data experiment, training, inference, calibration, cache rebuild or Target access was performed.

## 1. Release boundary

- Branch: `release/w0088-w0097-source-20261229`.
- Base: `42aebf627aada1baee9074927a30a5a6da29e4fa` (head of open PR #11, stacked on PR #8–#10).
- Target branch for the new pull request: `automation/w0076-readonly-quality-gates-20261228` (PR #11 head branch). This is a stacked, draft publication; it is intentionally not merged into `main`.
- `origin/main` is `6230bf8241a7b7a48a613c85eafed8d88b86f24e` and contains W0031 documentation. A simulated merge of the stack into `main` reports content conflicts in `docs/CHATGPT_HANDOFF.md`, `docs/PROJECT_STATUS.md`, `docs/RESEARCH_WORKLOG.md` and `docs/WORK_PLAN_PYTORCH_ONLY.md`. No merge, rebase, reset, checkout or force-push was used to hide this; reconciliation of W0031 with the research stack remains an explicit follow-up.
- The original dirty worktree is preserved. This branch was prepared in a separate `git worktree`.

## 2. Included

Source/tests/configs/docs only, 164 changed or new files (154 added, 10 modified; excluding validation logs):

| Group | Files | Content |
|---|---:|---|
| `src/torch_native/` | 16 | W0047/W0074–W0087 phase-residual/Q40/provenance modules, strict seven-class metric contract, newer preprocessing timestamp fields |
| `scripts/` | 62 | PT-005/data/physics audits, M23–M42 Source-only runners and finalizers, FSEL/LDA/nested diagnostics |
| `tests/` | 14 | Synthetic Q40, phase-residual, provenance, strict metric, W0097 tests and supporting tests |
| `configs/` | 8 | Q40 annotation/adjudication schemas, W0086 preregistration template, M37/M40/M42 preregistrations |
| `docs/` | 52 | W0047–W0098 reports, M43 read-only audit, readiness/checklist/working protocol, submission-package instructions |
| `notebooks/` | 1 | P7 inference modes notebook (no outputs) |
| `submission/` | 6 | README, output-free P8 notebook, inference/training CMD launchers, final-audit/readiness notes |
| Root files | 4 | `README.md`, `.gitignore`, `requirements-competition.txt`, `PROJECT_M43_REPORT.md` |
| `.github/workflows/pr-validation.yml` | 1 | Adds this release branch to the push trigger so the existing Ubuntu/Windows CI validates the PR |

Also included in the base PR #11 tree (not counted above): W0043–W0087 modules, tests, configs and docs, plus the existing M0–M22 source/tests.

## 3. Excluded

No raw measurements, local datasets, NPZ/feature caches, checkpoints or weights, prediction CSVs, logs, JUnit files, run artifacts, `reports/`, `artifacts/`, `data/`, secrets, or local absolute paths are added. `submission/runs/` and `submission/verification/` were excluded (they contain generated logs/predictions/local-path output). The obsolete absolute cache path in `configs/team5_preregistration.json` was replaced with `<LOCAL_CACHE_PATH_REDACTED>`; all numerical config fields are unchanged. The old local `1234.webm` deletion and unrelated worktree modifications were not included or reverted.

## 4. Verification

- `python -m compileall -q src scripts tests`: PASS.
- Fast tier (`scripts/run_test_tiers.py --tier fast`): **57 passed, 0 failed** in 18.237 s (first-run log).
- Full suite (`python -m pytest -q tests`): **792 passed, 12 skipped, 16 warnings, 63 subtests passed in 340.98 s**; exit 0. Skips are environment/hardware guards, not failures.
- Aggregate/added-file scan: no `.csv`, `.npz`, `.pt`, `.log`, `.xlsx`, `.zip` in the proposed diff; no absolute local path or token patterns in changed/new text files.
- Exact staged-file review completed. `git diff --check` reports only legacy Markdown hard-break spaces and three pre-existing script formatting items (trailing spaces/new blank EOF); no semantic code edits were made to clear formatting history.
- No Target raw/labels/features/statistics/cache/inference/calibration. No real-data run.

**Full-suite result:** 792 passed, 12 skipped; see `full_pytest_release.log` in the local publication workspace (not committed).

## 5. Confirmed quality state (Source-only; not official)

| Regime | Best reported | Detail |
|---|---|---|
| Strict single-sensor | P1 .4134 / P2 .2810 / P3 .3804 / P4 .4224 | M40 E1+V ensemble / V / V seed-vote / P4 nested LDA; Q40_UNVERIFIED |
| Strict equal-Pack | ~.3743 | mixed protocols |
| Non-strict both-Source | P1 .6175 / P2 .5446 / P3 .7484 / P4 .6750 | M40 ensemble choice; exploratory, not nested |
| Non-strict equal-Pack | .6464 | mixed protocols |
| Source-DG FSEL | P1 .3139 / P2 .2793 / P3 .3144 / P4 .4416 | exploratory outer maxima; P4 nested .4140; P3 no gain |

See `PROJECT_M43_REPORT.md` for the full M43 read-only audit, hardware identity UNKNOWN, PT-005 Q40_UNVERIFIED, M9.4/M11 NO-GO boundaries, FSEL caveats and UDA/meta-learning assessment.

## 6. Next step

Immediate: assemble the real H1/Q40 annotation/review/adjudication/governance package and the hardware/cohort crosswalk; hold W0036 until H1–H4 and R1/R2 are resolved. After a gate review, the recommended first Source-only experiment is Q40-valid M22-family features with FSEL selection inside outer train (strict P1–P3, P4 nested, P2 fallback declared), compared with matched no-FSEL baseline on both directions. No Target access before H2 and separate owner authorization.
