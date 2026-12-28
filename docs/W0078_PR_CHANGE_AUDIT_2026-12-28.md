# W0078 — automated pull-request change audit

**Date:** 2026-12-28  
**Scope:** read-only Git diff inspection; no repository or experiment mutation.

## Delivered

- `scripts/audit_pr_changes.py`: compares a base and head revision and emits a JSON audit.
- `tests/test_pr_change_audit.py`: covers protected paths, dependency changes, AST API discovery, test/doc reference checks, and path matching.
- Protected changes produce `BLOCKED`; dependency or API coverage gaps produce `WARNING`; otherwise the result is `PASS`.
- New public module-level functions and class methods are detected in changed `src/*.py` files and checked for textual references in the repository test and Markdown documentation trees.
- Dependency manifests are identified separately for human compatibility review.

## Run

\`\`\`powershell
python scripts/audit_pr_changes.py --base <BASE_BRANCH_OR_SHA> --head HEAD
python scripts/audit_pr_changes.py --base <BASE_BRANCH_OR_SHA> --head HEAD --output <REPORT_DIR>/pr_audit.json
\`\`\`

The optional output path is create-only. The command does not push, create a PR comment, approve, merge, or modify any tracked file.

## Interpretation

- `PASS`: exit 0; no configured protected-path change, dependency change, or detected public-API reference gap.
- `WARNING`: exit 1; dependency files changed and/or new public source functions have no textual test/documentation reference.
- `BLOCKED`: exit 2; a configured protected path changed.
- `PR AUDIT FAILED`: exit 2; invalid Git range, inaccessible revision, or output failure.

The test/doc check is a textual coverage heuristic, not proof of semantic correctness. Reviewers must inspect the actual tests and docs. Protected-path patterns are intentionally explicit and can be expanded only through a reviewed policy change.

## Safety boundaries

- No raw sensor data is read; only Git metadata and source text are inspected.
- No cache, feature generation, training, inference, Source OOF, Target access, calibration, evaluation, or metric computation.
- W0036 and W0045 remain OPEN and independent. This audit does not authorize or implement Phase-Residual/Q40 work.
