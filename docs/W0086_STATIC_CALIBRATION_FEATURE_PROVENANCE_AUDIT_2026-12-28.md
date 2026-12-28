# W0086 — static calibration and feature provenance audit

**Date:** 2026-12-28  
**Status:** implementation and synthetic tests added; CI pending.

## Objective

Audit the existing interfaces that separate calibration, evaluation, probability status, few-shot release artifacts and Q40 eligibility. This is a static source audit, not a calibration implementation.

## Implemented

- \`scripts/audit_calibration_provenance.py\` inspects seven source modules using Python AST and source-level contract checks.
- Verifies that \`TargetTestBatch\` has no label field.
- Verifies explicit calibration/evaluation ID roster structure and looks for overlap checks.
- Verifies sparse few-shot fit does not accept evaluation features or labels.
- Verifies probability predictions preserve the explicit \`softmax_uncalibrated\` status.
- Verifies ensemble composition checks both probability status and exact sample-ID alignment.
- Verifies few-shot release artifacts bind fit provenance, calibration-roster digest and base checkpoint digest.
- Emits PASS/WARNING/BLOCKED JSON and Markdown-compatible report data. Report file creation refuses overwrite.
- Seven synthetic regression tests cover passing safeguards and fail-closed cases.

## Findings and interpretation

The audit intentionally distinguishes code safeguards from unresolved project authorization:
- Existing Source/Target data structures and inference APIs contain several leakage controls.
- The current Q40 protocol module does not emit a project-level \`Q40_POLICY_VALIDATED\` provenance object. Q40 remains an open gate.
- Cross-Pack adaptation research helpers exist. They must remain outside the official evaluation path, whose input boundary is one Pack under W0075.
- The exact official calibration budget and scoring treatment remain unresolved.

The expected current report is therefore WARNING, not PASS: warnings represent known governance/authorization gaps, not a claim that existing safeguards failed. Any structural leakage or missing required binding produces BLOCKED.

## Safety boundary

- Reads source code only; no CSV, Pack, Target, cache, labels, checkpoints or predictions.
- No training, inference, calibration, evaluation, metric computation or feature transformation.
- Does not create a Q40 eligibility proof or change official evaluation policy.
- W0036 and W0045 remain OPEN.
