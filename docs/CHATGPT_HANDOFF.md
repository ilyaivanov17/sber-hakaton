## Current state — W0086

- W0085 is fully CI green: run 52295509577, Ubuntu + Windows + aggregate report PASS.
- W0086 adds scripts/audit_calibration_provenance.py and eight synthetic tests. It checks label-free target batches, calibration/evaluation split, sparse few-shot API, probability status, ensemble alignment and few-shot artifact provenance.
- W0086 intentionally warns on unresolved Q40_POLICY_VALIDATED provenance and on keeping cross-Pack research helpers outside the official one-Pack path.
- W0086 CI run 52296546808 completed successfully: Ubuntu, Windows and aggregate report PASS.
- Full project checklist: docs/MASTER_PROJECT_CHECKLIST.md.
- PR #11 remains Draft/unmerged. W0036/W0045 remain OPEN; no real-data operations.

## Current state — W0087

- W0086 CI run 52296546808 completed successfully: Ubuntu, Windows and aggregate report PASS.
- W0087 adds `src/torch_native/submission_contract.py`, ten synthetic tests and the full 25.12.2026 organizer-answer addendum; CI pending.
- Official one-Pack contract requires explicit mode key, same-Pack roster, both sensor directions and calibration/evaluation partition; calibration IDs are excluded from scoring. Cross-Pack pairs are rejected in the official path; the separate bonus workflow is not implemented here.
- Exact launch-key schema and numeric bonus-pair cap remain open. W0036/W0045 remain OPEN; no real-data operations.
