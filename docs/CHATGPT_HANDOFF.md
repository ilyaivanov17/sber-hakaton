## Current state — W0086

- W0085 is fully CI green: run 52295509577, Ubuntu + Windows + aggregate report PASS.
- W0086 adds scripts/audit_calibration_provenance.py and eight synthetic tests. It checks label-free target batches, calibration/evaluation split, sparse few-shot API, probability status, ensemble alignment and few-shot artifact provenance.
- W0086 intentionally warns on unresolved Q40_POLICY_VALIDATED provenance and on keeping cross-Pack research helpers outside the official one-Pack path.
- W0086 CI pending; do not mark complete until both platform jobs and aggregate report pass.
- Full project checklist: docs/MASTER_PROJECT_CHECKLIST.md.
- PR #11 remains Draft/unmerged. W0036/W0045 remain OPEN; no real-data operations.
