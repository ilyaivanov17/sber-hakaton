# Process automation checklist

Updated: 2026-12-28  
Branch: automation/w0076-readonly-quality-gates-20261228  
PR: #11 — stacked Draft PR; do not merge independently of its base chain.

The complete project-level checklist is maintained in [MASTER_PROJECT_CHECKLIST.md](MASTER_PROJECT_CHECKLIST.md). This file tracks the engineering automation sequence.

| Iteration | Deliverable | Implementation | Tests | Ubuntu CI | Windows CI |
|---|---|---:|---:|---:|---:|
| W0076 | Read-only raw CSV audit | DONE | Synthetic | PASS | PASS |
| W0077 | Experiment passport | DONE | 5 | PASS | PASS |
| W0078 | PR change audit | DONE | 7 | PASS | PASS |
| W0079 | Organizer Q&A supplement | Historical; provenance refined in W0081 | N/A | N/A | N/A |
| W0080 | Probability-bearing paired-transfer output | DONE | Extended bidirectional tests | PASS | PASS |
| W0081 | Cross-team Q&A provenance | DONE | Docs | PASS | PASS |
| W0082 | Static transfer interface audit | DONE | 7 | PASS | PASS |
| W0083 | File error/reliability taxonomy | DONE | 7 | PASS | PASS |
| W0084 | Unified cross-platform test report | DONE | 7 | PASS | PASS |
| W0085 | Read-only feature diagnostics | DONE | 10 cases | PASS | PASS |
| W0086 | Static calibration/feature provenance audit | DONE | 8 synthetic | PASS | PASS |
| W0087 | Official one-Pack submission validation contract | IMPLEMENTED | 10 synthetic | PASS | PASS |

W0085 CI run 52295509577 completed successfully: Ubuntu test, Windows test and aggregate report jobs PASS.

W0086 run 52296546808 completed successfully: Ubuntu and Windows tests plus aggregate report PASS.

W0087 records the 25.12.2026 organizer answers and adds a static one-Pack validation contract. Ubuntu and Windows tests PASS in run 52297394651; aggregation is pending. Exact launch-key schema remains open; cross-Pack bonus stays separate.

## Persistent engineering gates

- W0036 remains OPEN: Q40 event-level validation, independent authorized Target path, complete preregistration and measured real compute budget.
- W0045 remains OPEN: Phase-Residual implementation/tests are blocked until W0036 requirements pass.
- No real Pack/Target data, cache rebuild, real training/inference, Source OOF, calibration, evaluation or metrics in W0076–W0086.
- Synthetic tests and static source audits do not establish transfer improvement or official KPI achievement.
- No timestamp-based drift correction; R3–R12 are optional and must be checked for support; environment columns and arbitrary preprocessing filters are allowed by the 25.12.2026 common answers.
- Official one-Pack scoring excludes calibration IDs; other-Pack pair matrices are rejected. The separate cross-Pack bonus is not implemented in the official adapter.
