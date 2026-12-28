# Process automation checklist

**Updated:** 2026-12-28  
**Branch:** `automation/w0076-readonly-quality-gates-20261228`  
**PR:** [#11](https://github.com/ilyaivanov17/sber-hakaton/pull/11) — stacked Draft PR; do not merge independently of its base chain.

| Iteration | Deliverable | Implementation | Synthetic tests | Ubuntu CI | Windows CI |
|---|---|---:|---:|---:|---:|
| W0076 | Read-only streaming raw CSV quality audit | DONE | DONE | PASS | PASS |
| W0077 | Create-only experiment passport registration | DONE | DONE | PASS | PASS |
| W0078 | Automated PR change audit | DONE | ADDED | PENDING | PENDING |

## W0076 — complete

- [x] CSV structure, row width, timestamp and numeric diagnostics
- [x] R1–R17 ADC-censor inventory and BME channel inventory
- [x] Per-file SHA-256 and aggregate JSON report
- [x] Read-only behavior and create-only report output
- [x] Synthetic tests; no real Pack accessed

## W0077 — complete

- [x] M0–M5, Pack, seed and split registration
- [x] Exact-byte config hash and input file SHA-256
- [x] Sanitized configuration values, Git state and runtime inventory
- [x] Create-only manifest; explicit `REGISTERED_NOT_EXECUTED` status
- [x] Five synthetic tests
- [x] Latest cross-platform CI run 52290399812: Ubuntu PASS, Windows PASS

## W0078 — current iteration

- [x] Changed-file inventory from Git base...head
- [x] Explicit protected-path detection
- [x] New public source API discovery using Python AST
- [x] Textual test and documentation reference checks
- [x] Dependency-manifest change detection
- [x] PASS / WARNING / BLOCKED result and exit codes
- [x] Synthetic regression tests added
- [ ] Ubuntu CI
- [ ] Windows CI
- [ ] Record final CI run and outcome

## Standing project gates

- [x] No real Pack or Target data used by W0076–W0078
- [x] No cache build, training, inference, calibration, evaluation, or metric computation
- [x] W0036 remains OPEN
- [x] W0045 remains OPEN
- [ ] Do not implement Phase-Residual/Q40 integration until the independent W0036/W0045 requirements are satisfied
