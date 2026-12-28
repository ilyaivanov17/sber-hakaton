# Process automation and research checklist

Updated: 2026-12-28  
Branch: automation/w0076-readonly-quality-gates-20261228  
PR: #11 — stacked Draft PR; do not merge independently of its base chain.

| Iteration | Deliverable | Implementation | Synthetic tests | Ubuntu CI | Windows CI |
|---|---|---:|---:|---:|---:|
| W0076 | Read-only streaming raw CSV quality audit | DONE | DONE | PASS | PASS |
| W0077 | Create-only experiment passport registration | DONE | DONE | PASS | PASS |
| W0078 | Automated PR change audit | DONE | 7 PASS | PASS | PASS |
| W0079 | Organizer Q&A protocol supplement | DONE | N/A (docs only) | N/A | N/A |
| W0080 | Probability-bearing paired-transfer output | DONE | EXTENDED | PENDING | PENDING |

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
- [x] Create-only manifest; explicit REGISTERED_NOT_EXECUTED status
- [x] Five synthetic tests
- [x] GitHub Actions run 52290399812: Ubuntu PASS, Windows PASS

## W0078 — complete
- [x] Changed-file inventory from Git base...head
- [x] Explicit protected-path detection
- [x] New public source API discovery using Python AST
- [x] Textual test and documentation reference checks
- [x] Dependency-manifest change detection
- [x] PASS / WARNING / BLOCKED result and exit codes
- [x] Seven synthetic regression tests
- [x] GitHub Actions run 52291177873: Ubuntu PASS, Windows PASS

## W0079 — complete (documentation-only)
- [x] Both A→B and B→A transfer directions recorded
- [x] Train/predict interface and optional probability output recorded
- [x] Temperature segmentation preference and label-free filenames recorded
- [x] Arbitrary held-out file selection recorded
- [x] 10/20 Hz sampling and native-cadence default recorded
- [x] Additional 13-class Pack and unresolved tuning permission recorded
- [x] Cross-Pack calibration answer reconciled cautiously with later one-Pack official input
- [x] Unanswered BA1 sensor-1 scoring question retained explicitly
- [x] Worklog, Project Status and Handoff updated

## W0080 — current iteration
- [x] Probability matrix added to paired-transfer result
- [x] Single eval-mode forward pass; softmax probabilities validated
- [x] Predicted class derived from probability argmax
- [x] Per-class probability columns added to transfer_predictions.csv
- [x] Synthetic A→B and B→A checks extended
- [ ] Ubuntu CI
- [ ] Windows CI
- [ ] Record final CI run and outcome

## Open organizer questions
- [ ] Is BA1 on held-out sensor-1 files included in the official score?
- [ ] Is the additional 13-class Pack allowed for tuning/model selection or only final self-check?
- [ ] Does cross-Pack synchronized-pair calibration apply to official scoring, or only a separate bonus/research demonstration?
- [ ] Exact calibration count/composition and official score aggregation.

## Standing project gates
- [x] No real Pack or Target data used by W0076–W0080
- [x] No real cache build, training, inference, calibration, evaluation, or metric computation
- [x] W0036 remains OPEN
- [x] W0045 remains OPEN
- [ ] Do not implement Phase-Residual/Q40 integration until the independent W0036/W0045 requirements are satisfied
