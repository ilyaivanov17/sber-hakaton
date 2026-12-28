# Process automation and research checklist

Updated: 2026-12-28  
Branch: automation/w0076-readonly-quality-gates-20261228  
PR: #11 — stacked Draft PR; do not merge independently of its base chain.

| Iteration | Deliverable | Implementation | Tests | Ubuntu CI | Windows CI |
|---|---|---:|---:|---:|---:|
| W0076 | Read-only streaming raw CSV quality audit | DONE | DONE | PASS | PASS |
| W0077 | Create-only experiment passport registration | DONE | 5 PASS | PASS | PASS |
| W0078 | Automated PR change audit | DONE | 7 PASS | PASS | PASS |
| W0079 | Earlier organizer-Q&A documentation pass | HISTORICAL; provenance caveat added in W0081 | N/A | N/A | N/A |
| W0080 | Probability-bearing paired-transfer output | DONE | Extended bidirectional synthetic test | PASS | PASS |
| W0081 | Cross-team organizer Q&A provenance and applicability | DONE | N/A (docs only) | N/A | N/A |

## Completed automation

### W0076 — read-only CSV audit
- [x] CSV structure, row width, timestamp and numeric diagnostics
- [x] R1–R17 ADC-censor inventory and BME channel inventory
- [x] Per-file SHA-256 and aggregate JSON report
- [x] Read-only behavior and create-only report output
- [x] Synthetic tests; no real Pack accessed

### W0077 — experiment passport
- [x] M0–M5, Pack, seed and split registration
- [x] Exact-byte config hash and input file SHA-256
- [x] Sanitized configuration values, Git state and runtime inventory
- [x] Create-only manifest; explicit REGISTERED_NOT_EXECUTED status
- [x] Five synthetic tests
- [x] CI run 52290399812: Ubuntu PASS, Windows PASS

### W0078 — automated PR audit
- [x] Changed-file inventory from Git base...head
- [x] Explicit protected-path detection
- [x] New public source API discovery using Python AST
- [x] Textual test and documentation reference checks
- [x] Dependency-manifest change detection
- [x] PASS / WARNING / BLOCKED result and exit codes
- [x] Seven synthetic regression tests
- [x] CI run 52291177873: Ubuntu PASS, Windows PASS

### W0079 — organizer Q&A documentation pass
- [x] Historical documentation retained
- [x] Provenance caveat and applicability boundaries clarified in W0081
- [x] Cross-team questions not attributed to this team

### W0080 — probability-bearing paired-transfer output
- [x] Probability matrix added to paired-transfer result
- [x] Single eval-mode forward pass; softmax probabilities validated
- [x] Predicted class derived from probability argmax
- [x] Per-class probability columns added to transfer_predictions.csv
- [x] Synthetic A→B and B→A checks extended
- [x] CI run 52292115472: Ubuntu PASS, Windows PASS
- [x] Probabilities explicitly documented as uncalibrated softmax values

### W0081 — cross-team Q&A provenance
- [x] Record that supplied 25.12.2026 questions belong to other teams
- [x] Separate shared organizer technical clarifications from other-team setup details
- [x] Preserve W0075 single-Pack boundary for our official evaluation
- [x] Keep sensor mapping, 13-class Pack, 10/20 Hz score claims and seven-class holdout as unverified for our project
- [x] Keep BA1 on held-out sensor-1 files open
- [x] Record no real-data or experiment activity

## Next engineering iterations
- [ ] W0082 — executable contract consistency audit: compare CLI/API schemas, docs and output columns
- [ ] W0083 — standardized file-level error and reliability taxonomy
- [ ] W0084 — unified CI/test report with platform, skips, warnings and artifact references
- [ ] W0085 — read-only feature diagnostics on synthetic fixtures, with no Q40/Target integration

## Open organizer questions for our project
- [ ] Is BA1 on held-out sensor-1 files included in the official score?
- [ ] Is the extra 13-class Pack available to our team, and is tuning/model selection permitted on it?
- [ ] Does cross-Pack synchronized-pair calibration apply to our official evaluation, or only to a separate bonus/research demonstration?
- [ ] Exact calibration count/composition and official score aggregation.
- [ ] Confirm the physical experiment-ID-to-chip mapping from our own source, not another team's table.

## Standing project gates
- [x] No real Pack or Target data used by W0076–W0081
- [x] No real cache build, training, inference, calibration, evaluation, or metric computation
- [x] W0036 remains OPEN
- [x] W0045 remains OPEN
- [ ] Do not implement Phase-Residual/Q40 integration until independent W0036/W0045 requirements are satisfied


## W0082 — transfer interface contract audit
- [x] Static AST extraction of CLI flags and choices
- [x] PairedTransferInferenceResult field inventory
- [x] transfer_predictions.csv and source_cv_predictions.csv schema extraction
- [x] Dynamic per-class probability column detection
- [x] Documentation coverage checks
- [x] PASS / WARNING / BLOCKED report with exit codes
- [x] Seven synthetic tests added
- [ ] Ubuntu CI
- [ ] Windows CI
