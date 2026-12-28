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
| W0081 | Cross-team organizer Q&A provenance and applicability | DONE | N/A (docs only) | PASS via later run | PASS via later run |
| W0082 | Static transfer CLI/API/CSV contract audit | DONE | 7 added | PENDING | PENDING |
| W0083 | File error/reliability taxonomy integrated into raw CSV audit | DONE | 7 added | PENDING | PENDING |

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

### W0080 — probability-bearing paired-transfer output
- [x] Probability matrix added to paired-transfer result
- [x] Single eval-mode forward pass; softmax probabilities validated
- [x] Predicted class derived from probability argmax
- [x] Per-class probability columns added to transfer_predictions.csv
- [x] Synthetic A→B and B→A checks extended
- [x] CI run 52292115472: Ubuntu PASS, Windows PASS
- [x] Probabilities documented as uncalibrated softmax values

### W0081 — cross-team Q&A provenance
- [x] Record that supplied 25.12.2026 questions belong to other teams
- [x] Separate shared organizer technical clarifications from other-team setup details
- [x] Preserve W0075 one-Pack official evaluation boundary
- [x] Keep sensor map, 13-class Pack and score claims unverified for our project
- [x] Keep BA1 on held-out sensor-1 files open
- [x] Record the additional 28.12 calibration answers as cross-team evidence, not our questions

### W0082 — transfer interface contract audit
- [x] Static AST extraction of CLI flags and choices
- [x] PairedTransferInferenceResult field inventory
- [x] Transfer/source-CV CSV schema extraction and probability column detection
- [x] Documentation coverage checks
- [x] PASS / WARNING / BLOCKED report
- [x] Seven synthetic tests added
- [ ] Ubuntu CI
- [ ] Windows CI

### W0083 — file error/reliability taxonomy
- [x] Stable error codes, severities and advisory dispositions
- [x] Reject vs unreliable vs feature-stage review vs channel-mask distinction
- [x] Integrated taxonomy into read-only CSV audit output
- [x] Per-file diagnostic list and aggregate diagnostic counts
- [x] Explicit ADC-censoring rule: channel-level mask, not whole-file rejection
- [x] Unknown errors fail closed to manual review
- [x] Seven synthetic tests added
- [ ] Ubuntu CI
- [ ] Windows CI

## Next iterations
- [ ] W0084 — unified CI/test report with platform, skips, warnings and artifact references
- [ ] W0085 — read-only synthetic feature diagnostics, no Q40/Target integration

## Open organizer questions for our project
- [ ] Is BA1 on held-out sensor-1 files included in the official score?
- [ ] Is the extra 13-class Pack available to our team, and is tuning/model selection permitted on it?
- [ ] Does cross-Pack synchronized-pair calibration apply to our official evaluation, or only to a separate bonus/research demonstration?
- [ ] Exact calibration count/composition and official score aggregation.
- [ ] Confirm physical experiment-ID-to-chip mapping from our own source.

## Standing gates
- [x] No real Pack or Target data used by W0076–W0083
- [x] No real cache build, training, inference, calibration, evaluation, or metric computation
- [x] W0036 remains OPEN
- [x] W0045 remains OPEN
- [ ] No Phase-Residual/Q40 integration until W0036/W0045 requirements pass
