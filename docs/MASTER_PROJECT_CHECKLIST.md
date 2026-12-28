# MASTER PROJECT CHECKLIST — MOX sensor transfer

**Updated:** 2026-12-28  
**Repository:** \`ilyaivanov17/sber-hakaton\`  
**Working branch:** \`automation/w0076-readonly-quality-gates-20261228\`  
**PR:** #11, Draft, open and unmerged. It is stacked on the earlier PR chain; do not merge it independently.

This is the single project-level checklist. It separates implemented software, validated research evidence, remaining engineering, organizer uncertainties and authorization gates. A synthetic test passing is not evidence of improved real sensor transfer.

## 1. Project objective and fixed task contract

- [x] Build a reproducible PyTorch solution for MOX sensor transfer.
- [x] Preserve the Pack-local seven-class ontology: \`air\`, \`Analyte_1\` … \`Analyte_6\`.
- [x] Keep each Pack's analyte labels semantically local; never pool equal Analyte suffixes across Packs.
- [x] Model both transfer directions A→B and B→A; report them separately.
- [x] Preserve channel-level masks and measured temperature support.
- [x] Treat ADC-censored MOX readings as missing values for that channel, not physical measurements and not automatic whole-file rejection.
- [x] Keep BME optional; pipeline must tolerate absent/all-zero BME.
- [x] Do not extrapolate outside measured temperature support.
- [x] Keep M0 strict zero-shot as the reference; report M1–M5 as distinct operating modes.
- [ ] Verify physical experiment-ID → sensor A/B → chip mapping from our own authoritative source.
- [ ] Verify exact Pack rosters and official membership for every evaluated cohort.

## 2. Organizer protocol and evaluation boundary

- [x] Record that official evaluation input is one Pack with a calibration portion and remaining unlabeled measurements (W0075).
- [x] Record organizer preference to provide all supported operating options and nominate the expected best option.
- [x] Record that cross-Pack synchronized-pair matrices from the other three Packs should not be used in the official Pack-k path; this was also discouraged in the newly supplied cross-team answer.
- [x] Record that both A→B and B→A directions are part of the shared cross-team clarification; preserve both in internal testing.
- [x] Record that explicit launch by a key was accepted for the other team; do not treat its exact CLI key syntax as a project-specific mandate.
- [x] Keep the newly supplied 25.12.2026 answers marked as cross-team/common context, not our team's own questions or an authorization to access other data.
- [x] Record that launch mode must be selected by an explicit key; exact project key schema remains open.
- [x] Record both A→B and B→A directions for every Pack.
- [x] Record calibration/evaluation separation: same-Pack calibration files are excluded from BA (14 of 100 leaves 86 scored in the stated example).
- [x] Record composition guidance: mostly air + a few measurements of 1–2 analytes; avoid two examples of every analyte.
- [x] Record conditional R3–R12 availability, allowed environment columns, flexible filtering and no time-based drift correction.
- [ ] Finalize exact launch-key schema and required mode arguments.
- [ ] Confirm official BA1/BA2 score aggregation and whether held-out sensor-1 BA1 is included.
- [x] Calibration examples are excluded from BA; 14/100 leaves 86 evaluation rows in the stated example.
- [x] Organizer composition preference is predominantly air plus a few measurements of 1–2 analytes; no fixed quota was stated.
- [ ] Confirm exact calibration count/composition for each mode beyond this guidance.
- [ ] Confirm whether the extra 13-class Pack is available to our team and whether tuning/model selection on it is allowed.
- [ ] Confirm physical chip mapping and whether the two-chip dataset promised by organizers has been delivered.
- [ ] Confirm the official per-mode reporting/scoring treatment; never invent aggregation.

## 3. Data quality, physics and feature eligibility

### Implemented software

- [x] W0076: streaming read-only CSV structural/timestamp/numeric audit.
- [x] W0076: per-file SHA-256, ADC-censor and BME channel inventories, aggregate JSON.
- [x] W0083: stable file-error taxonomy, severity and review disposition.
- [x] W0083: unknown errors fail closed to manual review.
- [x] W0085: read-only [36,100] feature / [2,17,100] mask diagnostics.
- [x] W0085: channel support counts/fractions, finite-value statistics, no/low support and constant-channel diagnostics.
- [x] W0085: shared temperature-support vs per-channel mask consistency checks.
- [x] W0085: no input mutation; synthetic regression coverage.
- [x] W0073/W0046: organizer semantics documented for informative V-shaped cooling/heating sweeps, service-zone exclusion across modalities, and no universal 200°C cutoff.

### Still required

- [ ] Complete sample-level Q40 event annotation and eligibility proof for all three semantic phases: purge → analyte → air.
- [ ] Validate peak → trough → next-peak extrema and service-zone masks across all four Packs and both sensor sides.
- [ ] Independently review annotations; preserve reviewer/adjudication evidence and raw-file/annotation hashes.
- [ ] Validate all channel and BME masks against the same temperature-domain eligibility without collapsing independent channel validity.
- [ ] Establish a reproducible, provenance-bound eligibility artifact; do not use caller booleans to claim Q40 approval.
- [ ] Verify timestamp alignment, duplicate/conflict policy and synchronized A/B pair rosters from authoritative manifests.
- [ ] Confirm the raw-to-feature builder preserves required evidence and does not silently drop unsupported files or channels.
- [ ] Do not rebuild real caches or alter PT-005/M0/PT-004/P8 defaults before the relevant gates are passed.

## 4. Six-stage model roadmap

### Stage 1 — baseline MLP / 1D-CNN

- [x] Existing MLP and mask-aware 1D-CNN implemented.
- [x] Source TRAIN-only normalizer, label contract, checkpoint and inference foundations exist.
- [x] Chronological/date-grouped folds and Source-only validation infrastructure exist.
- [x] Historical EXP-025/026/027/028 evidence audited and recorded.
- [ ] After authorization, run only the preregistered matched baseline comparison needed to close remaining evidence gaps.
- [ ] Report Pack × direction × mode, BACC, Macro-F1, per-class recall, confusion matrix, coverage and uncertainty.
- [ ] Measure actual training/inference wall time, peak memory and artifact size under the competition environment.

### Stage 2 — physical feature engineering

- [x] Existing M8/M10–M22 physical-feature and transfer studies inventoried.
- [x] Q40 semantic rule documented: informative V-shaped sweeps; service/gas-replacement/unstable regions excluded; sub-200°C points are not automatically excluded.
- [x] W0085 read-only tensor/mask diagnostics implemented and cross-platform tested.
- [x] Phase-Residual candidate design documented: purge reference, analyte-minus-purge response, post-air-minus-purge recovery residual with independent masks.
- [ ] Close W0036 Q40 event-level validation and authorization.
- [ ] Only after W0036/W0045 explicitly pass, implement the separately versioned Phase-Residual tensor contract, Source-TRAIN-only normalizer and model adapter.
- [ ] Compare candidate against PT-005 on exactly matched raw rows, sample IDs, eligibility masks, folds and seeds.
- [ ] Reject the candidate if Source OOF does not improve robustly across Pack/direction contexts or harms important class recall.

### Stage 3 — domain adaptation

- [x] Existing CORAL/DANN/M2 and PDS research code inventoried.
- [x] W0061: multi-kernel MMD loss and legacy baseline-MLP adapter implemented with synthetic tests.
- [x] W0062: pair-ID-aligned symmetric sensor InfoNCE loss implemented with synthetic tests.
- [ ] Add/verify an authoritative synchronized-pair manifest loader with exact ID and timestamp provenance.
- [ ] Implement paired-contrastive trainer integration only after pair provenance and W0036 authorization.
- [ ] Specify and validate Phase-Residual adapters only after Stage 2 eligibility gates pass.
- [ ] Preregister adaptation loss, weights, bandwidth/temperature, seeds, compute limits and success/guardrail criteria.
- [ ] Compare each method to M0 and matched baselines; no method is accepted based on synthetic loss tests alone.

### Stage 4 — few-shot calibration

- [x] Sparse-label calibration split helper and source-initialized head fitting implemented.
- [x] Sparse prototype fallback for classes absent from calibration implemented.
- [x] Calibration/evaluation ID disjointness checks and API separation exist.
- [x] Few-shot head release artifact binds checkpoint, calibration roster and fit-provenance digests.
- [ ] Obtain official calibration count/composition and scoring-exclusion rule.
- [ ] Freeze mode key, calibration roster, class subset, seed and evaluation complement before any authorized fit.
- [x] W0087: static official one-Pack request validator rejects foreign-Pack inputs and cross-Pack pair matrices; calibration/evaluation rosters must partition the Pack roster.
- [ ] Wire the validator into the final executable submission CLI after the official mode-key schema is frozen.
- [ ] Execute calibration only after W0036 authorization; never fit on evaluation labels/features.
- [ ] Verify calibration artifact lineage against actual training invocation, not only caller-attested metadata.

### Stage 5 — ensemble

- [x] Probability-bearing inference result with explicit \`softmax_uncalibrated\` status.
- [x] Exact sample-ID alignment and weighted soft-vote/hard-vote primitives.
- [x] Few-shot and ensemble inference share a label-free result contract.
- [x] Frozen ensemble-weight manifest binds Source validation/OOF digests and member artifact hashes.
- [ ] Generate comparable Source OOF probabilities for candidate members under the same folds/roster.
- [ ] Select weights only on preregistered Source inner-validation/OOF; preserve an outer evaluation.
- [ ] Compare ensemble against every individual member and M0; retain only robust improvements.
- [ ] Do not interpret softmax values as calibrated probabilities without a separate validated calibration method.
- [ ] Freeze weights before any authorized Target evaluation; no oracle or evaluation-label selection.

### Stage 6 — offline finalization and submission

- [x] Baseline offline inference entry point and hash-verified release manifest exist.
- [x] Checkpoint identity checks cover Pack, class order, sensor and preprocessing version.
- [x] Few-shot head can be packaged as a checkpoint-bound release artifact.
- [x] Dependency versions are pinned for the CI environment; Ubuntu/Windows CI exists.
- [x] W0084 emits platform JUnit and unified JSON/Markdown CI artifacts.
- [x] W0087: one-Pack validation contract with explicit mode key, Pack identity, both directions and calibration/evaluation separation.
- [ ] Wire the validation contract into the final executable CLI after the official key schema is finalized.
- [ ] Ensure adapter supports both A→B and B→A and all authorized evaluation modes without mixing metrics.
- [ ] Complete clean offline-machine reproduction using only the final authorized artifacts.
- [ ] Measure deployment latency/memory on the competition hardware; distinguish synthetic smoke tests from measured production runtime.
- [ ] Freeze model card, config, seeds, preprocessing version, release manifest and reproducible training instructions.
- [ ] Prepare final report and concise 1–3 slide presentation with evidence, limitations and per-mode results.
- [ ] Verify no external service/network dependency is required by the submission runtime.

## 5. Research evidence and experiment hygiene

- [x] EXP-025/026 historical Source-only results and provenance are documented.
- [x] EXP-027/028 diagnostic evidence and limitations are documented.
- [x] M23 remains frozen; no unapproved M23/M24+ pooled experiment.
- [x] Experiment passport captures config/input hashes, Git/runtime and REGISTERED_NOT_EXECUTED state.
- [x] CI and PR audits run without touching project datasets.
- [ ] Keep an immutable preregistration for every newly authorized real-data run.
- [ ] Record all four Packs and both transfer directions; report missing contexts explicitly.
- [ ] Preserve negative results and failed hypotheses; no selective reporting.
- [ ] Do not rerun EXP-025/026 or rebuild PT-005 unless a verified input/hash change justifies it.
- [ ] Keep internal BACC separate from official BA until official scoring is confirmed.

## 6. Completed engineering iterations

| Iteration | Deliverable | Status |
|---|---|---|
| W0076 | Read-only raw CSV audit | DONE; Ubuntu/Windows PASS |
| W0077 | Experiment passport | DONE; 5 synthetic tests; Ubuntu/Windows PASS |
| W0078 | PR change audit | DONE; 7 synthetic tests; Ubuntu/Windows PASS |
| W0079 | Organizer-Q&A supplement | Historical documentation pass; provenance clarified in W0081 |
| W0080 | Probability-bearing paired-transfer output | DONE; Ubuntu/Windows PASS |
| W0081 | Cross-team Q&A provenance and applicability | DONE |
| W0082 | Static transfer interface audit | DONE; 7 tests; Ubuntu/Windows PASS |
| W0083 | File error/reliability taxonomy | DONE; 7 tests; Ubuntu/Windows PASS |
| W0084 | Unified cross-platform test report | DONE; 7 tests; Ubuntu/Windows + aggregation PASS |
| W0085 | Read-only feature diagnostics | DONE; 10 test cases; Ubuntu/Windows + aggregation PASS |
| W0086 | Static calibration/feature provenance audit | DONE; 8 synthetic tests; Ubuntu/Windows/aggregation PASS |
| W0087 | Official one-Pack submission validation contract | IMPLEMENTED; 10 synthetic tests; Ubuntu/Windows PASS; aggregation pending |

W0085 CI: [run 52295509577](https://github.com/ilyaivanov17/sber-hakaton/actions/runs/52295509577), Ubuntu PASS, Windows PASS, aggregation PASS.

## 7. Immediate next engineering iterations

- [x] W0086 — static calibration/feature provenance audit; 8 synthetic tests; CI run 52296546808 Ubuntu/Windows/aggregation PASS.
- [x] W0087 — official one-Pack validation contract: explicit mode key, Pack identity, both directions, calibration/evaluation roster separation; 10 synthetic tests; Ubuntu/Windows PASS; aggregation pending.
- [ ] W0088 — clean offline release reproduction and artifact integrity test using synthetic fixtures only.
- [ ] W0089 — Q40 annotation/provenance validation plan and independent review workflow design; implementation remains gated by W0036/W0045.
- [ ] W0090 — final experiment preregistration package: folds, modes, metrics, uncertainty, compute budget, success/failure/guardrails; no real run until approved.

## 8. Open gates — do not bypass

- [ ] W0036: validated Q40 event-level labels and reproducible eligibility mask.
- [ ] W0036: independent organizer-authorized Target evaluation path for any final KPI claim.
- [ ] W0036: complete preregistration of folds, uncertainty, compute budget and success criteria.
- [ ] W0036: measured real execution compute budget.
- [ ] W0045: Phase-Residual implementation/tests remain blocked until W0036 requirements pass.
- [ ] No real Target access, cache rebuild, real training/inference, Source OOF, calibration, evaluation or BACC computation while the applicable hold remains active.
- [ ] No official KPI/0.80/0.90 success claim until independently authorized evaluation exists.

## 9. Additional organizer clarifications (25.12.2026)

- [x] Options (2)/(3): calibration examples come from the same Pack/folder as evaluation and are excluded from BA; 14 calibration files from 100 leave 86 scored files in the stated example.
- [x] Prefer mostly air plus a few measurements of 1–2 analytes; two examples of every analyte are discouraged. No exact universal quota was given.
- [x] Explicit launch key; both A→B and B→A per Pack.
- [x] Official Pack-k path must not use other-Pack synchronized pairs. Separate cross-Pack bonus confirmed for a small number of synchronized pairs from air + 1–2 analytes; numeric cap unspecified.
- [x] R3–R12 may be used if available; check completeness. Environmental temperature/pressure/humidity columns may be used.
- [x] No timestamp-based drift correction; timestamps remain useful for synchronized-pair matching.
- [x] Any preprocessing filter is allowed; 40 Hz is not mandatory. Temperature range is team choice; Pipeline reference 168–395 °C.

## 10. CI / Git release state

- [x] W0082/W0083 CI run 52293625401: Ubuntu and Windows PASS.
- [x] W0084 CI run 52294581677: Ubuntu, Windows and aggregation PASS.
- [x] W0085 CI run 52295509577: Ubuntu, Windows and aggregation PASS.
- [x] W0086 CI run 52296546808: Ubuntu, Windows and aggregate report PASS.
- [ ] W0087 CI run 52297394651: Ubuntu PASS, Windows PASS; aggregate report pending.
- [ ] PR #11 remains Draft and unmerged; preserve the stacked PR base chain.
