# W0042 — PT-005 phase, cache, labels and Q40 source audit
**Date:** 2026-12-27
**Type:** read-only source/code/provenance audit
**Branch snapshot:** `research/exp026-aggregate-review-20261226` at `f9fbbaea3b7c504da016b7d088572deb36be6ed1`
**PR:** #8, open and unmerged at audit start.
## 1. Executive decision
The W0041 phase-aware candidate cannot be implemented from the existing PT-005 feature cache without information reconstruction. PT-005 constructs separate phase curves and masks transiently, but its public build result and cache persist only the compensated feature tensor and its intersected masks. The separate phase curves are not recoverable from those tensors. **Do not attempt to reverse the compensation or infer the missing phase curves from the cache.**
The Pack-local label contract passes static code inspection from measurement-manifest parsing through the Source plan, PT-005 cache reader, training identity validation and seven-class confusion-matrix computation. This is a code-level PASS only: no raw measurement manifest or sample-level label rows were opened. The confusion-matrix payload does not include an explicit `class_order`; future experiment outputs must serialize it beside every per-class array and matrix.
The PT-005 V-cycle selector is a genuine paired high→low→high selector and rejects a long service-band dwell. However, the current implementation does **not** explicitly remove every service-band or unstable-transition sample from the selected sweeps. It only rejects a candidate when the maximum contiguous dwell in the configured 295–305 °C band exceeds 2.5 s. Therefore current code and its synthetic tests do not establish full Q40 compliance. The numerical selector thresholds are engineering values, not organizer-approved limits; Q61 below-200 °C eligibility is still unresolved.
**Overall:** W0041 phase-cache precondition = **NO-GO from existing cache**; Pack-local label code path = **PASS with reporting caveat**; strict Q40 data eligibility = **NOT PROVEN**. No new experiment, implementation, cache load/rebuild, raw CSV processing, model fit, inference, Target access or test suite was run.
## 2. Scope and evidence boundary
W0042 inspected tracked source code, configuration, tests and documentation/provenance on the branch. W0042-A additionally reused pre-existing local aggregate Source audit JSON reports created on 2026-12-25; those reports were not rerun. No individual Source/Target row or tensor was opened. It did not:
- open or parse raw Source or Target CSV rows;
- open a feature-cache tensor, cache ledger, checkpoint, sample-level feature row or sample-level prediction;
- recompute the PT-005 cache or run fingerprint from local files;
- fit a transform, train/evaluate a model, run inference or access Target;
- modify preprocessing, model code, thresholds or cache contents;
- run unit tests or an experiment.
Consequently, statements about the saved PT-005 cache structure are derived from the tracked cache writer/reader implementation and its declared entry contract, not from opening a local tensor. The local cache-integrity and other Source audit reports were read only as pre-existing aggregate JSON metadata; they were not rerun.
## 3. PT-005 phase flow and information loss
### 3.1 What is constructed
`src/torch_native/preprocessing/paired_vcycle.py` segments the timestamp groups using `UserLabel`, expects the semantic phase order `purge → analyte → air`, and applies the same paired V-cycle selection rule separately within each labelled phase block. The selected cycle is the last qualifying high-temperature run before the global trough and the first qualifying high-temperature run after that trough. Cooling and heating bounds share the selected trough.
For each phase and each direction, `src/torch_native/preprocessing/pipeline.py::_build_phase_curve` constructs a gridded conductance curve with:
- phase values shaped `[17, 100]`;
- a temperature-support mask shaped `[100]`;
- a per-channel feature mask shaped `[17, 100]`.
Thus the builder does have access to phase-specific curves and masks **temporarily during feature construction**. These objects are local intermediates; they are not returned as phase-specific fields in `FeatureBuildResult`.
### 3.2 Where information is collapsed
`src/torch_native/preprocessing/features.py::compensate_three_segments` computes the reference as the mean of the first and third phase curves, then subtracts the middle/analyte curve according to the configured sign. PT-005 uses `air_minus_cycle2`, i.e. `(purge + air) / 2 - analyte` in the current semantic phase order.
The common temperature mask is the intersection of all three phase temperature masks. The channel-level feature mask intersects the phase channel masks, the compensation support and finite-value checks. Unsupported feature positions are zeroed.
The returned `FeatureBuildResult` contains:
- `features`: compensated `[36, 100]` representation;
- `feature_mask`: `[2, 17, 100]` mask for cooling/heating;
- `temperature_support_mask`;
- phase/cycle sequence and diagnostic metadata.
It does **not** contain the separate phase-1, phase-2 or phase-3 curves or their independent masks.
### 3.3 What the existing cache persists
The PT-005 cache worker stores only `result.features` and `result.feature_mask` as tensors. The per-entry payload also stores identity/provenance fields and `phase_sequence`/`cycle_sequence`; these are phase names, not phase signal arrays. The run manifest declares the entry contract as `features [36,100]` and `feature_mask [2,17,100]`.
The cache reader loads and validates those two tensors, then returns a `SourceTrainBatch`. It does not expose independent phase blocks or masks. Therefore:
- Existing PT-005 cache **cannot** support the proposed three-view phase-aware representation.
- Metadata containing the order `purge/analyte/air` does not restore the discarded signal values.
- The compensated tensor is not an invertible record of its three inputs; reconstructing phase 1/2/3 from it would be unsupported.
- A future phase-aware candidate, if later authorized, requires a separately versioned Source-raw-to-feature path that emits the three phase views and masks before compensation. It must leave the existing PT-005 cache and PT-005 control unchanged.
## 4. Pack-local labels: static end-to-end review
| Stage | Code contract | Finding |
|---|---|---|
| Measurement metadata parsing | `source_plan.py::_measurement_record` validates `run_type` against seven canonical classes, constructs `Pack::run_type`, and rejects a conflicting supplied `class_label`. | PASS by code inspection |
| Source plan | `SourceTrainPlan` aligns IDs and labels, requires every label to use the selected Pack prefix and requires all seven canonical classes. | PASS |
| PT-005 task/cache | Tasks carry the Source-plan label; cache records persist it. | PASS |
| PT-005 cache reader | Checks Pack, ID, sensor and exact class-label identity against the supplied Source plan; encodes using `pack_class_order(pack)`. | PASS |
| Training | `train_source_model` requires the canonical Pack-specific order `air, Analyte_1…Analyte_6`; the loss and class weights operate on those seven encoded indices. | PASS |
| Metrics | Confusion-matrix rows are true numeric class IDs and columns predicted numeric class IDs; BACC averages seven class recalls. | PASS with reporting caveat |
**Reporting caveat:** the serialized metric payload contains per-class arrays and a 7×7 confusion matrix but does not embed the class names/order. The mapping is currently implicit in the shared canonical contract. Any next candidate/experiment must write `class_order` explicitly in every run-level metric record and summary to make the output independently interpretable.
**Evidence boundary:** no actual measurement-manifest rows, source labels or cache entries were read. This review verifies the software contract, not the correctness of every real-world annotation or sample-to-chemical assignment.
## 5. Frozen selector and organizer Q40
### 5.1 Frozen implementation
The PT-005 selector implementation/configuration was introduced in commit `e2760795b9c857bfb463c054b46b49f2f7af9828` (2026-12-25 18:40:29 UTC, “Publish PT-005 and EXP-025/026 research handoff”). No later commit touching the PT-005 selector/config/cache code was found in the branch history inspected for this audit.
The config `configs/pt005_paired_vcycle_pipeline.json` declares:
- rolling-median smoothing window: 500 ms;
- high-run temperature: at least 340 °C for at least 2 s;
- peak plateau tolerance: 0.5 °C;
- trough range: 160–200 °C;
- minimum cooling and heating spans: 160 °C each;
- maximum endpoint peak mismatch: 15 °C;
- minimum selected-cycle duration: 25 s;
- trough position: 0.3–0.7 of the selected interval;
- service band: 295–305 °C; maximum contiguous dwell: 2.5 s;
- per-phase cadence derived from median Timestamp delta; no resampling.
These are frozen project engineering settings, **not numeric limits supplied by the organizer**.
### 5.2 What tests establish
The tracked PT-005 unit tests use synthetic temperature sequences. They verify that:
- a long 300 °C service prelude before the main V-cycle can be bypassed;
- a long service hold inside the selected cycle is rejected;
- endpoint mismatch, non-increasing timestamps and too-short fragments are rejected;
- the emitted compensated feature/mask shapes and semantic phase sequence are valid.
This audit only read those tests; it did not execute them. Synthetic tests establish those exact constructed cases, not the absence of all forbidden transition samples in real Pack measurements.
### 5.3 Why Q40 is not a PASS
The selector measures the maximum contiguous time spent in the smoothed 295–305 °C service band and rejects only when it exceeds 2.5 s. It does not produce a per-timestamp service-zone mask or trim short service-band/transition points from the accepted sweeps. The feature builder then processes the full selected index interval. A short passage through the band can therefore remain in a feature curve without failing the dwell test.
The organizer's Q40 answer prohibits service/gas-replacement zones, approximately 300 °C holds and unstable transitions in target-model/demo features. Current code therefore shows useful filtering of some service patterns, but not a proven complete exclusion rule.
There are two further unresolved semantic constraints:
- Q13 establishes the semantic `UserLabel` order `purge → analyte → air`; it does not by itself establish the physical mapping of these names to the organizer's p1/p2/p3 aliases. Do not infer this mapping from argument positions.
- PT-005's base temperature grid starts at 168 °C and its trough can be as low as 160 °C. Q61's permission for below-200 °C points remains unanswered. Current PT-005 features can therefore include values whose competition eligibility has not been confirmed.
**Decision:** PT-005 selector implementation is frozen, but its present behavior cannot be represented as an official Q40 compliance PASS. Do not silently change its thresholds or use the engineering selector values as organizer-approved limits.
## 6. Run/cache provenance available in tracked evidence
The tracked EXP-025 preregistration records:
- PT-005 config fingerprint: `87451a925e42f75970a051b335374fa020c36ae4ae60ddc45356eb99765c0d8d`;
- full PT-005 Source cache run fingerprint: `50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743`;
- recorded cache integrity result: `success=true`, exact parity with the previous 5,736-row Source audit.
The cache run fingerprint implementation binds the PT-005 config, code hashes for the preprocessing/cache/label pipeline, measurement manifest, competition protocol, source cohort, task count, Python version and PyTorch version. The recorded cache report is local/ignored and was not fetched or recomputed here; the fingerprints above are **documentary provenance**, not a fresh integrity verification in W0042.
Key code/config snapshots on branch head `f9fbbaea3b7c504da016b7d088572deb36be6ed1`:
| Path | Blob SHA |
|---|---|
| `configs/pt005_paired_vcycle_pipeline.json` | `7d5413376d5380701891bd823dab5f523dba88fd` |
| `src/torch_native/preprocessing/paired_vcycle.py` | `3bebeb0010472116f1eaa3dbdf5c18bbc41e73a0` |
| `src/torch_native/preprocessing/pipeline.py` | `2609acc9ea20cb53a124760c85abe7da64b5636c` |
| `src/torch_native/preprocessing/features.py` | `b4b45e4453a2e47b2d2e3813914150bca448a8dd` |
| `src/torch_native/preprocessing/pt005_source_cache.py` | `afaaa9bd5d81f166086a6524528190cc5914f5dc` |
| `src/torch_native/preprocessing/pt005_cache_reader.py` | `5a28f51e992b666d073ce92e3631e201593f725b` |
| `src/torch_native/contracts.py` | `d9ae55fc495aed54d224760c85abe7da64b5636c` |
| `src/torch_native/source_plan.py` | `5282fca7d00cc9cd6e9b5a86ec9ddb00dae6715c` |
| `src/torch_native/training.py` | `f3eeb00d673f344db710193fdb94ac8b1f0ab3ed` |
| `src/torch_native/metrics.py` | `40827e773fffa9ee273a8970d0b8cdf63eb5a7cea` |
| `scripts/run_exp025_pt005_pack_local_source_cv.py` | `24fe3ddc99c3ad44cbef8720a81efa1dbe1629ed` |
| `tests/torch_native/test_paired_vcycle.py` | `04256dcb5f1f64c044fce6a83f1f6f1045d9b6c5` |
Related protocol/provenance documents read: `docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md`, `docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md`, `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`, and `experiments/exp028_source_oof_error_decomposition_preregistration.md`. The latter confirm that EXP-025/028 metrics are Source-only diagnostics, not Target BACC or evidence of official 0.90 feasibility.
## 7. Consequences for the five-step recovery plan
1. **PT-005 read-only audit — COMPLETE.** Phase intermediates, result contract, cache writer/reader, frozen selector and label path have been inspected.
2. **Data correctness and eligible-zone review — PARTIAL / BLOCKED.** Pack-local label handling passes at code level. Q40 strict service/transition exclusion is not proven; p1/p2/p3 physical mapping and Q61 below-200 °C eligibility are unresolved. Actual raw sample-level annotation/data audit was not part of this read-only code audit.
3. **PT-005 vs phase-aware Source OOF experiment — NOT AUTHORIZED.** The current cache cannot supply the phase-aware representation. A separate raw-Source feature path, valid physical-zone contract, source-only preregistration, exact fold/ID/seed lock, GO/NO-GO rules and resource budget are required first. W0036's eight approval gates still apply.
4. **Remedy confirmed limitations — NOT STARTED.** No correction can be selected before a valid experiment establishes a causal/operational mechanism.
5. **Independent Target evaluation — NOT AUTHORIZED / SOURCE NOT ESTABLISHED.** The reused local Target holdout must not be used for repeated selection. A genuinely independent organizer-provided set must be confirmed as delivered and authorized for this role; then only one frozen candidate may be evaluated.
No EXP number is assigned by this audit. No code, configuration, model, cache, checkpoint or production path is modified. EXP-029 remains not authorized. The 0.90 BACC remains an ambitious research KPI, not an assured outcome; Source-only BACC must not be presented as Target progress.
## 8. Next permitted decision
Before any new Source experiment, prepare a revised candidate design that:
1. states that the current PT-005 cache is unusable for phase-aware inputs;
2. proposes a separate, provenance-bound raw-Source builder that emits the three phase curves and masks before compensation while retaining PT-005 as the unchanged control;
3. includes a strict, organizer-approved Q40/Q61 eligibility rule and resolves phase alias semantics before feature generation;
4. specifies a self-describing Pack-local class-order contract for metric/confusion outputs;
5. passes all eight W0036 approval gates, including an independent authorized final evaluation source and a bounded runtime/resource plan.
If these conditions cannot be established from available evidence and organizer-approved rules, the candidate remains blocked. No training, inference, cache rebuild, Target operation or preprocessing change is authorized by W0042.

## 9. W0042-A — reuse of existing Source aggregate and cache audits (2026-12-27)

This addendum advances step 2 using only pre-existing aggregate audit artifacts from the local ignored report directory. Their JSON structure, aggregate scalar fields, hashes and per-Pack counts were read. The raw CSVs, sample-level feature row JSONL, cache tensors, individual measurement rows and Target labels were not opened. No preprocessing or audit job was rerun.

### 9.1 Full Source selector and feature audit

The existing full-source reports identify scope as the M13 primary SourceTrainPlan only, both sensor sides, no Target, no training and no cache build:
- Selector audit: 2,868 Source IDs and 5,736 CSV files processed; zero exceptions.
- Feature audit: 2,868 Source IDs and 5,736 files expected/processed; 5,731 files feature-ready, classification-eligible and mask-contract-valid; zero exceptions.
- Pair-level feature readiness: Pack_1 793/793; Pack_2 411/415; Pack_3 1,025/1,025; Pack_4 634/635.
- The five one-sided failures are all on sensor A: four Pack_2 files rejected for `endpoint_peak_mismatch` (two purge, one analyte, one air); one Pack_4 file rejected in analyte/air because the trough is at a phase edge and a qualifying high-temperature run is missing. Their corresponding sensor-B files are feature-ready. All other files pass the frozen PT-005 feature builder.

These exclusions are not evidence that the measurements are scientifically invalid; they are the output of the frozen selector. Do not lower thresholds or manually reinsert them to improve coverage.

### 9.2 Existing cache integrity and Pack-local batch contract

The existing Dec 25 cache audits report:
- 5,736 planned and completed source-file records; 5,731 tensor entries expected and all 5,731 hash-checked/loaded by the independent audit;
- 5,736 raw Source-file hashes checked, zero raw-hash mismatches;
- 5,731 tensor entries checked, no missing/extra records, zero reference-row parity mismatches, exact parity with the prior 5,736-row feature audit;
- four preprocessing workers, 601.92 s cache build, 35.625 s independent integrity audit;
- Target access `none`, training `false`, zero audit errors, `passed=true`;
- the separate cache batch audit validated all 8 Pack×sensor batches, `success=true`.

The batch report stores the exact Pack-scoped orders:
`Pack_n::air, Pack_n::Analyte_1, …, Pack_n::Analyte_6`.
For every Pack and each loaded sensor batch, `all_seven_classes_present=true`. Loaded IDs by Pack/sensor are:
- Pack_1: A 793, B 793 (no exclusions);
- Pack_2: A 411, B 415 (four A exclusions);
- Pack_3: A 1,025, B 1,025 (no exclusions);
- Pack_4: A 634, B 635 (one A exclusion).

This extends the earlier code-only label review to an already-produced aggregate batch audit: the seven Pack-local classes were present in each batch, and the cache reader accepted the Pack-specific class order. It does not independently validate the chemical identity or manual annotation of every source measurement.

### 9.3 Aggregate temperature/service-band observations

The existing full selector audit records phase-level aggregate diagnostics for 24 Pack×sensor×UserLabel groups. Within selected V-cycle intervals:
- the maximum recorded contiguous 295–305 °C service-band dwell across all groups is 0.703 s; the largest group-level 95th percentile is 0.650 s;
- all 24 group summaries report some non-zero time in that band;
- selected trough temperatures span approximately 172.863–174.201 °C across the group-level minima/maxima.

This does **not** prove that every short band crossing is an organizer-prohibited service event: no individual temperature trace or event sequence was inspected. It does establish that accepted sweeps can include brief 295–305 °C passages below the configured 2.5 s rejection threshold. The selector does not explicitly mask those samples, so current Q40 compliance remains unproven. The observed selected troughs are below 200 °C, so Q61 eligibility must also be resolved before claiming target-method compliance.

### 9.4 Pack_3 cohort discrepancy

The existing identifier-only reconciliation report records:
- local measurement manifest: 1,025 Pack_3 IDs;
- local strict-sync roster: 1,025 Pack_3 pairs;
- fold-assignment roster: 1,025 unique IDs;
- all 1,025 marked `primary_cv_eligible=true`;
- the historical P5 repeat-0 evaluation cohort contained 1,024 IDs per direction;
- the report explicitly says the organizer-confirmed exact 1,024-ID core list was not present in the inspected local manifests. Its scope states `target_labels_read=false`.

This is a cohort-membership ambiguity, not evidence that the extra local ID is unpaired. Do not automatically delete it, count it as official, or substitute the historical 1,024-ID evaluation subset for the missing official core list. It must remain a named data-contract blocker for any future Pack_3 full Source/paired experiment.

### 9.5 Local repository state

The Desktop Commander local clone was read-only inspected. It remains on branch `research/exp026-aggregate-review-20261226` at local commit `c3b1653` (W0037); `git status --porcelain` showed 287 untracked entries and zero tracked modifications. The GitHub PR branch has advanced independently through W0042 documentation commits. No fetch/pull/checkout, staging, deletion or local-file modification was performed. Do not pull the remote PR branch into this working tree until the 287 untracked entries have been safely accounted for.

Local aggregate report SHA-256 values:
- `full_source_feature_audit_v2_compact.json`: `0108d5a2438d4233500b07bf136600a95386b65f7312c4592079fd32b7de3d8f`
- `full_source_selector_audit.json`: `1bb32492923c2d4ba8cd4c0b15da4b981c2f1c5fc676dc71242012b8af41d191`
- `pt005_cache_integrity_audit.json`: `eec38a891d1d1ca588b49cc93dcb36107b3787eea435b0809294b9b8648a5e13`
- `pt005_source_cache_integrity_audit.json`: `39af68df2f47828f494420166507c80328b9850010242b5c48d2e10be2453bc6`
- `pt005_source_cache_batch_audit.json`: `2b2449e21383fc62d6fcf74f994ac17d0aa4329abbd838def995ea1b82ebfba6`
- `pack3_pair_cohort_reconciliation.json`: `bef7caf62f8827be6c8e2e9d89c85d8f7de59b112a618410729d2dea1a003edc`

**Step-2 decision:** Source file accounting and saved-cache integrity = PASS according to the pre-existing Dec 25 audits; seven-class Pack-local batch contract = PASS; five selector exclusions = fully accounted; Pack_3 official cohort membership = BLOCKED; exact Q40 short-transition/service eligibility and Q61 below-200 °C permission = NOT PROVEN. Step 2 is therefore **PARTIAL / BLOCKED**, not a blanket data-quality PASS.

## 10. Updated five-step status after W0042-A

1. **PT-005 read-only source audit:** COMPLETE.
2. **Data correctness / eligible-zone verification:** PARTIAL. Existing Source aggregate/cache/batch audits pass for file accounting, integrity and seven Pack-local classes. Pack_3 official core membership and Q40/Q61 eligibility remain blockers; no individual transition traces or manual chemical annotations were re-audited.
3. **PT-005 vs phase-aware Source OOF:** NOT AUTHORIZED. Current cache lacks phase views; Pack_3 membership and eligible-zone contract are not yet resolved; a separate raw-Source builder and all W0036 gates remain prerequisites.
4. **Remedy confirmed limitations:** NOT STARTED; no causal correction is validated.
5. **Independent Target evaluation:** NOT AUTHORIZED; no genuinely independent, role-authorized evaluation set was established.

No new EXP number is assigned. Existing reports were reused; no data processing, cache access/rebuild, model fit, inference, Target operation or code/preprocessing/model/config modification was performed in W0042-A.


## 11. W0043 scope correction — active MOX temperature contract (2026-12-27)

W0043 rechecked the active project-scoped answer record created under W0040. The active MOX record contains Q18–Q34 and Q38–Q59 facts from the two supplied meeting fragments; it does not contain a separate answered MOX item establishing a numeric lower-temperature cutoff. Unanswered rows from the shared multi-participant Q1–Q115 table are archive-only under W0040 and must not be revived as active MOX blockers.

Therefore the earlier W0042 references to the archived low-temperature question identifier are superseded. Do not treat that shared-table row as an active MOX follow-up, and do not invent a 200 °C truncation. Retain physically measured points only when they belong to an informative, validated V leg and pass the ADC/channel/service-event masks. Q22 still requires comparison on actually observed common temperature support with no extrapolation.

W0043 also clarifies that Q40's prohibition is about service/gas-replacement/unstable events, not every ordinary monotonic crossing of approximately 300 °C. The current PT-005 dwell threshold is an engineering diagnostic and does not by itself establish the organizer's qualitative eligibility rule. See `docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md`.

