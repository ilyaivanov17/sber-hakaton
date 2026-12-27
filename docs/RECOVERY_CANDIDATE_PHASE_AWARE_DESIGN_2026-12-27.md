# W0041 — single recovery-candidate design (no execution authorized)

**Date:** 2026-12-27  
**Status:** DESIGN ONLY / NOT PREREGISTERED / NOT AUTHORIZED TO RUN  
**Basis:** W0036 strategy reset, W0037 data/measurement-physics audit, completed EXP-025–028, and the active MOX organizer-answer record `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`.

## 1. Decision

Do not start another descriptive diagnostic, architecture sweep or Target evaluation. The only candidate worth preparing from current evidence is a **Pack-local, phase-aware recovery representation** that retains the analyte response and post-analyte recovery residual as separate measured quantities instead of folding pre-air and post-air into one baseline.

This is a research hypothesis, not a conclusion that the representation will improve transfer.

## 2. Why this candidate, and why only this one

The evidence chain is specific:

- W0037 found that current PT-005 compensation estimates the air reference by averaging phases 1 and 3, then subtracts the analyte phase. This can suppress baseline variation, but it entangles the first and third phases and discards the post-phase residual as a separate signal.
- The M10 phase-sign summary shows that post-purge residual direction varies by Pack and file side. The third phase therefore cannot be assumed to be a clean duplicate of the first phase.
- M10 demonstrated that phase-level information can improve within-sensor discrimination, but its tested representation did not improve strict cross-sensor performance and damaged air recall. Therefore, simply restoring the old 255-feature representation is explicitly rejected.
- EXP-028 shows the cross-sensor failure is present in all eight matched Pack/direction contexts and is highly Pack-, direction- and class-dependent. EXP-027 did not support a universal shift correction.

The candidate targets a concrete information-loss hypothesis; it does not claim to solve all observed class overlap or sensor shift.

## 3. Candidate representation to evaluate later

Keep the existing PT-005 paired V-cycle selection and its mask-aware support handling frozen for the first design comparison. Do not edit the selector or change its thresholds as part of this proposal.

For each eligible channel, direction and temperature position, retain three distinct phase quantities:

1. **Pre-air reference:** phase-1 log-resistance/conductance curve.
2. **Analyte response:** phase-2 minus phase-1 curve, using the existing configured sign convention.
3. **Post-air residual/recovery:** phase-3 minus phase-1 curve, retained independently and never relabelled as clean-air baseline.

The primary candidate tensor is the concatenation of the three phase-derived blocks with explicit per-block masks. The existing compensated analyte block remains the control. Do not average phase 1 and phase 3 in the candidate representation. Do not impute ADC-censored or structurally absent measurements as zero. Do not infer missing support by extrapolation.

A later implementation may include compact phase-level summaries only if they are derived from these same eligible observations and preregistered; no feature fishing or large feature catalogue is proposed.

## 4. Class and model contract

- Preserve seven outputs within each Pack, including `air`.
- Keep `Analyte_i` class IDs Pack-local. Never pool equal suffixes across Packs as chemical identities.
- Use the same feature construction, model family, training recipe and evaluation rules across all four Packs.
- Train/evaluate each Pack using its own class ontology; do not combine chemically unverified labels into a single global chemical classifier.
- Evaluate both sensor-transfer directions separately. Report per-Pack, per-direction and per-class recall/BACC plus confusion matrices.
- Treat BME688 as optional and keep the candidate independent of its presence.

This is a common architecture/pipeline contract, not a claim that one global output head can safely merge Pack-local chemical labels.

## 5. Required source-only validation if the design is later approved

The comparison must be paired and date-held-out, with identical folds, IDs, seeds and training budgets for:

- **Control:** current frozen PT-005 compensated analyte representation.
- **Candidate:** phase-aware three-block representation above.

Primary comparison: cross-sensor Source OOF BACC, equally weighted across Pack × direction contexts. Required guardrails: per-class recall, air recall, same-sensor ceiling, and no context-level collapse. Report uncertainty across date folds; do not treat individual repeated predictions as independent samples.

The hypothesis is falsified if the candidate does not improve the cross-sensor aggregate over the control, if gains are confined to same-sensor evaluation, if any Pack/direction collapse worsens materially, or if air recall degrades. No threshold may be relaxed after results are seen.

This is a proposed validation shape only. Exact thresholds, fold reuse, runtime and artifact lineage must be specified in a separate preregistration before any execution.

## 6. Hard preconditions before implementation or execution

1. Reconfirm the exact PT-005 code/cache/run fingerprints to be used; do not rebuild or mutate existing cache.
2. Establish that the frozen PT-005 selected observations comply with the organizer's confirmed Q40 restriction: only informative V-shaped cooling/heating sweeps; exclude gas-replacement/service regions and the unstable approximately 300 °C hold/transitions. Existing numerical PT-005 selector values are engineering thresholds, not organizer-issued numeric limits.
3. Verify from code and existing metadata that phase-1, phase-2 and phase-3 masks remain independently recoverable for the same selected sweep. If the cache stores only the compensated tensor, stop: do not reconstruct phase values from the compensated result.
4. Verify Pack-local labels end-to-end through dataset construction, loss, metrics and confusion-matrix ordering.
5. Freeze a source-only date-held-out comparison and preregister GO/NO-GO thresholds before compute.
6. Keep the reused local Target holdout out of candidate selection. Any independent Target evaluation requires separate explicit authorization and must be performed once on a frozen candidate.

If any precondition fails, this candidate does not proceed. Do not create an experiment number or start a run to discover whether the preconditions hold.

## 7. Explicit non-goals

- No new global affine/domain-shift correction.
- No cross-Pack chemical pooling.
- No use of post-air as a clean-air reference.
- No architecture/loss/hyperparameter sweep.
- No target adaptation, calibration, pseudo-labeling, threshold fitting or Target-label access.
- No PT-004/PT-005 production changes, cache rebuild or checkpoint promotion.
- No EXP-029 or EXP-030.

## 8. Current decision

**W0041 decision: candidate selected for design review only. No-go for implementation or execution at this checkpoint.**

The next safe task is a read-only source/code/provenance audit of the existing PT-005 artifacts to answer only the preconditions in Section 6, without opening raw Source/Target samples, loading caches, fitting transforms or running inference. If that audit cannot establish phase recoverability and Pack-local label integrity from code/metadata alone, stop and retain the current production baseline.



## W0042 amendment — existing PT-005 cache does not preserve phase views (2026-12-27)

The read-only audit in `docs/W0042_PT005_PHASE_AND_LABEL_SOURCE_AUDIT_2026-12-27.md` resolved the W0041 recoverability precondition: PT-005 constructs separate per-phase curves/masks only as transient local intermediates. `FeatureBuildResult` returns the compensated `[36,100]` tensor and common/intersected masks; the PT-005 cache writer/reader persists and exposes only those tensors plus phase-name metadata. Therefore the proposed phase-aware representation **cannot be built from the existing PT-005 cache**. Do not invert compensation or reconstruct the three phases from cached features.

A future candidate would require a separately versioned raw-Source builder that emits the pre-air, analyte and post-air curves and their masks before compensation, with the current PT-005 cache and preprocessing retained unchanged as the control. This is a design requirement, not authorization to implement or run it.

The same audit finds the current selector is not a demonstrated Q40 PASS: it rejects a prolonged dwell in 295–305 °C but does not explicitly mask every short service-band or unstable-transition sample; its thresholds are engineering values, and below-200 °C eligibility plus physical phase aliases remain unresolved. The Pack-local label code path passes static inspection; future confusion-matrix reports must serialize the explicit Pack-specific `class_order`.

**Status remains DESIGN ONLY.** No experiment, cache rebuild, raw data processing, training, inference, Target access or preprocessing edit is authorized. All eight W0036 approval gates remain in force.

## W0042-A data-contract amendment (2026-12-27)

Existing Source aggregate/cache audits are available and were reused without rerun. They verify 5,736 Source files / 2,868 IDs, 5,731 feature-ready entries, zero raw-hash mismatches, exact prior-feature parity and eight Pack×sensor batches containing all seven Pack-local classes. They also show 5 selector rejections (four Pack_2 A and one Pack_4 A) and a Pack_3 membership ambiguity: local Source/strict-sync/fold manifests contain 1,025 IDs, while the organizer-confirmed paired core is 1,024 and the exact official membership list is unavailable locally.

The 24-group selector diagnostic reports non-zero 295–305 °C dwell in accepted sweeps (maximum 0.703 s) and selected troughs of approximately 172.863–174.201 °C. These aggregate summaries do not classify individual transitions as prohibited service events. Q40 eligibility and Q61 below-200 °C permission therefore remain unresolved; the candidate remains blocked until an authoritative eligible-zone contract is available. Pack-local metrics must include explicit `class_order`.

This amendment does not authorize implementation, raw-file processing, cache rebuild, training, inference or Target evaluation. The existing PT-005 pipeline/cache remains unchanged as the control.


## W0043 amendment — explicit Source data contract and builder specification (2026-12-27)

The W0043 design in `docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md` supersedes this W0041 proposal wherever it lacked precise mask/cohort definitions.

Key design requirements:
- Keep file-level `run_type` separate from within-file `UserLabel`; preserve Pack-local `class_order`.
- Build a new raw-Source path; persist `phase_curves [3,2,17,100]` and independent phase masks, then derive pre-air, analyte-minus-pre and post-air-minus-pre blocks. Do not reconstruct phases from PT-005 cache.
- Q40 event eligibility is event/topology based. Exclude gas-replacement/service/unstable segments; retain ordinary monotonic V crossings through approximately 300 °C. Do not use the current 295–305 °C / 2.5 s engineering diagnostic as official policy and do not erase the entire temperature band.
- The active MOX answers contain no universal numeric lower-temperature cutoff. Do not invent a 200 °C truncation.
- PT-005 compensation must be recomputed as the unchanged control from the same raw observations, same eligible sample/time mask and exact same IDs.
- The Pack_3 official 1,024-ID membership remains blocked; the 1,025-ID local cohort and historical P5 1,024-ID subset are not substitutes for an authoritative roster.

The source OOF comparison's fold/seed and matched-compute design is drafted, but exact GO/NO-GO aggregation and the measured resource cap must be completed in a formal preregistration. W0036 gates remain mandatory. No implementation or run is authorized.
