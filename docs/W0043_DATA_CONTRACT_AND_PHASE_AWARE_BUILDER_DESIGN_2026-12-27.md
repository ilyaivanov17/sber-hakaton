# W0043 — MOX data contract and phase-aware raw-Source builder design

**Date:** 2026-12-27  
**Branch:** `research/exp026-aggregate-review-20261226`  
**Status:** DESIGN ONLY — NOT IMPLEMENTED, NOT PREREGISTERED, NOT AUTHORIZED TO RUN  
**Basis:** W0040 active MOX organizer answers, W0041 phase-aware hypothesis, W0042 PT-005 source audit and W0042-A reuse of pre-existing Source aggregate/cache reports.

## 1. Decision

The project can now define a conservative, evidence-backed **semantic data contract** and a technical design for a separate phase-preserving Source builder. Two protocol gates remain open:

1. The authoritative membership of the organizer-confirmed 1,024 Pack_3 paired core is unavailable locally. The local 1,025-ID roster cannot be silently reduced or relabelled as the official core.
2. Q40 defines prohibited service/gas-replacement/unstable regions qualitatively, but the current PT-005 implementation does not explicitly mask every such event. An event-level eligibility rule must be validated before any features from the new path are used for a target model/demo.

This document does **not** close those gates by inventing IDs, phase aliases or numerical temperature boundaries. It does not authorize code changes, data processing, cache construction, model fitting, inference or Target access.

## 2. Pack_3 paired-core reconciliation

### 2.1 Evidence already available

| Evidence source | Pack_3 count | What it establishes |
|---|---:|---|
| Raw Pack_3 directory, filename inventory | 2,050 files | 1,025 filenames for exp167 and 1,025 for exp168 |
| Local measurement manifest | 1,025 IDs | All listed IDs have `primary_cv_eligible=true` |
| Local strict-sync 1:1 roster | 1,025 pairs | All 1,025 IDs appear in the local pairing roster |
| Local fold assignments | 1,025 unique IDs | All 1,025 IDs appear in the local date-fold roster |
| Historical P5 repeat-0 ID cohort | 1,024 IDs per direction | 35 calibration-pool IDs + 989 evaluation IDs; not an organizer-issued official roster |
| Organizer-confirmed paired-core size recorded in project history | 1,024 pairs | The expected core cardinality, but not its exact ID membership |

The filename inventory is balanced across exp167/exp168. Per experiment, the counts are: air 156; Analyte_1 136; Analyte_2 173; Analyte_3 130; Analyte_4 141; Analyte_5 143; Analyte_6 146. The total is 1,025 files per experiment.

### 2.2 The single disputed membership

The only ID in the local manifest/strict-sync/fold roster but absent from the historical P5 repeat-0 cohort is:

`Pack_3__Analyte_4__20261019_184001`

Both raw filenames exist:
- `exp167_Analyte_4_2026-10-19_18-40-01.csv`
- `exp168_Analyte_4_2026-10-19_18-40-01.csv`

The identifier-only reconciliation reports 3,655 one-to-one matched rows; A coverage 99.9726%; B coverage 100%; phase agreement 99.9176%; Cycle agreement 99.6443%. The separate cadence summary identifies 50 ms median cadence on both sides and in all three UserLabel phases; the normal Pack_3 cohort median is 100 ms. This cadence is an observable difference, **not an established exclusion reason**. The P5 artifact does not document why this ID was omitted.

### 2.3 Roster decision

**Official Pack_3 roster: BLOCKED.**

- Do not infer the official 1,024 IDs by taking the historical P5 1,024-ID subset.
- Do not exclude the disputed ID merely because its cadence is 50 ms.
- Do not include all 1,025 and call them the official core.
- Retain all 1,025 as the current local SourcePlan roster for provenance and diagnostics. Keep the official paired-core membership as a separate unresolved field.
- Before a paired-core experiment or official-coverage claim, require an authoritative 1,024-ID roster artifact or an already recorded organizer-provided membership mapping. Validate it as a set against exp167/exp168 file existence, Pack-local class, strict-sync identity and duplicate-free IDs. Store its source and SHA-256 in the experiment manifest.

If no authoritative roster becomes available, Pack_3 may only be described as a **local 1,025-ID diagnostic cohort**, never as the organizer's 1,024-pair core. The planned cross-sensor OOF comparison remains blocked until its cohort estimand is fixed and is identical for control and candidate.

## 3. Active MOX semantic data contract

The rules below are grounded in the active, project-scoped answer record `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`. They deliberately distinguish confirmed organizer statements from engineering implementation choices.

### 3.1 Identity and label namespaces

| Field | Contract |
|---|---|
| `Pack` | One of Pack_1…Pack_4; never pool local analyte suffixes across Packs |
| `experiment_id` | Canonical available metadata for identifying the sensor type/side used by the file; preserve the original value |
| `sample_id` | Stable Pack-local measurement identity; A/B counterparts must be linked by a separately validated pair roster |
| `run_type` | File-level classification target; canonical classes are `air`, `Analyte_1`…`Analyte_6` |
| `class_label` | Pack-scoped label `Pack::run_type`; do not strip the Pack prefix |
| `UserLabel` | Phase namespace within one measurement, semantically `purge → analyte → air`; it is not the file-level class label |
| `Cycle` | Historical metadata in these experiments; do not use `Cycle=1` as proof of a physical cycle boundary |

The file-level class `run_type=air` and the within-file `UserLabel=air` phase are different concepts and must not be conflated. Some measurements may use air as the analyte class; that does not remove the three-stage phase semantics.

The active MOX answers do not provide a verified mapping from positional aliases such as p1/p2/p3 to physical stage names. Therefore preserve the original `UserLabel`, its normalized semantic value and its observed sequence index. Do not infer a p1/p2/p3-to-UserLabel mapping from the order of function arguments or from array positions.

Every dataset, metric row and confusion matrix must carry explicit Pack-specific `class_order`: `Pack_n::air, Pack_n::Analyte_1, …, Pack_n::Analyte_6`.

### 3.2 Phase segmentation and V-sweep selection

- Use `UserLabel` to identify semantic phase blocks when present and valid.
- Use the measured temperature profile, peaks and trough topology to locate and validate the informative cooling/heating sweep **inside** each semantic phase block; do not rely solely on UserLabel.
- A valid candidate sweep is one coherent high-temperature → cooling → trough → heating → high-temperature V, with both legs joined by the same measured trough. Do not splice a cooling leg and a heating leg from different thermal cycles.
- An unknown phase, contradictory phase order, ambiguous thermal topology, missing shared trough or incomplete leg fails closed for target-feature eligibility. Preserve the reason in an audit record; do not silently relabel or repair it.
- A temperature profile alone must not be used to guess the chemical/file class.

### 3.3 Q40 service-zone eligibility

The active organizer statement is qualitative but explicit: gas-replacement intervals, approximately 300 °C service holds, short service loops/transitions (including the described high→295→300→high pattern) and other unstable service regions must not enter target-model or final-demo features. They may be retained in separate research diagnostics.

The feature contract must distinguish two different observations:

1. **Normal crossing:** a continuous, informative monotonic cooling or heating leg may pass through approximately 300 °C. Do not blanket-delete every sample in a fixed 295–305 °C band.
2. **Service event:** a dwell/hold, reversal loop, gas-replacement transition or unstable non-V segment is a separate event and must be excluded from target features, including its event interval and any event-boundary samples that cannot be assigned confidently to the V sweep.

A future builder must create an explicit per-timestamp `target_eligible_mask` before filtering/interpolation. It must record service-event start/end and exclusion reason. If a segment cannot be distinguished reliably between a normal crossing and a service event, fail closed for that phase/file instead of passing uncertain points into the target feature tensor.

The frozen PT-005 `295–305 °C / 2.5 s` rule is an engineering diagnostic only. It is not an organizer-approved numeric definition of a service event and is insufficient on its own because it only rejects a long contiguous dwell; it does not explicitly mask every short transition. No new numeric detector threshold is approved by W0043. Any numerical detector must be derived from documented Source evidence, tested against labelled normal-V and service-event examples, and shown not to remove normal monotonic crossings. If that distinction cannot be validated, the data-eligibility gate stays closed.

### 3.4 Temperature support, ADC and channel validity

- Use measured temperature support only. No extrapolation beyond observed phase/leg/channel support.
- For comparisons between sensors, report the actually observed common temperature support; do not fabricate unmeasured high-temperature response.
- The active MOX answers specify no universal numeric lower-temperature cutoff. Do not invent a 200 °C truncation. A measured point in the trough region is not excluded merely because it is below 200 °C; it remains eligible only when it belongs to a validated informative V leg and passes the physical, ADC and channel masks.
- ADC overrange/censored resistance is missing, not a physical plateau or an imputed constant. Unavailable R11/R12 remain missing. Structural absence, ADC censoring, invalid values and interpolation support must remain distinguishable in masks/reason codes.
- Do not replace missing sensor values with physical zero. Do not interpolate/extrapolate through unsupported intervals.

### 3.5 Duplicates and acquisition cadence

- Organizers allow duplicate rows in Pack_2/Pack_3 to be removed. Deduplication must be deterministic and auditable: record original row count, removed duplicate count, retained row key and policy version. Conflicting duplicate observations must not be silently averaged.
- Preserve original Timestamp values and native acquisition cadence. Derive filter sampling rate per semantic phase from its median positive Timestamp delta, as the frozen PT-005 v2 path does.
- Do not globally force Pack_3 to 10 Hz: the disputed 50 ms pair is a known exception while most Pack_3 phase files are 100 ms. Do not resample/downsample merely to simplify the cache. If later common-frequency conversion is proposed, specify anti-alias filtering, phase/mask propagation and a distinct fingerprint before implementation.
- A and B are the project's current transfer sides. Use the existing experiment-ID mapping; do not claim they correspond to a confirmed physical chip/bench identity beyond the available organizer metadata.

## 4. Separate raw-Source phase-aware builder — design

### 4.1 Immutable input and provenance

The builder is a new, separately versioned Source-only path. It reads only Source files selected by the frozen SourcePlan and the explicitly locked cohort. It must not read Target files, Target labels or Target-derived statistics. Its cache key must bind:
- source manifest and exact source cohort hashes;
- pair-roster hash (where the experiment requires paired IDs);
- raw file hashes and experiment-ID/sensor identity;
- phase-normalization, temperature-eligibility and service-event policy versions;
- filter/cadence configuration, temperature grid, channel schema and feature-domain choice;
- code revision, Python/PyTorch versions and output tensor/mask schema.

Existing PT-005 cache, fingerprints, checkpoints and outputs remain immutable. The new builder must never write into the existing PT-005 cache directory.

### 4.2 Processing order

1. Read and validate one Source file and preserve its raw hash, original timestamps, Pack, experiment ID, sample ID, file-level class and phase annotations.
2. Apply deterministic duplicate-row handling and the existing ADC/missing-channel semantics.
3. Build semantic phase blocks using UserLabel and corroborate them with the temperature profile/peak.
4. Identify one coherent paired cooling/heating V-sweep within each phase, sharing one measured trough.
5. Produce a timestamp-level service-event/target-eligibility mask. Exclude gas-replacement/service/unstable segments; retain normal monotonic crossings. Ambiguous segmentation fails closed.
6. Apply the same frozen filter family and phase-specific median cadence rule as the PT-005 control. Preserve the timestamps; do not resample.
7. Project only supported, actually measured values onto the same declared temperature grid as the control. No extrapolation; preserve independent support masks.
8. Emit all three phase curves and masks before any compensation. Separately compute the exact PT-005 compensation from those same selected observations for the control branch.
9. Write only local, resumable, fingerprinted Source artifacts plus aggregate audit reports. No raw CSV, cache tensors, checkpoints or sample-level predictions are to be committed to Git.

### 4.3 Tensor and mask contract

Let `P1`, `P2`, `P3` be the pre-air/purge, analyte and post-air/air phase curves in the existing PT-005 pre-compensation feature domain. For each cooling/heating direction, channel and temperature position:

- Persist `phase_curves [3, 2, 17, 100]` and independent `phase_masks [3, 2, 17, 100]`.
- Persist phase/direction temperature-support masks `phase_temperature_masks [3, 2, 100]` and the service/eligibility provenance mask.
- Candidate blocks are: pre-air reference `P1`; analyte response `P2 − P1`; post-air recovery residual `P3 − P1`.
- Derived masks are independent: `M_pre = M1`; `M_analyte = M1 ∩ M2`; `M_recovery = M1 ∩ M3`. A difference is valid only where both operands are valid; unsupported values remain masked, not imputed.
- The phase-aware model input therefore has three distinct masked blocks. The post-air block is never relabelled as a clean-air baseline.
- The unchanged control is the frozen PT-005 three-phase compensation, `(P1 + P3)/2 − P2` under the current configured sign convention, with the original three-way support intersection `M1 ∩ M2 ∩ M3`.

For the primary comparison, the control and candidate must use the exact same measurement IDs and the same target-eligible timestamps/support policy. A sample is not admitted to one branch only because the other branch has a weaker phase mask. If a phase-aware view is partially supported, preserve its per-block mask; sample-level inclusion remains governed by the common preregistered cohort rule. Record both sample-level eligibility and per-channel/per-temperature support.

### 4.4 Required invariants

- Phase sequence is exactly the declared semantic order; original UserLabel and phase index remain recoverable.
- Every cooling/heating leg belongs to one coherent V and shares the same trough index/time.
- Service-event samples cannot be marked target-eligible; normal monotonic crossings are not rejected solely by temperature value.
- All finite-value, ADC, structural-channel and interpolation-support masks are valid and independent.
- PT-005 control reconstructed from the same raw observations matches the frozen PT-005 implementation on a deterministic parity fixture within a preregistered numeric tolerance. A parity failure blocks the experiment.
- Every metric output includes Pack-specific `class_order`, source cohort hash, fold, direction, seed, variant, feature-policy fingerprint and class support.
- The same feature recipe and model contract apply across Packs; class meanings remain Pack-local.

## 5. One comparative Source OOF study — draft only

**Research question:** does preserving the pre-air reference, analyte response and post-air recovery residual as separate masked views improve Pack-local cross-sensor Source OOF classification over PT-005 compensation, under identical eligible measurements and a matched compute budget?

Proposed comparison:
- Variant A: PT-005 compensation recomputed from the same raw observations and new, common Q40-eligible sample/time mask. This is the control for the comparison; the historical cache is a reference/parity artifact, not a substitute if its eligibility support differs.
- Variant B: three-block phase-aware representation from §4, with independent masks.
- Same exact Pack-specific IDs, outer date folds, A→B/B→A directions and seeds in both variants. The existing EXP-025 design used 12 Pack/date folds × 2 directions × 3 seeds = 72 fits per variant; reuse that fold/seed structure only after exact Pack_3 membership and the eligible cohort are fixed.
- Same MLP family and hidden layers (128/64), GELU, dropout 0.20, batch size 128, AdamW learning-rate 0.001 and Source-TRAIN-only normalizer fit. Do not introduce architecture, loss or hyperparameter sweeps.
- Because Variant B has a wider input, equal epochs alone would not prove equal compute. Before registration, define one per-fit compute cap from a measured deterministic pilot (FLOPs or a fixed wall-clock budget), give both variants the same cap, record actual optimizer updates/epochs and stop at the cap. The pilot may validate runtime and parity only; its scores are not GO/NO-GO evidence.
- Outer TEST remains sealed for model selection. Use only Source inner-validation data for any epoch/checkpoint choice. Report the 8 Pack×direction contexts equally weighted, fold-paired differences, per-class recall, air recall, confusion matrices and support; retain each Pack's own ontology.

**Draft decision thresholds (not yet preregistered):**
- GO only if the equal-weight mean cross-sensor Source OOF BACC improves by at least +0.03 absolute over Variant A;
- the candidate improves at least 6 of 8 Pack×direction contexts;
- no Pack×direction context loses more than 0.03 BACC;
- no Pack-local class has a newly introduced zero-recall collapse, and air recall does not materially degrade;
- the paired date-fold result is directionally consistent and all cohort/mask/provenance checks pass.

These are proposed research thresholds for review, not official competition criteria and not authorization to run. The final preregistration must define the exact guardrail aggregation, uncertainty calculation and failure handling before any model sees outer TEST.

## 6. W0036 gates and current blockers

| W0036 gate | W0043 status |
|---|---|
| Decision question | Drafted in §5 |
| Falsifiable mechanism | Drafted: phase-1/phase-3 averaging may suppress a Pack-/sensor-dependent recovery residual |
| Evidence and novelty | Existing W0037/M10, W0042 and EXP-025–028 evidence reviewed; no repeat needed |
| Protocol eligibility | **BLOCKED:** exact Pack_3 1,024-ID membership unavailable; service-event mask not yet validated |
| Validation path | Draft Source date-held-out design; independent authorized Target set not established |
| GO/NO-GO | Draft thresholds only; final rules not preregistered |
| Resource budget | **OPEN:** representative builder/pair-fit runtime must be measured before a bounded full-run cap is approved |
| KPI relevance | Plausible but unproven; Source OOF gain is not Target progress |

Do not register an experiment or assign a new EXP number while any gate remains open. Do not use the historical local Target holdout for iterative model selection. If a genuinely independent, organizer-authorized paired evaluation set is not made available, no unbiased Target claim can be made.

## 7. Five-step plan status

1. **PT-005 audit — COMPLETE (W0042).** Existing cache loses independent phase views; labels pass code-level review.
2. **Data correctness — PARTIAL / BLOCKED (W0042-A/W0043).** Source/cache accounting and all eight seven-class batches pass. Five selector exclusions are accounted. Pack_3 exact official roster remains unresolved; Q40 service-event eligibility is not yet demonstrated.
3. **One phase-aware Source OOF experiment — DESIGN ONLY / NOT AUTHORIZED.** The new builder and comparison protocol are specified at design level; W0036 gates are not all passed.
4. **Remove confirmed limitations — NOT STARTED.** No causal correction has been experimentally validated.
5. **Independent Target evaluation — NOT AUTHORIZED.** No independent, role-authorized evaluation cohort is established.

## 8. Scope and prohibitions

W0043 is a documentation/design milestone only. Inspection was limited to filenames/counts, pre-existing aggregate Source reports, derived cohort/pairing/phase-agreement metadata and tracked code/docs. No raw Source/Target CSV rows, cache tensor, checkpoint, sample-level feature row, prediction or Target label was opened. No new preprocessing code, event detector, feature builder, cache, test, training, inference, calibration, transform fitting or Target operation was run. The existing PT-005 and production M0/PT-004/P8 paths remain unchanged.



## W0044 evidence amendment — Source A-side selector trace audit (2026-12-27)

W0044 subsequently audited all 2,863 existing feature-ready A-side Source files using the frozen PT-005 selector and existing keep-first timestamp policy. Across 8,589 accepted phase windows, every selected window had exactly two monotonic 295–305 °C crossings after the 500 ms rolling median; no within-band reversal was observed and maximum selected-window dwell was 0.703 s. This supports PT-005 selector behavior on the accepted Source A cohort, but it does not provide official Q40 sign-off or prove a complete service-event detector. The engineering 295–305 °C / 2.5 s rule remains non-official.

The owner's extracted local dataset contains 6,021 CSV files and filename sets identical to the earlier extraction; no official Pack_3 roster sidecar is present. Pack_3 remains 1,025 local IDs per side versus the recorded official-core cardinality of 1,024; exact membership remains BLOCKED.

W0044 also found 2,169 later duplicate-timestamp row occurrences with a differing audited `UserLabel` + mean-temperature signature under stable `keep_first` accounting. The count is not a unique conflicting-timestamp-group count and does not compare all sensor channels. The deduplication policy was not changed; record this as a data-quality caveat.

Full details and scope limits: `docs/W0044_SOURCE_A_Q40_SELECTOR_TRACE_AUDIT_2026-12-27.md`. Documentation-only validation: `git diff --check` exited 0; no Python suite was needed. This amendment does not authorize implementation, preprocessing changes, cache rebuild, training, inference, Target access or any experiment. W0036's eight gates remain mandatory.


## W0045 strategy amendment — phase-residual model candidate and local Pack_3 decision (2026-12-27)

The owner explicitly confirmed that the local Pack_3 extraction is complete and that **1,025 paired IDs are the working local cohort**. This supersedes any implication that missing official 1,024-ID membership blocks every local Source-only comparison. For a local diagnostic, lock/hash the 1,025 IDs, use the same cohort in control and candidate, retain the disputed ID, and never describe the cohort as the official 1,024-pair core. Official-core membership/coverage remains a separate unresolved claim.

The single design candidate is now specified in docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md: preserve semantic UserLabel phases separately as purge reference, analyte-minus-purge response and post-air-minus-purge recovery residual, with independent masks; compare against PT-005 compensation recomputed from the exact same raw observations. Use the existing mask-aware MLP family; no architecture sweep. The phase mapping comes from semantic UserLabel order, never guessed p1/p2/p3 aliases.

This remains DESIGN ONLY. W0044 supports the frozen selector on accepted Source A windows but does not certify a complete Q40 service-event mask. No independent organizer-authorized Target evaluation set or measured candidate compute cap is established; final preregistration is incomplete. W0036 hold remains in force: no implementation, training, inference, cache build, Target access or experiment is authorized.

A read-only code-compatibility review subsequently confirmed that the current `MLPClassifier`, tensor validators, normalizer and `train_source_model` are hard-coded to the baseline `[N,36,100]` feature plus `[N,2,17,100]` mask interface. The draft phase input is 20,400 values (three `[2,17,100]` blocks plus three masks) versus 7,000 baseline inputs. Dense-layer forward work is analytically 2.896x higher per sample; this is not a measured compute budget. A separately versioned phase-input contract, normalizer and trainer/model adapter will be required if the design is ever authorized. No implementation or tests were performed; production code remains untouched.

## W0046 organizer Q40 clarification amendment (27.12.2026)

The additional organizer transcript has now clarified the qualitative target-use rule: only the informative V-shaped cooling/heating portions within the semantic `purge -> analyte -> air` sequence may contribute target features/demo. Gas replacement, ~300 °C service holds, short loops such as `390 -> 295 -> 300 -> 390` and other unstable service transitions are excluded. Normal monotonic cooling/heating legs of the valid V-sweep remain eligible when crossing near 300 °C.

The approximate ~175 °C lower setpoint was not always reached and is not a universal numeric cutoff. Exact sample/timestamp/derivative boundaries were not provided. The Q40 semantic rule is therefore clarified, but executable event masking and event-level validation remain open. See `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md` and the W0046 transcript supplement. This supersedes any plan to ask the same broad Q40 question again; it does not authorize feature-builder implementation or an experiment under W0036.
