# W0055 — fail-closed implementation contract for W0047 (2026-12-28)

**Status:** design contract only; NOT approved for implementation or execution. W0036 remains active.  
**Worktree:** `sber-hakaton-w0047`  
**Branch:** `research/w0050-shared-organizer-qa-provenance-20261228`  
**HEAD at start:** `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`  
**Basis:** W0052 preregistration draft, W0054 static audit, W0043 data/builder contract, W0048/W0049 Q40 annotation governance and current W0047 module signatures.  
**Scope:** documentation and design only. No code, tests, data, cache, labels, annotations, checkpoints, predictions or experiment operations.

## 1. Decision and governing principle

W0047 remains a research-only prototype. The next implementation version, if separately authorized, must make invalid provenance or eligibility impossible to silently bypass through the public builder/inference interfaces.

**Fail-closed rule:** missing, malformed, stale, contradictory or mismatched provenance is a hard rejection. It must never be converted into a warning, a permissive default, an all-true mask, a guessed Pack/sensor identity or a best-effort Target prediction.

This document defines acceptance requirements, not a claim that the current code satisfies them. No W0036 gate is passed by writing this contract.

## 2. Contract A — Q40 eligibility attestation

### 2.1 Required conceptual object

A future public inference input must be a typed eligible sample, not a loose tuple of tensors:

`EligiblePhaseSample = (phase_curves, phase_masks, identity, q40_attestation)`

The attestation must bind at minimum:
- schema version and Q40 policy version;
- Pack identifier and physical/experiment sensor-side identifier as established by the approved mapping;
- measurement/sample identifier;
- SHA-256 of the exact raw input file;
- semantic phase order and the exact timestamp-level eligibility-mask digest;
- annotation-manifest digest;
- two independent review-record digests and adjudication-record digest;
- explicit adjudicated status (eligible / ineligible / unresolved);
- coverage/completeness status and the adjudicated timestamp interval/mask scope.

A hash provides integrity linkage; it does not by itself authenticate a reviewer or prove that an annotation is true. Reviewer identity/authority and adjudication provenance must be established by the governed annotation process, not inferred from a hash string.

### 2.2 Validation requirements

Before any feature sample can be marked eligible:
1. Validate the annotation/adjudication schemas and supported policy version.
2. Verify both original review records have `reviewed=true` and `complete=true`, distinct reviewer IDs, and bind to the same Pack, sensor, measurement, raw-file hash and phase.
3. Verify both reviews have full timestamp coverage and zero overlaps; disagreements may proceed only through a valid, independent adjudication whose decision is exactly `resolved`. Reject `unresolved`, missing review flags, incomplete coverage or mismatched annotation hashes.
4. Verify the final adjudicated annotation is `reviewed=true`, `complete=true`, has the same raw-file identity, and contains no unresolved/ambiguous interval. Aggregate all three semantic phases (purge, analyte, air) for the same Pack/sensor/measurement/raw file; reject a missing or mismatched phase.
5. Verify the exact eligible mask is bound to the attestation digest and does not mark adjudicated service/gas-replacement/unstable intervals as eligible.
6. Verify the tensor and mask dimensions, phase order and identity match the attestation.
7. Recompute/verify the mask digest from the actual mask passed to inference; do not trust a caller-supplied digest without checking the object.
8. Reject status unresolved, incomplete, unreviewed, stale-policy or mismatched.

The existing W0048/W0049 primitives should be reused for per-phase mapping, comparison and adjudication. The aggregate attestation is a new wrapper over those existing objects, not a replacement annotation schema. The wrapper must explicitly enforce the review flags and `decision="resolved"`; current validators do not enforce every one of these outer eligibility conditions themselves.

No new numeric temperature cutoff or event detector threshold is introduced here. W0043/W0046 semantics remain: valid informative V-shaped cooling/heating sweep portions may be eligible; service/gas-replacement/unstable transitions and ambiguous boundaries are excluded; normal monotonic crossings near 300 °C are not excluded solely by temperature.

### 2.3 Public inference API behavior

Future public API concept:
- `predict_eligible_phase_sample(model, checkpoint, eligible_sample, expected_task)`
- no public Target prediction function accepts naked phase tensors/masks;
- low-level tensor inference, if retained for unit tests/internal composition, must be private or explicitly marked non-production and inaccessible through the competition inference entry point;
- the API checks checkpoint/sample Pack, source/target sensor direction, preprocessing schema, Q40 policy and raw/mask identity before model execution;
- any absent/mismatched attestation raises a typed hard error and returns no logits.

The current W0047 builder's `Q40_UNVERIFIED` / `target_feature_eligible=false` output must remain rejected. The existing Q40 schemas and validators are per-phase primitives; a new aggregate wrapper must bind the three phases and mask digest, explicitly check reviewed/complete flags and require resolved adjudication. `feature_ready` must never be treated as equivalent to Q40-eligible.

## 3. Contract B — locked SourcePlan and raw-file identity

### 3.1 Builder input

Compose the existing `SourceTrainPlan` with a validated per-sensor raw-file task. `SourceTrainPlan` contains Source TRAIN sample IDs and Pack-local labels; it does not itself contain file paths, sensor identity or raw-file hashes. The existing `build_source_file_tasks` pattern in `pt005_source_cache.py` maps each planned ID to `file_A`/`file_B` and provides the basis for the future typed file record.

The future typed record should bind:
- source-manifest version and SHA-256 plus competition-protocol SHA-256;
- cohort ID and cohort-manifest SHA-256;
- the exact `SourceTrainPlan.plan_id`, Pack, sample ID and Pack-local class label;
- sensor A/B and deterministic task key;
- role/provenance derived from the locked primary Source selection, not caller assertion;
- canonical relative path under one approved Source root;
- expected raw-file SHA-256;
- pair/measurement grouping key where applicable.

Do not claim these file-level fields already exist on `SourceTrainPlan`.

### 3.2 Builder checks

Before parsing:
- validate the measurement manifest/protocol and their frozen digests, then derive the SourceTrainPlan and matching A/B file task;
- require exactly one matching Source file task for the requested Pack/sample/sensor;
- resolve the canonical relative path using the existing `resolve_relative_under` path-confinement pattern and ensure it remains inside the approved Source root;
- reject path traversal, ambiguous duplicate manifest entries, Target-role records and unlisted paths;
- verify the file SHA-256 equals the task's expected raw hash (the PT-005 source-cache pattern hashes files before processing);
- verify Pack/sample/class/sensor identity against the SourceTrainPlan, task and approved identity map.
- bind the task, cohort, measurement manifest, protocol, preprocessing config and code hashes into a deterministic run fingerprint, reusing the existing PT-005 fingerprint pattern where appropriate.

After parsing, verify the file has not changed during the read (or use an equivalent immutable-file guarantee) and retain only non-sensitive provenance hashes/IDs in the output record. Any identity or digest mismatch is a hard failure; no partial feature artifact is emitted.

### 3.3 Cache/artifact identity

Every future Source artifact must bind:
- source-manifest and cohort hashes;
- raw-file hash and record ID;
- pair-roster hash if paired grouping is part of the task;
- Q40 policy and annotation/adjudication hashes;
- duplicate-row policy version;
- feature-builder code revision/hash and full config fingerprint;
- channel schema, temperature grid, filter/cadence and tensor/mask schema versions.

Do not write new outputs into the existing PT-005 cache. Do not commit raw CSV, cache tensors, sample-level predictions or Target artifacts.

## 4. Contract C — checkpoint provenance schema

A future checkpoint schema must be versioned and self-describing. In addition to model weights and normalizer state, require these metadata groups:

| Group | Required fields |
|---|---|
| Task identity | schema version, Pack, exact Pack-local class_order, source sensor side, target sensor side, direction |
| Source cohort | source manifest SHA-256, cohort SHA-256, Source TRAIN ID-manifest SHA-256 |
| Split | outer fold ID, fold-manifest SHA-256, date/grouping policy version |
| Features | builder code revision/hash, preprocessing/config fingerprint, channel/grid/mask schema versions |
| Q40 | Q40 policy version, annotation-manifest hash, review/adjudication hashes, eligibility contract version |
| Experiment | preregistration-manifest SHA-256, candidate/control variant ID, paired run ID, seed |
| Training | model architecture/config, optimizer/training config, fixed epoch or approved stopping-policy ID |
| Compute | approved compute-budget policy ID and actual builder/fit measurement record ID, once measured |

Validation requirements:
- strict schema version and exact required-key set;
- reject missing/extra critical identity fields and unknown schema versions;
- verify expected Pack, class order, direction, sensor sides, preprocessing and preregistration identity at load;
- never load a checkpoint into a task with a different cohort/fold/direction/policy;
- preserve safe tensor-only/weights-only deserialization and atomic write/no-overwrite behavior;
- do not embed raw observations, Target labels, sample-level predictions or private raw paths in checkpoint metadata.

Checkpoint hashes establish artifact identity/integrity; they do not prove that the underlying experiment was authorized. Authorization remains a separate W0036/governance gate.

## 5. Contract D — Source validation and seven-class support

Current W0047 training API requires all seven classes in Source TRAIN and also requires all seven classes when optional Source validation is supplied. The latter may be incompatible with some date-held-out inner splits.

Decision rule for a future preregistered run:
1. Preserve all-seven-class support in Source TRAIN and the Pack-local seven-output class order.
2. Do not weaken outer-test scoring or inspect outer TEST labels to choose epochs.
3. Before any run, determine from authorized aggregate Source metadata whether every proposed inner-validation split has the required seven-class support.
4. If that support is not guaranteed, do not call the current all-seven-class validation path.
5. Select one policy before any outcomes are inspected:
   - **Fixed-epoch policy:** choose the epoch count in the preregistration and use no inner-validation-based epoch selection; or
   - **Separately reviewed validation API:** allow a predeclared validation subset with missing classes, while defining exactly how macro BACC/support and checkpoint selection behave when a class is absent.
6. Never choose between these policies after looking at outer-fold results.

No epoch count is selected by W0055. EXP-025's historical 30 epochs must not be copied automatically to W0047; reuse is permissible only after confirming the model/training configuration and preregistration compatibility. W0052's proposed model settings remain draft until frozen.

## 6. Contract E — measured compute budget

No runtime measurement is authorized under the current W0036 hold. After explicit authorization only, a bounded deterministic pilot must measure separately:
- builder wall-clock time per file and total cohort;
- model fit wall-clock time per fold/seed;
- peak resident memory (and GPU memory only if the approved local environment uses it);
- checkpoint size;
- actual optimizer updates/epochs and early-stop behavior, if applicable;
- machine/software identity and measurement method.

Before the pilot, preregister:
- exact approved pilot cohort and Source-only role;
- builder/control/candidate versions and fingerprints;
- warm-up/repeat policy and measurement statistic;
- maximum wall-clock and memory caps with immediate stop behavior;
- what constitutes a valid parity-only pilot versus prohibited model selection.

The pilot must not be used to select hyperparameters or inspect Target performance. Candidate and control must have a declared matched per-fit budget. Equal epochs alone are not evidence of equal compute. W0045's 2.896× input-width ratio is analytical only and must not be presented as measured runtime.

## 7. Future implementation sequence (not authorized now)

| Order | Change package | Depends on | Completion evidence |
|---|---|---|---|
| 1 | Typed Q40 attestation + fail-closed public inference boundary | Governed real annotations and approved Q40 policy | Positive/negative contract tests; current unverified builder output rejected |
| 2 | Validated Source manifest record + path/hash enforcement | Frozen SourcePlan and approved identity mapping | Unlisted/Target/tampered/mismatched files rejected |
| 3 | Versioned checkpoint provenance schema | Frozen preregistration and manifest schema | Round-trip, mismatch and legacy-schema rejection tests |
| 4 | Freeze training selection policy | Aggregate class-support evidence and preregistration review | Exactly one fixed-epoch or reviewed validation policy |
| 5 | Bounded compute pilot and budget | Explicit W0036 authorization | Reproducible runtime/RAM/size report; matched cap frozen |
| 6 | Integrated candidate-vs-control Source OOF | All applicable W0036 gates passed and preregistration frozen | Paired cohort/fold/seed evidence and all GO/NO-GO guardrails |
| 7 | One independent Target evaluation | Organizer authorization and Source GO | Frozen checkpoints, authorized interface/cohort, one-shot report |

No step can be skipped because an earlier synthetic test passes. No implementation step is authorized by this table.

## 8. Future acceptance-test matrix (design only; tests not run)

| Area | Must accept | Must reject |
|---|---|---|
| Q40 attestation | Complete, correctly bound, adjudicated eligible sample | Missing token; unresolved status; stale policy; raw hash, mask digest, Pack, sensor or sample mismatch |
| Annotation governance | Complete coverage and valid independent review/adjudication chain | Gaps, overlaps, contradictory labels, missing review, invalid adjudication |
| SourcePlan | Exact locked Source record and matching raw hash | Target role, unlisted file, path traversal, duplicate/ambiguous record, changed raw hash, identity mismatch |
| Inference | One eligible file, matching checkpoint/task/direction | Naked tensors through public API; batch-statistic/adaptation path; opposite/mismatched task; Q40-unverified sample |
| Checkpoint | Exact supported schema and matching task/provenance | Missing critical metadata, unknown schema, wrong Pack/class order/fold/direction/Q40/config hash |
| Training policy | Predeclared fixed epochs or reviewed valid Source-only validation | Outer TEST selection, Target fitting, post-result policy switch, invalid missing-class behavior |
| Compute | Approved pilot within caps with full measurement record | Unapproved pilot, budget exceedance, missing measurement provenance, candidate/control cap mismatch |

Tests above are requirements for a future authorized implementation. They have not been created or executed in W0055.

## 9. Relationship to W0036

W0055 closes no hold gate. Current disposition:
- H1 Q40: BLOCKED — no credible complete real event annotation corpus and independent review/adjudication evidence.
- H2 independent Target: BLOCKED — no authorized independent Target cohort/interface.
- H3 preregistration: PARTIAL — candidate design and decision rules drafted, but exact frozen manifests, folds, seeds, uncertainty implementation and formal approval remain.
- H4 compute: BLOCKED — no approved measured candidate runtime/resource budget.
- R1 official scoring/information regime: unresolved.
- R2 Pack ontology and physical sensor identity map: unresolved.
- R4 data contract: exact conflict handling and other executable decisions remain to be versioned after authorization.

W0051 is the complete set of additional organizer answers currently available to the owner. No further recording, written answer or organizer response is being requested in this project iteration. W0051 remains oral/ASR provenance and is not promoted to a formal rule amendment.

## 10. Scope, validation and next action

W0055 is a documentation-only contract design. No code was changed or executed; no tests were run; no raw Source/Target data, cache, labels, annotations, checkpoint, sample-level feature or prediction was opened; no Source OOF, training, inference, calibration, Target access, BACC calculation, compute pilot or experiment was performed. No Git staging, commit, push, PR or merge was performed.

**Next single action:** W0056 — reconcile the W0055 contract against the existing Q40 eligibility/governance and SourcePlan data structures, read-only, to identify exact reusable schemas and avoid duplicating existing validation logic. Do not implement or execute anything while W0036 remains active.


## W0056 reconciliation amendment (2026-12-28)

W0056 identified existing reusable foundations. This contract must be read with `docs/W0056_EXISTING_Q40_SOURCEPLAN_CONTRACT_RECONCILIATION_2026-12-28.md`.

- Q40 annotation and adjudication schemas are already versioned per phase; W0048 exact timestamp mapping/V-sweep validation and W0049 two-review comparison/adjudication are reusable. The future aggregate wrapper must explicitly require both source review flags and completeness, full coverage/no overlaps, a resolved independent adjudication, final complete/reviewed annotation and all three semantic phases. Current validators do not enforce every outer gate (notably review flags and resolved decision) by themselves.
- `SourceTrainPlan` contains IDs and Pack-local labels only. The existing `build_source_file_tasks` pattern maps those IDs to A/B raw paths; `resolve_relative_under`, `sha256_file` and the PT-005 run-fingerprint pattern provide reusable path/hash/provenance primitives. Future candidate code should compose these, not claim file paths/hashes live on SourceTrainPlan or create a parallel cohort selector.
- PT-005 cache artifacts remain separate and immutable; reuse helper patterns only, not PT-005 feature tensors/cache outputs.

This amendment is documentation-only. No code/tests/data/cache/annotation records/checkpoints/predictions were accessed or run.
