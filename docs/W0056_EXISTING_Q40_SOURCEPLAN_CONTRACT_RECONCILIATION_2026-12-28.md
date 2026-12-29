# W0056 — reconcile W0055 with existing Q40 and SourcePlan structures (2026-12-28)

**Type:** read-only static source/schema review. No code execution.  
**Worktree:** `sber-hakaton-w0047`; branch `research/w0050-shared-organizer-qa-provenance-20261228`; HEAD `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`.  
**Reviewed:** `q40_eligibility.py`, `q40_annotation_review.py`, Q40 JSON schemas, `source_plan.py`, `pt005_source_cache.py`, `pt005_cache_reader.py`, and W0055/W0054 contracts.  
**Not reviewed:** raw measurement files, data manifests as data, cache entries, labels from raw data, annotations as real records, checkpoint files, sample-level features or predictions.

## 1. Executive decision

W0055 should **reuse and compose existing primitives**, not introduce parallel Q40 annotation formats or a second unrelated Source cohort planner.

Two substantial foundations already exist:
1. Q40 has per-file/per-phase annotation objects, exact timestamp mapping, two-review comparison, adjudication binding and strict V-sweep structural validators.
2. The PT-005 Source-cache code already has SourceTrainPlan-based cohort selection, A/B file-task construction, path confinement, raw-file SHA-256, source-cohort/manifest/protocol/config/code fingerprints and integrity checks.

However, neither foundation currently provides the complete W0055 public contract:
- Q40 primitives do not produce one durable, three-phase, raw-file-bound eligibility attestation/mask digest for the phase-residual inference API, and some governance booleans/decision state need an explicit outer gate.
- `SourceTrainPlan` contains IDs and Pack-local labels only; raw A/B paths are mapped by a separate PT-005 source-file-task builder. The candidate builder currently bypasses both and accepts arbitrary path/Pack.
- Existing PT-005 helpers can be reused as a design reference, but do not reuse or mutate the PT-005 cache or treat its features as the new phase-residual artifact.

W0036 remains active. This audit authorizes no integration or implementation.

## 2. Existing Q40 primitives — reuse map

### 2.1 Annotation model and schemas

Existing files:
- `configs/q40_annotation_manifest.schema.json`
- `configs/q40_adjudication_record.schema.json`
- `src/torch_native/q40_eligibility.py`
- `src/torch_native/q40_annotation_review.py`

Current annotation manifest is schema version 1 and binds one Pack, sensor A/B, measurement ID, semantic phase (purge/analyte/air), raw-file SHA-256, annotation source, reviewer ID, reviewed/complete flags and timestamp intervals in milliseconds. It is intentionally per phase and per sensor/file, not a single three-phase sample bundle.

Existing canonical integrity functions:
- `canonical_q40_annotation_json`
- `q40_annotation_set_sha256`
- `q40_annotation_set_to_dict/from_dict`
- `q40_adjudication_record_to_dict/from_dict`

The annotation digest is a canonical JSON hash of the annotation document, not a raw-file hash. The raw-file SHA-256 is separately stored and identity-checked by the timestamp mapper.

### 2.2 Existing two-review and adjudication behavior

`compare_q40_annotation_sets`:
- requires the two review objects to share Pack/sensor/measurement/phase/raw-file identity;
- requires distinct reviewer ID strings;
- maps both sets against the exact Timestamp axis;
- reports gaps, overlaps, coverage mismatches, label disagreements and disagreement spans;
- exposes `both_full_coverage` and `unanimous`.

`validate_q40_adjudication_record`:
- requires two distinct reviewer IDs and a distinct adjudicator ID;
- binds the adjudication record to both canonical annotation hashes;
- requires final annotation identity to match and final annotation to be reviewed and complete;
- rejects an ambiguous-boundary interval when the decision is marked resolved.

**Important static gaps for a future eligibility wrapper:**
- The comparison's `unanimous` calculation is based on mapped completeness/full coverage/exact agreement; it does not explicitly require each input annotation's `reviewed` flag to be true.
- The adjudication validator does not require both original annotations' `reviewed` and `complete` flags to be true.
- The adjudication validator accepts a structurally valid `decision="unresolved"`; callers must explicitly reject unresolved decisions before eligibility.
- Reviewer/adjudicator IDs are strings and role-distinctness is checked, but real-world identity/authority is not authenticated by these functions or JSON schemas. Schema descriptions explicitly limit themselves to document shape/provenance.

Therefore the future Q40 gate must explicitly require:
1. first and second annotation `reviewed=true` and `complete=true`;
2. independent reviewer IDs;
3. no gaps or overlaps in both source reviews over the declared phase axis;
4. a valid adjudication record with an independent adjudicator and `decision="resolved"`;
5. final annotation `reviewed=true`, `complete=true`, correct identity and no unresolved/ambiguous interval;
6. exact binding of all three semantic phases for the same Pack/sensor/measurement/raw-file hash.

Do not infer reviewer identity or authorization from the string ID alone.

### 2.3 Existing timestamp and V-sweep validators

`map_q40_annotation_set_to_indices` already:
- checks Pack, sensor, measurement, phase and raw-file SHA-256 identity;
- requires exact observed Timestamp boundary matches; no nearest-neighbor/tolerance repair;
- rejects invalid/non-monotonic Timestamp axes and unresolved boundaries.

`validate_q40_leg` already:
- requires complete, non-overlapping event coverage;
- admits only informative V-sweep labels matching the declared direction;
- excludes gas replacement, service hold, short transition and unstable events;
- fails closed on gaps, overlaps, ambiguous intervals, non-finite data and non-monotonic thermal legs.

`validate_q40_v_sweep` already:
- requires both cooling and heating legs to pass;
- requires exact shared trough timestamp and temperature;
- rejects half-cycles.

These functions explicitly describe structural eligibility **under supplied annotations**, not organizer-certified event truth. Strict monotonicity is an engineering validator rule and may reject noisy sweeps; it is not an organizer-specified threshold.

### 2.4 Q40 pieces still missing

No existing object currently aggregates the three phase-level annotation/review/adjudication records into a single inference-ready attestation. The existing V-sweep result exposes masks, but no persistent policy-bound attestation object or canonical digest of the final combined timestamp eligibility mask is emitted by the current public path. There is also no explicit Q40 policy-version field in the schema-v1 annotation manifest.

**W0055 integration should add only the missing wrapper/aggregate contract**, not replace Q40AnnotationSet, event interval enums, canonical annotation hashing, comparison or adjudication formats. The wrapper must bind the policy/validator version and the final exact mask digest to all three phase records and the raw file.

## 3. Existing SourcePlan and raw-file task primitives — reuse map

### 3.1 What SourceTrainPlan actually contains

`src/torch_native/source_plan.py` defines immutable `SourceTrainPlan` with:
- Pack and plan ID;
- ordered Source TRAIN sample IDs and Pack-scoped class labels;
- optional fold ID and held-out date;
- source descriptor and derived Pack-local class order.

It enforces non-empty aligned ID/label sequences, unique sample IDs, Pack-scoped labels and all seven classes.

It does **not** contain raw file paths, sensor A/B identity, raw-file SHA-256, manifest SHA-256 or per-file task records. It is a cohort/label plan, not a raw-file manifest. W0055's phrase "SourcePlan record" must not imply that these file-level fields already exist on SourceTrainPlan.

### 3.2 Existing PT-005 Source file task builder

`src/torch_native/preprocessing/pt005_source_cache.py` already composes the required foundations:
- reads the measurement manifest and competition protocol;
- selects primary-CV Source rows and derives a `SourceTrainPlan`;
- maps each Source sample ID to `file_A` and `file_B`;
- emits one task per Pack/sample/sensor with a deterministic task key, Pack, sample ID, Pack-local class label, sensor, relative path and resolved source path;
- uses `resolve_relative_under` to reject absolute paths, traversal and paths resolving outside the Source root;
- uses `sha256_file` to hash raw files;
- builds a run fingerprint containing measurement-manifest SHA-256, protocol SHA-256, source-cohort digest, preprocessing config, source file task count, code hashes and Python/PyTorch versions;
- records raw-file SHA-256 in each processing record and validates cache/run integrity.

The existing task is a plain mapping, not a typed immutable SourceFileRecord, and the SourceTrainPlan remains a separate object. A future candidate builder should consume a validated task derived from the same locked Source cohort (or a new typed wrapper around it), rather than inventing a parallel cohort selector.

### 3.3 Reuse boundary

Reuse these concepts/functions as appropriate:
- `SourceTrainPlan` for Source TRAIN IDs and Pack-local labels;
- `build_source_file_tasks` for A/B raw-file mapping from the measurement manifest and protocol;
- `resolve_relative_under` for Source-root path confinement;
- `sha256_file` for raw-file identity;
- `canonical_sha256` and the existing run-fingerprint composition pattern for deterministic manifest/cohort/config/code identity.

Do not:
- pass a Target row or arbitrary user path to the candidate builder;
- assume SourceTrainPlan alone proves file membership;
- use PT-005 feature tensors as a substitute for raw phase curves;
- write phase-residual outputs into the existing PT-005 cache;
- change or rebuild the PT-005 cache as part of this design review.

A future typed Source file record should bind the SourceTrainPlan ID/label to exactly one A/B file task, source-manifest/protocol hashes, canonical relative path, expected raw-file SHA-256 and task key. The candidate builder must validate the record before reading.

## 4. Corrected W0055 contract language

Apply these clarifications to W0055:
- **Q40:** reuse the current per-phase schema and validation/review functions; add a three-phase aggregate attestation/mask-digest wrapper. Explicitly enforce original review flags, full coverage/no overlaps, resolved adjudication, final annotation completeness and policy version. Do not claim real-world reviewer authentication from current code.
- **Source files:** use `SourceTrainPlan + validated A/B file task`, not a fictional file-bearing SourceTrainPlan. Reuse the PT-005 task/path/hash/fingerprint pattern, but keep the phase-residual feature output separate from PT-005 cache artifacts.
- **Checkpoint:** include hashes/IDs of the exact aggregate Q40 attestation and source task/cohort/fold/protocol, in addition to the W0055 model/config provenance fields.
- **No new parallel annotation schema or cohort-selection implementation** unless a future review proves the existing one cannot represent an authorized requirement.

## 5. W0056 disposition

| Requirement | Existing foundation | Remaining gap |
|---|---|---|
| Per-file raw SHA-256 binding | Q40 schema + PT-005 source task/cache code | Candidate builder must verify and bind the hash |
| Timestamp-exact annotation mapping | Q40 eligibility mapper | Aggregate all three phases and persist exact combined mask digest |
| Two independent reviews | Q40 comparison | Explicitly require reviewed flags and full coverage |
| Adjudication | Q40 record validator/schema | Require resolved decision and final full coverage in eligibility wrapper |
| Reviewer authenticity | None | External governance/authorization evidence; IDs alone are insufficient |
| Source cohort | SourceTrainPlan | File/sensor mapping is a separate task; compose both |
| Path confinement | PT-005 resolve_relative_under | Reuse for candidate raw builder |
| Cohort/config/code fingerprint | PT-005 run fingerprint | Extend with candidate/Q40/fold/preregistration provenance |
| Inference eligibility boundary | None in W0047 public inference | Add typed aggregate attestation and hard-fail checks in a future authorized revision |

## 6. W0036 and scope

W0036 remains active; no gate is passed by W0056. H1 still lacks a real, credible, independently reviewed and cross-Pack/both-sensor annotation corpus. H2 independent Target authorization/cohort remains unavailable. H3 final frozen cohort/fold/seed/uncertainty/protocol approval remains partial. H4 measured candidate compute remains blocked pending authorization. Official scoring/information regime and physical ontology/sensor mapping remain unresolved.

This was a static source/schema review only. No code was executed; no tests were run; no raw measurement file, actual data manifest, cache entry, label, real annotation record, checkpoint, sample-level feature or prediction was opened. No preprocessing, training, inference, calibration, Source OOF, Target access, BACC, compute pilot or experiment was performed. No files outside the documentation set were changed.

## 7. Next single action

W0057: produce a compact versioned integration blueprint showing the future call sequence from locked SourceTrainPlan + A/B file task → Q40 three-phase aggregate attestation → phase-residual builder → typed eligible sample → inference/checkpoint identity checks. Documentation only; no code or tests until W0036 is explicitly lifted.
