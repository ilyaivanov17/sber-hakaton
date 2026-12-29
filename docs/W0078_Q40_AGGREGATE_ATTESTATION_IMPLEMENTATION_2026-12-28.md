# W0078 — Q40 Aggregate Attestation implementation (28.12.2026)

**Status:** COMPLETE for the synthetic/software contract; **H1/Q40 real-data validity remains OPEN / NOT PROVEN**.
**Scope:** compose the existing W0048/W0049 annotation-review/adjudication validators and the W0074 V-sweep/service/channel-mask primitives into one provenance-bound, fail-closed three-phase aggregate attestation and an opt-in Phase-Residual boundary.
**W0036:** unchanged. No real CSV, cache, Target data, Target label, real annotation, training, inference, Source OOF, calibration or BACC was opened/run. All fixtures and tests are synthetic.
**Production:** M0 / PT-004 / P8 / existing checkpoints / preprocessing unchanged.

## 1. Architecture

New module: `src/torch_native/q40_attestation.py`.

The aggregate composes, rather than replaces, existing primitives:

| Layer | Existing primitive reused | Aggregate use |
|---|---|---|
| Timestamp-bound annotation | `Q40AnnotationSet`, `Q40TimestampEventInterval`, `map_q40_annotation_set_to_indices` (W0048) | Each phase has two independent source manifests; exact observed boundaries only; no rounding/tolerance |
| Dual review | `compare_q40_annotation_sets`, `Q40AnnotationAgreementResult` (W0049) | Reviewer distinctness, full coverage/no overlaps, unanimous vs adjudication path |
| Adjudication | `Q40AdjudicationRecord`, `validate_q40_adjudication_record` (W0049) | Third-party adjudicator, resolved decision, exact source hashes, final reviewed/complete annotation |
| V-sweep | `build_v_sweep_mask` (W0074) | Inclusive peak→minimum→next-peak interval; below-200 °C allowed; no fixed cutoff |
| Service-zone exclusion | service mask input + W0074 semantics | Same exclusion applied to all modalities; final temperature mask never includes service samples |
| Channel validity | independent per-channel masks | ADC-censored MOX positions are masked at channel level while temperature positions and other channels survive |
| Grid | declared `temperature_grid_c` + policy | Common grid required across all three phases; no silent interpolation; mismatch fails closed |
| Phase reference | W0043/W0047/W0073 semantics | `purge` = pre-air, `analyte` = analyte, `air` = post-air; ordinary W0074 `analyte - mean(purge, air)` remains separate from the three-block Phase-Residual input `[purge, analyte-purge, air-purge]` |

New read-only helpers added to `q40_annotation_review.py`:
- `Q40AnnotationLabelView` / `q40_annotation_label_view(...)`: exact per-sample label expansion over a supplied Timestamp axis; returns gaps/overlaps instead of repairing them.
- `canonical_q40_adjudication_json(...)` / `q40_adjudication_record_sha256(...)`: deterministic adjudication digest.

### 1.1 File identity

`Q40FileIdentity` binds:
- schema version, Pack ID, measurement/sample ID, sensor side (`A`/`B`);
- canonical relative raw-file path (no absolute path, drive prefix, backslash/`..`/NUL traversal);
- raw-file SHA-256, Timestamp-axis SHA-256, timestamp unit `ms`;
- raw schema version, Q40 policy version, Phase-Residual contract version.

`build_q40_aggregate_attestation(...)` verifies the expected combined Timestamp-axis digest against all three supplied phase axes. It never opens/reads the raw file; raw-file digest is an asserted evidence binding. Path traversal is rejected structurally; when `allowed_root` is supplied, absolute/source paths are checked to stay inside that root.

### 1.2 Three semantic phases

`Q40PhaseInput` is required for exactly `purge`, `analyte`, `air` (in canonical order):
- exact observed Timestamp axis and temperature trace;
- explicit service-zone mask and `(peak, minimum, next_peak)` extrema indices;
- named per-channel validity masks;
- common temperature grid and grid-policy version;
- dual-review/adjudication evidence.

`Q40PhaseAttestation` records:
- phase, timestamp-axis digest;
- review mode (`unanimous` / `adjudicated`), reviewer IDs, adjudicator ID, annotation hashes (first, second, final), adjudication hash;
- final/review evidence objects for independent re-verification of hashes;
- extrema indices, V-sweep mask, service-zone mask, final temperature-eligibility mask, per-channel validity and combined channel masks;
- digests for V-sweep, service exclusion, temperature eligibility, channel validity, channel eligibility, grid; policy and grid-policy versions.

### 1.3 Review/adjudication rules

Both source manifests must:
- share the exact identity (Pack, sensor, measurement, phase, raw SHA-256) with the aggregate and each other;
- have distinct reviewer IDs (case-insensitive);
- have `reviewed=true` and `complete=true`;
- be fully covered without overlaps; every observed sample must map exactly.

Unanimous path:
- `compare_q40_annotation_sets(...).unanimous` must be true;
- no adjudication record is permitted;
- no `AMBIGUOUS_BOUNDARY` intervals; final annotation reviewed/complete;
- final annotation is the first source manifest (deterministic input order).

Adjudicated path:
- disagreement requires a `Q40AdjudicationRecord`;
- adjudicator must differ from both reviewers;
- `decision="resolved"`, non-empty rationale, exact first/second source hashes, final annotation reviewed/complete, same identity, no `AMBIGUOUS_BOUNDARY`;
- final annotation must itself be fully covered without overlaps.

External authority:
- aggregate requires `Q40GovernanceEvidence` with policy version, registry ID, relative registry path, registry SHA-256 and authorized reviewer/adjudicator IDs;
- reviewers and adjudicator must be listed;
- this validates only the supplied reference structure. It does **not** authenticate the registry, reviewers or people; real governance evidence is an external requirement.

### 1.4 V-sweep, service and channel binding

- `build_v_sweep_mask(...)` validates extrema order and temperatures; it does not detect extrema or read raw data.
- In the strict aggregate contract, the annotated `[peak, next_peak]` interval is one coherent informative V-sweep: samples inside it are informative cooling/heating; samples outside are service/exclusion; the trough may belong to either leg, but both legs must be non-empty and monotonic under W0048 `validate_q40_leg`.
- Service-zone mask must equal annotated exclusions and must be False on informative samples. A service-zone sample inside the valid annotated area rejects with `SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION`; an unexcluded outside sample rejects with `SERVICE_ZONE_NOT_EXCLUDED`.
- Temperature eligibility is `V-sweep AND NOT service`; the aggregate explicitly verifies service samples never appear in the final temperature mask.
- Per-channel validity is independent of temperature eligibility. For each channel, `channel_eligibility = temperature_eligibility AND channel_validity`. ADC-censored MOX values are invalid at that channel only; the temperature position and BME688_H remain available. Missing BME688_H is allowed and is not replaced by zeros.
- No extrapolation or silent grid alignment; all three phases must declare the same strictly increasing temperature grid and grid policy.

## 2. Public API (principal)

- `Q40FileIdentity`, `Q40GovernanceEvidence`, `Q40ReviewEvidence`, `Q40PhaseInput`, `Q40PhaseAttestation`, `Q40AggregateAttestation`, `Q40EligibilityResult`, `Q40EligiblePhaseResidualSample`; `Q40AdjudicationEvidence` aliases the existing `Q40AdjudicationRecord`.
- `q40_timestamp_axis_sha256`, `q40_combined_timestamp_axis_sha256`, `q40_temperature_grid_sha256`, `q40_channel_mask_sha256`, `q40_governance_evidence_sha256`.
- `build_q40_aggregate_attestation(identity, phases, governance_evidence, *, allowed_root=None) -> Q40EligibilityResult`.
- `validate_q40_aggregate_attestation(attestation, *, expected_identity=None, phase_inputs=None, allowed_root=None) -> Q40EligibilityResult`.
- `verify_q40_aggregate_digest(attestation)` and `check_q40_aggregate_phases(attestation)` for focused checks.
- `compute_q40_aggregate_digest(attestation)` and `q40_aggregate_canonical_json(attestation)` for deterministic serialization.
- `build_q40_eligible_phase_residual_sample(build_result, attestation, *, allowed_root=None) -> Q40EligibilityResult` — opt-in Phase-Residual boundary.

### 2.1 Result semantics

- Success: status `Q40_ANNOTATION_CONSISTENT`; `annotation_consistent=True`; `phase_residual_input_eligible=True` (full validation only); `target_feature_eligible=False`.
- Failure: status `Q40_UNVERIFIED`; all applicable reason codes; no attestation; `target_feature_eligible=False`.
- `Q40_POLICY_VALIDATED` is reserved and never emitted.
- `target_feature_eligible` is always False in W0078. A project-level policy decision and an authorized independent evaluation path are still required before any competition/Target claim (W0060/W0075).
- The brief `verify_q40_aggregate_digest` / `check_q40_aggregate_phases` helpers report `phase_residual_input_eligible=False`; only full `validate_q40_aggregate_attestation` or build success sets it True.

## 3. Digest contract

`aggregate_digest = SHA-256(canonical_json(payload))`, with sorted keys, compact separators, UTF-8, `allow_nan=False`; no runtime time, UUID, absolute local path or random value is included.

Payload includes:
- aggregate schema version, status, Q40 policy version, validator version, feature-contract version;
- full file identity (Pack, measurement, sensor, relative path, raw SHA-256, combined Timestamp-axis SHA-256, timestamp unit, raw schema/policy/contract versions);
- for each phase in canonical order: phase, timestamp-axis digest, review mode, first/second reviewer IDs, adjudicator ID, annotation hashes (first/second/final), adjudication hash, extrema indices, V-sweep mask digest, service-zone digest, temperature-eligibility digest, channel-validity digest, channel-eligibility digest, grid digest/policy;
- governance evidence digest.

Mask/annotation objects are stored on the runtime attestation so `validate_q40_aggregate_attestation` can recompute annotation, mask, channel and digest relations without raw files. Changing annotation content, reviewer/adjudication evidence, raw-file identity, masks, extrema, grid or policy changes the aggregate digest when a new valid attestation is built. Standalone validation also rejects a stale digest (`AGGREGATE_DIGEST_MISMATCH`), tampered mask digests, channel inconsistencies and foreign identities.

Full semantic revalidation against raw Timestamp/temperature axes is available by passing `phase_inputs=`; without them the attestation verifies its internal evidence/hashes/digest, not the raw trace itself.

## 4. Fail-closed reason codes

Implemented (stable strings; results may contain several):
`RAW_FILE_HASH_MISMATCH`, `TIMESTAMP_AXIS_MISMATCH`, `MISSING_PHASE`, `DUPLICATE_PHASE`, `UNKNOWN_PHASE`, `PHASE_ORDER_MISMATCH`, `REVIEWER_ID_COLLISION`, `REVIEW_NOT_REVIEWED`, `REVIEW_INCOMPLETE`, `ANNOTATION_COVERAGE_GAP`, `ANNOTATION_OVERLAP`, `UNRESOLVED_ADJUDICATION`, `ADJUDICATION_HASH_MISMATCH`, `ADJUDICATOR_ID_COLLISION`, `ADJUDICATION_INVALID`, `SERVICE_ZONE_NOT_EXCLUDED`, `SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION`, `CHANNEL_VALIDITY_MISMATCH`, `PHASE_GRID_MISMATCH`, `AGGREGATE_DIGEST_MISMATCH`, `ATTESTATION_INPUT_MISMATCH`, `GOVERNANCE_EVIDENCE_MISSING`, `GOVERNANCE_EVIDENCE_INVALID`, `REVIEWER_NOT_AUTHORIZED`, `ADJUDICATOR_NOT_AUTHORIZED`, `INVALID_EXTREMA`, `EXTREMA_ANNOTATION_MISMATCH`, `V_SWEEP_LEG_INVALID`, `ANNOTATION_IDENTITY_MISMATCH`, `PATH_TRAVERSAL`, `POLICY_VERSION_MISMATCH`, `CONTRACT_VERSION_MISMATCH`, `RAW_SCHEMA_VERSION_MISMATCH`, `INVALID_CHANNEL_MASKS`, `NO_ELIGIBLE_SUPPORT`, `INVALID_PHASE_INPUT`, `ANNOTATION_REVIEW_INVALID`, `PACK_MISMATCH`, `SENSOR_MISMATCH`, `MEASUREMENT_ID_MISMATCH`, `ATTESTATION_SCHEMA_MISMATCH`, `PHASE_RESIDUAL_BUILD_NOT_READY`, `PHASE_RESIDUAL_TENSOR_INVALID`, `SOURCE_PATH_MISMATCH`.

## 5. Phase-Residual integration boundary

Legacy `phase_residual_builder.py` was **not modified**. Its outputs remain `Q40_UNVERIFIED` / `target_feature_eligible=False`; legacy M0/PT-004/P8 paths remain unchanged.

Opt-in path:
1. build/validate a complete three-phase aggregate attestation;
2. pass it plus an existing `PhaseResidualBuildResult` to `build_q40_eligible_phase_residual_sample(...)`;
3. the wrapper verifies the attestation fully, requires `feature_ready`, matching relative source path/identity, phase tensor shapes/dtypes/finite values, residual mask semantics and non-empty phase support;
4. success returns `Q40EligiblePhaseResidualSample` with `q40_status=Q40_ANNOTATION_CONSISTENT` and **`target_feature_eligible=False`**;
5. failure returns `Q40_UNVERIFIED` with reasons and no sample.

This is an opt-in research gate, not a production promotion and not a Q40 policy decision. A future raw builder must consume a validated aggregate/eligibility object before producing model input; the present legacy builder does not do so.

## 6. Synthetic test results

New file: `tests/torch_native/test_q40_attestation.py` — **28 tests, all passed** (`Ran 28 tests in 0.212s`, Python 3.12.1, torch 2.16.0+cpu; synthetic fixtures only).

Coverage mapping to the required 28 cases:

| Requirement | Test coverage |
|---|---|
| 1 unanimous success | `test_valid_unanimous_path` |
| 2 adjudicated success | `test_valid_adjudicated_path` |
| 3 missing phase | `test_missing_and_duplicate_phase` |
| 4 duplicate phase | `test_missing_and_duplicate_phase` |
| 5 different raw hashes | `test_raw_hash_mismatch`, `test_reviewers_with_different_raw_file_hashes` |
| 6 mismatched Timestamp axes | `test_timestamp_axis_mismatch` (stale identity and shifted phase axis) |
| 7 incomplete annotation coverage | `test_incomplete_annotation_coverage` |
| 8 reviewer collision | `test_reviewer_and_adjudicator_collision` |
| 9 adjudicator collision | `test_reviewer_and_adjudicator_collision` |
| 10 `reviewed=false` | `test_review_flags_reviewed_and_complete` |
| 11 `complete=false` | `test_review_flags_reviewed_and_complete` |
| 12 unresolved adjudication | `test_unresolved_adjudication_and_bad_hashes` |
| 13 bad adjudication hashes | `test_unresolved_adjudication_and_bad_hashes` |
| 14 service-zone overlap with valid area | `test_service_zone_overlap_and_missing_exclusion` |
| 15 service samples absent from final mask | `test_service_samples_never_in_final_masks` |
| 16 ADC sentinel in one MOX channel | `test_adc_channel_censoring_keeps_temperature_and_other_channels` |
| 17 missing BME688_H | `test_missing_bme_is_allowed` |
| 18 invalid extrema | `test_invalid_extrema_and_grid_mismatch`, `test_extrema_annotation_mismatch` |
| 19 differing phase grids | `test_invalid_extrema_and_grid_mismatch` |
| 20 digest change after annotation change | `test_digest_is_deterministic_and_sensitive_to_critical_components` |
| 21 digest change after mask change | same test (channel-mask change) |
| 22 digest change after raw hash change | same test |
| 23 digest change after reviewer/adjudication evidence | same test + `test_digest_changes_after_adjudication_evidence_change` |
| 24 foreign Pack | `test_reuse_for_other_pack_sensor_and_measurement` |
| 25 foreign sensor side | same test |
| 26 path traversal | `test_policy_governance_and_path_fail_closed` |
| 27 wrong Q40 policy version | same test |
| 28 reuse of foreign attestation | `test_foreign_attestation_cannot_enter_opt_in_boundary` + identity reuse test |

Additional tests: phase order, no eligible support, unauthorized reviewer, channel-validity tamper, input rederivation, opt-in boundary, legacy builder remains unverified, tampered digest/phase.

Focused regression: Q40 modules (protocol, eligibility, annotation review, annotation review I/O, attestation) **96 tests passed**, 0 failed. Combined Q40 + Phase-Residual representation/builder suite (7 modules): **108 tests passed, 0 failed, 0 skipped** (`Ran 108 tests in 6.977s`). No real-data test was run.

## 7. Limitations and what remains open

- **Synthetic only:** no real CSV, real Timestamp axis, real Q40 annotations, real reviewer/adjudicator identities, real governance registry or real Pack/sensor validation was opened. Synthetic PASS is not Q40 real-data validity.
- **H1 remains OPEN:** real timestamp-bounded positive and negative Q40 labels, independent review/adjudication, external authority registry and cross-Pack/both-sensor coverage are still required.
- **Governance reference is structural:** SHA-256 and authorized-ID lists are supplied records, not authenticated signatures. `GOVERNANCE_EVIDENCE_MISSING` is enforced, but real authority cannot be proven here.
- **Standalone attestation verification** checks hashes, masks, governance references and digest; full raw-axis semantic revalidation needs `phase_inputs=`.
- **Strict service/annotation binding:** the aggregate requires the V-sweep `[p,q]` to be entirely informative and excludes service/interruption inside it; interrupted sweeps must be re-annotated as separate eligible/ineligible events or rejected. This is deliberately conservative and documented; it is not an organizer-prescribed segmentation rule.
- **Trough ownership:** the trough sample may be annotated cooling or heating; both legs are validated with W0048 `validate_q40_leg`. W0048's shared-trough `validate_q40_v_sweep` remains available for per-leg evidence, but this aggregate uses whole-phase annotation labels.
- **No policy/Target eligibility:** `target_feature_eligible` remains False; W0075 one-Pack input, official calibration/score aggregation, independent Target cohort and W0036 authorization remain external.
- **W0036:** unchanged; no real-data model run, Source OOF, training, inference, calibration, Target access or new BACC was performed.

## 8. Next concrete step

No further organizer question is required. The next safe real step is an **owner-authorized** Q40 annotation/governance pilot (not an experiment): assemble a small real timestamp-bound positive/negative annotation package with two independent reviewers, an adjudication record and a real governance registry reference; run only the attestation validator on that authorized package; then review H1 evidence across Packs and both sensor sides before any Phase-Residual training or Target inference. Without such authorization, keep Q40/H1 OPEN and `target_feature_eligible=False`.
