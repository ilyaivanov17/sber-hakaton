# W0079 — Q40 ↔ Phase-Residual provenance binding (28.12.2026)

**Status:** COMPLETE for the software/provenance contract on synthetic fixtures; H1/Q40 real-data validity remains OPEN; W0036 unchanged.
**Scope:** close the W0078 gap where only source path/shape was checked after the aggregate attestation. Bind raw-file/Timestamp/config/Q40-mask/tensor provenance cryptographically, reject unprovenanced legacy PT-005 results and tensor substitution.
**No real data / Target / training / inference / BACC.**

## 1. What was found

W0078's `build_q40_eligible_phase_residual_sample(...)` verified:
- aggregate attestation digest/hashes and identity;
- `feature_ready` and tensor shape/dtype/finite support;
- `source_path` and identity.

It did **not** prove that the tensors were produced from the same raw file/Timestamp axis/Q40 masks/config. Substituting tensors while keeping `source_path` could pass, and a legacy PT-005 result had no Q40 provenance. W0079 closes these gaps with a deterministic rebuild + provenance digest and explicitly records the remaining legacy-builder limitation.

## 2. Implementation

### 2.1 Builder provenance fields

Minimal provenance fields added to the existing research builder (production M0/PT-004/P8 untouched):

- `src/torch_native/preprocessing/pipeline.py`: `_SweepCurve` records the selected raw sweep `source_start_timestamp_ms` / `source_stop_timestamp_ms`.
- `src/torch_native/phase_residual_builder.py`: `PhaseResidualBuildResult.selected_sweep_bounds` is a tuple of `(phase, direction, start_timestamp_ms, stop_timestamp_ms)` for the six phase/direction sweeps; empty for failed/legacy results.
- Existing builder defaults and feature values are unchanged. A result without `selected_sweep_bounds` is legacy/unprovenanced and is rejected by the W0079 binder.

### 2.2 Provenance module

New file: `src/torch_native/phase_residual_provenance.py`.

Types:
- `PhaseResidualProvenance`: schema/validator/builder-contract/mask-mapping versions, `Q40FileIdentity`, Q40 aggregate digest, raw-file SHA-256, combined Timestamp-axis SHA-256, feature-build config digest, builder config fingerprint, source relative path, grid SHA-256/policy, source Q40 masks digest, grid-mapped masks digest, six selected sweep bounds, eight tensor digests, canonical provenance digest.
- `Q40ProvenanceBoundPhaseResidualSample`: identity, attestation, provenance, build result, `q40_status=Q40_ANNOTATION_CONSISTENT`, `target_feature_eligible=False`.
- `Q40PhaseResidualProvenanceResult`: fail-closed status (`Q40_UNVERIFIED` / `Q40_ANNOTATION_CONSISTENT`), detailed reason codes, optional provenance/sample.

Public API:
- `build_q40_provenance_bound_phase_residual_sample(raw_csv_path, config, *, pack, sensor, attestation, build_result=None, allowed_root=None)` — validates aggregate, checks pack/sensor/path, reads raw bytes for SHA-256, normalizes synthetic/authorized raw CSV, verifies Timestamp axes and config grid, deterministically rebuilds with the existing builder, compares submitted result, maps Q40 masks, and emits provenance.
- `verify_phase_residual_provenance(provenance, *, attestation, build_result, allowed_root=None)` — re-verifies digest, attestation binding, tensor digests, selected bounds and config fingerprint.
- `compute_phase_residual_provenance_digest(...)`.

### 2.3 Binding steps

1. **Attestation:** run full W0078 `validate_q40_aggregate_attestation`; reject unless `Q40_ANNOTATION_CONSISTENT`.
2. **Identity:** require `attestation.identity.pack == pack`, `sensor == sensor`; raw path must match identity under `allowed_root`.
3. **Raw file:** SHA-256 of actual raw bytes must equal `identity.raw_file_sha256`; re-check after normalization for TOCTOU (`RAW_FILE_CHANGED_DURING_BIND`).
4. **Timestamp axis:** normalize raw CSV with the resolved config repair policy; compute per-phase and combined Timestamp-axis digests; require equality with identity/phase attestations and phase axes.
5. **Config/grid:** feature-build config digest binds config fingerprint, builder contract, phase order, mask-mapping policy, config grid and grid policy; require all Q40 phase grids equal the config grid.
6. **Rebuild:** rebuild with `build_phase_residual_sample_pt005`; require `feature_ready` and six selected sweep bounds.
7. **Submitted result verification:** if supplied, reject empty `selected_sweep_bounds` as `LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED`; compare config fingerprint, source path, phase/cycle sequences, selected bounds and all eight tensors (exact dtype/shape/content) against the deterministic rebuild. Substitute tensors/masks with the same `source_path` fail.
8. **Q40 mask mapping:** map Q40 raw Timestamp masks to the selected builder sweeps:
   - every selected raw sample must be Q40 temperature-eligible (`SELECTED_SWEEP_NOT_Q40_ELIGIBLE` otherwise);
   - builder temperature masks must be subsets of the Q40-selected temperature envelope;
   - for each MOX channel R1–R17, builder channel masks must be subsets of the Q40 channel-valid selected temperature envelope;
   - selected sweeps must lie on exact normalized Timestamp axes; Q40 MOX channels must cover R1–R17.
9. **Provenance digest:** canonical JSON + SHA-256 over identity, Q40 aggregate digest, raw/Timestamp/config digests, source and mapped mask digests, selected sweep bounds, tensor digests, mapping policy and versions. No runtime time/UUID/absolute path.

### 2.4 Mapping policy and honest limitation

`MASK_MAPPING_POLICY_VERSION = "q40_selected_sweep_temperature_envelope_v1"`.

- Temporal Q40 eligibility is verified at the raw selected-sweep samples (builder selected bounds are inside Q40-eligible intervals).
- Grid masks are bound as conservative support envelopes: builder temperature/channel masks must be subsets of the Q40-selected temperature/channel envelopes; mapped masks are `builder_mask ∩ Q40_envelope`.
- **Limitation:** the legacy PT-005 builder interpolates raw sweeps onto the 100-point grid with filtering; exact per-grid interpolation-weight ↔ Q40 raw-cell mapping is not exposed by that builder. W0079 therefore does **not** claim exact grid-cell Q40 exclusion; it proves raw selected-sweep eligibility, builder-mask envelope containment, and full tensor/config/Q40 cryptographic binding. A future Q40-aware builder must apply Q40 masks before filtering/interpolation and emit per-grid mapping weights to close this residual gap. This is recorded, not hidden.

## 3. Reason codes (W0079)

`ATTESTATION_NOT_CONSISTENT`, `PACK_MISMATCH`, `SENSOR_MISMATCH`, `SOURCE_PATH_MISMATCH`, `RAW_FILE_MISSING`, `RAW_FILE_HASH_MISMATCH`, `RAW_FILE_CHANGED_DURING_BIND`, `TIMESTAMP_AXIS_MISMATCH`, `PHASE_GRID_MISMATCH`, `FEATURE_BUILD_CONFIG_MISMATCH`, `LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED`, `BUILD_RESULT_UNAVAILABLE`, `BUILD_RESULT_NOT_READY`, `BUILD_RESULT_MISMATCH`, `SELECTED_SWEEP_NOT_Q40_ELIGIBLE`, `SELECTED_SWEEP_BOUNDS_INVALID`, `Q40_MOX_CHANNEL_COVERAGE`, `MAPPED_GRID_MASK_MISMATCH`, `PROVENANCE_DIGEST_MISMATCH`, `INVALID_PROVENANCE_INPUT`.

`target_feature_eligible` remains False; no production policy promotion.

## 4. Adversarial synthetic tests

File: `tests/torch_native/test_phase_residual_provenance.py` — **14/14 passed** (`Ran 14 tests in 73.201s`; synthetic fixtures only).

Covered:
- correct provenance passes (raw/Timestamp/Q40/config/tensors/masks/digests; verify round-trip);
- same `source_path`, substituted feature tensors → reject;
- same `source_path`, substituted residual masks → reject;
- changed Timestamp digest → reject;
- changed raw-file SHA-256 → reject;
- changed Q40 aggregate digest → reject;
- changed feature-build config → reject;
- changed temperature-grid mask after mapping → reject;
- foreign Pack/sensor attestation → reject;
- reuse of attestation with another build result → reject;
- legacy PT-005 result without selected-sweep provenance → reject;
- tampered provenance digest → reject;
- selected-sweep/Q40-mask tamper → reject;
- MOX channel-coverage check present (full coverage enforced in the binder).

No real CSV/annotation/Target/training/inference/BACC; all fixtures synthetic.

## 5. Verification boundary and next step

- W0079 closes the programmatic provenance-binding gap for the existing research builder under the documented envelope-mask policy. It does not close H1/Q40 real-data validity, does not prove real annotation truth/authority, and does not authorize training or Target use.
- W0036 remains active; no owner override.
- Next: W0080 Python 3.12 environment verification, then W0081 source-readiness audit; real Q40 annotation/governance evidence and explicit owner authorization remain prerequisites for any real Source-only run.
