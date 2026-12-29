"""W0079 — cryptographic Q40 provenance binding for Phase-Residual builder output.

This module binds a deterministic Phase-Residual builder result (and the raw
file/config that produced it) to a validated Q40 aggregate attestation. It is
research-only and synthetic-testable; it does not read real measurement files,
authorize training/Target use, or promote the legacy PT-005 builder.

Guarantee boundary:
- raw-file SHA-256, per-phase Timestamp axes, Q40 aggregate digest, feature-build
  config digest, selected sweep bounds, source Q40 masks, grid-mapped masks and
  all builder tensor digests are bound into one canonical provenance digest;
- a submitted build result is accepted only if it matches a deterministic
  rebuild from the same raw file/config and its selected sweeps lie inside the
  Q40-eligible temporal masks;
- grid masks are checked as conservative Q40 support envelopes: builder
  temperature/channel masks must be subsets of the Q40-selected temperature
  envelopes. Exact interpolation-weight-to-Q40-cell mapping is NOT proven for
  the legacy PT-005 builder and is explicitly recorded as a limitation.
- old/unprovenanced results without selected-sweep provenance are rejected;
- target_feature_eligible is always False until project policy + independent
  evaluation gates are separately satisfied.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch

from src.torch_native.phase_residual_builder import (
    PhaseResidualBuildResult,
    build_phase_residual_sample_pt005,
)
from src.torch_native.preprocessing.normalization import (
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.paired_vcycle import PairedVCyclePipelineConfig
from src.torch_native.q40_attestation import (
    PHASE_ORDER,
    Q40_STATUS_ANNOTATION_CONSISTENT,
    Q40_STATUS_UNVERIFIED,
    Q40AggregateAttestation,
    Q40EligibilityResult,
    Q40FileIdentity,
    match_q40_source_path,
    q40_aggregate_canonical_json,
    q40_combined_timestamp_axis_sha256,
    q40_tensor_sha256,
    q40_temperature_grid_sha256,
    q40_timestamp_axis_sha256,
    validate_q40_aggregate_attestation,
)

PROVENANCE_SCHEMA_VERSION = 1
PROVENANCE_VALIDATOR_VERSION = "w0079_phase_residual_provenance_v1"
BUILDER_CONTRACT_VERSION = "phase_residual_builder_pt005_w0079_v1"
MASK_MAPPING_POLICY_VERSION = "q40_selected_sweep_temperature_envelope_v1"
TENSOR_NAMES = (
    "phase_curves",
    "phase_masks",
    "phase_temperature_masks",
    "residual_features",
    "residual_masks",
    "control_features",
    "control_feature_mask",
    "control_temperature_mask",
)

# W0079 reason codes
ATTESTATION_NOT_CONSISTENT = "ATTESTATION_NOT_CONSISTENT"
PACK_MISMATCH = "PACK_MISMATCH"
SENSOR_MISMATCH = "SENSOR_MISMATCH"
SOURCE_PATH_MISMATCH = "SOURCE_PATH_MISMATCH"
RAW_FILE_MISSING = "RAW_FILE_MISSING"
RAW_FILE_HASH_MISMATCH = "RAW_FILE_HASH_MISMATCH"
RAW_FILE_CHANGED_DURING_BIND = "RAW_FILE_CHANGED_DURING_BIND"
TIMESTAMP_AXIS_MISMATCH = "TIMESTAMP_AXIS_MISMATCH"
PHASE_GRID_MISMATCH = "PHASE_GRID_MISMATCH"
FEATURE_BUILD_CONFIG_MISMATCH = "FEATURE_BUILD_CONFIG_MISMATCH"
LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED = "LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED"
BUILD_RESULT_UNAVAILABLE = "BUILD_RESULT_UNAVAILABLE"
BUILD_RESULT_NOT_READY = "BUILD_RESULT_NOT_READY"
BUILD_RESULT_MISMATCH = "BUILD_RESULT_MISMATCH"
SELECTED_SWEEP_NOT_Q40_ELIGIBLE = "SELECTED_SWEEP_NOT_Q40_ELIGIBLE"
SELECTED_SWEEP_BOUNDS_INVALID = "SELECTED_SWEEP_BOUNDS_INVALID"
Q40_MOX_CHANNEL_COVERAGE = "Q40_MOX_CHANNEL_COVERAGE"
MAPPED_GRID_MASK_MISMATCH = "MAPPED_GRID_MASK_MISMATCH"
PROVENANCE_DIGEST_MISMATCH = "PROVENANCE_DIGEST_MISMATCH"
INVALID_PROVENANCE_INPUT = "INVALID_PROVENANCE_INPUT"


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_json(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _reason_list(reasons: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            ordered.append(reason)
    return tuple(ordered)


@dataclass(frozen=True)
class PhaseResidualProvenance:
    """Immutable provenance binding one builder result to one Q40 attestation."""

    schema_version: int
    validator_version: str
    builder_contract_version: str
    mask_mapping_policy_version: str
    identity: Q40FileIdentity
    q40_aggregate_digest: str
    raw_file_sha256: str
    timestamp_axis_sha256: str
    feature_build_config_digest: str
    builder_config_fingerprint: str
    source_path_relative: str
    grid_sha256: str
    grid_policy_version: str
    source_q40_masks_sha256: str
    mapped_grid_masks_sha256: str
    selected_sweep_bounds: tuple[tuple[str, str, float, float], ...]
    tensor_sha256: tuple[tuple[str, str], ...]
    provenance_digest: str


@dataclass(frozen=True)
class Q40ProvenanceBoundPhaseResidualSample:
    """Typed Phase-Residual sample whose content/config/raw/Q40 provenance is bound."""

    identity: Q40FileIdentity
    attestation: Q40AggregateAttestation
    provenance: PhaseResidualProvenance
    build_result: PhaseResidualBuildResult
    q40_status: str = Q40_STATUS_ANNOTATION_CONSISTENT
    target_feature_eligible: bool = False
    grid_mappings: tuple[object, ...] = ()


@dataclass(frozen=True)
class Q40PhaseResidualProvenanceResult:
    """Fail-closed provenance-binding result."""

    status: str
    annotation_consistent: bool
    provenance_bound: bool
    target_feature_eligible: bool
    reason_codes: tuple[str, ...]
    provenance: PhaseResidualProvenance | None = None
    sample: Q40ProvenanceBoundPhaseResidualSample | None = None


def _failure(reasons: list[str]) -> Q40PhaseResidualProvenanceResult:
    return Q40PhaseResidualProvenanceResult(
        status=Q40_STATUS_UNVERIFIED,
        annotation_consistent=False,
        provenance_bound=False,
        target_feature_eligible=False,
        reason_codes=_reason_list(reasons),
    )


def _success(provenance: PhaseResidualProvenance, sample: Q40ProvenanceBoundPhaseResidualSample) -> Q40PhaseResidualProvenanceResult:
    return Q40PhaseResidualProvenanceResult(
        status=Q40_STATUS_ANNOTATION_CONSISTENT,
        annotation_consistent=True,
        provenance_bound=True,
        target_feature_eligible=False,
        reason_codes=(),
        provenance=provenance,
        sample=sample,
    )


def _config_grid_tuple(config: PairedVCyclePipelineConfig, pack: str) -> tuple[float, ...]:
    spec = config.resolve_for_pack(pack).spec
    values = torch.linspace(
        float(spec.grid_min_c), float(spec.grid_max_c), int(spec.grid_points), dtype=torch.float64
    )
    return tuple(float(value) for value in values.tolist())


def _feature_build_config_digest(config: PairedVCyclePipelineConfig, pack: str, grid: tuple[float, ...]) -> str:
    spec = config.resolve_for_pack(pack).spec
    payload = {
        "builder_contract_version": BUILDER_CONTRACT_VERSION,
        "config_fingerprint": config.fingerprint,
        "phase_order": list(PHASE_ORDER),
        "mask_mapping_policy_version": MASK_MAPPING_POLICY_VERSION,
        "grid": list(grid),
        "grid_policy_version": "config_grid_v1",
        "grid_min_c": float(spec.grid_min_c),
        "grid_max_c": float(spec.grid_max_c),
        "grid_points": int(spec.grid_points),
    }
    return _sha256_json(payload)


def _phase_timestamps_from_groups(grouped, phase: str) -> torch.Tensor:
    values = [
        float(group.numeric.timestamp_ms)
        for group in grouped.groups
        if group.annotation.phase == phase
    ]
    return torch.tensor(values, dtype=torch.float64)


def _tensor_digest_map(build: PhaseResidualBuildResult) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, q40_tensor_sha256(getattr(build, name), tag=f"w0079_phase_residual_{name}"))
        for name in TENSOR_NAMES
    )


def _tensor_comparison_reasons(submitted: PhaseResidualBuildResult, rebuilt: PhaseResidualBuildResult) -> list[str]:
    reasons: list[str] = []
    if not isinstance(submitted, PhaseResidualBuildResult):
        return [BUILD_RESULT_MISMATCH]
    if not submitted.feature_ready:
        reasons.append(BUILD_RESULT_NOT_READY)
    if submitted.config_fingerprint != rebuilt.config_fingerprint:
        reasons.append(FEATURE_BUILD_CONFIG_MISMATCH)
    if submitted.selected_sweep_bounds != rebuilt.selected_sweep_bounds:
        reasons.append(BUILD_RESULT_MISMATCH)
    if submitted.phase_sequence != rebuilt.phase_sequence or submitted.cycle_sequence != rebuilt.cycle_sequence:
        reasons.append(BUILD_RESULT_MISMATCH)
    for name in TENSOR_NAMES:
        left = getattr(submitted, name, None)
        right = getattr(rebuilt, name, None)
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor) or left.shape != right.shape or left.dtype != right.dtype or not torch.equal(left, right):
            reasons.append(BUILD_RESULT_MISMATCH)
            break
    return reasons


def _source_q40_masks_digest(attestation: Q40AggregateAttestation) -> str:
    payload = []
    for phase in attestation.phases:
        payload.append({
            "phase": phase.phase,
            "timestamp_axis_sha256": phase.timestamp_axis_sha256,
            "v_sweep_mask_sha256": phase.v_sweep_mask_sha256,
            "service_zone_exclusion_sha256": phase.service_zone_exclusion_sha256,
            "temperature_eligibility_sha256": phase.temperature_eligibility_sha256,
            "channel_validity_sha256": phase.channel_validity_sha256,
            "channel_eligibility_sha256": phase.channel_eligibility_sha256,
        })
    return _sha256_json({"phase_order": list(PHASE_ORDER), "source_q40_masks": payload})


def _grid_mask_digest(mask: torch.Tensor, tag: str) -> str:
    return q40_tensor_sha256(mask, tag=tag)


def _mapped_grid_masks_digest(
    *,
    phase_temp_masks: Mapping[str, Mapping[str, torch.Tensor]],
    phase_channel_masks: Mapping[str, Mapping[str, tuple[torch.Tensor, ...]]],
) -> str:
    payload = []
    for phase in PHASE_ORDER:
        for direction in ("cooling", "heating"):
            payload.append({
                "phase": phase,
                "direction": direction,
                "temperature_mask_sha256": _grid_mask_digest(phase_temp_masks[phase][direction], f"w0079_mapped_temp_{phase}_{direction}"),
                "channel_mask_sha256": [
                    _grid_mask_digest(mask, f"w0079_mapped_channel_{phase}_{direction}_{channel_index}")
                    for channel_index, mask in enumerate(phase_channel_masks[phase][direction])
                ],
            })
    return _sha256_json({"mapping_policy_version": MASK_MAPPING_POLICY_VERSION, "mapped_grid_masks": payload})


def _provenance_payload(provenance: PhaseResidualProvenance) -> dict[str, object]:
    return {
        "schema_version": provenance.schema_version,
        "validator_version": provenance.validator_version,
        "builder_contract_version": provenance.builder_contract_version,
        "mask_mapping_policy_version": provenance.mask_mapping_policy_version,
        "identity": {
            "pack": provenance.identity.pack,
            "measurement_id": provenance.identity.measurement_id,
            "sensor": provenance.identity.sensor,
            "raw_file_relative_path": provenance.identity.raw_file_relative_path,
            "raw_file_sha256": provenance.identity.raw_file_sha256.lower(),
            "timestamp_axis_sha256": provenance.identity.timestamp_axis_sha256.lower(),
        },
        "q40_aggregate_digest": provenance.q40_aggregate_digest.lower(),
        "raw_file_sha256": provenance.raw_file_sha256.lower(),
        "timestamp_axis_sha256": provenance.timestamp_axis_sha256.lower(),
        "feature_build_config_digest": provenance.feature_build_config_digest.lower(),
        "builder_config_fingerprint": provenance.builder_config_fingerprint,
        "source_path_relative": provenance.source_path_relative,
        "grid_sha256": provenance.grid_sha256.lower(),
        "grid_policy_version": provenance.grid_policy_version,
        "source_q40_masks_sha256": provenance.source_q40_masks_sha256.lower(),
        "mapped_grid_masks_sha256": provenance.mapped_grid_masks_sha256.lower(),
        "selected_sweep_bounds": [list(item) for item in provenance.selected_sweep_bounds],
        "tensor_sha256": [list(item) for item in provenance.tensor_sha256],
    }


def compute_phase_residual_provenance_digest(provenance: PhaseResidualProvenance) -> str:
    return _sha256_json(_provenance_payload(provenance))


def _make_provenance(*, identity, attestation, raw_sha, timestamp_sha, config_digest, config_fp, source_relative, grid, grid_policy, source_masks_sha, mapped_masks_sha, selected_bounds, tensor_map) -> PhaseResidualProvenance:
    placeholder = PhaseResidualProvenance(
        schema_version=PROVENANCE_SCHEMA_VERSION,
        validator_version=PROVENANCE_VALIDATOR_VERSION,
        builder_contract_version=BUILDER_CONTRACT_VERSION,
        mask_mapping_policy_version=MASK_MAPPING_POLICY_VERSION,
        identity=identity,
        q40_aggregate_digest=attestation.aggregate_digest,
        raw_file_sha256=raw_sha,
        timestamp_axis_sha256=timestamp_sha,
        feature_build_config_digest=config_digest,
        builder_config_fingerprint=config_fp,
        source_path_relative=source_relative,
        grid_sha256=q40_temperature_grid_sha256(grid),
        grid_policy_version=grid_policy,
        source_q40_masks_sha256=source_masks_sha,
        mapped_grid_masks_sha256=mapped_masks_sha,
        selected_sweep_bounds=selected_bounds,
        tensor_sha256=tensor_map,
        provenance_digest="0" * 64,
    )
    digest = compute_phase_residual_provenance_digest(placeholder)
    return PhaseResidualProvenance(**{**placeholder.__dict__, "provenance_digest": digest})


def build_q40_provenance_bound_phase_residual_sample(
    raw_csv_path: str | Path,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
    sensor: str,
    attestation: Q40AggregateAttestation,
    build_result: PhaseResidualBuildResult | None = None,
    allowed_root: str | Path | None = None,
) -> Q40PhaseResidualProvenanceResult:
    """Bind a deterministic Phase-Residual build to a validated Q40 attestation.

    No real data is read implicitly: the caller supplies one synthetic/authorized
    raw CSV path and a validated aggregate. The file is read only to compute
    raw SHA-256 and deterministic normalization/rebuild for binding.
    """
    reasons: list[str] = []
    base = validate_q40_aggregate_attestation(attestation, allowed_root=allowed_root)
    if not base.annotation_consistent or base.attestation is None:
        return _failure(list(base.reason_codes) or [ATTESTATION_NOT_CONSISTENT])
    identity = attestation.identity
    if identity.pack != pack:
        reasons.append(PACK_MISMATCH)
    if identity.sensor != sensor:
        reasons.append(SENSOR_MISMATCH)
    raw_path = Path(raw_csv_path)
    if not match_q40_source_path(str(raw_path), identity, allowed_root):
        reasons.append(SOURCE_PATH_MISMATCH)
    if reasons:
        return _failure(reasons)

    try:
        raw_bytes = raw_path.read_bytes()
    except OSError:
        return _failure([RAW_FILE_MISSING])
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    if raw_sha != identity.raw_file_sha256.lower():
        reasons.append(RAW_FILE_HASH_MISMATCH)

    resolved = config.resolve_for_pack(pack)
    try:
        grouped = normalize_timestamp_groups_csv(
            raw_path,
            encoding="utf-8-sig",
            repair_policy=resolved.spec.csv_repair_policy,
        )
    except (OSError, ValueError):
        return _failure(reasons + [RAW_FILE_MISSING])
    if hashlib.sha256(raw_path.read_bytes()).hexdigest() != raw_sha:
        reasons.append(RAW_FILE_CHANGED_DURING_BIND)

    phase_axes = {phase: _phase_timestamps_from_groups(grouped, phase) for phase in PHASE_ORDER}
    if any(axis.numel() == 0 for axis in phase_axes.values()):
        reasons.append(TIMESTAMP_AXIS_MISMATCH)
    combined_timestamp = q40_combined_timestamp_axis_sha256(phase_axes)
    if combined_timestamp != identity.timestamp_axis_sha256.lower():
        reasons.append(TIMESTAMP_AXIS_MISMATCH)
    for phase_name, phase_att in zip(PHASE_ORDER, attestation.phases):
        if phase_att.timestamp_axis_sha256.lower() != q40_timestamp_axis_sha256(phase_axes[phase_name]):
            reasons.append(TIMESTAMP_AXIS_MISMATCH)

    grid = _config_grid_tuple(config, pack)
    for phase_att in attestation.phases:
        if tuple(phase_att.temperature_grid_c) != grid:
            reasons.append(PHASE_GRID_MISMATCH)
    grid_policy = "config_grid_v1"
    config_digest = _feature_build_config_digest(config, pack, grid)

    rebuilt = build_phase_residual_sample_pt005(grouped, config, pack=pack)
    if not rebuilt.feature_ready or not rebuilt.selected_sweep_bounds:
        return _failure(reasons + [BUILD_RESULT_NOT_READY])
    if build_result is not None:
        if not isinstance(build_result, PhaseResidualBuildResult):
            return _failure(reasons + [BUILD_RESULT_MISMATCH])
        if not build_result.selected_sweep_bounds:
            reasons.append(LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED)
        elif not isinstance(build_result, PhaseResidualBuildResult):
            reasons.append(BUILD_RESULT_MISMATCH)
        else:
            reasons.extend(_tensor_comparison_reasons(build_result, rebuilt))
        if not match_q40_source_path(str(build_result.source_path), identity, allowed_root):
            reasons.append(SOURCE_PATH_MISMATCH)
        if reasons:
            return _failure(reasons)
        target_build = build_result
    else:
        target_build = rebuilt
    if reasons:
        return _failure(reasons)

    # Map Q40 raw masks through selected builder sweeps to grid support envelopes.
    phase_groups = {phase: [s for s in grouped.groups if s.annotation.phase == phase] for phase in PHASE_ORDER}
    phase_group_index = {
        phase: {float(s.numeric.timestamp_ms): i for i, s in enumerate(phase_groups[phase])}
        for phase in PHASE_ORDER
    }
    q40_by_phase = {phase_att.phase: phase_att for phase_att in attestation.phases}
    source_temp_masks: dict[str, torch.Tensor] = {}
    source_channel_masks: dict[str, dict[str, torch.Tensor]] = {}
    for phase in PHASE_ORDER:
        att = q40_by_phase[phase]
        source_temp_masks[phase] = att.temperature_eligibility_mask
        source_channel_masks[phase] = dict(att.channel_validity_masks)
    for phase in PHASE_ORDER:
        att = q40_by_phase[phase]
        mox_names = [f"mox:R{i}" for i in range(1, 18)]
        if any(name not in source_channel_masks[phase] for name in mox_names):
            reasons.append(Q40_MOX_CHANNEL_COVERAGE)

    mapped_temp: dict[str, dict[str, torch.Tensor]] = {phase: {} for phase in PHASE_ORDER}
    mapped_channel: dict[str, dict[str, tuple[torch.Tensor, ...]]] = {phase: {} for phase in PHASE_ORDER}
    selected_bounds = target_build.selected_sweep_bounds
    if len(selected_bounds) != 6:
        reasons.append(SELECTED_SWEEP_BOUNDS_INVALID)
    bounds_by_key = {(phase, direction): (start, stop) for phase, direction, start, stop in selected_bounds}
    for phase_index, phase in enumerate(PHASE_ORDER):
        att = q40_by_phase[phase]
        phase_ts = phase_axes[phase]
        for direction_index, direction in enumerate(("cooling", "heating")):
            key = (phase, direction)
            if key not in bounds_by_key:
                reasons.append(SELECTED_SWEEP_BOUNDS_INVALID)
                continue
            start_ms, stop_ms = bounds_by_key[key]
            start_index = phase_group_index[phase].get(float(start_ms))
            stop_index = phase_group_index[phase].get(float(stop_ms))
            if start_index is None or stop_index is None or stop_index < start_index:
                reasons.append(SELECTED_SWEEP_BOUNDS_INVALID)
                continue
            selected_indices = list(range(start_index, stop_index + 1))
            q40_eligible = att.temperature_eligibility_mask[selected_indices]
            if not bool(q40_eligible.all().item()):
                reasons.append(SELECTED_SWEEP_NOT_Q40_ELIGIBLE)
            selected_groups = [phase_groups[phase][i] for i in selected_indices]
            selected_temps = [
                sum(float(v) for v in group.numeric.temperature_values) / len(group.numeric.temperature_values)
                for group in selected_groups
            ]
            grid_tensor = torch.tensor(grid, dtype=torch.float64)
            temp_envelope = (grid_tensor >= min(selected_temps)) & (grid_tensor <= max(selected_temps))
            builder_temp = target_build.phase_temperature_masks[phase_index, direction_index]
            if bool((builder_temp & ~temp_envelope).any().item()):
                reasons.append(MAPPED_GRID_MASK_MISMATCH)
            mapped_temp[phase][direction] = builder_temp & temp_envelope
            channel_masks: list[torch.Tensor] = []
            for channel_index in range(17):
                name = f"mox:R{channel_index + 1}"
                raw_valid = source_channel_masks[phase].get(name)
                if raw_valid is None:
                    channel_masks.append(torch.zeros(100, dtype=torch.bool))
                    continue
                selected_valid = raw_valid[selected_indices]
                if bool(selected_valid.any().item()):
                    valid_temps = [temp for temp, ok in zip(selected_temps, selected_valid.tolist()) if ok]
                    channel_envelope = (grid_tensor >= min(valid_temps)) & (grid_tensor <= max(valid_temps))
                else:
                    channel_envelope = torch.zeros(100, dtype=torch.bool)
                builder_channel = target_build.phase_masks[phase_index, direction_index, channel_index]
                if bool((builder_channel & ~channel_envelope).any().item()):
                    reasons.append(MAPPED_GRID_MASK_MISMATCH)
                channel_masks.append(builder_channel & channel_envelope)
            mapped_channel[phase][direction] = tuple(channel_masks)

    if reasons:
        return _failure(reasons)

    source_masks_sha = _source_q40_masks_digest(attestation)
    mapped_masks_sha = _mapped_grid_masks_digest(phase_temp_masks=mapped_temp, phase_channel_masks=mapped_channel)
    tensor_map = _tensor_digest_map(target_build)
    provenance = _make_provenance(
        identity=identity,
        attestation=attestation,
        raw_sha=raw_sha,
        timestamp_sha=combined_timestamp,
        config_digest=config_digest,
        config_fp=config.fingerprint,
        source_relative=identity.raw_file_relative_path,
        grid=grid,
        grid_policy=grid_policy,
        source_masks_sha=source_masks_sha,
        mapped_masks_sha=mapped_masks_sha,
        selected_bounds=selected_bounds,
        tensor_map=tensor_map,
    )
    sample = Q40ProvenanceBoundPhaseResidualSample(
        identity=identity,
        attestation=attestation,
        provenance=provenance,
        build_result=target_build,
        q40_status=Q40_STATUS_ANNOTATION_CONSISTENT,
        target_feature_eligible=False,
    )
    return _success(provenance, sample)


def verify_phase_residual_provenance(
    provenance: PhaseResidualProvenance,
    *,
    attestation: Q40AggregateAttestation,
    build_result: PhaseResidualBuildResult,
    allowed_root: str | Path | None = None,
) -> Q40PhaseResidualProvenanceResult:
    """Re-verify an existing provenance object against its attestation/build."""
    if not isinstance(provenance, PhaseResidualProvenance):
        return _failure([INVALID_PROVENANCE_INPUT])
    reasons: list[str] = []
    base = validate_q40_aggregate_attestation(attestation, allowed_root=allowed_root)
    if not base.annotation_consistent:
        return _failure(list(base.reason_codes) or [ATTESTATION_NOT_CONSISTENT])
    if provenance.q40_aggregate_digest.lower() != attestation.aggregate_digest.lower():
        reasons.append(PROVENANCE_DIGEST_MISMATCH)
    if provenance.identity != attestation.identity:
        reasons.append(PACK_MISMATCH)
    recomputed = compute_phase_residual_provenance_digest(provenance)
    if recomputed != provenance.provenance_digest.lower():
        reasons.append(PROVENANCE_DIGEST_MISMATCH)
    if provenance.tensor_sha256 != _tensor_digest_map(build_result):
        reasons.append(BUILD_RESULT_MISMATCH)
    if provenance.selected_sweep_bounds != build_result.selected_sweep_bounds:
        reasons.append(BUILD_RESULT_MISMATCH)
    if provenance.builder_config_fingerprint != build_result.config_fingerprint:
        reasons.append(FEATURE_BUILD_CONFIG_MISMATCH)
    if reasons:
        return _failure(reasons)
    return _success(provenance, Q40ProvenanceBoundPhaseResidualSample(
        identity=attestation.identity,
        attestation=attestation,
        provenance=provenance,
        build_result=build_result,
        q40_status=Q40_STATUS_ANNOTATION_CONSISTENT,
        target_feature_eligible=False,
    ))


__all__ = [
    "ATTESTATION_NOT_CONSISTENT",
    "BUILD_RESULT_MISMATCH",
    "BUILD_RESULT_NOT_READY",
    "FEATURE_BUILD_CONFIG_MISMATCH",
    "LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED",
    "MAPPED_GRID_MASK_MISMATCH",
    "MASK_MAPPING_POLICY_VERSION",
    "PACK_MISMATCH",
    "PHASE_GRID_MISMATCH",
    "PROVENANCE_DIGEST_MISMATCH",
    "PROVENANCE_SCHEMA_VERSION",
    "PROVENANCE_VALIDATOR_VERSION",
    "Q40PhaseResidualProvenanceResult",
    "Q40ProvenanceBoundPhaseResidualSample",
    "RAW_FILE_HASH_MISMATCH",
    "SENSOR_MISMATCH",
    "SELECTED_SWEEP_NOT_Q40_ELIGIBLE",
    "SOURCE_PATH_MISMATCH",
    "TIMESTAMP_AXIS_MISMATCH",
    "PhaseResidualProvenance",
    "build_q40_provenance_bound_phase_residual_sample",
    "compute_phase_residual_provenance_digest",
    "verify_phase_residual_provenance",
]
