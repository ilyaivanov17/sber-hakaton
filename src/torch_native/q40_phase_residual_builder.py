"""W0084 — unified Q40-aware Phase-Residual builder (research-only).

Order: raw file identity/SHA-256 → Timestamp/normalization → Q40 aggregate
attestation → Q40 masks applied to raw selected sweeps BEFORE Butterworth
filtering/interpolation → exact grid mapping → Phase-Residual tensors →
W0079-style provenance binding.

No legacy PT-005 result can enter this path: it requires a validated aggregate
attestation. The builder is synthetic-testable; real-data execution is W0036
blocked. ``target_feature_eligible`` remains False (policy/independent
evaluation gate is external).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.torch_native.phase_residual import (
    build_phase_residual_representation,
    validate_phase_residual_batch,
)
from src.torch_native.phase_residual_builder import PhaseResidualBuildResult
from src.torch_native.phase_residual_provenance import (
    BUILDER_CONTRACT_VERSION as W0079_BUILDER_CONTRACT_VERSION,
    PROVENANCE_SCHEMA_VERSION,
    PROVENANCE_VALIDATOR_VERSION,
    PhaseResidualProvenance,
    Q40ProvenanceBoundPhaseResidualSample,
    _feature_build_config_digest,
    _make_provenance,
    _source_q40_masks_digest,
    _tensor_digest_map,
)
from src.torch_native.preprocessing.features import (
    CompensatedBlock,
    assemble_feature_sample,
    compensate_three_segments,
)
from src.torch_native.preprocessing.normalization import (
    OBSERVED_PHASE_ORDER,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.paired_vcycle import PairedVCyclePipelineConfig
from src.torch_native.preprocessing.pipeline import FeatureBuildStatus
from src.torch_native.q40_attestation import (
    PHASE_ORDER,
    Q40_STATUS_ANNOTATION_CONSISTENT,
    Q40AggregateAttestation,
    match_q40_source_path,
    q40_aggregate_canonical_json,
    q40_combined_timestamp_axis_sha256,
    q40_temperature_grid_sha256,
    q40_timestamp_axis_sha256,
    validate_q40_aggregate_attestation,
)
from src.torch_native.q40_grid_mapping import (
    GRID_MAPPING_POLICY_VERSION,
    Q40GridMappingError,
    build_q40_grid_mapping,
    compute_q40_grid_mapping_digest,
    verify_q40_grid_mapping,
)

Q40_AWARE_BUILDER_CONTRACT_VERSION = "q40_aware_phase_residual_builder_w0084_v1"


@dataclass(frozen=True)
class Q40AwareBuildResult:
    status: str
    annotation_consistent: bool
    provenance_bound: bool
    target_feature_eligible: bool
    reason_codes: tuple[str, ...]
    sample: Q40ProvenanceBoundPhaseResidualSample | None = None
    mappings: tuple[Any, ...] = ()


def _fail(reasons: list[str]) -> Q40AwareBuildResult:
    return Q40AwareBuildResult(
        status="Q40_UNVERIFIED",
        annotation_consistent=False,
        provenance_bound=False,
        target_feature_eligible=False,
        reason_codes=tuple(dict.fromkeys(reasons)),
    )


def _config_grid(config: PairedVCyclePipelineConfig, pack: str) -> tuple[float, ...]:
    spec = config.resolve_for_pack(pack).spec
    return tuple(float(v) for v in torch.linspace(spec.grid_min_c, spec.grid_max_c, spec.grid_points, dtype=torch.float64).tolist())


def _sha256_json(payload: object) -> str:
    import json
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def build_q40_aware_phase_residual_sample(
    raw_csv_path: str | Path,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
    sensor: str,
    attestation: Q40AggregateAttestation,
    allowed_root: str | Path | None = None,
) -> Q40AwareBuildResult:
    """Build a provenance-bound Phase-Residual sample from a validated Q40 attestation."""
    base = validate_q40_aggregate_attestation(attestation, allowed_root=allowed_root)
    if not base.annotation_consistent or base.attestation is None:
        return _fail(list(base.reason_codes) or ["ATTESTATION_NOT_CONSISTENT"])
    identity = attestation.identity
    reasons: list[str] = []
    if identity.pack != pack:
        reasons.append("PACK_MISMATCH")
    if identity.sensor != sensor:
        reasons.append("SENSOR_MISMATCH")
    raw_path = Path(raw_csv_path)
    if not match_q40_source_path(str(raw_path), identity, allowed_root):
        reasons.append("SOURCE_PATH_MISMATCH")
    if reasons:
        return _fail(reasons)
    try:
        raw_bytes = raw_path.read_bytes()
    except OSError:
        return _fail(["RAW_FILE_MISSING"])
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    if raw_sha != identity.raw_file_sha256.lower():
        return _fail(["RAW_FILE_HASH_MISMATCH"])
    spec = config.resolve_for_pack(pack).spec
    try:
        grouped = normalize_timestamp_groups_csv(raw_path, encoding="utf-8-sig", repair_policy=spec.csv_repair_policy)
    except (OSError, ValueError):
        return _fail(["RAW_FILE_MISSING"])
    if hashlib.sha256(raw_path.read_bytes()).hexdigest() != raw_sha:
        return _fail(["RAW_FILE_CHANGED_DURING_BIND"])
    phase_axes = {phase: torch.tensor([float(g.numeric.timestamp_ms) for g in grouped.groups if g.annotation.phase == phase], dtype=torch.float64) for phase in PHASE_ORDER}
    if any(axis.numel() == 0 for axis in phase_axes.values()):
        return _fail(["TIMESTAMP_AXIS_MISMATCH"])
    if q40_combined_timestamp_axis_sha256(phase_axes) != identity.timestamp_axis_sha256.lower():
        return _fail(["TIMESTAMP_AXIS_MISMATCH"])
    for phase_name, phase_att in zip(PHASE_ORDER, attestation.phases):
        if phase_att.timestamp_axis_sha256.lower() != q40_timestamp_axis_sha256(phase_axes[phase_name]):
            return _fail(["TIMESTAMP_AXIS_MISMATCH"])
    grid = _config_grid(config, pack)
    for phase_att in attestation.phases:
        if tuple(phase_att.temperature_grid_c) != grid:
            return _fail(["PHASE_GRID_MISMATCH"])
    config_digest = _feature_build_config_digest(config, pack, grid)

    phase_groups = {phase: [g for g in grouped.groups if g.annotation.phase == phase] for phase in PHASE_ORDER}
    q40_by_phase = {phase_att.phase: phase_att for phase_att in attestation.phases}
    total_groups = len(grouped.groups)
    global_positions = {phase: [i for i, g in enumerate(grouped.groups) if g.annotation.phase == phase] for phase in PHASE_ORDER}
    mappings: list[Any] = []
    curves: dict[str, dict[str, Any]] = {phase: {} for phase in PHASE_ORDER}
    selected_bounds: list[tuple[str, str, float, float]] = []
    for phase_index, phase in enumerate(PHASE_ORDER):
        att = q40_by_phase[phase]
        groups = phase_groups[phase]
        p, m, q = att.extrema_indices
        if not (0 <= p < m < q < len(groups)):
            return _fail(["SELECTED_SWEEP_BOUNDS_INVALID"])
        positions = global_positions[phase]
        service_global = torch.zeros(total_groups, dtype=torch.bool)
        service_global[positions] = att.service_zone_mask
        temp_global = torch.zeros(total_groups, dtype=torch.bool)
        temp_global[positions] = att.temperature_eligibility_mask
        channel_validity_global: dict[str, torch.Tensor] = {}
        for name, raw_mask in att.channel_validity_masks:
            global_mask = torch.zeros(total_groups, dtype=torch.bool)
            global_mask[positions] = raw_mask
            channel_validity_global[name] = global_mask
        cooling_indices = tuple(range(p, m + 1))
        heating_indices = tuple(range(m, q + 1))
        for direction, idxs in (("cooling", cooling_indices), ("heating", heating_indices)):
            # Map phase-local indices to global normalized-group indices.
            global_index = {id(group): i for i, group in enumerate(grouped.groups)}
            selected_global = tuple(global_index[id(groups[i])] for i in idxs)
            try:
                mapping = build_q40_grid_mapping(
                    grouped,
                    config,
                    pack=pack,
                    phase=phase,
                    direction=direction,
                    selected_group_indices=selected_global,
                    service_zone_mask=service_global,
                    q40_channel_validity=channel_validity_global,
                    q40_temperature_eligibility=temp_global,
                    expected_temperature_grid=grid,
                )
                verify_q40_grid_mapping(mapping, expected_phase=phase, expected_direction=direction, expected_config_fingerprint=config.fingerprint)
            except Q40GridMappingError as exc:
                return _fail([str(exc)])
            mappings.append(mapping)
            curves[phase][direction] = mapping
            start_ts = float(groups[idxs[0]].numeric.timestamp_ms)
            stop_ts = float(groups[idxs[-1]].numeric.timestamp_ms)
            selected_bounds.append((phase, direction, start_ts, stop_ts))

    # Assemble residual + matched averaged-air control from exact mapped curves.
    from src.torch_native.phase_residual import build_phase_residual_representation
    from src.torch_native.preprocessing.features import compensate_three_segments

    phase_curves = torch.stack([torch.stack([curves[phase][direction].values for direction in ("cooling", "heating")], dim=0) for phase in OBSERVED_PHASE_ORDER], dim=0)
    phase_temperature_masks = torch.stack([torch.stack([curves[phase][direction].temperature_mask_tensor for direction in ("cooling", "heating")], dim=0) for phase in OBSERVED_PHASE_ORDER], dim=0)
    phase_channel_masks = torch.stack([torch.stack([curves[phase][direction].feature_mask for direction in ("cooling", "heating")], dim=0) for phase in OBSERVED_PHASE_ORDER], dim=0)
    phase_curves = torch.where(phase_channel_masks, phase_curves, torch.zeros_like(phase_curves))
    try:
        residual_features, residual_masks = build_phase_residual_representation(phase_curves.unsqueeze(0), phase_channel_masks.unsqueeze(0))
        residual_features = residual_features[0]; residual_masks = residual_masks[0]
        control_blocks = {}; control_feature_masks = {}; control_temperature_masks = {}
        for direction_index, direction in enumerate(("cooling", "heating")):
            compensated = compensate_three_segments(
                phase_curves[0, direction_index].to(torch.float64),
                phase_curves[1, direction_index].to(torch.float64),
                phase_curves[2, direction_index].to(torch.float64),
                phase_temperature_masks[0, direction_index], phase_temperature_masks[1, direction_index], phase_temperature_masks[2, direction_index],
                direction=spec.compensation_direction,
            )
            per_channel_mask = phase_channel_masks[0, direction_index] & phase_channel_masks[1, direction_index] & phase_channel_masks[2, direction_index] & compensated.mask.unsqueeze(0) & torch.isfinite(compensated.values)
            masked_values = torch.where(per_channel_mask, compensated.values, torch.zeros_like(compensated.values))
            control_blocks[direction] = CompensatedBlock(values=masked_values, mask=compensated.mask)
            control_feature_masks[direction] = per_channel_mask
            control_temperature_masks[direction] = compensated.mask
        control_features = assemble_feature_sample(control_blocks["cooling"], control_blocks["heating"])
        control_feature_mask = torch.stack((control_feature_masks["cooling"], control_feature_masks["heating"]), dim=0)
        control_temperature_mask = torch.stack((control_temperature_masks["cooling"], control_temperature_masks["heating"]), dim=0)
    except (ValueError, RuntimeError) as exc:
        return _fail([f"FEATURE_ASSEMBLY_ERROR:{type(exc).__name__}"])

    build = PhaseResidualBuildResult(
        source_path=str(raw_path),
        status=FeatureBuildStatus.FEATURE_READY,
        diagnostic_detail="Q40-aware Phase-Residual build (W0084); target_feature_eligible=False.",
        phase_sequence=tuple(OBSERVED_PHASE_ORDER),
        cycle_sequence=("1", "1", "1"),
        phase_curves=phase_curves.to(torch.float32),
        phase_masks=phase_channel_masks,
        phase_temperature_masks=phase_temperature_masks,
        residual_features=residual_features.to(torch.float32),
        residual_masks=residual_masks,
        control_features=control_features,
        control_feature_mask=control_feature_mask,
        control_temperature_mask=control_temperature_mask,
        config_fingerprint=config.fingerprint,
        selected_sweep_bounds=tuple(selected_bounds),
        q40_semantic_status="Q40_SEMANTICS_CLARIFIED",
        q40_event_mask_status=Q40_STATUS_ANNOTATION_CONSISTENT,
        target_feature_eligible=False,
    )
    try:
        validate_phase_residual_batch(build.residual_features.unsqueeze(0), build.residual_masks.unsqueeze(0))
    except (TypeError, ValueError):
        return _fail(["PHASE_RESIDUAL_TENSOR_INVALID"])

    mapping_digest = _sha256_json([compute_q40_grid_mapping_digest(mapping) for mapping in mappings])
    source_masks_sha = _source_q40_masks_digest(attestation)
    tensor_map = _tensor_digest_map(build)
    provenance = _make_provenance(
        identity=identity,
        attestation=attestation,
        raw_sha=raw_sha,
        timestamp_sha=identity.timestamp_axis_sha256,
        config_digest=config_digest,
        config_fp=config.fingerprint,
        source_relative=identity.raw_file_relative_path,
        grid=grid,
        grid_policy="config_grid_v1",
        source_masks_sha=source_masks_sha,
        mapped_masks_sha=mapping_digest,
        selected_bounds=tuple(selected_bounds),
        tensor_map=tensor_map,
    )
    # Preserve exact-mapping policy explicitly in the provenance builder/mapping versions.
    from dataclasses import replace
    provenance = replace(
        provenance,
        builder_contract_version=Q40_AWARE_BUILDER_CONTRACT_VERSION,
        mask_mapping_policy_version=GRID_MAPPING_POLICY_VERSION,
    )
    from src.torch_native.phase_residual_provenance import compute_phase_residual_provenance_digest
    provenance = replace(provenance, provenance_digest=compute_phase_residual_provenance_digest(provenance))
    sample = Q40ProvenanceBoundPhaseResidualSample(
        identity=identity,
        attestation=attestation,
        provenance=provenance,
        build_result=build,
        q40_status=Q40_STATUS_ANNOTATION_CONSISTENT,
        target_feature_eligible=False,
        grid_mappings=tuple(mappings),
    )
    return Q40AwareBuildResult(
        status=Q40_STATUS_ANNOTATION_CONSISTENT,
        annotation_consistent=True,
        provenance_bound=True,
        target_feature_eligible=False,
        reason_codes=(),
        sample=sample,
        mappings=tuple(mappings),
    )


__all__ = ["Q40AwareBuildResult", "build_q40_aware_phase_residual_sample"]
