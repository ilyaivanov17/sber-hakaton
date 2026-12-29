"""W0082 — exact Q40 raw-mask → temperature-grid mapping.

PROJECT PROPOSAL (not an organizer rule): Q40-aware Phase-Residual curves use
the existing PT-005 Butterworth + not-a-knot cubic transform, but the raw
selected sweep is first restricted to Q40-eligible samples. This module records
the exact raw Timestamp indices, temperatures, weights, channel masks and masks
for every grid cell. No interpolation rule is invented beyond the existing
contract; the measured-cadence filter override and the explicit Q40 masking
order are declared policy ``q40_exact_grid_mapping_v1``.

Research-only; no real data is read unless a caller passes an authorized raw
fixture. Synthetic tests only in W0082.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Mapping

import torch

from src.torch_native.preprocessing.filtering import butterworth_filter_temperature
from src.torch_native.preprocessing.interpolation import cubic_spline_interpolate
from src.torch_native.preprocessing.normalization import (
    ResistanceStatus,
    TimestampGroupNormalizationResult,
)
from src.torch_native.preprocessing.paired_vcycle import PairedVCyclePipelineConfig
from src.torch_native.preprocessing.pipeline import (
    _accepted_channel_values,
    _mean_temperature,
)

GRID_MAPPING_POLICY_VERSION = "q40_exact_grid_mapping_v1"
CONFIG_GRID_POLICY_VERSION = "config_grid_v1"
MIN_INTERPOLATION_POINTS = 4


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_json(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class Q40GridMappingError(ValueError):
    """Fail-closed error for an ambiguous or inconsistent grid mapping."""


@lru_cache(maxsize=64)
def _spline_weights_cached(x_values: tuple[float, ...], query_values: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
    """Exact not-a-knot linear weights, cached for repeated synthetic shapes.

    The spline is linear in knot values; evaluating it on an identity matrix
    yields the exact weights used by ``cubic_spline_interpolate``. The cache is
    keyed by exact float tuples and changes no numerical rule.
    """
    x_tensor = torch.tensor(x_values, dtype=torch.float64)
    query_tensor = torch.tensor(query_values, dtype=torch.float64)
    weights = cubic_spline_interpolate(x_tensor, torch.eye(x_tensor.numel(), dtype=torch.float64), query_tensor)
    return tuple(tuple(float(v) for v in row) for row in weights.transpose(0, 1).tolist())


@dataclass(frozen=True)
class Q40GridCell:
    grid_index: int
    temperature_c: float
    raw_group_indices: tuple[int, ...]
    timestamp_ms: tuple[float, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class Q40ChannelGridMapping:
    channel_index: int
    cells: tuple[Q40GridCell, ...]
    grid_mask: tuple[bool, ...]


@dataclass(frozen=True)
class Q40PhaseGridMapping:
    phase: str
    direction: str
    policy_version: str
    config_fingerprint: str
    interpolation_domain: str
    selected_group_indices: tuple[int, ...]
    grid_policy_version: str
    temperature_grid: tuple[float, ...]
    temperature_mask: tuple[bool, ...]
    channels: tuple[Q40ChannelGridMapping, ...]
    source_q40_channel_mask_sha256: str
    mapping_digest: str
    values: torch.Tensor
    feature_mask: torch.Tensor
    temperature_mask_tensor: torch.Tensor


def _canonical_mapping_payload(mapping: Q40PhaseGridMapping) -> dict[str, object]:
    return {
        "phase": mapping.phase,
        "direction": mapping.direction,
        "policy_version": mapping.policy_version,
        "config_fingerprint": mapping.config_fingerprint,
        "interpolation_domain": mapping.interpolation_domain,
        "selected_group_indices": list(mapping.selected_group_indices),
        "grid_policy_version": mapping.grid_policy_version,
        "temperature_grid": list(mapping.temperature_grid),
        "temperature_mask": list(mapping.temperature_mask),
        "source_q40_channel_mask_sha256": mapping.source_q40_channel_mask_sha256,
        "channels": [
            {
                "channel_index": channel.channel_index,
                "grid_mask": list(channel.grid_mask),
                "cells": [
                    {
                        "grid_index": cell.grid_index,
                        "temperature_c": cell.temperature_c,
                        "raw_group_indices": list(cell.raw_group_indices),
                        "timestamp_ms": list(cell.timestamp_ms),
                        "weights": list(cell.weights),
                    }
                    for cell in channel.cells
                ],
            }
            for channel in mapping.channels
        ],
    }


def compute_q40_grid_mapping_digest(mapping: Q40PhaseGridMapping) -> str:
    return _sha256_json(_canonical_mapping_payload(mapping))


def verify_q40_grid_mapping(
    mapping: Q40PhaseGridMapping,
    *,
    expected_phase: str | None = None,
    expected_direction: str | None = None,
    expected_config_fingerprint: str | None = None,
) -> None:
    """Recompute the mapping digest and verify basic invariants; fail closed."""
    if not isinstance(mapping, Q40PhaseGridMapping):
        raise Q40GridMappingError("GRID_MAPPING_INVALID")
    if expected_phase is not None and mapping.phase != expected_phase:
        raise Q40GridMappingError("GRID_MAPPING_PHASE_MISMATCH")
    if expected_direction is not None and mapping.direction != expected_direction:
        raise Q40GridMappingError("GRID_MAPPING_DIRECTION_MISMATCH")
    if expected_config_fingerprint is not None and mapping.config_fingerprint != expected_config_fingerprint:
        raise Q40GridMappingError("GRID_MAPPING_CONFIG_MISMATCH")
    if compute_q40_grid_mapping_digest(mapping) != mapping.mapping_digest:
        raise Q40GridMappingError("GRID_MAPPING_DIGEST_MISMATCH")
    if len(mapping.channels) != 17:
        raise Q40GridMappingError("GRID_MAPPING_CHANNEL_COUNT_MISMATCH")


def _mox_validity(
    selected_group_indices: tuple[int, ...],
    grouped: TimestampGroupNormalizationResult,
    q40_channel_validity: Mapping[str, torch.Tensor] | None,
) -> torch.Tensor:
    """Return [17, n_selected] Q40 validity; require all 17 MOX names."""
    n = len(selected_group_indices)
    if q40_channel_validity is None:
        return torch.ones((17, n), dtype=torch.bool)
    result = []
    for index in range(1, 18):
        name = f"mox:R{index}"
        if name not in q40_channel_validity:
            raise Q40GridMappingError("Q40_MOX_CHANNEL_COVERAGE")
        raw = q40_channel_validity[name]
        if not isinstance(raw, torch.Tensor) or raw.dtype is not torch.bool or raw.ndim != 1 or raw.numel() != len(grouped.groups):
            raise Q40GridMappingError("Q40_CHANNEL_MASK_INVALID")
        selected = torch.tensor(selected_group_indices, dtype=torch.long)
        result.append(raw.index_select(0, selected))
    return torch.stack(result, dim=0)


def build_q40_grid_mapping(
    grouped: TimestampGroupNormalizationResult,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
    phase: str,
    direction: str,
    selected_group_indices: tuple[int, ...],
    service_zone_mask: torch.Tensor,
    q40_channel_validity: Mapping[str, torch.Tensor] | None = None,
    q40_temperature_eligibility: torch.Tensor | None = None,
    expected_temperature_grid: tuple[float, ...] | None = None,
) -> Q40PhaseGridMapping:
    """Compute exact raw-index/weight mapping for one phase/direction sweep.

    Raw rows are filtered by the existing accepted-channel/ADC policy, then
    intersected with Q40 channel validity BEFORE Butterworth filtering and
    cubic interpolation. Q40 service samples and Q40-ineligible temperature
    samples are rejected at mapping entry. Missing/duplicate/ambiguous data
    fails closed; no extrapolation or nearest-neighbour repair is performed.
    """
    if not isinstance(grouped, TimestampGroupNormalizationResult):
        raise TypeError("grouped must be a TimestampGroupNormalizationResult.")
    if not isinstance(config, PairedVCyclePipelineConfig):
        raise TypeError("config must be a PairedVCyclePipelineConfig.")
    if phase not in {"purge", "analyte", "air"}:
        raise Q40GridMappingError("GRID_MAPPING_PHASE_INVALID")
    if direction not in {"cooling", "heating"}:
        raise Q40GridMappingError("GRID_MAPPING_DIRECTION_INVALID")
    if not selected_group_indices:
        raise Q40GridMappingError("GRID_MAPPING_EMPTY_SWEEP")
    if len(set(selected_group_indices)) != len(selected_group_indices):
        raise Q40GridMappingError("GRID_MAPPING_DUPLICATE_RAW_INDEX")
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(grouped.groups) for i in selected_group_indices):
        raise Q40GridMappingError("GRID_MAPPING_RAW_INDEX_INVALID")
    if not isinstance(service_zone_mask, torch.Tensor) or service_zone_mask.dtype is not torch.bool or service_zone_mask.ndim != 1 or service_zone_mask.numel() != len(grouped.groups):
        raise Q40GridMappingError("GRID_MAPPING_SERVICE_MASK_INVALID")
    selected = tuple(selected_group_indices)
    selected_tensor = torch.tensor(selected, dtype=torch.long)
    if bool(service_zone_mask.index_select(0, selected_tensor).any().item()):
        raise Q40GridMappingError("GRID_MAPPING_SERVICE_SAMPLE_SELECTED")
    if q40_temperature_eligibility is not None:
        if not isinstance(q40_temperature_eligibility, torch.Tensor) or q40_temperature_eligibility.dtype is not torch.bool or q40_temperature_eligibility.ndim != 1 or q40_temperature_eligibility.numel() != len(grouped.groups):
            raise Q40GridMappingError("GRID_MAPPING_TEMPERATURE_MASK_INVALID")
        if not bool(q40_temperature_eligibility.index_select(0, selected_tensor).all().item()):
            raise Q40GridMappingError("GRID_MAPPING_Q40_INELIGIBLE_SAMPLE_SELECTED")

    groups = tuple(grouped.groups[i] for i in selected)
    timestamps = torch.tensor([float(group.numeric.timestamp_ms) for group in groups], dtype=torch.float64)
    if timestamps.numel() > 1 and not bool(((timestamps[1:] - timestamps[:-1]) > 0).all().item()):
        raise Q40GridMappingError("GRID_MAPPING_TIMESTAMP_NOT_STRICTLY_INCREASING")
    raw_temperature = torch.tensor([_mean_temperature(group) for group in groups], dtype=torch.float64)
    resolved = config.resolve_for_pack(pack)
    spec = resolved.spec
    deltas = timestamps[1:] - timestamps[:-1]
    if deltas.numel() == 0 or not bool((deltas > 0).all().item()):
        raise Q40GridMappingError("GRID_MAPPING_CADENCE_INVALID")
    cadence_ms = float(deltas.median().item())
    measured_rate = 1000.0 / cadence_ms
    spec = replace(spec, filter_sample_rate_hz=measured_rate)
    if int(raw_temperature.numel()) < MIN_INTERPOLATION_POINTS:
        raise Q40GridMappingError("GRID_MAPPING_INSUFFICIENT_POINTS")
    filtered_temperature = butterworth_filter_temperature(raw_temperature, spec)
    values, accepted = _accepted_channel_values(groups, resolved)
    q40_validity = _mox_validity(selected, grouped, q40_channel_validity)
    accepted = accepted & q40_validity
    raw_order = torch.arange(len(groups), dtype=torch.long)
    if direction == "cooling":
        filtered_temperature = torch.flip(filtered_temperature, dims=(0,))
        values = torch.flip(values, dims=(1,))
        accepted = torch.flip(accepted, dims=(1,))
        raw_order = torch.flip(raw_order, dims=(0,))
    if spec.monotonicity_policy == "reject":
        keep = torch.ones_like(filtered_temperature, dtype=torch.bool)
        if not bool(((filtered_temperature[1:] - filtered_temperature[:-1]) > 0).all().item()):
            raise Q40GridMappingError("GRID_MAPPING_NON_MONOTONIC_TEMPERATURE")
    elif spec.monotonicity_policy == "drop_non_increasing":
        previous_max = torch.cummax(filtered_temperature[:-1], dim=0).values
        keep = torch.cat((torch.ones((1,), dtype=torch.bool), filtered_temperature[1:] > previous_max), dim=0)
    else:
        raise Q40GridMappingError("GRID_MAPPING_MONOTONICITY_POLICY_UNSUPPORTED")
    temperature = filtered_temperature[keep]
    values = values[:, keep]
    accepted = accepted[:, keep]
    raw_order = raw_order[keep]
    if temperature.numel() < MIN_INTERPOLATION_POINTS:
        raise Q40GridMappingError("GRID_MAPPING_INSUFFICIENT_POINTS")

    grid = tuple(float(v) for v in torch.linspace(spec.grid_min_c, spec.grid_max_c, spec.grid_points, dtype=torch.float64).tolist())
    if expected_temperature_grid is not None and tuple(expected_temperature_grid) != grid:
        raise Q40GridMappingError("GRID_MAPPING_GRID_MISMATCH")
    grid_tensor = torch.tensor(grid, dtype=torch.float64)
    temperature_mask = (grid_tensor >= temperature[0]) & (grid_tensor <= temperature[-1])
    if not bool(temperature_mask.any().item()):
        raise Q40GridMappingError("GRID_MAPPING_EMPTY_TEMPERATURE_SUPPORT")

    channel_maps: list[Q40ChannelGridMapping] = []
    output = torch.zeros((17, len(grid)), dtype=torch.float64)
    feature_mask = torch.zeros((17, len(grid)), dtype=torch.bool)
    raw_global = torch.tensor(selected, dtype=torch.long)
    for channel_index in range(17):
        channel_accepted = accepted[channel_index]
        if int(channel_accepted.sum().item()) < int(spec.interpolation_min_points):
            channel_maps.append(Q40ChannelGridMapping(channel_index=channel_index, cells=(), grid_mask=(False,) * len(grid)))
            continue
        x = temperature[channel_accepted]
        y = values[channel_index, channel_accepted]
        channel_grid_mask = (grid_tensor >= x[0]) & (grid_tensor <= x[-1])
        if not bool(channel_grid_mask.any().item()):
            channel_maps.append(Q40ChannelGridMapping(channel_index=channel_index, cells=(), grid_mask=(False,) * len(grid)))
            continue
        query = grid_tensor[channel_grid_mask]
        domain = spec.interpolation_domain
        if domain == "resistance":
            interpolated = cubic_spline_interpolate(x, y.unsqueeze(0), query, boundary_condition=spec.interpolation_boundary_condition)
            if not bool(torch.isfinite(interpolated).all().item()):
                raise Q40GridMappingError("GRID_MAPPING_NONFINITE_INTERPOLATION")
            # Exact mapping fails closed if the ADC clamp would make the final
            # conductance nonlinear in the recorded raw weights.
            if bool(((interpolated < spec.adc_min_ohm) | (interpolated > spec.adc_max_ohm)).any().item()):
                raise Q40GridMappingError("GRID_MAPPING_ADC_CLAMP_ACTIVE")
            conductance = torch.reciprocal(interpolated)
            if bool((conductance > 1.0).any().item()):
                raise Q40GridMappingError("GRID_MAPPING_CONDUCTANCE_CLAMP_ACTIVE")
        elif domain == "conductance":
            if bool(((y < spec.adc_min_ohm) | (y > spec.adc_max_ohm)).any().item()):
                raise Q40GridMappingError("GRID_MAPPING_ADC_CLAMP_ACTIVE")
            conductance = cubic_spline_interpolate(x, torch.reciprocal(y).unsqueeze(0), query, boundary_condition=spec.interpolation_boundary_condition)
            if not bool(torch.isfinite(conductance).all().item()):
                raise Q40GridMappingError("GRID_MAPPING_NONFINITE_INTERPOLATION")
            if bool((conductance > 1.0).any().item()):
                raise Q40GridMappingError("GRID_MAPPING_CONDUCTANCE_CLAMP_ACTIVE")
        else:
            raise Q40GridMappingError("GRID_MAPPING_INTERPOLATION_DOMAIN_UNSUPPORTED")
        output[channel_index, channel_grid_mask] = conductance[0]
        feature_mask[channel_index, channel_grid_mask] = True
        # Exact linear weights for the not-a-knot spline: basis identity matrix.
        weights_rows = _spline_weights_cached(
            tuple(float(v) for v in x.tolist()),
            tuple(float(v) for v in query.tolist()),
        )
        knot_raw_indices = raw_global.index_select(0, raw_order.index_select(0, torch.nonzero(channel_accepted, as_tuple=False).flatten()))
        knot_timestamps = timestamps.index_select(0, raw_order.index_select(0, torch.nonzero(channel_accepted, as_tuple=False).flatten()))
        cells: list[Q40GridCell] = []
        for local_index, grid_index in enumerate(torch.nonzero(channel_grid_mask, as_tuple=False).flatten().tolist()):
            row_values = weights_rows[local_index]
            nonzero = [k for k, value in enumerate(row_values) if abs(value) > 0.0]
            if not nonzero:
                raise Q40GridMappingError("GRID_MAPPING_EMPTY_WEIGHTS")
            total = sum(row_values[k] for k in nonzero)
            if abs(total - 1.0) > 1e-9:
                raise Q40GridMappingError("GRID_MAPPING_WEIGHTS_NOT_NORMALIZED")
            cells.append(Q40GridCell(
                grid_index=int(grid_index),
                temperature_c=float(grid[grid_index]),
                raw_group_indices=tuple(int(knot_raw_indices[k].item()) for k in nonzero),
                timestamp_ms=tuple(float(knot_timestamps[k].item()) for k in nonzero),
                weights=tuple(float(row_values[k]) for k in nonzero),
            ))
        channel_maps.append(Q40ChannelGridMapping(
            channel_index=channel_index,
            cells=tuple(cells),
            grid_mask=tuple(bool(v) for v in channel_grid_mask.tolist()),
        ))

    if not any(any(channel.grid_mask) for channel in channel_maps):
        raise Q40GridMappingError("GRID_MAPPING_NO_CHANNEL_SUPPORT")
    q40_validity_digest = _sha256_json({f"mox:R{i+1}": [bool(v) for v in q40_validity[i].tolist()] for i in range(17)})
    placeholder = Q40PhaseGridMapping(
        phase=phase,
        direction=direction,
        policy_version=GRID_MAPPING_POLICY_VERSION,
        config_fingerprint=config.fingerprint,
        interpolation_domain=spec.interpolation_domain or "unspecified",
        selected_group_indices=selected,
        grid_policy_version=CONFIG_GRID_POLICY_VERSION,
        temperature_grid=grid,
        temperature_mask=tuple(bool(v) for v in temperature_mask.tolist()),
        channels=tuple(channel_maps),
        source_q40_channel_mask_sha256=q40_validity_digest,
        mapping_digest="0" * 64,
        values=output.to(dtype=torch.float32),
        feature_mask=feature_mask,
        temperature_mask_tensor=temperature_mask,
    )
    digest = compute_q40_grid_mapping_digest(placeholder)
    return replace(placeholder, mapping_digest=digest)


__all__ = [
    "GRID_MAPPING_POLICY_VERSION",
    "Q40ChannelGridMapping",
    "Q40GridCell",
    "Q40GridMappingError",
    "Q40PhaseGridMapping",
    "build_q40_grid_mapping",
    "compute_q40_grid_mapping_digest",
    "verify_q40_grid_mapping",
]
