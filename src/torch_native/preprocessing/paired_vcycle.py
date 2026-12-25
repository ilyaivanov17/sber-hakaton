"""PT-005 paired V-cycle preprocessing.

This module is deliberately separate from PT-004. It uses UserLabel phase
blocks from the existing segmenter, then selects the final high-temperature
run before the global trough and the first high-temperature run after it.
Only the boundary detector is smoothed; feature construction uses original
Timestamp groups and the existing interpolation/compensation code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.torch_native.preprocessing.normalization import (
    TimestampGroupNormalizationResult,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.pipeline import (
    FeatureBuildResult,
    FeatureBuildStatus,
    FeaturePipelineConfig,
    FeaturePipelineConfigError,
    _build_feature_sample_from_segmentation,
    _failure,
    _mean_temperature,
)
from src.torch_native.preprocessing.segmentation import (
    PhaseSegment,
    PhaseSegmentStatus,
    PhaseSegmentationResult,
    SweepBounds,
    SweepStatus,
    segment_timestamp_groups,
)
from src.torch_native.preprocessing.pipeline import load_feature_pipeline_config
from src.torch_native.preprocessing.spec import PreprocessingSpecError


class PairedVCycleConfigError(ValueError):
    """Raised when PT-005 configuration is invalid or incomplete."""


@dataclass(frozen=True)
class PairedVCycleSelectionSpec:
    """Frozen, source-derived constraints for paired V-cycle selection."""

    algorithm: str = "last_high_run_before_global_trough__first_high_run_after_global_trough"
    smoothing: str = "rolling_median"
    smoothing_window_ms: float = 500.0
    high_run_min_temperature_c: float = 340.0
    high_run_min_duration_s: float = 2.0
    peak_plateau_tolerance_c: float = 0.5
    trough_temperature_min_c: float = 160.0
    trough_temperature_max_c: float = 200.0
    minimum_cooling_leg_span_c: float = 160.0
    minimum_heating_leg_span_c: float = 160.0
    maximum_endpoint_peak_delta_c: float = 15.0
    minimum_cycle_duration_s: float = 25.0
    trough_position_min_fraction: float = 0.30
    trough_position_max_fraction: float = 0.70
    service_band_min_c: float = 295.0
    service_band_max_c: float = 305.0
    maximum_contiguous_service_band_duration_s: float = 2.5

    def __post_init__(self) -> None:
        if self.algorithm != "last_high_run_before_global_trough__first_high_run_after_global_trough":
            raise PairedVCycleConfigError("Unsupported paired V-cycle selection algorithm.")
        if self.smoothing != "rolling_median":
            raise PairedVCycleConfigError("Only rolling_median boundary smoothing is supported.")
        numeric = {key: value for key, value in asdict(self).items() if key not in {"algorithm", "smoothing"}}
        for name, value in numeric.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise PairedVCycleConfigError(f"{name} must be a finite number.")
        if self.smoothing_window_ms <= 0:
            raise PairedVCycleConfigError("smoothing_window_ms must be positive.")
        if self.high_run_min_duration_s <= 0:
            raise PairedVCycleConfigError("high_run_min_duration_s must be positive.")
        if self.peak_plateau_tolerance_c < 0:
            raise PairedVCycleConfigError("peak_plateau_tolerance_c must be non-negative.")
        if self.trough_temperature_max_c <= self.trough_temperature_min_c:
            raise PairedVCycleConfigError("Invalid trough temperature range.")
        if self.minimum_cooling_leg_span_c <= 0 or self.minimum_heating_leg_span_c <= 0:
            raise PairedVCycleConfigError("Minimum leg spans must be positive.")
        if self.maximum_endpoint_peak_delta_c <= 0:
            raise PairedVCycleConfigError("maximum_endpoint_peak_delta_c must be positive.")
        if self.minimum_cycle_duration_s <= 0:
            raise PairedVCycleConfigError("minimum_cycle_duration_s must be positive.")
        if not 0 <= self.trough_position_min_fraction < self.trough_position_max_fraction <= 1:
            raise PairedVCycleConfigError("Invalid trough position fraction bounds.")
        if self.service_band_max_c <= self.service_band_min_c:
            raise PairedVCycleConfigError("Invalid service temperature band.")
        if self.maximum_contiguous_service_band_duration_s <= 0:
            raise PairedVCycleConfigError("Service-band dwell limit must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedVCycleSelection:
    """Result for one phase block; bounds are half-open and share one trough."""

    accepted: bool
    cooling: SweepBounds | None
    heating: SweepBounds | None
    reason: str
    diagnostics: tuple[tuple[str, float], ...]

    def diagnostic_dict(self) -> dict[str, float]:
        return dict(self.diagnostics)


@dataclass(frozen=True)
class PairedVCyclePipelineConfig:
    """PT-005 wrapper around the stable PT-004 feature transforms."""

    identifier: str
    base_pipeline_config_path: Path
    base_pipeline_config: Any
    selection: PairedVCycleSelectionSpec
    nominal_filter_sample_rate_hz_by_pack: tuple[tuple[str, float], ...]
    filter_sample_rate_policy: str
    schema_version: int = 2

    def __post_init__(self) -> None:
        if not self.identifier.strip():
            raise PairedVCycleConfigError("identifier must be non-empty.")
        if self.filter_sample_rate_policy != "phase_median_timestamp_delta":
            raise PairedVCycleConfigError(
                "filter_sample_rate_policy must be 'phase_median_timestamp_delta'."
            )
        mapping = dict(self.nominal_filter_sample_rate_hz_by_pack)
        expected = {"Pack_1", "Pack_2", "Pack_3", "Pack_4"}
        if set(mapping) != expected:
            raise PairedVCycleConfigError(
                "nominal_filter_sample_rate_hz_by_pack must define Pack_1 through Pack_4."
            )
        for pack, rate in mapping.items():
            if not math.isfinite(float(rate)) or float(rate) <= 0:
                raise PairedVCycleConfigError(f"Invalid filter sample rate for {pack}.")

    @property
    def base_fingerprint(self) -> str:
        return str(self.base_pipeline_config.fingerprint)

    @property
    def fingerprint(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "identifier": self.identifier,
            "base_pipeline_config": self.base_pipeline_config_path.name,
            "base_pipeline_fingerprint": self.base_fingerprint,
            "selection": self.selection.to_dict(),
            "nominal_filter_sample_rate_hz_by_pack": dict(self.nominal_filter_sample_rate_hz_by_pack),
            "filter_sample_rate_policy": self.filter_sample_rate_policy,
            "resampling_policy": "none_preserve_native_cadence",
            "phase_source": "UserLabel",
            "class_label_policy": "pack_scoped",
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return sha256(encoded).hexdigest()

    @property
    def cache_identity(self) -> str:
        return f"{self.identifier}:{self.fingerprint[:16]}"

    def resolve_for_pack(self, pack: str) -> FeaturePipelineConfig:
        rates = dict(self.nominal_filter_sample_rate_hz_by_pack)
        if pack not in rates:
            raise PairedVCycleConfigError(f"No PT-005 nominal filter cadence declared for {pack!r}.")
        base = self.base_pipeline_config.resolve_for_pack(pack)
        try:
            pt005_spec = replace(
                base.spec,
                identifier="pt005_paired_vcycle_preprocessing_spec_v2",
                filter_sample_rate_hz=float(rates[pack]),
            )
            return replace(
                base,
                spec=pt005_spec,
                identifier=self.identifier,
            )
        except (TypeError, ValueError, PreprocessingSpecError) as exc:
            raise PairedVCycleConfigError(f"Cannot resolve PT-005 config for {pack}: {exc}") from exc


def load_paired_vcycle_config(path: str | Path) -> PairedVCyclePipelineConfig:
    """Load PT-005 JSON and its referenced PT-004 transform configuration."""
    config_path = Path(path).expanduser().resolve()
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PairedVCycleConfigError(f"Cannot read PT-005 config {config_path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise PairedVCycleConfigError("PT-005 config schema_version must be 2.")
    base_name = payload.get("base_pipeline_config")
    if not isinstance(base_name, str) or not base_name.strip():
        raise PairedVCycleConfigError("base_pipeline_config must be a non-empty relative filename.")
    base_path = (config_path.parent / base_name).resolve()
    try:
        base_path.relative_to(config_path.parent)
    except ValueError as exc:
        raise PairedVCycleConfigError("base_pipeline_config must stay inside the config directory.") from exc
    base_config = load_feature_pipeline_config(base_path)
    selection_payload = payload.get("sweep_selection")
    if not isinstance(selection_payload, dict):
        raise PairedVCycleConfigError("sweep_selection must be an object.")
    try:
        selection = PairedVCycleSelectionSpec(**selection_payload)
    except TypeError as exc:
        raise PairedVCycleConfigError(f"Invalid sweep_selection fields: {exc}") from exc
    rates_payload = payload.get("nominal_filter_sample_rate_hz_by_pack")
    if not isinstance(rates_payload, dict):
        raise PairedVCycleConfigError("nominal_filter_sample_rate_hz_by_pack must be an object.")
    rates = tuple(sorted((str(key), float(value)) for key, value in rates_payload.items()))
    sample_rate_policy = payload.get("filter_sample_rate_policy")
    if not isinstance(sample_rate_policy, str) or not sample_rate_policy.strip():
        raise PairedVCycleConfigError("filter_sample_rate_policy must be a non-empty string.")
    return PairedVCyclePipelineConfig(
        identifier=str(payload.get("identifier", "")),
        base_pipeline_config_path=base_path,
        base_pipeline_config=base_config,
        selection=selection,
        nominal_filter_sample_rate_hz_by_pack=rates,
        filter_sample_rate_policy=sample_rate_policy,
        schema_version=2,
    )


def _contiguous_runs(mask: torch.Tensor) -> list[tuple[int, int]]:
    """Return half-open runs of True positions in a one-dimensional bool tensor."""
    if mask.ndim != 1 or mask.dtype is not torch.bool:
        raise TypeError("mask must be a 1D bool tensor.")
    indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()
    if not indices:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for current in indices[1:]:
        current = int(current)
        if current == previous + 1:
            previous = current
            continue
        runs.append((start, previous + 1))
        start = previous = current
    runs.append((start, previous + 1))
    return runs


def _rolling_median(values: torch.Tensor, *, window_samples: int) -> torch.Tensor:
    if values.ndim != 1 or values.dtype not in (torch.float32, torch.float64):
        raise TypeError("values must be a 1D float tensor.")
    if values.numel() < 3:
        raise ValueError("At least three values are required for rolling-median smoothing.")
    window = max(3, int(window_samples))
    if window % 2 == 0:
        window += 1
    maximum_odd = values.numel() if values.numel() % 2 else values.numel() - 1
    window = min(window, maximum_odd)
    if window < 3:
        raise ValueError("Series is too short for rolling-median smoothing.")
    pad = window // 2
    padded = F.pad(values.reshape(1, 1, -1), (pad, pad), mode="replicate").reshape(-1)
    return padded.unfold(0, window, 1).median(dim=1).values


def _last_near_maximum(values: torch.Tensor, start: int, stop: int, tolerance_c: float) -> int:
    window = values[start:stop]
    maximum = float(window.max().item())
    candidates = torch.nonzero(window >= maximum - tolerance_c, as_tuple=False).flatten()
    if candidates.numel() == 0:
        return start + int(torch.argmax(window).item())
    return start + int(candidates[-1].item())


def select_paired_vcycle_bounds(
    temperatures_c: torch.Tensor,
    timestamps_ms: torch.Tensor,
    spec: PairedVCycleSelectionSpec,
) -> PairedVCycleSelection:
    """Select the paired high→low→high cycle inside one labelled phase block."""
    if not isinstance(spec, PairedVCycleSelectionSpec):
        raise TypeError("spec must be PairedVCycleSelectionSpec.")
    if temperatures_c.ndim != 1 or timestamps_ms.ndim != 1:
        raise ValueError("temperatures_c and timestamps_ms must be one-dimensional.")
    if temperatures_c.numel() != timestamps_ms.numel():
        raise ValueError("Temperature and timestamp lengths differ.")
    if temperatures_c.numel() < 9:
        return PairedVCycleSelection(False, None, None, "phase_too_short", ())
    temperatures = temperatures_c.to(dtype=torch.float64, device="cpu")
    timestamps = timestamps_ms.to(dtype=torch.float64, device="cpu")
    if not bool(torch.isfinite(temperatures).all().item()):
        return PairedVCycleSelection(False, None, None, "non_finite_temperature", ())
    if not bool(torch.isfinite(timestamps).all().item()):
        return PairedVCycleSelection(False, None, None, "non_finite_timestamp", ())
    deltas_ms = torch.diff(timestamps)
    if not bool((deltas_ms > 0).all().item()):
        return PairedVCycleSelection(False, None, None, "non_increasing_timestamps", ())
    cadence_ms = float(torch.median(deltas_ms).item())
    if not math.isfinite(cadence_ms) or cadence_ms <= 0:
        return PairedVCycleSelection(False, None, None, "invalid_timestamp_cadence", ())
    smooth_window_samples = max(3, int(round(spec.smoothing_window_ms / cadence_ms)))
    smoothed = _rolling_median(temperatures, window_samples=smooth_window_samples)
    smoothed_trough_index = int(torch.argmin(smoothed).item())
    refine_radius = smooth_window_samples
    refine_start = max(1, smoothed_trough_index - refine_radius)
    refine_stop = min(len(temperatures) - 1, smoothed_trough_index + refine_radius + 1)
    trough_index = refine_start + int(torch.argmin(temperatures[refine_start:refine_stop]).item())
    if trough_index < 2 or trough_index >= len(smoothed) - 2:
        return PairedVCycleSelection(False, None, None, "trough_at_phase_edge", ())

    high = smoothed >= spec.high_run_min_temperature_c
    left_runs = _contiguous_runs(high[:trough_index])
    right_runs = [(a + trough_index + 1, b + trough_index + 1)
                  for a, b in _contiguous_runs(high[trough_index + 1:])]
    if not left_runs or not right_runs:
        return PairedVCycleSelection(False, None, None, "missing_high_temperature_run", ())

    left_start, left_stop = left_runs[-1]
    right_start, right_stop = right_runs[0]
    left_duration = float((timestamps[left_stop - 1] - timestamps[left_start]).item() / 1000.0)
    right_duration = float((timestamps[right_stop - 1] - timestamps[right_start]).item() / 1000.0)
    if left_duration < spec.high_run_min_duration_s or right_duration < spec.high_run_min_duration_s:
        return PairedVCycleSelection(False, None, None, "high_temperature_run_too_short", (
            ("left_high_run_duration_s", left_duration),
            ("right_high_run_duration_s", right_duration),
        ))

    start_index = _last_near_maximum(smoothed, left_start, left_stop, spec.peak_plateau_tolerance_c)
    end_index = _last_near_maximum(smoothed, right_start, right_stop, spec.peak_plateau_tolerance_c)
    if not (start_index < trough_index < end_index):
        return PairedVCycleSelection(False, None, None, "invalid_peak_trough_order", ())
    start_temp = float(smoothed[start_index].item())
    smoothed_trough_temp = float(smoothed[trough_index].item())
    trough_temp = float(temperatures[trough_index].item())
    end_temp = float(smoothed[end_index].item())
    cooling_span = start_temp - smoothed_trough_temp
    heating_span = end_temp - smoothed_trough_temp
    endpoint_delta = abs(start_temp - end_temp)
    duration_s = float((timestamps[end_index] - timestamps[start_index]).item() / 1000.0)
    trough_fraction = (trough_index - start_index) / max(end_index - start_index, 1)

    cycle_band = (
        (smoothed[start_index:end_index + 1] >= spec.service_band_min_c)
        & (smoothed[start_index:end_index + 1] <= spec.service_band_max_c)
    )
    band_runs = _contiguous_runs(cycle_band)
    max_service_dwell_s = 0.0
    for local_start, local_stop in band_runs:
        absolute_start = start_index + local_start
        absolute_stop = start_index + local_stop
        if absolute_stop - absolute_start > 1:
            dwell = float((timestamps[absolute_stop - 1] - timestamps[absolute_start]).item() / 1000.0)
        else:
            dwell = 0.0
        max_service_dwell_s = max(max_service_dwell_s, dwell)

    diagnostics = (
        ("start_peak_c", start_temp),
        ("trough_c", trough_temp),
        ("smoothed_trough_c", smoothed_trough_temp),
        ("end_peak_c", end_temp),
        ("cooling_span_c", cooling_span),
        ("heating_span_c", heating_span),
        ("endpoint_delta_c", endpoint_delta),
        ("cycle_duration_s", duration_s),
        ("trough_fraction", trough_fraction),
        ("max_service_band_dwell_s", max_service_dwell_s),
        ("cadence_ms", cadence_ms),
        ("smoothing_window_samples", float(smooth_window_samples)),
        ("start_index", float(start_index)),
        ("trough_index", float(trough_index)),
        ("end_index", float(end_index)),
    )
    failures: list[str] = []
    if not spec.trough_temperature_min_c <= trough_temp <= spec.trough_temperature_max_c:
        failures.append("trough_temperature_out_of_range")
    if cooling_span < spec.minimum_cooling_leg_span_c:
        failures.append("cooling_leg_amplitude_too_small")
    if heating_span < spec.minimum_heating_leg_span_c:
        failures.append("heating_leg_amplitude_too_small")
    if endpoint_delta > spec.maximum_endpoint_peak_delta_c:
        failures.append("endpoint_peak_mismatch")
    if duration_s < spec.minimum_cycle_duration_s:
        failures.append("cycle_duration_too_short")
    if not spec.trough_position_min_fraction <= trough_fraction <= spec.trough_position_max_fraction:
        failures.append("trough_position_out_of_range")
    if max_service_dwell_s > spec.maximum_contiguous_service_band_duration_s:
        failures.append("service_band_dwell_inside_cycle")
    if failures:
        return PairedVCycleSelection(False, None, None, ";".join(failures), diagnostics)

    cooling = SweepBounds("cooling", start_index, trough_index + 1)
    heating = SweepBounds("heating", trough_index, end_index + 1)
    return PairedVCycleSelection(True, cooling, heating, "accepted", diagnostics)


def build_feature_sample_pt005(
    grouped: TimestampGroupNormalizationResult,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
) -> FeatureBuildResult:
    """Build a PT-005 feature sample using a shared paired V-cycle per phase."""
    if not isinstance(grouped, TimestampGroupNormalizationResult):
        raise TypeError("grouped must be a TimestampGroupNormalizationResult.")
    if not isinstance(config, PairedVCyclePipelineConfig):
        raise TypeError("config must be PairedVCyclePipelineConfig.")
    try:
        resolved = config.resolve_for_pack(pack)
    except (PairedVCycleConfigError, FeaturePipelineConfigError) as exc:
        return _failure(grouped.source_path, FeatureBuildStatus.INPUT_ERROR, str(exc))

    segmentation = segment_timestamp_groups(
        grouped,
        tie_break_policy=resolved.spec.sweep_tie_break_policy,
        threshold_c=resolved.spec.direction_threshold_c,
        max_timestamp_gap_ms=resolved.max_timestamp_gap_ms,
    )
    selected_segments: list[PhaseSegment] = []
    phase_configs: dict[str, FeaturePipelineConfig] = {}
    rejected: list[str] = []
    for segment in segmentation.segments:
        temperatures = torch.tensor(
            [_mean_temperature(group) for group in segment.groups],
            dtype=torch.float64,
        )
        timestamps = torch.tensor(
            [group.numeric.timestamp_ms for group in segment.groups],
            dtype=torch.float64,
        )
        selection = select_paired_vcycle_bounds(temperatures, timestamps, config.selection)
        if not selection.accepted or selection.cooling is None or selection.heating is None:
            rejected.append(f"{segment.phase}/{segment.cycle}:{selection.reason}")
            selected_segments.append(replace(
                segment,
                cooling_sweep=None,
                heating_sweep=None,
                cooling_sweep_status=SweepStatus.MISSING,
                heating_sweep_status=SweepStatus.MISSING,
                diagnostic_status=PhaseSegmentStatus.MISSING_BOTH_SWEEPS,
            ))
            continue
        cadence_ms = selection.diagnostic_dict().get("cadence_ms")
        if cadence_ms is None or not math.isfinite(float(cadence_ms)) or float(cadence_ms) <= 0:
            rejected.append(f"{segment.phase}/{segment.cycle}:invalid_filter_sample_rate_cadence")
            selected_segments.append(replace(
                segment,
                cooling_sweep=None,
                heating_sweep=None,
                cooling_sweep_status=SweepStatus.MISSING,
                heating_sweep_status=SweepStatus.MISSING,
                diagnostic_status=PhaseSegmentStatus.MISSING_BOTH_SWEEPS,
            ))
            continue
        measured_sample_rate_hz = 1000.0 / float(cadence_ms)
        try:
            phase_configs[segment.phase] = replace(
                resolved,
                spec=replace(
                    resolved.spec,
                    filter_sample_rate_hz=measured_sample_rate_hz,
                ),
            )
        except (TypeError, ValueError, PreprocessingSpecError) as exc:
            rejected.append(
                f"{segment.phase}/{segment.cycle}:invalid_filter_sample_rate:{type(exc).__name__}"
            )
            selected_segments.append(replace(
                segment,
                cooling_sweep=None,
                heating_sweep=None,
                cooling_sweep_status=SweepStatus.MISSING,
                heating_sweep_status=SweepStatus.MISSING,
                diagnostic_status=PhaseSegmentStatus.MISSING_BOTH_SWEEPS,
            ))
            continue
        selected_segments.append(replace(
            segment,
            cooling_sweep=selection.cooling,
            heating_sweep=selection.heating,
            cooling_sweep_status=SweepStatus.READY,
            heating_sweep_status=SweepStatus.READY,
            diagnostic_status=PhaseSegmentStatus.FEATURE_READY,
        ))

    updated_segmentation = replace(segmentation, segments=tuple(selected_segments))
    if rejected:
        return _failure(
            grouped.source_path,
            FeatureBuildStatus.SEGMENTATION_NOT_READY,
            "PT-005 paired V-cycle selector rejected phase(s): " + ", ".join(rejected),
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            missing_phases=updated_segmentation.missing_phases,
        )
    return _build_feature_sample_from_segmentation(
        grouped,
        resolved,
        updated_segmentation,
        phase_configs=phase_configs,
    )


def build_feature_sample_from_csv_pt005(
    path: str | Path,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
    encoding: str = "utf-8-sig",
) -> FeatureBuildResult:
    """Normalize one raw CSV and build features using the PT-005 selector."""
    if not isinstance(config, PairedVCyclePipelineConfig):
        raise TypeError("config must be PairedVCyclePipelineConfig.")
    source_path = str(path)
    try:
        resolved = config.resolve_for_pack(pack)
        grouped = normalize_timestamp_groups_csv(
            path,
            encoding=encoding,
            repair_policy=resolved.spec.csv_repair_policy,
        )
    except (OSError, ValueError, FeaturePipelineConfigError, PairedVCycleConfigError) as exc:
        return _failure(source_path, FeatureBuildStatus.INPUT_ERROR, f"{type(exc).__name__}: {exc}")
    return build_feature_sample_pt005(grouped, config, pack=pack)


__all__ = [
    "PairedVCycleConfigError",
    "PairedVCycleSelectionSpec",
    "PairedVCycleSelection",
    "PairedVCyclePipelineConfig",
    "load_paired_vcycle_config",
    "select_paired_vcycle_bounds",
    "build_feature_sample_pt005",
    "build_feature_sample_from_csv_pt005",
]
