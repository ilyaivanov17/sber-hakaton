"""End-to-end PT-004 raw-grouped → feature sample orchestration.

This module keeps every unresolved preprocessing choice explicit in
FeaturePipelineConfig. It is a project reconstruction, not a claim of
organizer parity.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Literal

import torch

from src.torch_native.contracts import validate_feature_mask
from src.torch_native.preprocessing.features import (
    CompensatedBlock,
    assemble_feature_sample,
    compensate_three_segments,
)
from src.torch_native.preprocessing.filtering import butterworth_filter_temperature
from src.torch_native.preprocessing.interpolation import cubic_spline_interpolate
from src.torch_native.preprocessing.normalization import (
    CHANNEL_NAMES,
    OBSERVED_PHASE_ORDER,
    ResistanceStatus,
    TimestampGroupNormalizationResult,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.segmentation import (
    PhaseSegment,
    PhaseSegmentationResult,
    segment_timestamp_groups,
)
from src.torch_native.preprocessing.spec import (
    PreprocessingSpec,
    PreprocessingSpecError,
)


MissingResistancePolicy = Literal["exclude_points", "fill_adc_max"]
OutOfRangePolicy = Literal["exclude_points", "clip"]
_MISSING_POLICIES = {"exclude_points", "fill_adc_max"}
_OUT_OF_RANGE_POLICIES = {"exclude_points", "clip"}
NO_FEATURE_SUPPORT = "no_feature_support"


class FeaturePipelineConfigError(ValueError):
    """Raised when the pipeline configuration or its policies are invalid."""


class FeatureBuildStatus(str, Enum):
    """Explicit outcome of one raw-measurement feature build attempt."""

    FEATURE_READY = "feature_ready"
    INPUT_ERROR = "input_error"
    SEGMENTATION_NOT_READY = "segmentation_not_ready"
    FILTER_ERROR = "filter_error"
    NON_MONOTONIC_TEMPERATURE = "non_monotonic_temperature"
    INSUFFICIENT_TEMPERATURE_POINTS = "insufficient_temperature_points"
    INTERPOLATION_ERROR = "interpolation_error"
    FEATURE_INVARIANT_ERROR = "feature_invariant_error"


@dataclass(frozen=True)
class FeaturePipelineConfig:
    """Versioned explicit policy set for one PT-004 feature cache build.

    ``spec`` carries the documented grid/filter/interpolation/compensation
    variants. The remaining feature-level ambiguity is explicitly selected by
    missing/out-of-range policies and Timestamp gap cutoff configuration. A
    scalar cutoff is used for one direct measurement; a Pack-keyed cutoff map
    must be resolved with ``resolve_for_pack(pack)`` before feature building.
    The channel-validity variant must be per-channel feature masking because
    this pipeline always emits both shared X mask rows and the per-channel
    sidecar.
    """

    spec: PreprocessingSpec
    missing_resistance_policy: MissingResistancePolicy
    out_of_range_policy: OutOfRangePolicy
    identifier: str
    max_timestamp_gap_ms: float | None = None
    max_timestamp_gap_ms_by_pack: (
        tuple[tuple[str, float], ...] | Mapping[str, float] | None
    ) = None
    gap_cutoff_policy: str = "explicit"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.spec, PreprocessingSpec):
            raise TypeError("spec must be a PreprocessingSpec instance.")
        self.spec.require_executable()
        if self.spec.channel_validity_policy != "per_channel_feature_mask":
            raise FeaturePipelineConfigError(
                "Pipeline requires spec.channel_validity_policy='per_channel_feature_mask'."
            )
        if self.max_timestamp_gap_ms is not None:
            if not isinstance(self.max_timestamp_gap_ms, (int, float)) or not math.isfinite(
                float(self.max_timestamp_gap_ms)
            ) or self.max_timestamp_gap_ms <= 0:
                raise FeaturePipelineConfigError(
                    "max_timestamp_gap_ms must be a finite positive number."
                )
        if self.max_timestamp_gap_ms_by_pack is not None:
            raw_map = self.max_timestamp_gap_ms_by_pack
            if isinstance(raw_map, Mapping):
                items = raw_map.items()
            else:
                items = raw_map
            normalized: list[tuple[str, float]] = []
            try:
                for key, value in items:
                    name = str(key).strip()
                    if not name:
                        raise FeaturePipelineConfigError(
                            "max_timestamp_gap_ms_by_pack keys must be non-empty."
                        )
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise FeaturePipelineConfigError(
                            "max_timestamp_gap_ms_by_pack values must be numeric."
                        )
                    cutoff = float(value)
                    if not math.isfinite(cutoff) or cutoff <= 0:
                        raise FeaturePipelineConfigError(
                            "max_timestamp_gap_ms_by_pack values must be finite and positive."
                        )
                    normalized.append((name, cutoff))
            except TypeError as exc:
                raise FeaturePipelineConfigError(
                    "max_timestamp_gap_ms_by_pack must be a Pack->cutoff mapping."
                ) from exc
            if not normalized:
                raise FeaturePipelineConfigError(
                    "max_timestamp_gap_ms_by_pack must not be empty."
                )
            if len({name for name, _ in normalized}) != len(normalized):
                raise FeaturePipelineConfigError(
                    "max_timestamp_gap_ms_by_pack contains duplicate Packs."
                )
            object.__setattr__(
                self,
                "max_timestamp_gap_ms_by_pack",
                tuple(sorted(normalized)),
            )
        if (self.max_timestamp_gap_ms is None) == (self.max_timestamp_gap_ms_by_pack is None):
            raise FeaturePipelineConfigError(
                "Set exactly one of max_timestamp_gap_ms or max_timestamp_gap_ms_by_pack."
            )
        if not isinstance(self.gap_cutoff_policy, str) or not self.gap_cutoff_policy.strip():
            raise FeaturePipelineConfigError("gap_cutoff_policy must be a non-empty string.")
        if self.missing_resistance_policy not in _MISSING_POLICIES:
            raise FeaturePipelineConfigError(
                "missing_resistance_policy must be one of: exclude_points, fill_adc_max."
            )
        if self.out_of_range_policy not in _OUT_OF_RANGE_POLICIES:
            raise FeaturePipelineConfigError(
                "out_of_range_policy must be one of: exclude_points, clip."
            )
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise FeaturePipelineConfigError("identifier must be a non-empty string.")
        if not isinstance(self.schema_version, int) or self.schema_version < 1:
            raise FeaturePipelineConfigError("schema_version must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        pack_gaps = self.max_timestamp_gap_ms_by_pack
        return {
            "schema_version": self.schema_version,
            "identifier": self.identifier,
            "gap_cutoff_policy": self.gap_cutoff_policy,
            "max_timestamp_gap_ms": (
                None if self.max_timestamp_gap_ms is None else float(self.max_timestamp_gap_ms)
            ),
            "max_timestamp_gap_ms_by_pack": (
                None
                if pack_gaps is None
                else {
                    name: float(value)
                    for name, value in sorted(
                        pack_gaps.items() if isinstance(pack_gaps, Mapping) else pack_gaps
                    )
                }
            ),
            "missing_resistance_policy": self.missing_resistance_policy,
            "out_of_range_policy": self.out_of_range_policy,
            "preprocessing_spec": self.spec.to_dict(),
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    @property
    def cache_identity(self) -> str:
        return f"{self.identifier}:{self.fingerprint[:16]}"

    def with_max_timestamp_gap_ms(self, value: float) -> "FeaturePipelineConfig":
        """Return an explicit all-Pack scalar override (diagnostic/manual run)."""
        return replace(
            self,
            max_timestamp_gap_ms=value,
            max_timestamp_gap_ms_by_pack=None,
            gap_cutoff_policy="explicit_override",
        )

    def resolve_for_pack(self, pack: str) -> "FeaturePipelineConfig":
        """Resolve the timestamp gap for one Pack; unknown Packs fail closed."""
        if not isinstance(pack, str) or not pack.strip():
            raise FeaturePipelineConfigError("pack must be a non-empty string.")
        if self.max_timestamp_gap_ms is not None:
            return self
        pack = pack.strip()
        mapping = dict(self.max_timestamp_gap_ms_by_pack or ())
        if pack not in mapping:
            raise FeaturePipelineConfigError(
                f"No Timestamp gap cutoff configured for Pack {pack!r}; "
                f"configured Packs: {sorted(mapping)}."
            )
        return replace(
            self,
            max_timestamp_gap_ms=mapping[pack],
            max_timestamp_gap_ms_by_pack=None,
        )


def load_feature_pipeline_config(path: str | Path) -> FeaturePipelineConfig:
    """Load an explicit JSON pipeline configuration; no cutoffs are guessed."""
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "identifier",
        "missing_resistance_policy",
        "out_of_range_policy",
        "preprocessing_spec",
    }
    allowed = required | {
        "max_timestamp_gap_ms",
        "max_timestamp_gap_ms_by_pack",
        "gap_cutoff_policy",
    }
    missing = required - set(data)
    if missing:
        raise FeaturePipelineConfigError(
            f"Pipeline config is missing fields: {sorted(missing)}."
        )
    unexpected = set(data) - allowed
    if unexpected:
        raise FeaturePipelineConfigError(
            f"Pipeline config contains unknown fields: {sorted(unexpected)}."
        )
    spec_data = data["preprocessing_spec"]
    if not isinstance(spec_data, dict):
        raise FeaturePipelineConfigError("preprocessing_spec must be an object.")
    try:
        spec = PreprocessingSpec(**spec_data)
    except TypeError as exc:
        raise FeaturePipelineConfigError(
            f"Invalid preprocessing_spec fields: {exc}"
        ) from exc
    return FeaturePipelineConfig(
        spec=spec,
        max_timestamp_gap_ms=data.get("max_timestamp_gap_ms"),
        max_timestamp_gap_ms_by_pack=data.get("max_timestamp_gap_ms_by_pack"),
        gap_cutoff_policy=data.get("gap_cutoff_policy", "explicit"),
        missing_resistance_policy=data["missing_resistance_policy"],
        out_of_range_policy=data["out_of_range_policy"],
        identifier=data["identifier"],
        schema_version=data["schema_version"],
    )


@dataclass(frozen=True)
class FeatureBuildResult:
    """Feature build outcome, retaining explicit diagnostics for failures."""

    source_path: str
    status: FeatureBuildStatus
    features: torch.Tensor | None = None
    feature_mask: torch.Tensor | None = None
    temperature_support_mask: torch.Tensor | None = None
    diagnostic_detail: str = ""
    diagnostic_codes: tuple[str, ...] = ()
    phase_sequence: tuple[str, ...] = ()
    cycle_sequence: tuple[str, ...] = ()
    missing_phases: tuple[str, ...] = ()

    @property
    def feature_ready(self) -> bool:
        """Technical pipeline success: finite X and M_feature were assembled."""
        return (
            self.status is FeatureBuildStatus.FEATURE_READY
            and self.features is not None
            and self.feature_mask is not None
        )

    @property
    def has_feature_support(self) -> bool:
        """True only when M_feature contains at least one usable position."""
        return self.feature_mask is not None and bool(self.feature_mask.any().item())

    @property
    def classification_eligible(self) -> bool:
        """True only for technically ready measurements with usable features."""
        return self.feature_ready and self.has_feature_support

    @property
    def no_feature_support(self) -> bool:
        """True for a technically ready measurement whose M_feature is all false."""
        return self.feature_ready and not self.has_feature_support

    @property
    def eligibility_status(self) -> str:
        """Explicit classification eligibility label for diagnostics/manifests."""
        if not self.feature_ready:
            return "not_feature_ready"
        return "eligible" if self.has_feature_support else NO_FEATURE_SUPPORT


@dataclass(frozen=True)
class _SweepCurve:
    values: torch.Tensor
    temperature_mask: torch.Tensor
    feature_mask: torch.Tensor
    source_start_timestamp_ms: float = 0.0
    source_stop_timestamp_ms: float = 0.0


class _CurveFailure(Exception):
    def __init__(self, status: FeatureBuildStatus, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _mean_temperature(group) -> float:
    values = group.numeric.temperature_values
    if not values:
        raise _CurveFailure(
            FeatureBuildStatus.INPUT_ERROR,
            f"Numeric group at Timestamp {group.numeric.timestamp_ms} has no temperature values.",
        )
    parsed = [float(value) for value in values]
    if any(not math.isfinite(value) for value in parsed):
        raise _CurveFailure(
            FeatureBuildStatus.INPUT_ERROR,
            f"Numeric group at Timestamp {group.numeric.timestamp_ms} has a non-finite temperature value.",
        )
    return sum(parsed) / len(parsed)


def _accepted_channel_values(
    groups: tuple,
    config: FeaturePipelineConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply explicit missing/out-of-range policies and return values + accepted masks.

    Variant effects (all fingerprinted in FeaturePipelineConfig):
    - ``out_of_range_policy='clip'`` accepts finite out-of-range values after
      clamping to the ADC interval; ``'exclude_points'`` does not accept them.
    - ``missing_resistance_policy='fill_adc_max'`` fills missing/invalid cells
      with ADC_MAX for channels that have at least one observed numeric value,
      and those fills count as accepted points for interpolation/support;
      completely absent channels remain all-false. ``'exclude_points'`` never
      creates synthetic values. Filled values are therefore a policy-tagged
      provisional choice, not observed measurements.
    """
    # Explicit policy application is intentionally kept in one place so masks,
    # interpolation support and cache metadata cannot silently diverge.
    sample_count = len(groups)
    values = torch.zeros((17, sample_count), dtype=torch.float64)
    accepted = torch.zeros((17, sample_count), dtype=torch.bool)
    adc_min = config.spec.adc_min_ohm
    adc_max = config.spec.adc_max_ohm

    for channel_index in range(17):
        statuses = [group.numeric.resistance_status[channel_index] for group in groups]
        observed_numeric = any(
            status
            in (
                ResistanceStatus.VALID,
                ResistanceStatus.BELOW_ADC_MIN,
                ResistanceStatus.ABOVE_ADC_MAX,
            )
            for status in statuses
        )
        for sample_index, (group, status) in enumerate(zip(groups, statuses)):
            raw_value = group.numeric.resistance_ohm[channel_index]
            if status is ResistanceStatus.VALID:
                if raw_value is None:
                    raise _CurveFailure(
                        FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
                        "VALID resistance has no numeric value.",
                    )
                values[channel_index, sample_index] = raw_value
                accepted[channel_index, sample_index] = True
            elif status in (
                ResistanceStatus.BELOW_ADC_MIN,
                ResistanceStatus.ABOVE_ADC_MAX,
            ):
                if raw_value is None:
                    raise _CurveFailure(
                        FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
                        "Out-of-range resistance has no numeric value.",
                    )
                if config.out_of_range_policy == "clip":
                    values[channel_index, sample_index] = min(
                        max(raw_value, adc_min), adc_max
                    )
                    accepted[channel_index, sample_index] = True
            elif status in (
                ResistanceStatus.MISSING,
                ResistanceStatus.INVALID,
            ):
                if (
                    config.missing_resistance_policy == "fill_adc_max"
                    and observed_numeric
                ):
                    values[channel_index, sample_index] = adc_max
                    accepted[channel_index, sample_index] = True
            else:  # pragma: no cover - enum exhaustiveness guard
                raise _CurveFailure(
                    FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
                    f"Unsupported resistance status: {status!r}.",
                )
        # A fully absent channel keeps its canonical position but is never usable.
        if not observed_numeric:
            accepted[channel_index, :] = False
            values[channel_index, :] = 0.0
    return values, accepted


def _build_phase_curve(
    segment: PhaseSegment,
    direction: Literal["cooling", "heating"],
    config: FeaturePipelineConfig,
) -> _SweepCurve:
    """Align one selected directional sweep to the canonical grid.

    The Butterworth filter is applied to the selected sweep's mean temperature
    coordinate in original Timestamp order (per-sweep scope), then cooling is
    oriented to increasing temperature. Monotonicity is handled after that
    orientation. Each channel is interpolated only on its accepted points and
    only inside their support interval, so no extrapolation occurs. Channel
    masks are intersected during compensation; shared temperature support is
    computed independently from the kept temperature sequence.
    """
    spec = config.spec
    sweep = (
        segment.cooling_sweep
        if direction == "cooling"
        else segment.heating_sweep
    )
    if sweep is None:
        raise _CurveFailure(
            FeatureBuildStatus.SEGMENTATION_NOT_READY,
            f"Phase {segment.phase} has no {direction} sweep.",
        )
    if sweep.start < 0 or sweep.stop > len(segment.groups) or sweep.stop <= sweep.start:
        raise _CurveFailure(
            FeatureBuildStatus.SEGMENTATION_NOT_READY,
            f"Phase {segment.phase} {direction} sweep bounds are invalid.",
        )
    groups = tuple(segment.groups[sweep.start : sweep.stop])
    raw_temperature = torch.tensor(
        [_mean_temperature(group) for group in groups],
        dtype=torch.float64,
    )
    try:
        filtered_temperature = butterworth_filter_temperature(raw_temperature, spec)
    except (PreprocessingSpecError, ValueError) as exc:
        raise _CurveFailure(
            FeatureBuildStatus.FILTER_ERROR,
            f"Phase {segment.phase} {direction}: {exc}",
        ) from exc

    values, accepted = _accepted_channel_values(groups, config)
    if direction == "cooling":
        filtered_temperature = torch.flip(filtered_temperature, dims=(0,))
        values = torch.flip(values, dims=(1,))
        accepted = torch.flip(accepted, dims=(1,))

    minimum_points = int(spec.interpolation_min_points)
    if filtered_temperature.numel() < minimum_points:
        raise _CurveFailure(
            FeatureBuildStatus.INSUFFICIENT_TEMPERATURE_POINTS,
            f"Phase {segment.phase} {direction}: {filtered_temperature.numel()} samples after orientation.",
        )

    if spec.monotonicity_policy == "reject":
        if not bool(((filtered_temperature[1:] - filtered_temperature[:-1]) > 0).all().item()):
            raise _CurveFailure(
                FeatureBuildStatus.NON_MONOTONIC_TEMPERATURE,
                f"Phase {segment.phase} {direction}: temperatures are not strictly increasing.",
            )
        keep = torch.ones_like(filtered_temperature, dtype=torch.bool)
    elif spec.monotonicity_policy == "drop_non_increasing":
        previous_max = torch.cummax(filtered_temperature[:-1], dim=0).values
        keep = torch.cat(
            (
                torch.ones((1,), dtype=torch.bool),
                filtered_temperature[1:] > previous_max,
            ),
            dim=0,
        )
    else:  # pragma: no cover - spec validation covers this
        raise _CurveFailure(
            FeatureBuildStatus.FILTER_ERROR,
            f"Unsupported monotonicity policy: {spec.monotonicity_policy!r}.",
        )

    temperature = filtered_temperature[keep]
    values = values[:, keep]
    accepted = accepted[:, keep]
    if temperature.numel() < minimum_points:
        raise _CurveFailure(
            FeatureBuildStatus.INSUFFICIENT_TEMPERATURE_POINTS,
            f"Phase {segment.phase} {direction}: {temperature.numel()} samples after monotonicity filtering.",
        )

    grid = torch.linspace(
        spec.grid_min_c,
        spec.grid_max_c,
        spec.grid_points,
        dtype=torch.float64,
    )
    temperature_mask = (grid >= temperature[0]) & (grid <= temperature[-1])
    output = torch.zeros((17, spec.grid_points), dtype=torch.float64)
    feature_mask = torch.zeros((17, spec.grid_points), dtype=torch.bool)

    for channel_index in range(17):
        channel_accepted = accepted[channel_index]
        if int(channel_accepted.sum().item()) < minimum_points:
            continue
        x = temperature[channel_accepted]
        y = values[channel_index, channel_accepted]
        channel_grid_mask = (grid >= x[0]) & (grid <= x[-1])
        if not bool(channel_grid_mask.any().item()):
            continue
        query = grid[channel_grid_mask]
        try:
            if spec.interpolation_domain == "resistance":
                interpolated = cubic_spline_interpolate(
                    x,
                    y.unsqueeze(0),
                    query,
                    boundary_condition=spec.interpolation_boundary_condition,
                )
                resistance = torch.clamp(
                    interpolated,
                    min=spec.adc_min_ohm,
                    max=spec.adc_max_ohm,
                )
                conductance = torch.reciprocal(resistance).clamp(max=1.0)
            elif spec.interpolation_domain == "conductance":
                resistance = torch.clamp(
                    y,
                    min=spec.adc_min_ohm,
                    max=spec.adc_max_ohm,
                )
                conductance_input = torch.reciprocal(resistance)
                conductance = cubic_spline_interpolate(
                    x,
                    conductance_input.unsqueeze(0),
                    query,
                    boundary_condition=spec.interpolation_boundary_condition,
                ).clamp(max=1.0)
            else:  # pragma: no cover - spec validation covers this
                raise PreprocessingSpecError("Unsupported interpolation_domain.")
        except (PreprocessingSpecError, ValueError, RuntimeError) as exc:
            raise _CurveFailure(
                FeatureBuildStatus.INTERPOLATION_ERROR,
                f"Phase {segment.phase} {direction} channel {CHANNEL_NAMES[channel_index]}: {exc}",
            ) from exc
        if not bool(torch.isfinite(conductance).all().item()):
            raise _CurveFailure(
                FeatureBuildStatus.INTERPOLATION_ERROR,
                f"Phase {segment.phase} {direction} channel {CHANNEL_NAMES[channel_index]} produced non-finite values.",
            )
        output[channel_index, channel_grid_mask] = conductance[0]
        feature_mask[channel_index, channel_grid_mask] = True

    return _SweepCurve(
        values=output,
        temperature_mask=temperature_mask,
        feature_mask=feature_mask,
        source_start_timestamp_ms=float(groups[0].numeric.timestamp_ms),
        source_stop_timestamp_ms=float(groups[-1].numeric.timestamp_ms),
    )


def _failure(
    source_path: str,
    status: FeatureBuildStatus,
    detail: str,
    *,
    phase_sequence: tuple[str, ...] = (),
    cycle_sequence: tuple[str, ...] = (),
    missing_phases: tuple[str, ...] = (),
) -> FeatureBuildResult:
    return FeatureBuildResult(
        source_path=source_path,
        status=status,
        diagnostic_detail=detail,
        phase_sequence=phase_sequence,
        cycle_sequence=cycle_sequence,
        missing_phases=missing_phases,
    )


def _build_feature_sample_from_segmentation(
    grouped: TimestampGroupNormalizationResult,
    config: FeaturePipelineConfig,
    segmentation: PhaseSegmentationResult,
    *,
    phase_configs: dict[str, FeaturePipelineConfig] | None = None,
) -> FeatureBuildResult:
    """Build features from a precomputed phase segmentation.

    Internal extension point for separately versioned sweep selectors; the
    legacy PT-004 public entry point still computes and uses its original
    segmentation unchanged.
    """
    phase_sequence = segmentation.phase_sequence
    cycle_sequence = segmentation.cycle_sequence
    if not segmentation.feature_ready:
        segment_details = ", ".join(
            f"{segment.phase}/{segment.cycle}:{segment.diagnostic_status.value}"
            for segment in segmentation.segments
        )
        return _failure(
            grouped.source_path,
            FeatureBuildStatus.SEGMENTATION_NOT_READY,
            "Segmentation is not feature-ready: "
            f"phase_order_valid={segmentation.phase_order_valid}, "
            f"missing_phases={segmentation.missing_phases}, segments=[{segment_details}].",
            phase_sequence=phase_sequence,
            cycle_sequence=cycle_sequence,
            missing_phases=segmentation.missing_phases,
        )

    segments_by_phase = {segment.phase: segment for segment in segmentation.segments}
    if phase_configs is not None:
        expected_phases = set(OBSERVED_PHASE_ORDER)
        if set(phase_configs) != expected_phases:
            return _failure(
                grouped.source_path,
                FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
                "Phase-specific filter configurations must exactly cover "
                f"{OBSERVED_PHASE_ORDER}; got {tuple(sorted(phase_configs))}.",
                phase_sequence=phase_sequence,
                cycle_sequence=cycle_sequence,
                missing_phases=segmentation.missing_phases,
            )
        if any(not isinstance(phase_configs[phase], FeaturePipelineConfig) for phase in expected_phases):
            return _failure(
                grouped.source_path,
                FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
                "Every phase-specific filter configuration must be a FeaturePipelineConfig.",
                phase_sequence=phase_sequence,
                cycle_sequence=cycle_sequence,
                missing_phases=segmentation.missing_phases,
            )
    try:
        blocks: dict[str, CompensatedBlock] = {}
        direction_masks: dict[str, torch.Tensor] = {}
        direction_support: dict[str, torch.Tensor] = {}
        for direction in ("cooling", "heating"):
            curves = {
                phase: _build_phase_curve(
                    segments_by_phase[phase],
                    direction,
                    config if phase_configs is None else phase_configs[phase],
                )
                for phase in OBSERVED_PHASE_ORDER
            }
            compensated = compensate_three_segments(
                curves["purge"].values,
                curves["analyte"].values,
                curves["air"].values,
                curves["purge"].temperature_mask,
                curves["analyte"].temperature_mask,
                curves["air"].temperature_mask,
                direction=config.spec.compensation_direction,
            )
            per_channel_mask = (
                curves["purge"].feature_mask
                & curves["analyte"].feature_mask
                & curves["air"].feature_mask
                & compensated.mask.unsqueeze(0)
                & torch.isfinite(compensated.values)
            )
            masked_values = torch.where(
                per_channel_mask,
                compensated.values,
                torch.zeros_like(compensated.values),
            )
            blocks[direction] = CompensatedBlock(
                values=masked_values,
                mask=compensated.mask,
            )
            direction_masks[direction] = per_channel_mask
            direction_support[direction] = compensated.mask
        features = assemble_feature_sample(blocks["cooling"], blocks["heating"])
        feature_mask = torch.stack(
            (direction_masks["cooling"], direction_masks["heating"]),
            dim=0,
        )
        temperature_support_mask = torch.stack(
            (direction_support["cooling"], direction_support["heating"]),
            dim=0,
        )
        validate_feature_mask(
            feature_mask,
            features=features,
            sample_id=grouped.source_path,
        )
    except _CurveFailure as exc:
        return _failure(
            grouped.source_path,
            exc.status,
            exc.detail,
            phase_sequence=phase_sequence,
            cycle_sequence=cycle_sequence,
            missing_phases=segmentation.missing_phases,
        )
    except (ValueError, RuntimeError, PreprocessingSpecError) as exc:
        return _failure(
            grouped.source_path,
            FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
            f"{type(exc).__name__}: {exc}",
            phase_sequence=phase_sequence,
            cycle_sequence=cycle_sequence,
            missing_phases=segmentation.missing_phases,
        )

    has_support = bool(feature_mask.any().item())
    return FeatureBuildResult(
        source_path=grouped.source_path,
        status=FeatureBuildStatus.FEATURE_READY,
        features=features,
        feature_mask=feature_mask,
        temperature_support_mask=temperature_support_mask,
        diagnostic_detail="" if has_support else "no_feature_support: M_feature is all false.",
        diagnostic_codes=() if has_support else (NO_FEATURE_SUPPORT,),
        phase_sequence=phase_sequence,
        cycle_sequence=cycle_sequence,
        missing_phases=segmentation.missing_phases,
    )

def build_feature_sample(
    grouped: TimestampGroupNormalizationResult,
    config: FeaturePipelineConfig,
) -> FeatureBuildResult:
    """Build X[36,100], M_feature[2,17,100] from one grouped normalization result."""
    if not isinstance(grouped, TimestampGroupNormalizationResult):
        raise TypeError("grouped must be a TimestampGroupNormalizationResult.")
    if not isinstance(config, FeaturePipelineConfig):
        raise TypeError("config must be a FeaturePipelineConfig.")
    if config.max_timestamp_gap_ms is None:
        raise FeaturePipelineConfigError(
            "Pack-specific max_timestamp_gap_ms config must be resolved with "
            "resolve_for_pack(pack) before building features."
        )
    assert config.spec.sweep_tie_break_policy is not None
    segmentation = segment_timestamp_groups(
        grouped,
        tie_break_policy=config.spec.sweep_tie_break_policy,
        threshold_c=config.spec.direction_threshold_c,
        max_timestamp_gap_ms=config.max_timestamp_gap_ms,
    )
    return _build_feature_sample_from_segmentation(grouped, config, segmentation)


def build_feature_sample_from_csv(
    path: str | Path,
    config: FeaturePipelineConfig,
    *,
    encoding: str = "utf-8-sig",
) -> FeatureBuildResult:
    """Normalize one raw CSV independently and build its feature sample/result."""
    if not isinstance(config, FeaturePipelineConfig):
        raise TypeError("config must be a FeaturePipelineConfig.")
    if config.max_timestamp_gap_ms is None:
        raise FeaturePipelineConfigError(
            "Pack-specific max_timestamp_gap_ms config must be resolved with "
            "resolve_for_pack(pack) before building features."
        )
    source_path = str(path)
    try:
        grouped = normalize_timestamp_groups_csv(
            path,
            encoding=encoding,
            repair_policy=config.spec.csv_repair_policy,
        )
    except (OSError, ValueError) as exc:
        return _failure(
            source_path,
            FeatureBuildStatus.INPUT_ERROR,
            f"{type(exc).__name__}: {exc}",
        )
    return build_feature_sample(grouped, config)


__all__ = [
    "FeatureBuildResult",
    "FeatureBuildStatus",
    "FeaturePipelineConfig",
    "FeaturePipelineConfigError",
    "NO_FEATURE_SUPPORT",
    "build_feature_sample",
    "build_feature_sample_from_csv",
    "load_feature_pipeline_config",
]
