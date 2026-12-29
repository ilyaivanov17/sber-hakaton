"""Research-only raw phase-curve extraction for the phase-residual candidate.

This builder reuses the PT-005 paired V-cycle selector and the existing
PT-004 filtering/interpolation primitives. It exposes the three semantic
phases before compensation and reconstructs the legacy PT-005 control from
the same selected curves.

CRITICAL: PT-005 numeric service-zone settings are engineering selector
settings, not an organizer-approved Q40 event mask. Every result is
explicitly Q40_UNVERIFIED and target_feature_eligible=False. It is not
authorized for Target/competition inference.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import torch

from src.torch_native.contracts import validate_feature_mask
from src.torch_native.phase_residual import build_phase_residual_representation
from src.torch_native.preprocessing.features import (
    CompensatedBlock,
    assemble_feature_sample,
    compensate_three_segments,
)
from src.torch_native.preprocessing.normalization import (
    OBSERVED_PHASE_ORDER,
    TimestampGroupNormalizationResult,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.paired_vcycle import (
    PairedVCycleConfigError,
    PairedVCyclePipelineConfig,
    select_paired_vcycle_bounds,
)
from src.torch_native.preprocessing.pipeline import (
    FeatureBuildStatus,
    FeaturePipelineConfigError,
    _CurveFailure,
    _SweepCurve,
    _build_phase_curve,
    _mean_temperature,
)
from src.torch_native.preprocessing.segmentation import (
    PhaseSegment,
    PhaseSegmentStatus,
    PhaseSegmentationResult,
    SweepStatus,
    segment_timestamp_groups,
)
from src.torch_native.preprocessing.spec import PreprocessingSpecError


Q40_EVENT_MASK_STATUS = "Q40_UNVERIFIED"
Q40_SEMANTIC_STATUS = "Q40_SEMANTICS_CLARIFIED"
TARGET_FEATURE_ELIGIBLE = False


@dataclass(frozen=True)
class PhaseResidualBuildResult:
    """Raw-phase candidate and matched baseline control for one measurement.

    Tensor axes:
      phase_curves: [3,2,17,100] in semantic [purge, analyte, air] order;
      phase_masks: [3,2,17,100] per-channel/per-temperature support;
      phase_temperature_masks: [3,2,100] shared temperature support;
      residual_features/masks: [3,2,17,100] in [reference,response,recovery];
      control_features: [36,100] in the existing PT-005 feature layout;
      control_feature_mask: [2,17,100] per-channel baseline support;
      control_temperature_mask: [2,100] baseline common temperature support.

    target_feature_eligible is hard-coded false until a separately validated
    organizer-compliant Q40 event mask is connected.
    """

    source_path: str
    status: FeatureBuildStatus
    diagnostic_detail: str
    phase_sequence: tuple[str, ...] = ()
    cycle_sequence: tuple[str, ...] = ()
    phase_curves: torch.Tensor | None = None
    phase_masks: torch.Tensor | None = None
    phase_temperature_masks: torch.Tensor | None = None
    residual_features: torch.Tensor | None = None
    residual_masks: torch.Tensor | None = None
    control_features: torch.Tensor | None = None
    control_feature_mask: torch.Tensor | None = None
    control_temperature_mask: torch.Tensor | None = None
    config_fingerprint: str = ""
    selected_sweep_bounds: tuple[tuple[str, str, float, float], ...] = ()
    selector_diagnostics: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    q40_semantic_status: str = Q40_SEMANTIC_STATUS
    q40_event_mask_status: str = Q40_EVENT_MASK_STATUS
    target_feature_eligible: bool = TARGET_FEATURE_ELIGIBLE

    @property
    def feature_ready(self) -> bool:
        return (
            self.status is FeatureBuildStatus.FEATURE_READY
            and self.phase_curves is not None
            and self.phase_masks is not None
            and self.phase_temperature_masks is not None
            and self.residual_features is not None
            and self.residual_masks is not None
            and self.control_features is not None
            and self.control_feature_mask is not None
            and self.control_temperature_mask is not None
        )

    @property
    def q40_validated(self) -> bool:
        return self.q40_event_mask_status == "Q40_VALIDATED"


def _failed_result(
    source_path: str,
    status: FeatureBuildStatus,
    detail: str,
    *,
    phase_sequence: tuple[str, ...] = (),
    cycle_sequence: tuple[str, ...] = (),
    config_fingerprint: str = "",
    selector_diagnostics: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = (),
) -> PhaseResidualBuildResult:
    return PhaseResidualBuildResult(
        source_path=source_path,
        status=status,
        diagnostic_detail=detail,
        phase_sequence=phase_sequence,
        cycle_sequence=cycle_sequence,
        config_fingerprint=config_fingerprint,
        selector_diagnostics=selector_diagnostics,
    )


def build_phase_residual_sample_pt005(
    grouped: TimestampGroupNormalizationResult,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
) -> PhaseResidualBuildResult:
    """Expose three PT-005 semantic phase curves before compensation.

    Uses the same per-phase PT-005 selector, measured-cadence filter rate and
    phase-curve transform as the PT-005 control. The legacy control is built
    from the same internal curve objects; no second CSV read or selector call
    is required.

    This builder does not create or claim a Q40-compliant service-event mask.
    """
    if not isinstance(grouped, TimestampGroupNormalizationResult):
        raise TypeError("grouped must be a TimestampGroupNormalizationResult.")
    if not isinstance(config, PairedVCyclePipelineConfig):
        raise TypeError("config must be a PairedVCyclePipelineConfig.")
    if not isinstance(pack, str) or not pack.strip():
        raise ValueError("pack must be a non-empty string.")
    pack = pack.strip()

    try:
        resolved = config.resolve_for_pack(pack)
    except (PairedVCycleConfigError, FeaturePipelineConfigError) as exc:
        return _failed_result(
            grouped.source_path,
            FeatureBuildStatus.INPUT_ERROR,
            f"{type(exc).__name__}: {exc}",
        )

    segmentation = segment_timestamp_groups(
        grouped,
        tie_break_policy=resolved.spec.sweep_tie_break_policy,
        threshold_c=resolved.spec.direction_threshold_c,
        max_timestamp_gap_ms=resolved.max_timestamp_gap_ms,
    )

    selected_segments: list[PhaseSegment] = []
    phase_configs = {}
    diagnostics: list[tuple[str, tuple[tuple[str, float], ...]]] = []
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
        selection = select_paired_vcycle_bounds(
            temperatures,
            timestamps,
            config.selection,
        )
        diagnostics.append((segment.phase, selection.diagnostics))
        if not selection.accepted or selection.cooling is None or selection.heating is None:
            rejected.append(f"{segment.phase}/{segment.cycle}:{selection.reason}")
            selected_segments.append(
                replace(
                    segment,
                    cooling_sweep=None,
                    heating_sweep=None,
                    cooling_sweep_status=SweepStatus.MISSING,
                    heating_sweep_status=SweepStatus.MISSING,
                    diagnostic_status=PhaseSegmentStatus.MISSING_BOTH_SWEEPS,
                )
            )
            continue

        cadence_ms = selection.diagnostic_dict().get("cadence_ms")
        if cadence_ms is None or not math.isfinite(float(cadence_ms)) or float(cadence_ms) <= 0:
            rejected.append(
                f"{segment.phase}/{segment.cycle}:invalid_filter_sample_rate_cadence"
            )
            selected_segments.append(
                replace(
                    segment,
                    cooling_sweep=None,
                    heating_sweep=None,
                    cooling_sweep_status=SweepStatus.MISSING,
                    heating_sweep_status=SweepStatus.MISSING,
                    diagnostic_status=PhaseSegmentStatus.MISSING_BOTH_SWEEPS,
                )
            )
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
            selected_segments.append(
                replace(
                    segment,
                    cooling_sweep=None,
                    heating_sweep=None,
                    cooling_sweep_status=SweepStatus.MISSING,
                    heating_sweep_status=SweepStatus.MISSING,
                    diagnostic_status=PhaseSegmentStatus.MISSING_BOTH_SWEEPS,
                )
            )
            continue

        selected_segments.append(
            replace(
                segment,
                cooling_sweep=selection.cooling,
                heating_sweep=selection.heating,
                cooling_sweep_status=SweepStatus.READY,
                heating_sweep_status=SweepStatus.READY,
                diagnostic_status=PhaseSegmentStatus.FEATURE_READY,
            )
        )

    updated_segmentation = PhaseSegmentationResult(
        source_path=segmentation.source_path,
        groups=segmentation.groups,
        segments=tuple(selected_segments),
        direction_threshold_c=segmentation.direction_threshold_c,
        sweep_tie_break_policy=segmentation.sweep_tie_break_policy,
        max_timestamp_gap_ms=segmentation.max_timestamp_gap_ms,
    )
    selector_diagnostics = tuple(diagnostics)

    if rejected:
        return _failed_result(
            grouped.source_path,
            FeatureBuildStatus.SEGMENTATION_NOT_READY,
            "PT-005 paired V-cycle selector rejected phase(s): " + ", ".join(rejected),
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            config_fingerprint=config.fingerprint,
            selector_diagnostics=selector_diagnostics,
        )
    if not updated_segmentation.feature_ready:
        return _failed_result(
            grouped.source_path,
            FeatureBuildStatus.SEGMENTATION_NOT_READY,
            "PT-005 phase segmentation is not feature-ready: "
            f"phase_order_valid={updated_segmentation.phase_order_valid}, "
            f"missing_phases={updated_segmentation.missing_phases}, "
            f"segments={updated_segmentation.phase_sequence}.",
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            config_fingerprint=config.fingerprint,
            selector_diagnostics=selector_diagnostics,
        )
    if set(phase_configs) != set(OBSERVED_PHASE_ORDER):
        return _failed_result(
            grouped.source_path,
            FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
            "PT-005 phase filter configs do not cover the three semantic phases.",
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            config_fingerprint=config.fingerprint,
            selector_diagnostics=selector_diagnostics,
        )

    segments_by_phase = {
        segment.phase: segment for segment in updated_segmentation.segments
    }
    curves: dict[str, dict[str, _SweepCurve]] = {}
    try:
        for phase in OBSERVED_PHASE_ORDER:
            curves[phase] = {}
            for direction in ("cooling", "heating"):
                curves[phase][direction] = _build_phase_curve(
                    segments_by_phase[phase],
                    direction,
                    phase_configs[phase],
                )
    except _CurveFailure as exc:
        return _failed_result(
            grouped.source_path,
            exc.status,
            exc.detail,
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            config_fingerprint=config.fingerprint,
            selector_diagnostics=selector_diagnostics,
        )
    except (ValueError, RuntimeError, PreprocessingSpecError) as exc:
        return _failed_result(
            grouped.source_path,
            FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
            f"{type(exc).__name__}: {exc}",
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            config_fingerprint=config.fingerprint,
            selector_diagnostics=selector_diagnostics,
        )

    phase_curves64 = torch.stack(
        [
            torch.stack(
                [curves[phase][direction].values for direction in ("cooling", "heating")],
                dim=0,
            )
            for phase in OBSERVED_PHASE_ORDER
        ],
        dim=0,
    )
    phase_temperature_masks = torch.stack(
        [
            torch.stack(
                [
                    curves[phase][direction].temperature_mask
                    for direction in ("cooling", "heating")
                ],
                dim=0,
            )
            for phase in OBSERVED_PHASE_ORDER
        ],
        dim=0,
    )
    phase_channel_masks = torch.stack(
        [
            torch.stack(
                [
                    curves[phase][direction].feature_mask
                    & curves[phase][direction].temperature_mask.unsqueeze(0)
                    for direction in ("cooling", "heating")
                ],
                dim=0,
            )
            for phase in OBSERVED_PHASE_ORDER
        ],
        dim=0,
    )

    phase_curves = torch.where(
        phase_channel_masks,
        phase_curves64,
        torch.zeros_like(phase_curves64),
    ).to(dtype=torch.float32)
    try:
        residual_features, residual_masks = build_phase_residual_representation(
            phase_curves.unsqueeze(0),
            phase_channel_masks.unsqueeze(0),
        )

        control_blocks: dict[str, CompensatedBlock] = {}
        control_feature_masks: dict[str, torch.Tensor] = {}
        control_temperature_masks: dict[str, torch.Tensor] = {}
        for direction in ("cooling", "heating"):
            compensated = compensate_three_segments(
                curves["purge"][direction].values,
                curves["analyte"][direction].values,
                curves["air"][direction].values,
                curves["purge"][direction].temperature_mask,
                curves["analyte"][direction].temperature_mask,
                curves["air"][direction].temperature_mask,
                direction=resolved.spec.compensation_direction,
            )
            per_channel_mask = (
                curves["purge"][direction].feature_mask
                & curves["analyte"][direction].feature_mask
                & curves["air"][direction].feature_mask
                & compensated.mask.unsqueeze(0)
                & torch.isfinite(compensated.values)
            )
            masked_values = torch.where(
                per_channel_mask,
                compensated.values,
                torch.zeros_like(compensated.values),
            )
            control_blocks[direction] = CompensatedBlock(
                values=masked_values,
                mask=compensated.mask,
            )
            control_feature_masks[direction] = per_channel_mask
            control_temperature_masks[direction] = compensated.mask

        control_features = assemble_feature_sample(
            control_blocks["cooling"],
            control_blocks["heating"],
        )
        control_feature_mask = torch.stack(
            (
                control_feature_masks["cooling"],
                control_feature_masks["heating"],
            ),
            dim=0,
        )
        control_temperature_mask = torch.stack(
            (
                control_temperature_masks["cooling"],
                control_temperature_masks["heating"],
            ),
            dim=0,
        )
        validate_feature_mask(
            control_feature_mask,
            features=control_features,
            sample_id=grouped.source_path,
        )
    except (ValueError, RuntimeError) as exc:
        return _failed_result(
            grouped.source_path,
            FeatureBuildStatus.FEATURE_INVARIANT_ERROR,
            f"Phase/control assembly failed: {type(exc).__name__}: {exc}",
            phase_sequence=updated_segmentation.phase_sequence,
            cycle_sequence=updated_segmentation.cycle_sequence,
            config_fingerprint=config.fingerprint,
            selector_diagnostics=selector_diagnostics,
        )

    return PhaseResidualBuildResult(
        source_path=grouped.source_path,
        status=FeatureBuildStatus.FEATURE_READY,
        diagnostic_detail=(
            "PT-005 phase curves and matched control built. "
            "Q40 event-level eligibility remains UNVERIFIED; target_feature_eligible=False."
        ),
        phase_sequence=updated_segmentation.phase_sequence,
        cycle_sequence=updated_segmentation.cycle_sequence,
        phase_curves=phase_curves,
        phase_masks=phase_channel_masks,
        phase_temperature_masks=phase_temperature_masks,
        residual_features=residual_features[0],
        residual_masks=residual_masks[0],
        control_features=control_features,
        control_feature_mask=control_feature_mask,
        control_temperature_mask=control_temperature_mask,
        config_fingerprint=config.fingerprint,
        selected_sweep_bounds=tuple(
            (
                phase,
                direction,
                float(curves[phase][direction].source_start_timestamp_ms),
                float(curves[phase][direction].source_stop_timestamp_ms),
            )
            for phase in OBSERVED_PHASE_ORDER
            for direction in ("cooling", "heating")
        ),
        selector_diagnostics=selector_diagnostics,
        q40_semantic_status=Q40_SEMANTIC_STATUS,
        q40_event_mask_status=Q40_EVENT_MASK_STATUS,
        target_feature_eligible=False,
    )


def build_phase_residual_sample_from_csv_pt005(
    path: str | Path,
    config: PairedVCyclePipelineConfig,
    *,
    pack: str,
    encoding: str = "utf-8-sig",
) -> PhaseResidualBuildResult:
    """Normalize one Source CSV and build the research-only phase residual sample."""
    source_path = str(path)
    try:
        resolved = config.resolve_for_pack(pack)
        grouped = normalize_timestamp_groups_csv(
            path,
            encoding=encoding,
            repair_policy=resolved.spec.csv_repair_policy,
        )
    except (OSError, ValueError, FeaturePipelineConfigError, PairedVCycleConfigError) as exc:
        return _failed_result(
            source_path,
            FeatureBuildStatus.INPUT_ERROR,
            f"{type(exc).__name__}: {exc}",
        )
    return build_phase_residual_sample_pt005(
        grouped,
        config,
        pack=pack,
    )


__all__ = [
    "Q40_EVENT_MASK_STATUS",
    "Q40_SEMANTIC_STATUS",
    "PhaseResidualBuildResult",
    "build_phase_residual_sample_pt005",
    "build_phase_residual_sample_from_csv_pt005",
]
