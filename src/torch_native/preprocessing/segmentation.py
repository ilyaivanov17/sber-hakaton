"""PyTorch-native temperature sweeps and grouped phase segmentation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal

import torch

from src.torch_native.preprocessing.spec import DEFAULT_PREPROCESSING_SPEC
from src.torch_native.preprocessing.normalization import (
    AnnotationStatus,
    NumericTimestampRecord,
    OBSERVED_PHASE_ORDER,
    TimestampAnnotation,
    TimestampGroup,
    TimestampGroupNormalizationResult,
)


SweepDirection = Literal["cooling", "heating"]
TieBreakPolicy = Literal["earliest", "latest"]
PHASE_INDEX = {phase: index for index, phase in enumerate(OBSERVED_PHASE_ORDER)}


class PhaseSegmentationError(ValueError):
    """Raised when grouped annotations cannot be segmented safely."""


class SweepStatus(str, Enum):
    """Interpolation eligibility of one selected directional sweep."""

    READY = "ready"
    TOO_SHORT = "too_short"
    MISSING = "missing"


class PhaseSegmentStatus(str, Enum):
    """Aggregate diagnostic status of one continuous LABELED phase segment."""

    FEATURE_READY = "feature_ready"
    MISSING_COOLING_SWEEP = "missing_cooling_sweep"
    MISSING_HEATING_SWEEP = "missing_heating_sweep"
    MISSING_BOTH_SWEEPS = "missing_both_sweeps"
    TOO_SHORT_COOLING_SWEEP = "too_short_cooling_sweep"
    TOO_SHORT_HEATING_SWEEP = "too_short_heating_sweep"
    TOO_SHORT_BOTH_SWEEPS = "too_short_both_sweeps"


@dataclass(frozen=True)
class SweepBounds:
    """Half-open sample bounds for a selected temperature sweep."""

    direction: SweepDirection
    start: int
    stop: int

    @property
    def sample_count(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class PhaseSegment:
    """One continuous block of LABELED records with equal phase and cycle.

    ``groups`` retain the original TimestampGroup objects, so every member
    keeps its Timestamp-level link between NumericTimestampRecord and
    TimestampAnnotation. Each block exposes separate longest cooling and
    heating sweeps computed on the mean temperature of the selected source
    values per Timestamp.
    """

    phase: str
    cycle: str
    groups: tuple[TimestampGroup, ...]
    cooling_sweep: SweepBounds | None
    heating_sweep: SweepBounds | None
    cooling_sweep_status: SweepStatus
    heating_sweep_status: SweepStatus
    diagnostic_status: PhaseSegmentStatus

    @property
    def feature_ready(self) -> bool:
        return (
            self.cooling_sweep_status is SweepStatus.READY
            and self.heating_sweep_status is SweepStatus.READY
        )

    @property
    def group_count(self) -> int:
        return len(self.groups)

    @property
    def timestamp_ms(self) -> tuple[float, ...]:
        return tuple(group.numeric.timestamp_ms for group in self.groups)

    @property
    def numeric_records(self) -> tuple[NumericTimestampRecord, ...]:
        return tuple(group.numeric for group in self.groups)

    @property
    def annotations(self) -> tuple[TimestampAnnotation, ...]:
        return tuple(group.annotation for group in self.groups)

    @property
    def missing_directions(self) -> tuple[SweepDirection, ...]:
        missing: list[SweepDirection] = []
        if self.cooling_sweep_status is SweepStatus.MISSING:
            missing.append("cooling")
        if self.heating_sweep_status is SweepStatus.MISSING:
            missing.append("heating")
        return tuple(missing)

    @property
    def short_directions(self) -> tuple[SweepDirection, ...]:
        short: list[SweepDirection] = []
        if self.cooling_sweep_status is SweepStatus.TOO_SHORT:
            short.append("cooling")
        if self.heating_sweep_status is SweepStatus.TOO_SHORT:
            short.append("heating")
        return tuple(short)


@dataclass(frozen=True)
class PhaseSegmentationResult:
    """Phase segmentation of one normalized measurement, retaining all groups.

    ``groups`` contains every numeric Timestamp group from the input, including
    UNLABELED and AMBIGUOUS records. AMBIGUOUS and UNLABELED records are never
    phase groups and are never dropped; they are simply absent from
    ``segments`` and act as hard boundaries between continuous LABELED blocks.
    """

    source_path: str
    groups: tuple[TimestampGroup, ...]
    segments: tuple[PhaseSegment, ...]
    direction_threshold_c: float
    sweep_tie_break_policy: TieBreakPolicy
    max_timestamp_gap_ms: float

    @property
    def group_count(self) -> int:
        return len(self.groups)

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def numeric_records(self) -> tuple[NumericTimestampRecord, ...]:
        return tuple(group.numeric for group in self.groups)

    @property
    def annotations(self) -> tuple[TimestampAnnotation, ...]:
        return tuple(group.annotation for group in self.groups)

    @property
    def phase_sequence(self) -> tuple[str, ...]:
        """Phases of continuous LABELED blocks in Timestamp order."""
        return tuple(segment.phase for segment in self.segments)

    @property
    def cycle_sequence(self) -> tuple[str, ...]:
        """Cycle labels aligned with ``phase_sequence``."""
        return tuple(segment.cycle for segment in self.segments)

    @property
    def phase_order(self) -> tuple[str, ...]:
        """Distinct phases in first-appearance order, ignoring repeat blocks."""
        order: list[str] = []
        for phase in self.phase_sequence:
            if phase not in order:
                order.append(phase)
        return tuple(order)

    @property
    def expected_phase_order(self) -> tuple[str, ...]:
        return OBSERVED_PHASE_ORDER

    @property
    def missing_phases(self) -> tuple[str, ...]:
        observed = set(self.phase_order)
        return tuple(
            phase for phase in OBSERVED_PHASE_ORDER if phase not in observed
        )

    @property
    def phase_order_valid(self) -> bool:
        """Require all three expected phases in order without backtracking."""
        if self.phase_order != OBSERVED_PHASE_ORDER:
            return False
        indices = [PHASE_INDEX[phase] for phase in self.phase_sequence]
        return all(
            left <= right for left, right in zip(indices, indices[1:])
        )

    @property
    def cycle_consistent(self) -> bool:
        """True only when the three phase blocks belong to one Cycle."""
        return (
            len(self.segments) == len(OBSERVED_PHASE_ORDER)
            and len({segment.cycle for segment in self.segments}) == 1
        )

    @property
    def feature_ready(self) -> bool:
        """True only for exactly three ordered phase blocks from one Cycle."""
        return (
            self.phase_sequence == OBSERVED_PHASE_ORDER
            and self.cycle_consistent
            and all(segment.feature_ready for segment in self.segments)
        )


def find_longest_directional_sweep(
    temperature_c: torch.Tensor,
    direction: SweepDirection,
    threshold_c: float = 0.2,
    *,
    tie_break_policy: Literal["earliest", "latest"],
) -> SweepBounds:
    """Find the longest contiguous run of qualifying adjacent temperature steps.

    A step qualifies only when its signed delta is strictly greater than
    threshold_c for heating or strictly less than -threshold_c for cooling.
    Returned half-open bounds include both endpoint samples of every
    qualifying delta. Equal-length runs use the explicitly selected tie policy.
    """
    if not isinstance(temperature_c, torch.Tensor):
        raise TypeError("temperature_c must be a torch.Tensor.")
    if temperature_c.ndim != 1 or temperature_c.numel() < 2:
        raise ValueError("temperature_c must be a 1D tensor with at least two samples.")
    if not temperature_c.dtype.is_floating_point:
        raise TypeError("temperature_c must use a floating-point dtype.")
    if not math.isfinite(float(threshold_c)) or threshold_c <= 0:
        raise ValueError("threshold_c must be a finite positive number.")
    if direction not in ("cooling", "heating"):
        raise ValueError("direction must be 'cooling' or 'heating'.")
    if not bool(torch.isfinite(temperature_c).all().item()):
        raise ValueError("temperature_c contains NaN or infinity.")

    delta = temperature_c[1:] - temperature_c[:-1]
    if direction == "heating":
        qualifies = delta > threshold_c
    else:
        qualifies = delta < -threshold_c

    if tie_break_policy not in ("earliest", "latest"):
        raise ValueError("tie_break_policy must be 'earliest' or 'latest'.")

    qualifying_steps = torch.nonzero(qualifies, as_tuple=False).flatten()
    if qualifying_steps.numel() == 0:
        raise ValueError(
            f"No continuous {direction} sweep exceeds the {threshold_c} C threshold."
        )

    breaks = torch.nonzero(
        qualifying_steps[1:] != qualifying_steps[:-1] + 1,
        as_tuple=False,
    ).flatten() + 1

    run_starts = torch.cat((qualifying_steps[:1], qualifying_steps[breaks]))
    run_ends = torch.cat((qualifying_steps[breaks - 1], qualifying_steps[-1:]))
    run_lengths = run_ends - run_starts + 1

    best_candidates = torch.nonzero(run_lengths == run_lengths.max(), as_tuple=False).flatten()
    if tie_break_policy == "earliest":
        best = int(best_candidates[0].item())
    else:
        best = int(best_candidates[-1].item())
    start = int(run_starts[best].item())
    last_delta_index = int(run_ends[best].item())

    # A delta at index i spans samples i and i+1, hence stop=i+2.
    return SweepBounds(direction=direction, start=start, stop=last_delta_index + 2)


def select_sweep(values: torch.Tensor, bounds: SweepBounds) -> torch.Tensor:
    """Select samples using previously validated half-open sweep bounds."""
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a torch.Tensor.")
    if values.ndim == 0:
        raise ValueError("values must have a sample dimension.")
    if not isinstance(bounds, SweepBounds):
        raise TypeError("bounds must be a SweepBounds instance.")
    if bounds.start < 0 or bounds.stop > values.shape[0] or bounds.stop <= bounds.start:
        raise ValueError("Sweep bounds are outside the values sample dimension.")
    return values[bounds.start : bounds.stop]


def _mean_temperature(group: TimestampGroup) -> float:
    values = group.numeric.temperature_values
    if not values:
        raise PhaseSegmentationError(
            f"Numeric group at Timestamp {group.numeric.timestamp_ms} has no temperature values."
        )
    parsed = [float(value) for value in values]
    if any(not math.isfinite(value) for value in parsed):
        raise PhaseSegmentationError(
            f"Numeric group at Timestamp {group.numeric.timestamp_ms} has a non-finite temperature value."
        )
    return sum(parsed) / len(parsed)


def _find_sweep_if_present(
    temperature_c: torch.Tensor,
    direction: SweepDirection,
    threshold_c: float,
    tie_break_policy: TieBreakPolicy,
) -> SweepBounds | None:
    if temperature_c.numel() < 2:
        return None
    try:
        return find_longest_directional_sweep(
            temperature_c,
            direction,
            threshold_c=threshold_c,
            tie_break_policy=tie_break_policy,
        )
    except ValueError:
        return None


def _sweep_status(
    bounds: SweepBounds | None,
    minimum_samples: int,
) -> SweepStatus:
    if bounds is None:
        return SweepStatus.MISSING
    if bounds.sample_count < minimum_samples:
        return SweepStatus.TOO_SHORT
    return SweepStatus.READY


def _build_segment(
    phase: str,
    cycle: str,
    groups: list[TimestampGroup],
    *,
    threshold_c: float,
    tie_break_policy: TieBreakPolicy,
    minimum_sweep_samples: int,
) -> PhaseSegment:
    temperatures = torch.tensor(
        [_mean_temperature(group) for group in groups],
        dtype=torch.float64,
    )
    cooling_sweep = _find_sweep_if_present(
        temperatures, "cooling", threshold_c, tie_break_policy
    )
    heating_sweep = _find_sweep_if_present(
        temperatures, "heating", threshold_c, tie_break_policy
    )
    cooling_status = _sweep_status(cooling_sweep, minimum_sweep_samples)
    heating_status = _sweep_status(heating_sweep, minimum_sweep_samples)

    if cooling_status is SweepStatus.READY and heating_status is SweepStatus.READY:
        status = PhaseSegmentStatus.FEATURE_READY
    elif cooling_status is SweepStatus.MISSING and heating_status is SweepStatus.MISSING:
        status = PhaseSegmentStatus.MISSING_BOTH_SWEEPS
    elif cooling_status is SweepStatus.MISSING:
        status = PhaseSegmentStatus.MISSING_COOLING_SWEEP
    elif heating_status is SweepStatus.MISSING:
        status = PhaseSegmentStatus.MISSING_HEATING_SWEEP
    elif cooling_status is SweepStatus.TOO_SHORT and heating_status is SweepStatus.TOO_SHORT:
        status = PhaseSegmentStatus.TOO_SHORT_BOTH_SWEEPS
    elif cooling_status is SweepStatus.TOO_SHORT:
        status = PhaseSegmentStatus.TOO_SHORT_COOLING_SWEEP
    else:
        status = PhaseSegmentStatus.TOO_SHORT_HEATING_SWEEP

    return PhaseSegment(
        phase=phase,
        cycle=cycle,
        groups=tuple(groups),
        cooling_sweep=cooling_sweep,
        heating_sweep=heating_sweep,
        cooling_sweep_status=cooling_status,
        heating_sweep_status=heating_status,
        diagnostic_status=status,
    )

def _validate_labeled_annotation(
    group: TimestampGroup,
) -> tuple[str, str]:
    annotation = group.annotation
    phase = annotation.phase
    if phase is None or not str(phase).strip():
        raise PhaseSegmentationError(
            f"LABELED annotation at Timestamp {group.numeric.timestamp_ms} has no phase."
        )
    if phase not in PHASE_INDEX:
        raise PhaseSegmentationError(
            f"Unknown nonempty phase {phase!r} in LABELED annotation "
            f"at Timestamp {group.numeric.timestamp_ms}."
        )
    cycle = annotation.cycle
    if cycle is None or not str(cycle).strip():
        raise PhaseSegmentationError(
            f"LABELED annotation at Timestamp {group.numeric.timestamp_ms} "
            "has no normalized cycle."
        )
    return phase, str(cycle)


def segment_timestamp_groups(
    grouped: TimestampGroupNormalizationResult,
    *,
    tie_break_policy: Literal["earliest", "latest"],
    max_timestamp_gap_ms: float,
    threshold_c: float = 0.2,
) -> PhaseSegmentationResult:
    """Segment grouped Timestamp records into continuous LABELED phase blocks.

    A block contains consecutive LABELED groups with equal (phase, cycle). A
    phase/cycle transition or any UNLABELED/AMBIGUOUS group ends the current
    block; blocks are never joined across such a gap. Every numeric record is
    retained in ``groups``. AMBIGUOUS and UNLABELED groups are never phase
    groups and do not become segments.

    Unknown/non-recognized non-empty phase labels in LABELED annotations, and
    LABELED annotations without a normalized cycle, fail closed with
    PhaseSegmentationError. The expected phase order is purge -> analyte -> air;
    cycle is preserved separately in each segment and in cycle_sequence.
    ``tie_break_policy`` is explicit and is passed to both sweep searches.
    """
    if not isinstance(grouped, TimestampGroupNormalizationResult):
        raise TypeError("grouped must be a TimestampGroupNormalizationResult.")
    if tie_break_policy not in ("earliest", "latest"):
        raise ValueError("tie_break_policy must be 'earliest' or 'latest'.")
    if not math.isfinite(float(threshold_c)) or threshold_c <= 0:
        raise ValueError("threshold_c must be a finite positive number.")
    if (
        not isinstance(max_timestamp_gap_ms, (int, float))
        or not math.isfinite(float(max_timestamp_gap_ms))
        or max_timestamp_gap_ms <= 0
    ):
        raise ValueError("max_timestamp_gap_ms must be a finite positive number.")

    blocks: list[tuple[str, str, list[TimestampGroup]]] = []
    current_phase: str | None = None
    current_cycle: str | None = None
    current_groups: list[TimestampGroup] = []

    def flush_current() -> None:
        nonlocal current_phase, current_cycle, current_groups
        if current_groups:
            assert current_phase is not None and current_cycle is not None
            blocks.append((current_phase, current_cycle, current_groups))
            current_phase = None
            current_cycle = None
            current_groups = []

    for group in grouped.groups:
        if group.annotation.status is AnnotationStatus.LABELED:
            phase, cycle = _validate_labeled_annotation(group)
            if current_groups:
                timestamp_gap_ms = (
                    group.numeric.timestamp_ms
                    - current_groups[-1].numeric.timestamp_ms
                )
                if not math.isfinite(timestamp_gap_ms) or timestamp_gap_ms <= 0:
                    raise PhaseSegmentationError(
                        "LABELED Timestamp groups must be strictly increasing."
                    )
                if timestamp_gap_ms > max_timestamp_gap_ms:
                    flush_current()

            if current_groups and current_phase == phase and current_cycle == cycle:
                current_groups.append(group)
            else:
                flush_current()
                current_phase = phase
                current_cycle = cycle
                current_groups = [group]
        else:
            flush_current()
    flush_current()

    segments = tuple(
        _build_segment(
            phase,
            cycle,
            groups,
            threshold_c=threshold_c,
            tie_break_policy=tie_break_policy,
            minimum_sweep_samples=DEFAULT_PREPROCESSING_SPEC.interpolation_min_points,
        )
        for phase, cycle, groups in blocks
    )
    return PhaseSegmentationResult(
        source_path=grouped.source_path,
        groups=tuple(grouped.groups),
        segments=segments,
        direction_threshold_c=float(threshold_c),
        sweep_tie_break_policy=tie_break_policy,
        max_timestamp_gap_ms=float(max_timestamp_gap_ms),
    )


__all__ = [
    "SweepStatus",
    "PhaseSegment",
    "PhaseSegmentStatus",
    "PhaseSegmentationError",
    "PhaseSegmentationResult",
    "SweepBounds",
    "find_longest_directional_sweep",
    "segment_timestamp_groups",
    "select_sweep",
]
