"""Conservative, annotation-driven Q40 thermal-sweep eligibility validation.

This module validates the consistency of supplied event annotations and
thermal sweep structure. It does NOT detect gas replacement from temperature
alone and it does NOT create organizer-approved event labels. Missing,
overlapping or incomplete annotations fail closed.

No numeric temperature band, lower-temperature cutoff, dwell threshold,
derivative epsilon or loop-duration threshold is introduced here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
import re

import torch

from src.torch_native.preprocessing.normalization import OBSERVED_PHASE_ORDER


class Q40EventKind(str, Enum):
    """Event classes used by the proposed audit/annotation interface."""

    INFORMATIVE_V_SWEEP = "informative_v_sweep"
    GAS_REPLACEMENT = "gas_replacement"
    SERVICE_HOLD = "service_hold"
    SHORT_TRANSITION = "short_transition"
    UNSTABLE = "unstable"
    AMBIGUOUS_BOUNDARY = "ambiguous_boundary"


class Q40LegStatus(str, Enum):
    """Consistency status under the supplied annotation set."""

    ELIGIBLE_UNDER_ANNOTATIONS = "eligible_under_annotations"
    EXCLUDED_BY_ANNOTATION = "excluded_by_annotation"
    AMBIGUOUS_FAIL_CLOSED = "ambiguous_fail_closed"


@dataclass(frozen=True)
class Q40EventInterval:
    """Half-open sample-index interval [start, stop) with an event annotation.

    Indices are local to the one leg passed to the validator. Intervals must
    lie inside that leg. An informative interval must declare its direction.
    Exclusion/ambiguity intervals must not declare a direction.
    """

    start: int
    stop: int
    kind: Q40EventKind
    direction: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("event interval start must be an integer sample index.")
        if isinstance(self.stop, bool) or not isinstance(self.stop, int):
            raise TypeError("event interval stop must be an integer sample index.")
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("event interval must satisfy 0 <= start < stop.")
        if not isinstance(self.kind, Q40EventKind):
            raise TypeError("event interval kind must be a Q40EventKind.")
        if self.kind is Q40EventKind.INFORMATIVE_V_SWEEP:
            if self.direction not in {"cooling", "heating"}:
                raise ValueError(
                    "informative_v_sweep intervals require cooling/heating direction."
                )
        elif self.direction is not None:
            raise ValueError(
                "excluded/ambiguous event intervals must not declare a direction."
            )


@dataclass(frozen=True)
class Q40TimestampEventInterval:
    """Inclusive Timestamp bounds for an event in one semantic phase.

    The mapper converts these exact observed timestamps to local half-open
    sample indices. No nearest-neighbour or tolerance-based boundary repair is
    permitted.
    """

    start_timestamp_ms: float
    end_timestamp_ms: float
    kind: Q40EventKind
    direction: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("start_timestamp_ms", self.start_timestamp_ms),
            ("end_timestamp_ms", self.end_timestamp_ms),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite numeric timestamp.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite numeric timestamp.")
        if self.start_timestamp_ms > self.end_timestamp_ms:
            raise ValueError("Timestamp event interval start must not exceed end.")
        if not isinstance(self.kind, Q40EventKind):
            raise TypeError("Timestamp event kind must be a Q40EventKind.")
        if self.kind is Q40EventKind.INFORMATIVE_V_SWEEP:
            if self.direction not in {"cooling", "heating"}:
                raise ValueError(
                    "informative_v_sweep intervals require cooling/heating direction."
                )
        elif self.direction is not None:
            raise ValueError(
                "excluded/ambiguous timestamp intervals must not declare a direction."
            )


@dataclass(frozen=True)
class Q40AnnotationSet:
    """Reviewed annotation manifest bound to one exact raw file and sensor."""

    schema_version: int
    pack: str
    sensor: str
    measurement_id: str
    phase: str
    raw_file_sha256: str
    annotation_source: str
    reviewed_by: str
    reviewed: bool
    complete: bool
    intervals: tuple[Q40TimestampEventInterval, ...]
    timestamp_unit: str = "ms"

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Q40 annotation schema_version must be 1.")
        for name, value in (
            ("pack", self.pack),
            ("measurement_id", self.measurement_id),
            ("annotation_source", self.annotation_source),
            ("reviewed_by", self.reviewed_by),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if self.sensor not in {"A", "B"}:
            raise ValueError("Q40 annotation sensor must be 'A' or 'B'.")
        _validate_phase(self.phase)
        if not isinstance(self.raw_file_sha256, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", self.raw_file_sha256
        ):
            raise ValueError("raw_file_sha256 must contain exactly 64 hexadecimal characters.")
        if self.timestamp_unit != "ms":
            raise ValueError("Q40 annotation timestamps must use milliseconds.")
        if type(self.reviewed) is not bool or type(self.complete) is not bool:
            raise TypeError("reviewed and complete must be booleans.")
        if not isinstance(self.intervals, tuple):
            raise TypeError("Q40 annotation intervals must be an immutable tuple.")
        if any(not isinstance(item, Q40TimestampEventInterval) for item in self.intervals):
            raise TypeError("Q40 annotation intervals contain an invalid item.")


@dataclass(frozen=True)
class Q40MappedAnnotationSet:
    """Exact timestamp-to-index mapping result for one expected raw file."""

    event_intervals: tuple[Q40EventInterval, ...]
    annotations_complete: bool
    annotation_source: str
    reviewed_by: str
    boundary_resolved: bool
    reason_code: str


@dataclass(frozen=True)
class Q40LegResult:
    """Per-sample structural eligibility result for one candidate V-sweep leg."""

    status: Q40LegStatus
    sample_mask: torch.Tensor
    reason_codes: tuple[str, ...]
    phase: str
    direction: str
    annotation_source: str

    @property
    def structurally_eligible(self) -> bool:
        return self.status is Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS


@dataclass(frozen=True)
class Q40VSweepResult:
    """Paired cooling/heating decision; both legs pass or neither is admitted."""

    status: Q40LegStatus
    cooling_mask: torch.Tensor
    heating_mask: torch.Tensor
    cooling_reason_codes: tuple[str, ...]
    heating_reason_codes: tuple[str, ...]
    phase: str
    annotation_source: str

    @property
    def structurally_eligible(self) -> bool:
        return self.status is Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS


_EXCLUSION_REASON = {
    Q40EventKind.GAS_REPLACEMENT: "excluded_gas_change",
    Q40EventKind.SERVICE_HOLD: "excluded_service_hold",
    Q40EventKind.SHORT_TRANSITION: "excluded_short_transition",
    Q40EventKind.UNSTABLE: "excluded_unstable",
    Q40EventKind.AMBIGUOUS_BOUNDARY: "ambiguous_boundary",
}


def map_q40_annotation_set_to_indices(
    timestamps_ms: torch.Tensor,
    annotation_set: Q40AnnotationSet,
    *,
    expected_pack: str,
    expected_sensor: str,
    expected_measurement_id: str,
    expected_phase: str,
    expected_raw_file_sha256: str,
) -> Q40MappedAnnotationSet:
    """Map reviewed absolute Timestamp spans to exact local sample indices.

    The annotation document must match Pack, sensor, measurement ID, phase and
    SHA-256 of the exact raw CSV. Timestamp boundaries are inclusive and must
    exactly match observed Timestamp values; the mapped Q40EventInterval uses
    half-open indices [start_index, end_index + 1).

    No rounding, nearest-neighbour mapping or timestamp tolerance is used.
    Missing/invalid timestamp axes and absent boundary timestamps return an
    incomplete mapping which the leg validator will reject fail-closed.
    Identity mismatches raise ValueError instead of applying foreign labels.
    """
    if not isinstance(annotation_set, Q40AnnotationSet):
        raise TypeError("annotation_set must be a Q40AnnotationSet.")
    if not isinstance(timestamps_ms, torch.Tensor):
        raise TypeError("timestamps_ms must be a torch.Tensor.")
    if timestamps_ms.ndim != 1 or not timestamps_ms.dtype.is_floating_point:
        raise ValueError("timestamps_ms must be a 1D floating-point tensor.")

    expected_phase = _validate_phase(expected_phase)
    expected_values = (
        ("pack", expected_pack, annotation_set.pack),
        ("sensor", expected_sensor, annotation_set.sensor),
        ("measurement_id", expected_measurement_id, annotation_set.measurement_id),
        ("phase", expected_phase, annotation_set.phase),
    )
    for name, expected, actual in expected_values:
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(f"Expected {name} must be a non-empty string.")
        if expected != actual:
            raise ValueError(
                f"Q40 annotation {name} mismatch: expected {expected!r}, got {actual!r}."
            )

    if (
        not isinstance(expected_raw_file_sha256, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_raw_file_sha256)
    ):
        raise ValueError("expected_raw_file_sha256 must be a 64-character SHA-256 hex digest.")
    if annotation_set.raw_file_sha256.lower() != expected_raw_file_sha256.lower():
        raise ValueError("Q40 annotation raw-file SHA-256 mismatch.")

    source = annotation_set.annotation_source.strip()
    reviewer = annotation_set.reviewed_by.strip()
    empty_result = lambda reason: Q40MappedAnnotationSet(
        event_intervals=(),
        annotations_complete=False,
        annotation_source=source,
        reviewed_by=reviewer,
        boundary_resolved=False,
        reason_code=reason,
    )

    if timestamps_ms.numel() == 0:
        return empty_result("ambiguous_empty_timestamp_axis")
    if not bool(torch.isfinite(timestamps_ms).all().item()):
        return empty_result("ambiguous_non_finite_timestamp_axis")
    if timestamps_ms.numel() > 1 and not bool(
        ((timestamps_ms[1:] - timestamps_ms[:-1]) > 0).all().item()
    ):
        return empty_result("ambiguous_timestamp_order")

    timestamp_to_index = {
        float(value.item()): index
        for index, value in enumerate(timestamps_ms)
    }
    mapped: list[Q40EventInterval] = []
    for interval in annotation_set.intervals:
        start_value = float(interval.start_timestamp_ms)
        end_value = float(interval.end_timestamp_ms)
        if start_value not in timestamp_to_index or end_value not in timestamp_to_index:
            return empty_result("ambiguous_timestamp_boundary_missing")
        start_index = timestamp_to_index[start_value]
        end_index = timestamp_to_index[end_value]
        if start_index > end_index:
            return empty_result("ambiguous_timestamp_boundary_order")
        mapped.append(
            Q40EventInterval(
                start=start_index,
                stop=end_index + 1,
                kind=interval.kind,
                direction=interval.direction,
            )
        )

    annotations_complete = annotation_set.reviewed and annotation_set.complete
    reason_code = (
        "annotation_set_reviewed_complete"
        if annotations_complete
        else (
            "ambiguous_annotation_not_reviewed"
            if not annotation_set.reviewed
            else "ambiguous_annotation_set_incomplete"
        )
    )
    return Q40MappedAnnotationSet(
        event_intervals=tuple(mapped),
        annotations_complete=annotations_complete,
        annotation_source=source,
        reviewed_by=reviewer,
        boundary_resolved=True,
        reason_code=reason_code,
    )


def _validate_phase(phase: str) -> str:
    if not isinstance(phase, str) or phase not in OBSERVED_PHASE_ORDER:
        raise ValueError(
            "phase must be one of the semantic UserLabel phases "
            f"{OBSERVED_PHASE_ORDER}."
        )
    return phase


def _validate_inputs(
    timestamps_ms: torch.Tensor,
    temperatures_c: torch.Tensor,
    *,
    phase: str,
    direction: str,
    annotation_source: str,
) -> tuple[str, str, str]:
    if not isinstance(timestamps_ms, torch.Tensor):
        raise TypeError("timestamps_ms must be a torch.Tensor.")
    if not isinstance(temperatures_c, torch.Tensor):
        raise TypeError("temperatures_c must be a torch.Tensor.")
    if timestamps_ms.ndim != 1 or temperatures_c.ndim != 1:
        raise ValueError("timestamps_ms and temperatures_c must be one-dimensional.")
    if timestamps_ms.numel() < 2 or temperatures_c.numel() < 2:
        raise ValueError("A V-sweep leg requires at least two samples.")
    if timestamps_ms.numel() != temperatures_c.numel():
        raise ValueError("Timestamp and temperature sample counts differ.")
    if not timestamps_ms.dtype.is_floating_point:
        raise TypeError("timestamps_ms must use a floating-point dtype.")
    if not temperatures_c.dtype.is_floating_point:
        raise TypeError("temperatures_c must use a floating-point dtype.")
    if timestamps_ms.device != temperatures_c.device:
        raise ValueError("Timestamp and temperature tensors must share a device.")
    if direction not in {"cooling", "heating"}:
        raise ValueError("direction must be 'cooling' or 'heating'.")
    if not isinstance(annotation_source, str) or not annotation_source.strip():
        raise ValueError("annotation_source must be a non-empty provenance label.")
    return _validate_phase(phase), direction, annotation_source.strip()


def _false_leg_result(
    sample_count: int,
    device: torch.device,
    *,
    status: Q40LegStatus,
    reason: str,
    phase: str,
    direction: str,
    annotation_source: str,
) -> Q40LegResult:
    return Q40LegResult(
        status=status,
        sample_mask=torch.zeros(sample_count, dtype=torch.bool, device=device),
        reason_codes=tuple(reason for _ in range(sample_count)),
        phase=phase,
        direction=direction,
        annotation_source=annotation_source,
    )


def validate_q40_leg(
    timestamps_ms: torch.Tensor,
    temperatures_c: torch.Tensor,
    *,
    phase: str,
    direction: str,
    event_intervals: Sequence[Q40EventInterval],
    annotations_complete: bool,
    annotation_source: str,
) -> Q40LegResult:
    """Validate one candidate leg against a complete, non-overlapping event map.

    Positive samples require exactly one INFORMATIVE_V_SWEEP annotation whose
    direction agrees with this leg. Every sample must be covered. Service,
    gas-replacement, short-transition, unstable and ambiguous samples fail
    closed. A gap or overlap in the annotation map is ambiguous.

    Thermal structure is checked without a fitted tolerance: timestamps must
    increase strictly and temperature must move strictly in the declared
    direction. Any flat step or reversal is ambiguous rather than repaired.
    This exact monotonicity rule is deliberately conservative; it may reject
    noisy but otherwise valid sweeps. It is not an organizer-specified rule.

    This function validates annotations supplied by a caller. It cannot infer
    gas-flow events, prove annotation completeness, or certify official Q40.
    """
    phase, direction, annotation_source = _validate_inputs(
        timestamps_ms,
        temperatures_c,
        phase=phase,
        direction=direction,
        annotation_source=annotation_source,
    )
    count = int(timestamps_ms.numel())
    device = timestamps_ms.device

    if type(annotations_complete) is not bool:
        raise TypeError("annotations_complete must be a bool.")
    if not annotations_complete:
        return _false_leg_result(
            count,
            device,
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            reason="ambiguous_annotation_set_incomplete",
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )
    if not isinstance(event_intervals, Sequence):
        raise TypeError("event_intervals must be a sequence of Q40EventInterval.")
    if any(not isinstance(item, Q40EventInterval) for item in event_intervals):
        raise TypeError("event_intervals may contain only Q40EventInterval objects.")

    per_sample: list[list[Q40EventInterval]] = [[] for _ in range(count)]
    for interval in event_intervals:
        if interval.stop > count:
            raise ValueError(
                f"Event interval [{interval.start}, {interval.stop}) exceeds "
                f"the {count}-sample leg."
            )
        for index in range(interval.start, interval.stop):
            per_sample[index].append(interval)

    reasons: list[str] = []
    has_exclusion = False
    has_ambiguity = False
    for annotations in per_sample:
        if not annotations:
            reasons.append("ambiguous_annotation_gap")
            has_ambiguity = True
            continue
        if len(annotations) != 1:
            reasons.append("ambiguous_overlapping_event_annotations")
            has_ambiguity = True
            continue

        annotation = annotations[0]
        if annotation.kind is Q40EventKind.INFORMATIVE_V_SWEEP:
            if annotation.direction != direction:
                reasons.append("ambiguous_event_direction_mismatch")
                has_ambiguity = True
            else:
                reasons.append(
                    "eligible_v_cooling"
                    if direction == "cooling"
                    else "eligible_v_heating"
                )
        else:
            reasons.append(_EXCLUSION_REASON[annotation.kind])
            if annotation.kind is Q40EventKind.AMBIGUOUS_BOUNDARY:
                has_ambiguity = True
            else:
                has_exclusion = True

    # Conflicting or incomplete boundaries are more informative than a
    # neighbouring explicit exclusion: preserve AMBIGUOUS as the aggregate
    # status rather than hiding a boundary conflict behind SERVICE_HOLD, etc.
    if has_ambiguity:
        return Q40LegResult(
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            sample_mask=torch.zeros(count, dtype=torch.bool, device=device),
            reason_codes=tuple(reasons),
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )
    if has_exclusion:
        final_reasons = tuple(
            reason
            if reason.startswith("excluded_")
            else "excluded_candidate_contains_ineligible_event"
            for reason in reasons
        )
        return Q40LegResult(
            status=Q40LegStatus.EXCLUDED_BY_ANNOTATION,
            sample_mask=torch.zeros(count, dtype=torch.bool, device=device),
            reason_codes=final_reasons,
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )

    if not bool(torch.isfinite(timestamps_ms).all().item()):
        return _false_leg_result(
            count,
            device,
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            reason="ambiguous_non_finite_timestamp",
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )
    if not bool(torch.isfinite(temperatures_c).all().item()):
        return _false_leg_result(
            count,
            device,
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            reason="ambiguous_non_finite_temperature",
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )

    timestamp_steps = timestamps_ms[1:] - timestamps_ms[:-1]
    if not bool((timestamp_steps > 0).all().item()):
        return _false_leg_result(
            count,
            device,
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            reason="ambiguous_timestamp_order",
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )

    temperature_steps = temperatures_c[1:] - temperatures_c[:-1]
    monotonic = (
        bool((temperature_steps < 0).all().item())
        if direction == "cooling"
        else bool((temperature_steps > 0).all().item())
    )
    if not monotonic:
        return _false_leg_result(
            count,
            device,
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            reason="ambiguous_non_monotonic_thermal_leg",
            phase=phase,
            direction=direction,
            annotation_source=annotation_source,
        )

    return Q40LegResult(
        status=Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS,
        sample_mask=torch.ones(count, dtype=torch.bool, device=device),
        reason_codes=tuple(reasons),
        phase=phase,
        direction=direction,
        annotation_source=annotation_source,
    )


def _false_v_sweep_result(
    cooling_count: int,
    heating_count: int,
    device: torch.device,
    *,
    status: Q40LegStatus,
    cooling_reason: str,
    heating_reason: str,
    phase: str,
    annotation_source: str,
) -> Q40VSweepResult:
    return Q40VSweepResult(
        status=status,
        cooling_mask=torch.zeros(cooling_count, dtype=torch.bool, device=device),
        heating_mask=torch.zeros(heating_count, dtype=torch.bool, device=device),
        cooling_reason_codes=tuple(cooling_reason for _ in range(cooling_count)),
        heating_reason_codes=tuple(heating_reason for _ in range(heating_count)),
        phase=phase,
        annotation_source=annotation_source,
    )


def validate_q40_v_sweep(
    cooling_timestamps_ms: torch.Tensor,
    cooling_temperatures_c: torch.Tensor,
    heating_timestamps_ms: torch.Tensor,
    heating_temperatures_c: torch.Tensor,
    *,
    phase: str,
    cooling_event_intervals: Sequence[Q40EventInterval],
    heating_event_intervals: Sequence[Q40EventInterval],
    cooling_annotations_complete: bool,
    heating_annotations_complete: bool,
    annotation_source: str,
) -> Q40VSweepResult:
    """Validate a paired V-sweep; both legs must pass and share one trough.

    The cooling and heating arrays both include the same trough sample as
    their touching boundary. No high-temperature minimum, low-temperature
    minimum, 300 C band or duration threshold is imposed. Those exact numeric
    rules were not supplied by the organizer.

    If either leg fails, neither leg is admitted to features; this prevents a
    half-cycle from being treated as a complete informative V-sweep.
    """
    phase = _validate_phase(phase)
    for name, value in (
        ("cooling_timestamps_ms", cooling_timestamps_ms),
        ("cooling_temperatures_c", cooling_temperatures_c),
        ("heating_timestamps_ms", heating_timestamps_ms),
        ("heating_temperatures_c", heating_temperatures_c),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
    if cooling_timestamps_ms.device != cooling_temperatures_c.device:
        raise ValueError("Cooling timestamps and temperatures must share a device.")
    if heating_timestamps_ms.device != heating_temperatures_c.device:
        raise ValueError("Heating timestamps and temperatures must share a device.")
    if cooling_timestamps_ms.device != heating_timestamps_ms.device:
        raise ValueError("Both V-sweep legs must use the same device.")
    device = cooling_timestamps_ms.device

    cooling = validate_q40_leg(
        cooling_timestamps_ms,
        cooling_temperatures_c,
        phase=phase,
        direction="cooling",
        event_intervals=cooling_event_intervals,
        annotations_complete=cooling_annotations_complete,
        annotation_source=annotation_source,
    )
    heating = validate_q40_leg(
        heating_timestamps_ms,
        heating_temperatures_c,
        phase=phase,
        direction="heating",
        event_intervals=heating_event_intervals,
        annotations_complete=heating_annotations_complete,
        annotation_source=annotation_source,
    )

    if not cooling.structurally_eligible or not heating.structurally_eligible:
        failed_statuses = {cooling.status, heating.status}
        status = (
            Q40LegStatus.AMBIGUOUS_FAIL_CLOSED
            if Q40LegStatus.AMBIGUOUS_FAIL_CLOSED in failed_statuses
            else Q40LegStatus.EXCLUDED_BY_ANNOTATION
        )
        cooling_reasons = (
            cooling.reason_codes
            if not cooling.structurally_eligible
            else tuple(
                "excluded_paired_v_sweep_other_leg_excluded"
                if heating.status is Q40LegStatus.EXCLUDED_BY_ANNOTATION
                else "ambiguous_paired_v_sweep_other_leg_invalid"
                for _ in range(cooling.sample_mask.numel())
            )
        )
        heating_reasons = (
            heating.reason_codes
            if not heating.structurally_eligible
            else tuple(
                "excluded_paired_v_sweep_other_leg_excluded"
                if cooling.status is Q40LegStatus.EXCLUDED_BY_ANNOTATION
                else "ambiguous_paired_v_sweep_other_leg_invalid"
                for _ in range(heating.sample_mask.numel())
            )
        )
        return Q40VSweepResult(
            status=status,
            cooling_mask=torch.zeros_like(cooling.sample_mask),
            heating_mask=torch.zeros_like(heating.sample_mask),
            cooling_reason_codes=cooling_reasons,
            heating_reason_codes=heating_reasons,
            phase=phase,
            annotation_source=annotation_source.strip(),
        )

    trough_time_matches = bool(
        (cooling_timestamps_ms[-1] == heating_timestamps_ms[0]).item()
    )
    trough_temperature_matches = bool(
        (cooling_temperatures_c[-1] == heating_temperatures_c[0]).item()
    )
    if not trough_time_matches or not trough_temperature_matches:
        return _false_v_sweep_result(
            int(cooling_timestamps_ms.numel()),
            int(heating_timestamps_ms.numel()),
            device,
            status=Q40LegStatus.AMBIGUOUS_FAIL_CLOSED,
            cooling_reason="ambiguous_shared_trough_mismatch",
            heating_reason="ambiguous_shared_trough_mismatch",
            phase=phase,
            annotation_source=annotation_source.strip(),
        )

    return Q40VSweepResult(
        status=Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS,
        cooling_mask=cooling.sample_mask,
        heating_mask=heating.sample_mask,
        cooling_reason_codes=cooling.reason_codes,
        heating_reason_codes=heating.reason_codes,
        phase=phase,
        annotation_source=annotation_source.strip(),
    )


__all__ = [
    "Q40AnnotationSet",
    "Q40EventInterval",
    "Q40EventKind",
    "Q40LegResult",
    "Q40LegStatus",
    "Q40MappedAnnotationSet",
    "Q40TimestampEventInterval",
    "Q40VSweepResult",
    "map_q40_annotation_set_to_indices",
    "validate_q40_leg",
    "validate_q40_v_sweep",
]
