"""Standard-Library normalization of raw MOX CSV rows.

This stage converts one structurally valid raw CSV into typed measurement
records. It deliberately does not perform resistance imputation/clipping,
cycle segmentation, filtering, interpolation, compensation, or feature-cache
creation. Those operations have separate contracts and unresolved policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
import math
import re
from typing import Literal

from src.torch_native.preprocessing.csv_reader import (
    RawCSVReadResult,
    read_raw_measurement_csv,
)
from src.torch_native.preprocessing.spec import DEFAULT_PREPROCESSING_SPEC


CHANNEL_NAMES = tuple(f"R{index}" for index in range(1, 18))
OBSERVED_PHASE_ORDER = ("purge", "analyte", "air")
OBSERVED_PHASE_CYCLE = "1"
PHASE_ALIASES = {
    "air": "air",
    "analyte": "analyte",
    "purge": "purge",
    "воздух": "air",
    "аналит": "analyte",
    "продувка": "purge",
}
ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE = "UNKNOWN_PHASE_LABEL"
_TIMESTAMP_ORDER_POLICIES = {"stable_ascending"}
_DUPLICATE_TIMESTAMP_POLICIES = {"keep_first"}
_MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null"}
_STATE_VALUES = {"OPEN": 1, "CLOSE": 0, "ON": 1, "OFF": 0}
_CYCLE_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


class RawRowNormalizationError(ValueError):
    """Raised when a raw CSV result cannot be normalized."""


@dataclass(frozen=True)
class RawMeasurementRecord:
    """One typed measurement row, retaining raw-file provenance."""

    timestamp_ms: float
    time_utc: datetime
    label: str
    cycle: str
    temperature_values: tuple[float, ...]
    resistance_ohm: tuple[float | None, ...]
    state_values: tuple[tuple[str, int], ...]
    raw_user_label: str
    source_path: str
    source_line_number: int


@dataclass(frozen=True)
class RawRowIssue:
    """A rejected or deduplicated row, without copying measurement values."""

    source_line_number: int
    reason_code: str
    message: str


@dataclass(frozen=True)
class RawRowNormalizationSummary:
    input_rows: int
    valid_timestamp_rows: int
    duplicate_timestamp_rows: int
    accepted_rows: int
    rejected_rows: int
    temperature_source: str
    missing_resistance_columns: tuple[str, ...]
    missing_resistance_values: tuple[int, ...]
    invalid_resistance_values: tuple[int, ...]
    timestamp_order_policy: str
    duplicate_timestamp_policy: str


@dataclass(frozen=True)
class RawRowNormalizationResult:
    source_path: str
    rows: tuple[RawMeasurementRecord, ...]
    rejected: tuple[RawRowIssue, ...]
    duplicates: tuple[RawRowIssue, ...]
    summary: RawRowNormalizationSummary

    @property
    def row_count(self) -> int:
        return len(self.rows)


class AnnotationStatus(str, Enum):
    """Group-level UserLabel status, separate from classification classes."""

    LABELED = "LABELED"
    UNLABELED = "UNLABELED"
    AMBIGUOUS = "AMBIGUOUS"


class ResistanceStatus(str, Enum):
    """Per-channel resistance state for the numeric layer."""

    VALID = "valid"
    MISSING = "missing"
    INVALID = "invalid"
    BELOW_ADC_MIN = "below_adc_min"
    ABOVE_ADC_MAX = "above_adc_max"


@dataclass(frozen=True)
class TimestampAnnotation:
    """Annotation of all rows sharing one exact Timestamp.

    Status is derived only from the non-empty UserLabel phase labels and their
    normalized cycles. A cycle disagreement, even with equal phase strings, is
    an inconsistent non-empty annotation and therefore AMBIGUOUS. AMBIGUOUS
    groups never receive a phase or cycle. No label is inferred or repaired.
    """

    status: AnnotationStatus
    phase: str | None
    cycle: str | None
    raw_user_labels: tuple[str, ...]
    source_line_numbers: tuple[int, ...]
    diagnostic_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class NumericTimestampRecord:
    """One numeric feature-input record per unique Timestamp.

    R1-R17 and chip temperatures use the first row in stable original order.
    Missing/invalid resistance cells stay None; out-of-range numeric values are
    kept unchanged. Auxiliary/control fields are intentionally not represented
    here because first-row equality was established only for R1-R17 and chip
    temperatures.
    """

    timestamp_ms: float
    time_utc: datetime
    temperature_values: tuple[float, ...]
    resistance_ohm: tuple[float | None, ...]
    resistance_status: tuple[ResistanceStatus, ...]
    resistance_valid_mask: tuple[bool, ...]
    resistance_out_of_range_mask: tuple[bool, ...]
    source_path: str
    source_line_number: int


@dataclass(frozen=True)
class TimestampGroup:
    """One unique Timestamp: numeric payload plus separate label annotation."""

    numeric: NumericTimestampRecord
    annotation: TimestampAnnotation
    group_size: int

    @property
    def duplicate_row_count(self) -> int:
        return self.group_size - 1


@dataclass(frozen=True)
class TimestampGroupNormalizationSummary:
    input_rows: int
    valid_timestamp_rows: int
    duplicate_timestamp_rows: int
    unique_timestamp_groups: int
    numeric_groups: int
    rejected_rows: int
    labeled_groups: int
    unlabeled_groups: int
    ambiguous_groups: int
    ambiguous_blank_plus_nonblank_groups: int
    ambiguous_conflicting_nonblank_groups: int
    labeled_unique_timestamp_groups: int
    labeled_duplicate_groups: int
    unlabeled_unique_timestamp_groups: int
    unlabeled_duplicate_groups: int
    temperature_source: str
    missing_resistance_columns: tuple[str, ...]
    missing_resistance_values: tuple[int, ...]
    invalid_resistance_values: tuple[int, ...]
    out_of_range_resistance_values: tuple[int, ...]
    timestamp_order_policy: str
    duplicate_timestamp_policy: str
    ambiguous_unknown_phase_groups: int = 0

    @property
    def accounted_groups(self) -> int:
        return self.labeled_groups + self.unlabeled_groups + self.ambiguous_groups


@dataclass(frozen=True)
class TimestampGroupNormalizationResult:
    source_path: str
    groups: tuple[TimestampGroup, ...]
    rejected: tuple[RawRowIssue, ...]
    duplicates: tuple[RawRowIssue, ...]
    summary: TimestampGroupNormalizationSummary

    @property
    def group_count(self) -> int:
        return len(self.groups)

    @property
    def numeric_records(self) -> tuple[NumericTimestampRecord, ...]:
        return tuple(group.numeric for group in self.groups)

    @property
    def annotations(self) -> tuple[TimestampAnnotation, ...]:
        return tuple(group.annotation for group in self.groups)


def _missing(value: str | None) -> bool:
    return value is None or value.strip().casefold() in _MISSING_TOKENS


def _parse_finite_float(value: str | None) -> tuple[float | None, Literal["ok", "missing", "invalid"]]:
    if _missing(value):
        return None, "missing"
    try:
        parsed = float(value.strip())  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None, "invalid"
    if not math.isfinite(parsed):
        return None, "invalid"
    return parsed, "ok"


def _normalize_cycle(value: str | None) -> str | None:
    if _missing(value):
        return None
    text = value.strip().casefold()  # type: ignore[union-attr]
    match = _CYCLE_NUMBER.search(text)
    if match is None:
        return text or None
    try:
        number = float(match.group(0))
    except ValueError:
        return text or None
    if not math.isfinite(number):
        return text or None
    if number.is_integer():
        return str(int(number))
    return format(number, ".15g")


def _split_user_label(value: str | None) -> tuple[str | None, str | None]:
    if _missing(value):
        return None, None
    parts = value.split(",", 1)  # type: ignore[union-attr]
    label = parts[0].strip()
    embedded_cycle = parts[1].strip() if len(parts) > 1 else None
    return (label or None), embedded_cycle


def _temperature_source(columns: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    observed = set(columns)
    if "T_mean" in observed:
        return "T_mean", ("T_mean",)
    if {"Chip_T0_C", "Chip_T1_C"}.issubset(observed):
        return "mean_chip_t0_t1", ("Chip_T0_C", "Chip_T1_C")
    if {"Chip_T(R1)", "Chip_T(R2)"}.issubset(observed):
        return "mean_chip_t_r1_r2", ("Chip_T(R1)", "Chip_T(R2)")
    raise RawRowNormalizationError(
        "Cannot select a temperature source from the CSV header."
    )


def _parse_temperature(
    row: dict[str, str],
    source_columns: tuple[str, ...],
) -> tuple[float, ...] | None:
    values: list[float] = []
    for column in source_columns:
        value, status = _parse_finite_float(row.get(column))
        if status != "ok" or value is None:
            return None
        values.append(value)
    return tuple(values)


def _state_values(row: dict[str, str]) -> tuple[tuple[str, int], ...]:
    excluded = {"Timestamp", "UserLabel", "Cycle", *CHANNEL_NAMES}
    result: list[tuple[str, int]] = []
    for name, value in row.items():
        if name in excluded or _missing(value):
            continue
        mapped = _STATE_VALUES.get(value.strip().upper())
        if mapped is not None:
            result.append((name, mapped))
    return tuple(result)


def normalize_raw_measurement_rows(
    raw: RawCSVReadResult,
    *,
    timestamp_order_policy: str = "stable_ascending",
    duplicate_timestamp_policy: str = "keep_first",
) -> RawRowNormalizationResult:
    """Normalize rows using explicit, legacy-compatible timestamp policies.

    Timestamp is interpreted as Unix milliseconds. Rows are stably sorted in
    ascending timestamp order; exact duplicate timestamps keep the first row
    in original file order. These ordering/deduplication choices reproduce the
    tracked local reconstruction, not an independently confirmed organizer
    implementation.

    UserLabel is split at its first comma. A non-empty separate Cycle column
    takes precedence; otherwise the embedded suffix is used. Resistance cells
    are parsed but never imputed or clipped here: missing/invalid values remain
    None and are counted independently for each channel. Temperature source
    values are preserved as parsed scalars; their mean is intentionally deferred
    to a batched PyTorch operation in a later preprocessing stage.
    """
    if not isinstance(raw, RawCSVReadResult):
        raise TypeError("raw must be a RawCSVReadResult.")
    if timestamp_order_policy not in _TIMESTAMP_ORDER_POLICIES:
        raise ValueError(
            "timestamp_order_policy must be 'stable_ascending'."
        )
    if duplicate_timestamp_policy not in _DUPLICATE_TIMESTAMP_POLICIES:
        raise ValueError("duplicate_timestamp_policy must be 'keep_first'.")
    if len(raw.rows) != len(raw.source_line_numbers):
        raise RawRowNormalizationError(
            "Raw CSV rows and physical source line numbers have different lengths."
        )

    temperature_name, temperature_columns = _temperature_source(raw.columns)
    present_columns = set(raw.columns)
    missing_columns = tuple(
        name for name in CHANNEL_NAMES if name not in present_columns
    )

    timestamp_candidates: list[
        tuple[float, datetime, dict[str, str], int]
    ] = []
    rejected: list[RawRowIssue] = []

    for row, line_number in zip(raw.rows, raw.source_line_numbers):
        timestamp, status = _parse_finite_float(row.get("Timestamp"))
        if status != "ok" or timestamp is None:
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="invalid_timestamp",
                    message="Timestamp is missing or is not a finite number of Unix milliseconds.",
                )
            )
            continue
        try:
            time_utc = datetime.fromtimestamp(timestamp / 1000.0, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="timestamp_out_of_range",
                    message="Timestamp cannot be represented as a UTC datetime.",
                )
            )
            continue
        timestamp_candidates.append(
            (timestamp, time_utc, row, line_number)
        )

    timestamp_candidates.sort(key=lambda item: item[0])
    unique_candidates: list[
        tuple[float, datetime, dict[str, str], int]
    ] = []
    duplicates: list[RawRowIssue] = []
    seen_timestamps: set[float] = set()
    for candidate in timestamp_candidates:
        timestamp, _, _, line_number = candidate
        if timestamp in seen_timestamps:
            duplicates.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="duplicate_timestamp_keep_first",
                    message="Exact duplicate Timestamp was removed; the first row in original file order was retained.",
                )
            )
            continue
        seen_timestamps.add(timestamp)
        unique_candidates.append(candidate)

    missing_counts = [0] * len(CHANNEL_NAMES)
    invalid_counts = [0] * len(CHANNEL_NAMES)
    normalized: list[RawMeasurementRecord] = []

    for timestamp, time_utc, row, line_number in unique_candidates:
        label, embedded_cycle = _split_user_label(row.get("UserLabel"))
        separate_cycle = row.get("Cycle") if "Cycle" in present_columns else None
        cycle_value = separate_cycle if not _missing(separate_cycle) else embedded_cycle
        cycle = _normalize_cycle(cycle_value)
        temperature_values = _parse_temperature(row, temperature_columns)

        resistance_values: list[float | None] = []
        for index, channel in enumerate(CHANNEL_NAMES):
            if channel not in present_columns:
                missing_counts[index] += 1
                resistance_values.append(None)
                continue
            value, status = _parse_finite_float(row.get(channel))
            if status == "missing":
                missing_counts[index] += 1
            elif status == "invalid":
                invalid_counts[index] += 1
            resistance_values.append(value)

        if label is None:
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="missing_user_label",
                    message="UserLabel is empty or missing before the first comma.",
                )
            )
            continue
        if cycle is None:
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="missing_cycle",
                    message="Neither a usable Cycle column value nor an embedded UserLabel cycle was present.",
                )
            )
            continue
        if temperature_values is None:
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="invalid_temperature",
                    message="The selected temperature source is missing or contains a non-finite/non-numeric value.",
                )
            )
            continue

        normalized.append(
            RawMeasurementRecord(
                timestamp_ms=timestamp,
                time_utc=time_utc,
                label=label,
                cycle=cycle,
                temperature_values=temperature_values,
                resistance_ohm=tuple(resistance_values),
                state_values=_state_values(row),
                raw_user_label=row.get("UserLabel", ""),
                source_path=raw.source_path,
                source_line_number=line_number,
            )
        )

    summary = RawRowNormalizationSummary(
        input_rows=len(raw.rows),
        valid_timestamp_rows=len(timestamp_candidates),
        duplicate_timestamp_rows=len(duplicates),
        accepted_rows=len(normalized),
        rejected_rows=len(rejected),
        temperature_source=temperature_name,
        missing_resistance_columns=missing_columns,
        missing_resistance_values=tuple(missing_counts),
        invalid_resistance_values=tuple(invalid_counts),
        timestamp_order_policy=timestamp_order_policy,
        duplicate_timestamp_policy=duplicate_timestamp_policy,
    )
    return RawRowNormalizationResult(
        source_path=raw.source_path,
        rows=tuple(normalized),
        rejected=tuple(sorted(rejected, key=lambda issue: issue.source_line_number)),
        duplicates=tuple(sorted(duplicates, key=lambda issue: issue.source_line_number)),
        summary=summary,
    )


def normalize_raw_measurement_csv(
    path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    repair_policy: str = "reject_malformed",
) -> RawRowNormalizationResult:
    """Read and normalize one raw CSV file; intended for one file at a time."""
    raw = read_raw_measurement_csv(
        path,
        encoding=encoding,
        repair_policy=repair_policy,
    )
    return normalize_raw_measurement_rows(raw)


def _canonical_phase(label: str) -> str | None:
    stripped = label.strip()
    return PHASE_ALIASES.get(stripped.casefold())


def _annotation_for_rows(
    rows: list[dict[str, str]],
    line_numbers: list[int],
    present_columns: set[str],
) -> TimestampAnnotation:
    raw_user_labels = tuple(row.get("UserLabel", "") for row in rows)
    labels: list[str | None] = []
    cycles: list[str | None] = []
    for row, raw_user_label in zip(rows, raw_user_labels):
        label, embedded_cycle = _split_user_label(raw_user_label)
        separate_cycle = row.get("Cycle") if "Cycle" in present_columns else None
        cycle_value = separate_cycle if not _missing(separate_cycle) else embedded_cycle
        labels.append(label)
        cycles.append(_normalize_cycle(cycle_value))

    nonblank_indices = [index for index, label in enumerate(labels) if label is not None]
    if not nonblank_indices:
        return TimestampAnnotation(
            status=AnnotationStatus.UNLABELED,
            phase=None,
            cycle=None,
            raw_user_labels=raw_user_labels,
            source_line_numbers=tuple(line_numbers),
        )

    canonical_by_index = {
        index: _canonical_phase(labels[index] or "")
        for index in nonblank_indices
    }
    diagnostic_reasons: list[str] = []
    if any(phase is None for phase in canonical_by_index.values()):
        diagnostic_reasons.append(ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE)

    if len(nonblank_indices) != len(rows) or diagnostic_reasons:
        return TimestampAnnotation(
            status=AnnotationStatus.AMBIGUOUS,
            phase=None,
            cycle=None,
            raw_user_labels=raw_user_labels,
            source_line_numbers=tuple(line_numbers),
            diagnostic_reasons=tuple(diagnostic_reasons),
        )

    canonical_phases = [
        canonical_by_index[index] for index in nonblank_indices
    ]
    if len(set(canonical_phases)) != 1:
        return TimestampAnnotation(
            status=AnnotationStatus.AMBIGUOUS,
            phase=None,
            cycle=None,
            raw_user_labels=raw_user_labels,
            source_line_numbers=tuple(line_numbers),
        )

    cycle_values = {cycles[index] for index in nonblank_indices}
    if len(cycle_values) != 1 or None in cycle_values:
        return TimestampAnnotation(
            status=AnnotationStatus.AMBIGUOUS,
            phase=None,
            cycle=None,
            raw_user_labels=raw_user_labels,
            source_line_numbers=tuple(line_numbers),
        )

    return TimestampAnnotation(
        status=AnnotationStatus.LABELED,
        phase=canonical_phases[0],
        cycle=next(iter(cycle_values)),
        raw_user_labels=raw_user_labels,
        source_line_numbers=tuple(line_numbers),
    )

def _resistance_reading(
    row: dict[str, str],
    channel: str,
    present_columns: set[str],
    adc_min_ohm: float,
    adc_max_ohm: float,
) -> tuple[float | None, ResistanceStatus]:
    if channel not in present_columns:
        return None, ResistanceStatus.MISSING
    value, status = _parse_finite_float(row.get(channel))
    if status == "missing":
        return None, ResistanceStatus.MISSING
    if status == "invalid":
        return None, ResistanceStatus.INVALID
    assert value is not None
    if value < adc_min_ohm:
        return value, ResistanceStatus.BELOW_ADC_MIN
    if value > adc_max_ohm:
        return value, ResistanceStatus.ABOVE_ADC_MAX
    return value, ResistanceStatus.VALID


def normalize_timestamp_groups(
    raw: RawCSVReadResult,
    *,
    timestamp_order_policy: str = "stable_ascending",
    duplicate_timestamp_policy: str = "keep_first",
) -> TimestampGroupNormalizationResult:
    """Normalize one raw CSV into numeric Timestamp groups and annotations.

    One group is built for every unique Timestamp that passes Timestamp and
    chip-temperature numeric validation. R1-R17 missing/invalid/out-of-range
    values never remove a numeric group: they are retained as None/value plus
    per-channel status and validity/diagnostic masks. Missing or ambiguous
    UserLabel does not reject the numeric group.

    The first row in stable original order supplies R1-R17 and chip
    temperatures, the only fields for which dataset-wide equality was verified.
    Auxiliary/control fields are deliberately outside this numeric contract.
    The annotation status is computed from all rows in the duplicate-Timestamp
    group; AMBIGUOUS groups receive no phase or cycle.
    """
    if not isinstance(raw, RawCSVReadResult):
        raise TypeError("raw must be a RawCSVReadResult.")
    if timestamp_order_policy not in _TIMESTAMP_ORDER_POLICIES:
        raise ValueError(
            "timestamp_order_policy must be 'stable_ascending'."
        )
    if duplicate_timestamp_policy not in _DUPLICATE_TIMESTAMP_POLICIES:
        raise ValueError("duplicate_timestamp_policy must be 'keep_first'.")
    if len(raw.rows) != len(raw.source_line_numbers):
        raise RawRowNormalizationError(
            "Raw CSV rows and physical source line numbers have different lengths."
        )

    temperature_name, temperature_columns = _temperature_source(raw.columns)
    present_columns = set(raw.columns)
    missing_columns = tuple(
        name for name in CHANNEL_NAMES if name not in present_columns
    )
    adc_min_ohm = DEFAULT_PREPROCESSING_SPEC.adc_min_ohm
    adc_max_ohm = DEFAULT_PREPROCESSING_SPEC.adc_max_ohm

    timestamp_candidates: list[tuple[float, datetime, dict[str, str], int]] = []
    rejected: list[RawRowIssue] = []
    for row, line_number in zip(raw.rows, raw.source_line_numbers):
        timestamp, status = _parse_finite_float(row.get("Timestamp"))
        if status != "ok" or timestamp is None:
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="invalid_timestamp",
                    message="Timestamp is missing or is not a finite number of Unix milliseconds.",
                )
            )
            continue
        try:
            time_utc = datetime.fromtimestamp(timestamp / 1000.0, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            rejected.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="timestamp_out_of_range",
                    message="Timestamp cannot be represented as a UTC datetime.",
                )
            )
            continue
        timestamp_candidates.append((timestamp, time_utc, row, line_number))

    timestamp_candidates.sort(key=lambda item: item[0])
    by_timestamp: dict[float, list[tuple[float, datetime, dict[str, str], int]]] = {}
    for candidate in timestamp_candidates:
        by_timestamp.setdefault(candidate[0], []).append(candidate)

    duplicates: list[RawRowIssue] = []
    for candidates in by_timestamp.values():
        for _, _, _, line_number in candidates[1:]:
            duplicates.append(
                RawRowIssue(
                    source_line_number=line_number,
                    reason_code="duplicate_timestamp_keep_first",
                    message="Exact duplicate Timestamp was removed; the first row in original file order was retained.",
                )
            )

    missing_counts = [0] * len(CHANNEL_NAMES)
    invalid_counts = [0] * len(CHANNEL_NAMES)
    out_of_range_counts = [0] * len(CHANNEL_NAMES)
    groups: list[TimestampGroup] = []
    labeled_groups = 0
    unlabeled_groups = 0
    ambiguous_groups = 0
    ambiguous_blank_plus_nonblank = 0
    ambiguous_conflicting_nonblank = 0
    ambiguous_unknown_phase = 0
    labeled_unique = 0
    labeled_duplicate = 0
    unlabeled_unique = 0
    unlabeled_duplicate = 0

    for timestamp, candidates in by_timestamp.items():
        first_timestamp, first_time_utc, first_row, first_line = candidates[0]
        rows = [candidate[2] for candidate in candidates]
        line_numbers = [candidate[3] for candidate in candidates]
        temperature_values = _parse_temperature(first_row, temperature_columns)
        if temperature_values is None:
            rejected.append(
                RawRowIssue(
                    source_line_number=first_line,
                    reason_code="invalid_temperature",
                    message="The selected temperature source is missing or contains a non-finite/non-numeric value.",
                )
            )
            continue

        resistance_ohm: list[float | None] = []
        resistance_status: list[ResistanceStatus] = []
        for channel_index, channel in enumerate(CHANNEL_NAMES):
            value, channel_status = _resistance_reading(
                first_row,
                channel,
                present_columns,
                adc_min_ohm,
                adc_max_ohm,
            )
            resistance_ohm.append(value)
            resistance_status.append(channel_status)
            if channel_status == ResistanceStatus.MISSING:
                missing_counts[channel_index] += 1
            elif channel_status == ResistanceStatus.INVALID:
                invalid_counts[channel_index] += 1
            elif channel_status in (
                ResistanceStatus.BELOW_ADC_MIN,
                ResistanceStatus.ABOVE_ADC_MAX,
            ):
                out_of_range_counts[channel_index] += 1

        annotation = _annotation_for_rows(rows, line_numbers, present_columns)
        if annotation.status == AnnotationStatus.LABELED:
            labeled_groups += 1
            if len(rows) == 1:
                labeled_unique += 1
            else:
                labeled_duplicate += 1
        elif annotation.status == AnnotationStatus.UNLABELED:
            unlabeled_groups += 1
            if len(rows) == 1:
                unlabeled_unique += 1
            else:
                unlabeled_duplicate += 1
        else:
            ambiguous_groups += 1
            has_blank_label = any(
                _split_user_label(raw_user_label)[0] is None
                for raw_user_label in annotation.raw_user_labels
            )
            if has_blank_label:
                ambiguous_blank_plus_nonblank += 1
            elif ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE not in annotation.diagnostic_reasons:
                ambiguous_conflicting_nonblank += 1
            if ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE in annotation.diagnostic_reasons:
                ambiguous_unknown_phase += 1

        numeric = NumericTimestampRecord(
            timestamp_ms=first_timestamp,
            time_utc=first_time_utc,
            temperature_values=temperature_values,
            resistance_ohm=tuple(resistance_ohm),
            resistance_status=tuple(resistance_status),
            resistance_valid_mask=tuple(
                status == ResistanceStatus.VALID for status in resistance_status
            ),
            resistance_out_of_range_mask=tuple(
                status
                in (ResistanceStatus.BELOW_ADC_MIN, ResistanceStatus.ABOVE_ADC_MAX)
                for status in resistance_status
            ),
            source_path=raw.source_path,
            source_line_number=first_line,
        )
        groups.append(
            TimestampGroup(
                numeric=numeric,
                annotation=annotation,
                group_size=len(rows),
            )
        )

    summary = TimestampGroupNormalizationSummary(
        input_rows=len(raw.rows),
        valid_timestamp_rows=len(timestamp_candidates),
        duplicate_timestamp_rows=len(duplicates),
        unique_timestamp_groups=len(by_timestamp),
        numeric_groups=len(groups),
        rejected_rows=len(rejected),
        labeled_groups=labeled_groups,
        unlabeled_groups=unlabeled_groups,
        ambiguous_groups=ambiguous_groups,
        ambiguous_blank_plus_nonblank_groups=ambiguous_blank_plus_nonblank,
        ambiguous_conflicting_nonblank_groups=ambiguous_conflicting_nonblank,
        ambiguous_unknown_phase_groups=ambiguous_unknown_phase,
        labeled_unique_timestamp_groups=labeled_unique,
        labeled_duplicate_groups=labeled_duplicate,
        unlabeled_unique_timestamp_groups=unlabeled_unique,
        unlabeled_duplicate_groups=unlabeled_duplicate,
        temperature_source=temperature_name,
        missing_resistance_columns=missing_columns,
        missing_resistance_values=tuple(missing_counts),
        invalid_resistance_values=tuple(invalid_counts),
        out_of_range_resistance_values=tuple(out_of_range_counts),
        timestamp_order_policy=timestamp_order_policy,
        duplicate_timestamp_policy=duplicate_timestamp_policy,
    )
    return TimestampGroupNormalizationResult(
        source_path=raw.source_path,
        groups=tuple(groups),
        rejected=tuple(sorted(rejected, key=lambda issue: issue.source_line_number)),
        duplicates=tuple(sorted(duplicates, key=lambda issue: issue.source_line_number)),
        summary=summary,
    )


def normalize_timestamp_groups_csv(
    path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    repair_policy: str = "reject_malformed",
) -> TimestampGroupNormalizationResult:
    """Read and group-normalize one raw CSV file; intended for one file at a time."""
    raw = read_raw_measurement_csv(
        path,
        encoding=encoding,
        repair_policy=repair_policy,
    )
    return normalize_timestamp_groups(raw)


__all__ = [
    "ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE",
    "AnnotationStatus",
    "CHANNEL_NAMES",
    "OBSERVED_PHASE_CYCLE",
    "OBSERVED_PHASE_ORDER",
    "PHASE_ALIASES",
    "NumericTimestampRecord",
    "RawMeasurementRecord",
    "RawRowIssue",
    "RawRowNormalizationError",
    "RawRowNormalizationResult",
    "RawRowNormalizationSummary",
    "ResistanceStatus",
    "TimestampAnnotation",
    "TimestampGroup",
    "TimestampGroupNormalizationResult",
    "TimestampGroupNormalizationSummary",
    "normalize_raw_measurement_csv",
    "normalize_raw_measurement_rows",
    "normalize_timestamp_groups",
    "normalize_timestamp_groups_csv",
]
