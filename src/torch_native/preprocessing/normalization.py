"""Standard-Library normalization of raw MOX CSV rows.

This stage converts one structurally valid raw CSV into typed measurement
records. It deliberately does not perform resistance imputation/clipping,
cycle segmentation, filtering, interpolation, compensation, or feature-cache
creation. Those operations have separate contracts and unresolved policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
from typing import Literal

from src.torch_native.preprocessing.csv_reader import (
    RawCSVReadResult,
    read_raw_measurement_csv,
)


CHANNEL_NAMES = tuple(f"R{index}" for index in range(1, 18))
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
    source_name: str,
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
        tuple[int, float, datetime, dict[str, str], int]
    ] = []
    rejected: list[RawRowIssue] = []

    for input_index, (row, line_number) in enumerate(
        zip(raw.rows, raw.source_line_numbers)
    ):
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
            (input_index, timestamp, time_utc, row, line_number)
        )

    timestamp_candidates.sort(key=lambda item: item[1])
    unique_candidates: list[
        tuple[int, float, datetime, dict[str, str], int]
    ] = []
    duplicates: list[RawRowIssue] = []
    seen_timestamps: set[float] = set()
    for candidate in timestamp_candidates:
        _, timestamp, _, _, line_number = candidate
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

    for _, timestamp, time_utc, row, line_number in unique_candidates:
        label, embedded_cycle = _split_user_label(row.get("UserLabel"))
        separate_cycle = row.get("Cycle") if "Cycle" in present_columns else None
        cycle_value = separate_cycle if not _missing(separate_cycle) else embedded_cycle
        cycle = _normalize_cycle(cycle_value)
        temperature_values = _parse_temperature(
            row, temperature_name, temperature_columns
        )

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
    path: str,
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


__all__ = [
    "CHANNEL_NAMES",
    "RawMeasurementRecord",
    "RawRowIssue",
    "RawRowNormalizationError",
    "RawRowNormalizationResult",
    "RawRowNormalizationSummary",
    "normalize_raw_measurement_csv",
    "normalize_raw_measurement_rows",
]
