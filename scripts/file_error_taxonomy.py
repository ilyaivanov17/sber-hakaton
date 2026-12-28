"""Stable file-level diagnostics for raw MOX CSV auditing.

This module classifies failures and quality flags without changing source files.
It deliberately distinguishes file rejection from channel-level censoring and
from feature-stage reliability checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str
    disposition: str
    description: str


# disposition is an operational hint, not an automatic repair instruction.
_RULES: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("FILE_NOT_FOUND", "error", "reject_file", "Input file is absent.", ("filenotfounderror", "not found")),
    ("EMPTY_OR_NO_HEADER", "error", "reject_file", "File has no readable CSV header.", ("empty csv", "no header", "empty file")),
    ("ENCODING_ERROR", "error", "reject_file", "Bytes cannot be decoded using the declared encoding.", ("cannot decode", "unicodedecodeerror")),
    ("MALFORMED_CSV", "error", "reject_file", "CSV quoting or record structure is malformed.", ("malformed csv", "csv.error", "unexpected end of data")),
    ("INVALID_HEADER", "error", "reject_file", "Header is empty, duplicated, or structurally invalid.", ("duplicate column", "empty column", "header contains")),
    ("MISSING_REQUIRED_COLUMNS", "error", "reject_file", "Required timestamp or phase-label columns are absent.", ("missing required columns", "missing columns")),
    ("TEMPERATURE_SOURCE_MISSING", "error", "reject_file", "No complete supported temperature source is present.", ("temperature source", "temperature columns")),
    ("ROW_WIDTH_MISMATCH", "error", "flag_file_unreliable", "One or more records have a field count different from the header.", ("field count", "expected", "malformed_rows")),
)


def classify_file_error(error_type: str, message: str) -> Diagnostic:
    """Map known parser/audit errors to a stable code; unknowns fail closed."""
    kind = (error_type or "").casefold()
    text = (message or "").casefold()
    if kind == "filenotfounderror":
        return Diagnostic("FILE_NOT_FOUND", "error", "reject_file", "Input file is absent.")
    for code, severity, disposition, description, needles in _RULES[1:]:
        if any(needle in text for needle in needles):
            return Diagnostic(code, severity, disposition, description)
    if "unicodedecodeerror" in kind:
        return Diagnostic("ENCODING_ERROR", "error", "reject_file", "Bytes cannot be decoded using the declared encoding.")
    return Diagnostic("UNCLASSIFIED_READ_ERROR", "error", "manual_review", "Unrecognized failure; do not guess a repair.")


def quality_diagnostics(file_result: dict[str, Any]) -> list[Diagnostic]:
    """Return non-destructive flags for readable files; never reject on ADC alone."""
    out: list[Diagnostic] = []
    if int(file_result.get("malformed_rows", 0) or 0) > 0:
        out.append(Diagnostic("ROW_WIDTH_MISMATCH", "warning", "flag_file_unreliable",
                              "Malformed-width rows were excluded from numeric parsing."))
    if int(file_result.get("invalid_timestamp_rows", 0) or 0) > 0:
        out.append(Diagnostic("INVALID_TIMESTAMP", "warning", "flag_file_unreliable",
                              "Some rows have missing, non-numeric, or non-finite timestamps."))
    if int(file_result.get("non_monotonic_timestamp_transitions", 0) or 0) > 0:
        out.append(Diagnostic("NON_MONOTONIC_TIMESTAMP", "warning", "feature_stage_review",
                              "Timestamp order is not monotonic; do not silently reorder raw rows."))
    if int(file_result.get("adjacent_duplicate_timestamp_transitions", 0) or 0) > 0:
        out.append(Diagnostic("ADJACENT_DUPLICATE_TIMESTAMP", "warning", "feature_stage_review",
                              "Adjacent duplicate timestamps exist; apply only a declared duplicate policy."))
    censored = file_result.get("adc_censored_counts_by_mox_channel", {})
    if any(int(count or 0) > 0 for count in censored.values()):
        out.append(Diagnostic("ADC_CENSORED_CHANNEL_VALUES", "warning", "mask_channel_values",
                              "ADC-censored MOX readings are invalid at channel level; do not discard the whole temperature region or independent channels."))
    if not file_result.get("temperature_columns_used"):
        out.append(Diagnostic("TEMPERATURE_SOURCE_MISSING", "error", "reject_file",
                              "No complete supported temperature source is available."))
    return out


def diagnostic_to_dict(item: Diagnostic) -> dict[str, str]:
    return {
        "code": item.code,
        "severity": item.severity,
        "disposition": item.disposition,
        "description": item.description,
    }
