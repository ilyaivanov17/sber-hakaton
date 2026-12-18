#!/usr/bin/env python3
"""Metadata-only inspection and full-dataset audit of normalized MOX CSV files.

The existing default mode inspects a bounded number of files for smoke checks.
Use --full-audit to process every accepted inventory entry exactly once and
write aggregate JSON/Markdown reports. No raw sensor values are exported.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.torch_native.preprocessing.normalization import (
    CHANNEL_NAMES,
    normalize_raw_measurement_csv,
    normalize_raw_measurement_rows,
)
from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv


MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null"}
EXPECTED_PHASES = ("air", "analyte", "purge")
PHASE_ALIASES = {
    "air": "air",
    "воздух": "air",
    "analyte": "analyte",
    "аналит": "analyte",
    "purge": "purge",
    "продувка": "purge",
}
ADC_MIN_OHM = 1.0
ADC_MAX_OHM = 10_400_000.0
UNKNOWN_EXPERIMENT_CLASS = "UNKNOWN_NOT_IN_MANIFEST"
AUDIT_SCHEMA_VERSION = 1


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_relative_path(value: str) -> str:
    normalized = str(value).strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe or empty relative path in metadata: {value!r}.")
    return path.as_posix()


def _safe_data_path(root: Path, relative_path: str) -> Path:
    relative = _canonical_relative_path(relative_path)
    path = (root / Path(*PurePosixPath(relative).parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Inventory path escapes the data root: {relative_path!r}."
        ) from exc
    return path


def _manifest_index(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    if not path.is_file():
        raise FileNotFoundError(f"Verified measurement manifest not found: {path}")

    required = {"pack", "run_type", "class_label", "file_A", "file_B"}
    result: dict[str, dict[str, Any]] = {}
    manifest_rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Measurement manifest is empty or has no header.")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Measurement manifest is missing required columns: {sorted(missing)}."
            )
        for row_number, row in enumerate(reader, start=2):
            manifest_rows += 1
            for side, file_field, exp_field in (
                ("A", "file_A", "exp_A"),
                ("B", "file_B", "exp_B"),
            ):
                if not str(row.get(file_field, "")).strip():
                    continue
                relative = _canonical_relative_path(row[file_field])
                if relative in result:
                    previous = result[relative]
                    raise ValueError(
                        "Manifest file path is not unique: "
                        f"{relative!r} (rows {previous['manifest_row']} and {row_number})."
                    )
                result[relative] = {
                    "manifest_status": "matched",
                    "manifest_row": row_number,
                    "sample_id": str(row.get("sample_id", "")).strip(),
                    "pack": str(row.get("pack", "")).strip() or None,
                    "experiment_class": str(row.get("run_type", "")).strip() or None,
                    "manifest_class_label": str(row.get("class_label", "")).strip(),
                    "sensor_side": side,
                    "sensor_experiment_id": str(row.get(exp_field, "")).strip() or None,
                }
    return result, manifest_rows


def _numeric_status(value: str | None, column_present: bool = True) -> tuple[str, float | None]:
    if not column_present or value is None:
        return "missing", None
    text = value.strip()
    if text.casefold() in MISSING_TOKENS:
        return "missing", None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return "invalid", None
    if not math.isfinite(number):
        return "invalid", None
    return "valid", number


def _phase_label(label: str) -> str:
    return PHASE_ALIASES.get(label.strip().casefold(), "unknown")


def _percentage(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) * 100.0 / float(denominator), 6)


def _temperature_columns(source: str) -> tuple[str, ...]:
    if source == "T_mean":
        return ("T_mean",)
    if source == "mean_chip_t0_t1":
        return ("Chip_T0_C", "Chip_T1_C")
    if source == "mean_chip_t_r1_r2":
        return ("Chip_T(R1)", "Chip_T(R2)")
    raise ValueError(f"Unsupported temperature source reported by normalizer: {source!r}.")


def _channel_statistics(raw: Any, normalized: Any) -> dict[str, dict[str, Any]]:
    accepted_lines = {record.source_line_number for record in normalized.rows}
    present_columns = set(raw.columns)
    row_count = len(raw.rows)
    accepted_count = len(normalized.rows)
    result: dict[str, dict[str, Any]] = {}

    for channel in CHANNEL_NAMES:
        raw_counts = Counter()
        accepted_counts = Counter()
        for row, line_number in zip(raw.rows, raw.source_line_numbers):
            status, number = _numeric_status(
                row.get(channel),
                column_present=channel in present_columns,
            )
            raw_counts[status] += 1
            if status == "valid" and number is not None:
                if number < ADC_MIN_OHM:
                    raw_counts["below_adc_min"] += 1
                if number > ADC_MAX_OHM:
                    raw_counts["above_adc_max"] += 1
            if line_number in accepted_lines:
                accepted_counts[status] += 1
                if status == "valid" and number is not None:
                    if number < ADC_MIN_OHM:
                        accepted_counts["below_adc_min"] += 1
                    if number > ADC_MAX_OHM:
                        accepted_counts["above_adc_max"] += 1

        all_missing = (
            row_count > 0
            and raw_counts["valid"] == 0
            and raw_counts["invalid"] == 0
            and raw_counts["missing"] == row_count
        )
        if all_missing:
            availability = "all_missing"
        elif raw_counts["valid"] == 0 and raw_counts["invalid"] > 0:
            availability = "no_valid_numeric_values"
        elif raw_counts["missing"] > 0 or raw_counts["invalid"] > 0:
            availability = "partial_or_invalid"
        else:
            availability = "fully_numeric"

        result[channel] = {
            "header_column_present": channel in present_columns,
            "availability": availability,
            "raw": {
                "denominator_data_records": row_count,
                "valid_numeric": raw_counts["valid"],
                "missing": raw_counts["missing"],
                "invalid": raw_counts["invalid"],
                "below_adc_min": raw_counts["below_adc_min"],
                "above_adc_max": raw_counts["above_adc_max"],
                "coverage_pct": _percentage(raw_counts["valid"], row_count),
            },
            "accepted": {
                "denominator_accepted_records": accepted_count,
                "valid_numeric": accepted_counts["valid"],
                "missing": accepted_counts["missing"],
                "invalid": accepted_counts["invalid"],
                "below_adc_min": accepted_counts["below_adc_min"],
                "above_adc_max": accepted_counts["above_adc_max"],
                "coverage_pct": _percentage(accepted_counts["valid"], accepted_count),
            },
        }
    return result


def _temperature_statistics(raw: Any, normalized: Any) -> dict[str, Any]:
    source = normalized.summary.temperature_source
    columns = _temperature_columns(source)
    accepted_lines = {record.source_line_number for record in normalized.rows}
    column_stats: dict[str, Counter] = {
        name: Counter() for name in columns
    }
    row_status = Counter()
    accepted_row_status = Counter()

    for row, line_number in zip(raw.rows, raw.source_line_numbers):
        statuses = []
        for name in columns:
            status, _ = _numeric_status(row.get(name), column_present=name in raw.columns)
            column_stats[name][status] += 1
            statuses.append(status)
        if "invalid" in statuses:
            combined = "invalid"
        elif "missing" in statuses:
            combined = "missing"
        else:
            combined = "valid"
        row_status[combined] += 1
        if line_number in accepted_lines:
            accepted_row_status[combined] += 1

    def _counts(counter: Counter, denominator: int) -> dict[str, Any]:
        return {
            "denominator_data_records": denominator,
            "valid": counter["valid"],
            "missing": counter["missing"],
            "invalid": counter["invalid"],
            "valid_pct": _percentage(counter["valid"], denominator),
        }

    return {
        "source": source,
        "source_columns": list(columns),
        "raw": _counts(row_status, len(raw.rows)),
        "accepted": _counts(accepted_row_status, len(normalized.rows)),
        "column_cells": {
            name: {
                "denominator_data_records": len(raw.rows),
                "valid": counts["valid"],
                "missing": counts["missing"],
                "invalid": counts["invalid"],
                "coverage_pct": _percentage(counts["valid"], len(raw.rows)),
            }
            for name, counts in column_stats.items()
        },
    }


def _phase_cycle_statistics(normalized: Any) -> dict[str, Any]:
    phase_counts: Counter = Counter()
    cycle_counts: Counter = Counter()
    group_counts: dict[tuple[str, str], dict[str, Any]] = {}
    phase_rows_by_cycle: dict[str, Counter] = {}
    first_appearance = sorted(
        normalized.rows,
        key=lambda record: record.source_line_number,
    )

    for record in first_appearance:
        phase = _phase_label(record.label)
        cycle = record.cycle
        phase_counts[phase] += 1
        cycle_counts[cycle] += 1
        # Preserve the actual normalized UserLabel group key; phase aliases
        # are a separate reporting dimension and must not collapse groups.
        key = (record.label, cycle)
        if key not in group_counts:
            group_counts[key] = {
                "phase_label": phase,
                "group_label": record.label,
                "row_count": 0,
                "first_source_line": record.source_line_number,
            }
        group_counts[key]["row_count"] += 1
        phase_rows_by_cycle.setdefault(cycle, Counter())[phase] += 1

    group_order = [
        {
            "phase_label": values["phase_label"],
            "group_label": values["group_label"],
            "cycle": cycle,
            "row_count": values["row_count"],
            "first_source_line": values["first_source_line"],
        }
        for (group_label, cycle), values in group_counts.items()
    ]
    cycle_order = list(dict.fromkeys(record.cycle for record in first_appearance))
    phase_order = list(dict.fromkeys(_phase_label(record.label) for record in first_appearance))
    missing_phases = [
        phase for phase in EXPECTED_PHASES if phase_counts[phase] == 0
    ]
    incomplete_cycles = []
    for cycle, counts in phase_rows_by_cycle.items():
        absent = [phase for phase in EXPECTED_PHASES if counts[phase] == 0]
        if absent:
            incomplete_cycles.append({
                "cycle": cycle,
                "missing_expected_phases": absent,
                "observed_phase_counts": dict(sorted(counts.items())),
            })

    return {
        "phase_denominator_accepted_rows": len(normalized.rows),
        "phase_distribution": {
            phase: phase_counts[phase]
            for phase in (*EXPECTED_PHASES, "unknown")
        },
        "phase_distribution_pct": {
            phase: _percentage(phase_counts[phase], len(normalized.rows))
            for phase in (*EXPECTED_PHASES, "unknown")
        },
        "phase_first_appearance_order": phase_order,
        "unrecognized_phase_labels": dict(sorted(
            Counter(
                record.label
                for record in first_appearance
                if _phase_label(record.label) == "unknown"
            ).items()
        )),
        "cycle_denominator_accepted_rows": len(normalized.rows),
        "cycle_distribution": dict(sorted(cycle_counts.items())),
        "cycle_distribution_pct": {
            cycle: _percentage(count, len(normalized.rows))
            for cycle, count in sorted(cycle_counts.items())
        },
        "cycle_first_appearance_order": cycle_order,
        "phase_cycle_group_count": len(group_order),
        "phase_cycle_group_order": group_order,
        "expected_phases": list(EXPECTED_PHASES),
        "missing_expected_phases": missing_phases,
        "incomplete_cycles": incomplete_cycles,
        "phase_rows_by_cycle": {
            cycle: dict(sorted(counts.items()))
            for cycle, counts in phase_rows_by_cycle.items()
        },
    }


def _file_metadata(
    relative_path: str,
    inventory_item: dict[str, Any],
    raw: Any,
    normalized: Any,
    manifest_info: dict[str, Any] | None,
    pack_directory: str | None,
) -> dict[str, Any]:
    summary = normalized.summary
    rejected_counts = Counter(issue.reason_code for issue in normalized.rejected)
    duplicate_counts = Counter(issue.reason_code for issue in normalized.duplicates)
    invalid_timestamp_rows = (
        rejected_counts["invalid_timestamp"]
        + rejected_counts["timestamp_out_of_range"]
    )
    row_accounting_ok = (
        summary.input_rows
        == summary.accepted_rows + summary.rejected_rows + summary.duplicate_timestamp_rows
    )
    timestamp_accounting_ok = (
        summary.input_rows == summary.valid_timestamp_rows + invalid_timestamp_rows
    )
    valid_timestamp_post_dedup_rows = (
        summary.valid_timestamp_rows - summary.duplicate_timestamp_rows
    )
    normalized_post_timestamp_rows = (
        summary.accepted_rows + summary.rejected_rows - invalid_timestamp_rows
    )
    timestamp_partition_ok = (
        valid_timestamp_post_dedup_rows == normalized_post_timestamp_rows
    )

    if manifest_info:
        pack = manifest_info.get("pack") or pack_directory or "UNKNOWN_PACK"
        experiment_class = manifest_info.get("experiment_class")
        manifest_class_label = manifest_info.get("manifest_class_label", "")
        sensor_side = manifest_info.get("sensor_side")
        sensor_experiment_id = manifest_info.get("sensor_experiment_id")
        manifest_status = "matched_baseline_manifest"
        pack_source = "baseline_measurement_manifest"
        pack_mismatch = bool(
            pack_directory and manifest_info.get("pack")
            and pack_directory != manifest_info.get("pack")
        )
    else:
        pack = pack_directory or "UNKNOWN_PACK"
        experiment_class = None
        manifest_class_label = None
        sensor_side = None
        sensor_experiment_id = None
        manifest_status = "not_in_manifest"
        pack_source = "dataset_directory"
        pack_mismatch = False

    channel_stats = _channel_statistics(raw, normalized)
    temperature_stats = _temperature_statistics(raw, normalized)
    phase_stats = _phase_cycle_statistics(normalized)
    flags: list[str] = []
    if summary.rejected_rows:
        flags.append("row_rejections_present")
    if not row_accounting_ok or not timestamp_accounting_ok or not timestamp_partition_ok:
        flags.append("row_accounting_inconsistent")
    if phase_stats["missing_expected_phases"]:
        flags.append("missing_expected_phases")
    if phase_stats["incomplete_cycles"]:
        flags.append("incomplete_phase_cycle_groups")
    if phase_stats["unrecognized_phase_labels"]:
        flags.append("unrecognized_phase_labels")
    if phase_stats["phase_cycle_group_count"] < len(EXPECTED_PHASES):
        flags.append("fewer_phase_cycle_groups_than_expected_phases")
    if phase_stats["phase_cycle_group_count"] > len(EXPECTED_PHASES):
        flags.append("more_phase_cycle_groups_than_expected_phases")
    if temperature_stats["raw"]["missing"] > 0:
        flags.append("missing_temperature_values")
    if temperature_stats["raw"]["invalid"] > 0:
        flags.append("invalid_temperature_values")
    if pack_mismatch:
        flags.append("manifest_pack_directory_mismatch")

    channels_with_partial_fill = [
        channel for channel, values in channel_stats.items()
        if values["availability"] == "partial_or_invalid"
    ]
    channels_all_missing = [
        channel for channel, values in channel_stats.items()
        if values["availability"] == "all_missing"
    ]

    rejected_details = [
        {
            "source_line_number": issue.source_line_number,
            "reason_code": issue.reason_code,
            "message": issue.message,
        }
        for issue in normalized.rejected
    ]
    duplicate_details = [
        {
            "source_line_number": issue.source_line_number,
            "reason_code": issue.reason_code,
            "message": issue.message,
        }
        for issue in normalized.duplicates
    ]

    return {
        "relative_path": relative_path,
        "pack": pack,
        "pack_source": pack_source,
        "experiment_class": experiment_class,
        "manifest_class_label": manifest_class_label,
        "manifest_match_status": manifest_status,
        "manifest_sample_id": manifest_info.get("sample_id") if manifest_info else None,
        "sensor_side": sensor_side,
        "sensor_experiment_id": sensor_experiment_id,
        "status": (
            "normalized_with_rejected_rows"
            if summary.rejected_rows
            else "normalized"
        ),
        "file_size_bytes_at_audit": int(inventory_item.get("file_size_bytes", 0)),
        "physical_file_lines_including_header": int(
            getattr(raw, "physical_line_count", 0)
        ),
        "blank_physical_records": raw.blank_rows_skipped,
        "logical_data_records": summary.input_rows,
        "valid_timestamp_rows": summary.valid_timestamp_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "duplicate_timestamp_rows": summary.duplicate_timestamp_rows,
        "unique_valid_timestamp_rows": valid_timestamp_post_dedup_rows,
        "accepted_rows": summary.accepted_rows,
        "rejected_rows": summary.rejected_rows,
        "accepted_pct_of_logical_data_records": _percentage(
            summary.accepted_rows, summary.input_rows
        ),
        "valid_timestamp_pct_of_logical_data_records": _percentage(
            summary.valid_timestamp_rows, summary.input_rows
        ),
        "rejected_pct_of_logical_data_records": _percentage(
            summary.rejected_rows, summary.input_rows
        ),
        "duplicate_pct_of_valid_timestamp_rows": _percentage(
            summary.duplicate_timestamp_rows, summary.valid_timestamp_rows
        ),
        "row_accounting": {
            "logical_data_records": summary.input_rows,
            "accepted_plus_rejected_plus_duplicates": (
                summary.accepted_rows
                + summary.rejected_rows
                + summary.duplicate_timestamp_rows
            ),
            "valid_timestamp_rows": summary.valid_timestamp_rows,
            "duplicate_plus_post_timestamp_unique_rows": (
                summary.duplicate_timestamp_rows
                + normalized_post_timestamp_rows
            ),
            "row_partition_ok": row_accounting_ok,
            "timestamp_partition_ok": timestamp_accounting_ok and timestamp_partition_ok,
        },
        "rejected_by_reason": dict(sorted(rejected_counts.items())),
        "rejected_row_details": rejected_details,
        "duplicate_by_reason": dict(sorted(duplicate_counts.items())),
        "duplicate_row_details": duplicate_details,
        "temperature": temperature_stats,
        "phase_cycle": phase_stats,
        "channels": channel_stats,
        "channels_all_missing": channels_all_missing,
        "channels_with_partial_or_invalid_values": channels_with_partial_fill,
        "timestamp_order_policy": summary.timestamp_order_policy,
        "duplicate_timestamp_policy": summary.duplicate_timestamp_policy,
        "flags": flags,
        "raw_measurement_values_included": False,
    }


def _new_channel_aggregate() -> dict[str, Any]:
    def part() -> dict[str, int]:
        return {
            "denominator": 0,
            "valid": 0,
            "missing": 0,
            "invalid": 0,
            "below_adc_min": 0,
            "above_adc_max": 0,
        }
    return {
        "raw": part(),
        "accepted": part(),
        "files_total": 0,
        "files_column_absent": 0,
        "files_all_values_missing": 0,
        "files_partial_or_invalid": 0,
    }


def _aggregate_files(files: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {
        "files_total": len(files),
        "files_normalized": 0,
        "files_with_errors": 0,
        "physical_file_lines_including_headers": 0,
        "blank_physical_records": 0,
        "logical_data_records": 0,
        "valid_timestamp_rows": 0,
        "invalid_timestamp_rows": 0,
        "duplicate_timestamp_rows": 0,
        "accepted_rows": 0,
        "rejected_rows": 0,
        "row_rejection_reasons": Counter(),
        "phase_counts": Counter(),
        "cycle_counts": Counter(),
        "temperature_source_file_counts": Counter(),
        "temperature_raw_counts": Counter(),
        "temperature_accepted_counts": Counter(),
        "files_missing_expected_phases": 0,
        "files_with_incomplete_cycles": 0,
        "files_with_unrecognized_phases": 0,
        "phase_cycle_group_counts": Counter(),
        "channels": {channel: _new_channel_aggregate() for channel in CHANNEL_NAMES},
    }

    for item in files:
        if item.get("status", "").startswith("normalization_error") or item.get("status") == "file_missing":
            aggregate["files_with_errors"] += 1
            continue
        aggregate["files_normalized"] += 1
        for aggregate_field, item_field in (
            ("physical_file_lines_including_headers", "physical_file_lines_including_header"),
            ("blank_physical_records", "blank_physical_records"),
            ("logical_data_records", "logical_data_records"),
            ("valid_timestamp_rows", "valid_timestamp_rows"),
            ("invalid_timestamp_rows", "invalid_timestamp_rows"),
            ("duplicate_timestamp_rows", "duplicate_timestamp_rows"),
            ("accepted_rows", "accepted_rows"),
            ("rejected_rows", "rejected_rows"),
        ):
            aggregate[aggregate_field] += int(item.get(item_field, 0))

        for reason, count in item.get("rejected_by_reason", {}).items():
            aggregate["row_rejection_reasons"][reason] += int(count)

        phase = item["phase_cycle"]
        for name, count in phase["phase_distribution"].items():
            aggregate["phase_counts"][name] += int(count)
        for name, count in phase["cycle_distribution"].items():
            aggregate["cycle_counts"][name] += int(count)
        if phase["missing_expected_phases"]:
            aggregate["files_missing_expected_phases"] += 1
        if phase["incomplete_cycles"]:
            aggregate["files_with_incomplete_cycles"] += 1
        if phase["unrecognized_phase_labels"]:
            aggregate["files_with_unrecognized_phases"] += 1
        aggregate["phase_cycle_group_counts"][str(phase["phase_cycle_group_count"])] += 1

        temperature = item["temperature"]
        aggregate["temperature_source_file_counts"][temperature["source"]] += 1
        for key in ("valid", "missing", "invalid"):
            aggregate["temperature_raw_counts"][key] += int(temperature["raw"][key])
            aggregate["temperature_accepted_counts"][key] += int(temperature["accepted"][key])

        for channel, values in item["channels"].items():
            dst = aggregate["channels"][channel]
            dst["files_total"] += 1
            if not values["header_column_present"]:
                dst["files_column_absent"] += 1
            if values["availability"] == "all_missing":
                dst["files_all_values_missing"] += 1
            if values["availability"] == "partial_or_invalid":
                dst["files_partial_or_invalid"] += 1
            for period in ("raw", "accepted"):
                source = values[period]
                target = dst[period]
                denom_key = (
                    "denominator_data_records"
                    if period == "raw"
                    else "denominator_accepted_records"
                )
                target["denominator"] += int(source[denom_key])
                for key in ("valid_numeric", "missing", "invalid", "below_adc_min", "above_adc_max"):
                    target_key = "valid" if key == "valid_numeric" else key
                    target[target_key] += int(source[key])

    for channel, values in aggregate["channels"].items():
        for period in ("raw", "accepted"):
            counts = values[period]
            counts["coverage_pct"] = _percentage(counts["valid"], counts["denominator"])
    return aggregate


def _aggregate_to_json(aggregate: dict[str, Any]) -> dict[str, Any]:
    result = dict(aggregate)
    for name in (
        "row_rejection_reasons",
        "phase_counts",
        "cycle_counts",
        "temperature_source_file_counts",
        "temperature_raw_counts",
        "temperature_accepted_counts",
        "phase_cycle_group_counts",
    ):
        result[name] = dict(sorted(aggregate[name].items()))
    result["channels"] = aggregate["channels"]
    return result


def _channel_absence_assessment(
    aggregate: dict[str, Any],
    *,
    invalid_warning_pct: float = 1.0,
    out_of_range_warning_pct: float = 1.0,
) -> dict[str, Any]:
    absent_all = []
    no_numeric = []
    header_absent_all = []
    high_invalid = []
    high_out_of_range = []
    for channel, values in aggregate["channels"].items():
        raw = values["raw"]
        denominator = raw["denominator"]
        if denominator and raw["valid"] == 0 and raw["missing"] == denominator and raw["invalid"] == 0:
            absent_all.append(channel)
        elif denominator and raw["valid"] == 0:
            no_numeric.append(channel)
        if values["files_total"] and values["files_column_absent"] == values["files_total"]:
            header_absent_all.append(channel)
        invalid_pct = _percentage(raw["invalid"], denominator)
        out_pct = _percentage(raw["below_adc_min"] + raw["above_adc_max"], denominator)
        if invalid_pct is not None and invalid_pct >= invalid_warning_pct and raw["invalid"] > 0:
            high_invalid.append(channel)
        if out_pct is not None and out_pct >= out_of_range_warning_pct and (
            raw["below_adc_min"] + raw["above_adc_max"]
        ) > 0:
            high_out_of_range.append(channel)
    return {
        "files_assessed": aggregate["files_normalized"],
        "files_with_errors_not_assessed": aggregate["files_with_errors"],
        "record_denominator": aggregate["logical_data_records"],
        "absent_or_blank_in_all_records": absent_all,
        "no_numeric_valid_values": no_numeric,
        "column_absent_in_every_successfully_normalized_file": header_absent_all,
        "partial_channels": [
            channel for channel, values in aggregate["channels"].items()
            if values["raw"]["valid"] > 0 and (
                values["raw"]["missing"] > 0 or values["raw"]["invalid"] > 0
            )
        ],
        "invalid_rate_at_or_above_warning_threshold": high_invalid,
        "out_of_adc_range_rate_at_or_above_warning_threshold": high_out_of_range,
        "invalid_warning_threshold_pct": invalid_warning_pct,
        "out_of_range_warning_threshold_pct": out_of_range_warning_pct,
    }


def _group_key(item: dict[str, Any]) -> str:
    return item.get("experiment_class") or UNKNOWN_EXPERIMENT_CLASS


def audit_full_dataset(
    data_root: Path,
    inventory_path: Path,
    *,
    manifest_path: Path,
    protocol_path: Path,
    expected_accepted_files: int | None = 6021,
    expected_inventory_files: int | None = 6040,
    progress_every: int = 100,
    invalid_warning_pct: float = 1.0,
    out_of_range_warning_pct: float = 1.0,
    short_series_ratio: float = 0.5,
    short_series_min_cohort: int = 5,
) -> dict[str, Any]:
    """Fully normalize each accepted inventory CSV once and aggregate metadata."""
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    inventory_file = inventory_path.expanduser().resolve()
    if not inventory_file.is_file():
        raise FileNotFoundError(f"Inventory report not found: {inventory_file}")
    manifest_file = manifest_path.expanduser().resolve()
    protocol_file = protocol_path.expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")
    if not protocol_file.is_file():
        raise FileNotFoundError(f"Competition protocol not found: {protocol_file}")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative.")
    if not (0 <= invalid_warning_pct <= 100 and 0 <= out_of_range_warning_pct <= 100):
        raise ValueError("Warning percentages must lie in [0, 100].")
    if not (0 < short_series_ratio < 1):
        raise ValueError("short_series_ratio must lie strictly between 0 and 1.")
    if short_series_min_cohort < 1:
        raise ValueError("short_series_min_cohort must be positive.")

    inventory_bytes = inventory_file.read_bytes()
    inventory = json.loads(inventory_bytes.decode("utf-8"))
    if inventory.get("inspection_mode") != "header_plus_bounded_sample":
        raise ValueError("Input JSON is not a bounded raw CSV inventory report.")
    inventory_items = inventory.get("files")
    if not isinstance(inventory_items, list):
        raise ValueError("Inventory report has no files list.")

    statuses = Counter(str(item.get("status", "")) for item in inventory_items)
    accepted_items = [
        item for item in inventory_items
        if item.get("status") == "header_and_sample_valid"
    ]
    rejected_items = [
        item for item in inventory_items
        if item.get("status") == "rejected"
    ]
    unknown_status_items = [
        item for item in inventory_items
        if item.get("status") not in {"header_and_sample_valid", "rejected"}
    ]

    relative_paths: list[str] = []
    path_counts: Counter = Counter()
    for item in inventory_items:
        relative = _canonical_relative_path(str(item.get("relative_path", "")))
        relative_paths.append(relative)
        path_counts[relative] += 1
    duplicate_paths = sorted(path for path, count in path_counts.items() if count > 1)
    if duplicate_paths:
        raise ValueError(
            "Inventory contains duplicate relative paths; refusing repeated processing: "
            + ", ".join(duplicate_paths[:10])
        )
    if unknown_status_items:
        raise ValueError(
            f"Inventory contains {len(unknown_status_items)} entries with unknown statuses."
        )
    if len(accepted_items) + len(rejected_items) != len(inventory_items):
        raise ValueError("Inventory accepted/rejected entry counts do not sum to total entries.")
    for item in accepted_items:
        size = item.get("file_size_bytes")
        columns = item.get("columns")
        if not isinstance(size, int) or size < 0:
            raise ValueError(
                f"Accepted inventory entry {item.get('relative_path')!r} "
                "has no valid file_size_bytes snapshot."
            )
        if (
            not isinstance(columns, list)
            or not columns
            or any(not isinstance(column, str) or not column for column in columns)
        ):
            raise ValueError(
                f"Accepted inventory entry {item.get('relative_path')!r} "
                "has no valid columns snapshot."
            )

    manifest_index, manifest_row_count = _manifest_index(manifest_file)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    protocol_classes = protocol.get("classes")
    if not isinstance(protocol_classes, list) or not protocol_classes:
        raise ValueError("Competition protocol must define a non-empty classes list.")

    # Keep header schemas as metadata once per unique schema, not copied per file.
    schema_counts: Counter = Counter()
    schema_columns: dict[str, list[str]] = {}
    for item in accepted_items:
        columns = item.get("columns", [])
        if not isinstance(columns, list):
            raise ValueError("Inventory entry columns must be a list.")
        signature = _sha256_bytes("\0".join(str(x) for x in columns).encode("utf-8"))
        schema_counts[signature] += 1
        schema_columns[signature] = [str(x) for x in columns]

    file_records: list[dict[str, Any]] = []
    full_pass_schema_counts: Counter = Counter()
    full_pass_schema_columns: dict[str, list[str]] = {}
    attempted_paths: set[str] = set()
    for index, item in enumerate(accepted_items, start=1):
        relative = _canonical_relative_path(str(item["relative_path"]))
        if relative in attempted_paths:
            raise RuntimeError(f"Internal guard: file would be processed twice: {relative}")
        attempted_paths.add(relative)

        manifest_info = manifest_index.get(relative)
        path = root
        parts = PurePosixPath(relative).parts
        pack_directory = parts[0] if parts and parts[0].startswith("Pack_") else None
        try:
            path = _safe_data_path(root, relative)
            if not path.is_file():
                raise FileNotFoundError(f"Inventory-accepted file is missing: {relative}")
            actual_size = path.stat().st_size
            expected_size = int(item.get("file_size_bytes", actual_size))
            raw = read_raw_measurement_csv(
                path,
                encoding=str(inventory.get("encoding", "utf-8-sig")),
                repair_policy="reject_malformed",
            )
            normalized = normalize_raw_measurement_rows(raw)
            record = _file_metadata(
                relative, item, raw, normalized, manifest_info, pack_directory
            )
            inventory_columns = [str(name) for name in item.get("columns", [])]
            actual_columns = [str(name) for name in raw.columns]
            actual_header_sha256 = _sha256_bytes("\0".join(actual_columns).encode("utf-8"))
            full_pass_schema_counts[actual_header_sha256] += 1
            full_pass_schema_columns[actual_header_sha256] = actual_columns
            header_matches_inventory = actual_columns == inventory_columns
            record["header_schema_sha256"] = actual_header_sha256
            record["header_matches_inventory"] = header_matches_inventory
            if not header_matches_inventory:
                record["flags"].append("header_changed_since_inventory")
            record["file_size_bytes_at_audit"] = actual_size
            record["file_size_matches_inventory"] = actual_size == expected_size
            record["inventory_file_size_bytes"] = expected_size
            if actual_size != expected_size:
                record["flags"].append("file_size_changed_since_inventory")
            file_records.append(record)
        except Exception as exc:
            message = str(exc).replace(str(path), relative)
            file_records.append({
                "relative_path": relative,
                "pack": (
                    manifest_info.get("pack")
                    if manifest_info and manifest_info.get("pack")
                    else pack_directory or "UNKNOWN_PACK"
                ),
                "pack_source": (
                    "baseline_measurement_manifest" if manifest_info and manifest_info.get("pack")
                    else "dataset_directory"
                ),
                "experiment_class": (
                    manifest_info.get("experiment_class") if manifest_info else None
                ),
                "manifest_class_label": (
                    manifest_info.get("manifest_class_label") if manifest_info else None
                ),
                "manifest_match_status": "matched_baseline_manifest" if manifest_info else "not_in_manifest",
                "manifest_sample_id": manifest_info.get("sample_id") if manifest_info else None,
                "sensor_side": manifest_info.get("sensor_side") if manifest_info else None,
                "sensor_experiment_id": (
                    manifest_info.get("sensor_experiment_id") if manifest_info else None
                ),
                "status": "file_missing" if isinstance(exc, FileNotFoundError) else "normalization_error",
                "error_type": type(exc).__name__,
                "error": message,
                "flags": ["file_processing_error"],
                "raw_measurement_values_included": False,
            })

        if progress_every and (index % progress_every == 0 or index == len(accepted_items)):
            successful = sum(
                row.get("status", "").startswith("normalized")
                for row in file_records
            )
            print(
                f"Audited {index}/{len(accepted_items)} accepted CSV "
                f"(normalized={successful}, errors={index - successful})",
                flush=True,
            )

    # Short-series detection is a transparent cohort-relative warning only.
    cohorts: dict[tuple[str, str], list[int]] = defaultdict(list)
    for item in file_records:
        if item.get("status", "").startswith("normalized"):
            cohorts[(item["pack"], _group_key(item))].append(
                int(item["unique_valid_timestamp_rows"])
            )
    cohort_medians = {
        key: statistics.median(counts)
        for key, counts in cohorts.items()
        if len(counts) >= short_series_min_cohort
    }
    for item in file_records:
        if not item.get("status", "").startswith("normalized"):
            continue
        key = (item["pack"], _group_key(item))
        if key not in cohort_medians:
            item["short_series_reference"] = {
                "status": "not_assessed",
                "reason": "cohort_has_fewer_than_minimum_reference_files",
                "cohort_size": len(cohorts[key]),
            }
            continue
        median_rows = cohort_medians[key]
        threshold_rows = median_rows * short_series_ratio
        observed_rows = int(item["unique_valid_timestamp_rows"])
        is_short = observed_rows < threshold_rows
        item["short_series_reference"] = {
            "status": "suspicious_short_series" if is_short else "within_cohort_range",
            "metric": "unique_valid_timestamp_rows_after_duplicate_removal",
            "observed_unique_valid_timestamp_rows": observed_rows,
            "cohort_size": len(cohorts[key]),
            "cohort_median_unique_valid_timestamp_rows": median_rows,
            "threshold_ratio_of_median": short_series_ratio,
            "threshold_unique_valid_timestamp_rows": threshold_rows,
        }
        if is_short:
            item["flags"].append("suspicious_short_series")

    # File-level invalid/out-of-ADC values are warnings, not automatic rejection.
    for item in file_records:
        if not item.get("status", "").startswith("normalized"):
            continue
        high_invalid = []
        high_out_of_range = []
        for channel, values in item["channels"].items():
            raw_counts = values["raw"]
            invalid_pct = _percentage(
                raw_counts["invalid"], raw_counts["denominator_data_records"]
            )
            out_pct = _percentage(
                raw_counts["below_adc_min"] + raw_counts["above_adc_max"],
                raw_counts["denominator_data_records"],
            )
            if invalid_pct is not None and invalid_pct >= invalid_warning_pct and raw_counts["invalid"] > 0:
                high_invalid.append(channel)
            if out_pct is not None and out_pct >= out_of_range_warning_pct and (
                raw_counts["below_adc_min"] + raw_counts["above_adc_max"]
            ) > 0:
                high_out_of_range.append(channel)
        item["channels_invalid_rate_above_threshold"] = high_invalid
        item["channels_out_of_adc_range_above_threshold"] = high_out_of_range
        if high_invalid:
            item["flags"].append("channel_invalid_rate_above_threshold")
        if high_out_of_range:
            item["flags"].append("channel_out_of_adc_range_above_threshold")

    pack_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    type_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    sensor_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in file_records:
        pack = item.get("pack") or "UNKNOWN_PACK"
        experiment_class = _group_key(item)
        pack_groups[pack].append(item)
        type_groups[(pack, experiment_class)].append(item)
        if item.get("sensor_experiment_id") and item.get("sensor_side"):
            sensor_groups[(
                pack, experiment_class,
                str(item["sensor_experiment_id"]),
                str(item["sensor_side"]),
            )].append(item)

    pack_summaries = []
    for pack, files in sorted(pack_groups.items()):
        aggregate = _aggregate_files(files)
        pack_summaries.append({
            "pack": pack,
            **_aggregate_to_json(aggregate),
            "channel_absence": _channel_absence_assessment(
                aggregate,
                invalid_warning_pct=invalid_warning_pct,
                out_of_range_warning_pct=out_of_range_warning_pct,
            ),
        })

    pack_type_summaries = []
    for (pack, experiment_class), files in sorted(type_groups.items()):
        aggregate = _aggregate_files(files)
        pack_type_summaries.append({
            "pack": pack,
            "experiment_class": (
                None if experiment_class == UNKNOWN_EXPERIMENT_CLASS else experiment_class
            ),
            "experiment_class_group": experiment_class,
            **_aggregate_to_json(aggregate),
            "channel_absence": _channel_absence_assessment(
                aggregate,
                invalid_warning_pct=invalid_warning_pct,
                out_of_range_warning_pct=out_of_range_warning_pct,
            ),
        })

    sensor_summaries = []
    for (pack, experiment_class, sensor_id, side), files in sorted(sensor_groups.items()):
        aggregate = _aggregate_files(files)
        sensor_summaries.append({
            "pack": pack,
            "experiment_class": (
                None if experiment_class == UNKNOWN_EXPERIMENT_CLASS else experiment_class
            ),
            "sensor_experiment_id": sensor_id,
            "sensor_side": side,
            **_aggregate_to_json(aggregate),
            "channel_absence": _channel_absence_assessment(
                aggregate,
                invalid_warning_pct=invalid_warning_pct,
                out_of_range_warning_pct=out_of_range_warning_pct,
            ),
        })

    overall_aggregate = _aggregate_files(file_records)
    row_rejection_reasons: Counter = Counter()
    duplicate_reasons: Counter = Counter()
    for item in file_records:
        for reason, count in item.get("rejected_by_reason", {}).items():
            row_rejection_reasons[reason] += int(count)
        for reason, count in item.get("duplicate_by_reason", {}).items():
            duplicate_reasons[reason] += int(count)

    inventory_rejected_files = []
    for item in rejected_items:
        inventory_rejected_files.append({
            "relative_path": _canonical_relative_path(str(item["relative_path"])),
            "status": "inventory_rejected_not_normalized",
            "error_type": item.get("error_type"),
            "error": item.get("error"),
            "file_size_bytes": item.get("file_size_bytes"),
        })

    inventory_unique_paths = len(path_counts) == len(inventory_items)
    attempted_once = (
        len(attempted_paths) == len(accepted_items)
        and len(attempted_paths) == len(set(attempted_paths))
    )
    processed_successfully = sum(
        item.get("status", "").startswith("normalized") for item in file_records
    )
    file_errors = [
        item for item in file_records
        if item.get("status") in {"normalization_error", "file_missing"}
    ]
    row_accounting_errors = [
        item for item in file_records
        if item.get("status", "").startswith("normalized")
        and not (
            item["row_accounting"]["row_partition_ok"]
            and item["row_accounting"]["timestamp_partition_ok"]
        )
    ]
    counts_match = (
        (expected_accepted_files is None or len(accepted_items) == expected_accepted_files)
        and (expected_inventory_files is None or len(inventory_items) == expected_inventory_files)
        and int(inventory.get("files_found", len(inventory_items))) == len(inventory_items)
        and int(inventory.get("files_accepted", len(accepted_items))) == len(accepted_items)
        and int(inventory.get("files_rejected", len(rejected_items))) == len(rejected_items)
    )
    all_entries_accounted = (
        inventory_unique_paths
        and len(accepted_items) + len(rejected_items) == len(inventory_items)
        and len(file_records) == len(accepted_items)
        and attempted_once
    )

    inventory_schema_counts = dict(sorted(
        (signature, count) for signature, count in schema_counts.items()
    ))
    header_schemas = [
        {
            "sha256": signature,
            "file_count": count,
            "column_count": len(schema_columns[signature]),
            "columns": schema_columns[signature],
        }
        for signature, count in sorted(schema_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    full_pass_header_schemas = [
        {
            "sha256": signature,
            "file_count": count,
            "column_count": len(full_pass_schema_columns[signature]),
            "columns": full_pass_schema_columns[signature],
        }
        for signature, count in sorted(
            full_pass_schema_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]

    file_problem_records = []
    for item in file_records:
        if item.get("flags"):
            file_problem_records.append({
                "relative_path": item["relative_path"],
                "pack": item.get("pack"),
                "experiment_class": item.get("experiment_class"),
                "status": item.get("status"),
                "flags": item.get("flags", []),
                "rejected_by_reason": item.get("rejected_by_reason", {}),
                "channels_all_missing": item.get("channels_all_missing", []),
                "channels_with_partial_or_invalid_values": item.get(
                    "channels_with_partial_or_invalid_values", []
                ),
                "channels_invalid_rate_above_threshold": item.get(
                    "channels_invalid_rate_above_threshold", []
                ),
                "channels_out_of_adc_range_above_threshold": item.get(
                    "channels_out_of_adc_range_above_threshold", []
                ),
                "header_matches_inventory": item.get("header_matches_inventory"),
                "file_size_matches_inventory": item.get("file_size_matches_inventory"),
                "error_type": item.get("error_type"),
                "error": item.get("error"),
            })

    successful_file_count = len(file_records) - len(file_errors)
    coverage_complete = (
        all_entries_accounted
        and counts_match
        and processed_successfully + len(file_errors) == len(accepted_items)
    )
    snapshot_mismatch_files = [
        item for item in file_records
        if (
            item.get("file_size_matches_inventory") is False
            or item.get("header_matches_inventory") is False
        )
    ]
    snapshot_consistency = (
        len(snapshot_mismatch_files) == 0
        and all(
            item.get("file_size_matches_inventory") is True
            and item.get("header_matches_inventory") is True
            for item in file_records
            if item.get("status", "").startswith("normalized")
        )
    )
    readiness = {
        "audit_coverage_complete": coverage_complete,
        "all_accepted_files_normalized": len(file_errors) == 0 and processed_successfully == len(accepted_items),
        "all_row_accounting_checks_pass": len(row_accounting_errors) == 0,
        "all_successfully_read_files_match_inventory_size_and_header": snapshot_consistency,
        "files_with_inventory_snapshot_mismatch": len(snapshot_mismatch_files),
        "files_without_snapshot_check_due_to_file_error": len(file_errors),
        "unaccounted_inventory_entries": 0 if all_entries_accounted else (
            len(inventory_items) - len(rejected_items) - len(file_records)
        ),
        "normalization_file_errors": len(file_errors),
        "row_accounting_error_files": len(row_accounting_errors),
        "feature_pipeline_ready": False,
        "feature_pipeline_blockers": [
            "This audit does not resolve compensation direction.",
            "This audit does not resolve per-channel validity semantics.",
            "This audit does not resolve interpolation domain, monotonicity, or filter edge policies.",
            "No segmentation, filtering, interpolation, compensation, or feature construction was run.",
        ],
    }
    if not coverage_complete:
        readiness["conclusion"] = "Audit coverage is incomplete or inventory counts do not match."
    elif file_errors:
        readiness["conclusion"] = "All accepted inventory entries were attempted once, but some files could not be normalized and require review."
    elif row_accounting_errors:
        readiness["conclusion"] = "Files normalized, but row-accounting invariants failed and require review."
    else:
        readiness["conclusion"] = "Full metadata audit completed; raw input quality is characterized, but preprocessing semantics remain unresolved."

    report = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "audit_type": "pt004d_full_dataset_raw_row_normalization",
        "raw_measurement_values_included": False,
        "algorithm_scope": {
            "normalization_function": "normalize_raw_measurement_rows",
            "files_processed_exactly_once_per_run": True,
            "normalization_order_policy": "stable_ascending",
            "duplicate_timestamp_policy": "keep_first",
            "resistance_imputation": "none",
            "resistance_clipping": "none",
            "temperature_filtering": "not_run",
            "temperature_segmentation": "not_run",
            "interpolation": "not_run",
            "compensation": "not_run",
            "feature_construction": "not_run",
            "phase_label_aliases": PHASE_ALIASES,
            "expected_within_measurement_phases": list(EXPECTED_PHASES),
            "phase_labels_are_not_experiment_classes": True,
            "experiment_class_source": "reports/baseline/measurement_manifest.csv field run_type",
            "manifest_class_label_is_reported_but_not_remapped": True,
            "competition_protocol_classes_reference_only": list(protocol_classes),
            "competition_class_mapping_applied": False,
            "adc_range_used_only_for_out_of_range_diagnostics_ohm": [
                ADC_MIN_OHM, ADC_MAX_OHM
            ],
            "invalid_rate_warning_threshold_pct": invalid_warning_pct,
            "out_of_adc_range_warning_threshold_pct": out_of_range_warning_pct,
            "short_series_rule": {
                "method": "unique valid Timestamp rows after duplicate removal < ratio * median within Pack × manifest experiment_class cohort",
                "ratio": short_series_ratio,
                "minimum_reference_files": short_series_min_cohort,
                "effect": "warning only; no file is dropped",
            },
            "channel_coverage_denominator": "all nonblank logical data records in the CSV file",
            "accepted_channel_coverage_denominator": "accepted normalized measurement records in the CSV file",
            "temperature_row_denominator": "all nonblank logical data records in the CSV file",
            "phase_and_cycle_denominator": "accepted normalized measurement records in the CSV file",
            "physical_line_definition": "csv.reader physical line count including header and multiline quoted fields; logical data records are counted separately",
        },
        "inputs": {
            "inventory_file_name": inventory_file.name,
            "inventory_sha256": _sha256_bytes(inventory_bytes),
            "manifest_file_name": manifest_file.name,
            "manifest_sha256": _sha256_file(manifest_file),
            "competition_protocol_file_name": protocol_file.name,
            "competition_protocol_sha256": _sha256_file(protocol_file),
            "data_root_directory_name": root.name,
            "inventory_encoding": inventory.get("encoding", "utf-8-sig"),
        },
        "inventory": {
            "files_found": len(inventory_items),
            "files_accepted": len(accepted_items),
            "files_rejected": len(rejected_items),
            "unknown_status_files": len(unknown_status_items),
            "unique_relative_paths": len(path_counts),
            "duplicate_relative_paths": duplicate_paths,
            "expected_accepted_files": expected_accepted_files,
            "expected_inventory_files": expected_inventory_files,
            "expected_counts_match": counts_match,
            "inventory_entry_status_counts": dict(sorted(statuses.items())),
            "accepted_header_schema_variant_count": len(schema_counts),
            "accepted_header_schemas_from_bounded_inventory": header_schemas,
            "accepted_header_schema_counts_from_bounded_inventory": inventory_schema_counts,
            "actual_header_schema_variant_count_from_full_pass": len(full_pass_header_schemas),
            "actual_header_schemas_from_full_pass": full_pass_header_schemas,
            "files_with_header_changed_since_inventory": sum(
                item.get("header_matches_inventory") is False for item in file_records
            ),
        },
        "manifest": {
            "manifest_measurement_rows": manifest_row_count,
            "manifest_sensor_file_path_entries": len(manifest_index),
            "accepted_inventory_files_matched_to_manifest": sum(
                item.get("manifest_match_status") == "matched_baseline_manifest" for item in file_records
            ),
            "accepted_inventory_files_not_in_manifest": sum(
                item.get("manifest_match_status") == "not_in_manifest" for item in file_records
            ),
            "unmapped_files_are_not_assigned_an_experiment_class": True,
            "manifest_run_type_is_preserved_as_experiment_class": True,
            "manifest_class_label_values_are_preserved_verbatim": True,
        },
        "completion": {
            "accepted_files_expected": expected_accepted_files,
            "accepted_files_attempted": len(attempted_paths),
            "accepted_files_successfully_normalized": processed_successfully,
            "accepted_files_with_file_errors": len(file_errors),
            "accepted_files_attempted_exactly_once": attempted_once,
            "all_inventory_entries_accounted": all_entries_accounted,
            "inventory_count_checks_pass": counts_match,
            "successful_file_count": successful_file_count,
        },
        "overall": {
            **_aggregate_to_json(overall_aggregate),
            "row_rejection_reasons": dict(sorted(row_rejection_reasons.items())),
            "duplicate_timestamp_reasons": dict(sorted(duplicate_reasons.items())),
            "row_rejection_denominator_logical_data_records": overall_aggregate["logical_data_records"],
            "unique_valid_timestamp_rows": (
                overall_aggregate["valid_timestamp_rows"]
                - overall_aggregate["duplicate_timestamp_rows"]
            ),
            "row_rejection_pct_of_logical_data_records": _percentage(
                overall_aggregate["rejected_rows"], overall_aggregate["logical_data_records"]
            ),
            "invalid_timestamp_pct_of_logical_data_records": _percentage(
                overall_aggregate["invalid_timestamp_rows"], overall_aggregate["logical_data_records"]
            ),
            "valid_timestamp_pct_of_logical_data_records": _percentage(
                overall_aggregate["valid_timestamp_rows"], overall_aggregate["logical_data_records"]
            ),
            "duplicate_pct_of_logical_data_records": _percentage(
                overall_aggregate["duplicate_timestamp_rows"], overall_aggregate["logical_data_records"]
            ),
            "duplicate_pct_of_valid_timestamp_rows": _percentage(
                overall_aggregate["duplicate_timestamp_rows"], overall_aggregate["valid_timestamp_rows"]
            ),
            "accepted_pct_of_logical_data_records": _percentage(
                overall_aggregate["accepted_rows"], overall_aggregate["logical_data_records"]
            ),
            "channel_absence": _channel_absence_assessment(
                overall_aggregate,
                invalid_warning_pct=invalid_warning_pct,
                out_of_range_warning_pct=out_of_range_warning_pct,
            ),
        },
        "by_pack": pack_summaries,
        "by_pack_and_experiment_class": pack_type_summaries,
        "by_sensor_experiment": sensor_summaries,
        "files": file_records,
        "inventory_rejected_files": inventory_rejected_files,
        "problem_files": file_problem_records,
        "file_errors": [
            {
                "relative_path": item["relative_path"],
                "pack": item.get("pack"),
                "experiment_class": item.get("experiment_class"),
                "status": item.get("status"),
                "error_type": item.get("error_type"),
                "error": item.get("error"),
            }
            for item in file_errors
        ],
        "row_accounting_error_files": [
            item["relative_path"] for item in row_accounting_errors
        ],
        "readiness": readiness,
    }
    return report


def _format_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _format_channel_table(channels: dict[str, Any]) -> list[str]:
    lines = [
        "| Канал | Raw denominator | Raw valid | Raw missing | Raw missing % | Raw invalid | Raw invalid % | Ниже ADC min | Выше ADC max | Raw coverage | Accepted denominator | Accepted valid | Accepted missing | Accepted invalid | Accepted coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for channel in CHANNEL_NAMES:
        values = channels[channel]
        raw = values["raw"]
        accepted = values["accepted"]
        raw_denominator = raw.get("denominator", raw.get("denominator_data_records", 0))
        raw_valid = raw.get("valid", raw.get("valid_numeric", 0))
        accepted_denominator = accepted.get(
            "denominator", accepted.get("denominator_accepted_records", 0)
        )
        accepted_valid = accepted.get("valid", accepted.get("valid_numeric", 0))
        lines.append(
            f"| {channel} | {raw_denominator} | {raw_valid} | "
            f"{raw['missing']} | {_format_pct(_percentage(raw['missing'], raw_denominator))} | "
            f"{raw['invalid']} | {_format_pct(_percentage(raw['invalid'], raw_denominator))} | "
            f"{raw['below_adc_min']} | {raw['above_adc_max']} | "
            f"{_format_pct(raw['coverage_pct'])} | "
            f"{accepted_denominator} | {accepted_valid} | "
            f"{accepted['missing']} | {accepted['invalid']} | "
            f"{_format_pct(accepted['coverage_pct'])} |"
        )
    return lines


def render_full_audit_markdown(report: dict[str, Any]) -> str:
    overall = report["overall"]
    completion = report["completion"]
    readiness = report["readiness"]
    lines = [
        "# PT-004D — полный аудит нормализации CSV",
        "",
        "Отчёт содержит диагностические метаданные; исходные measurement values не включены.",
        "",
        "## 1. Общая статистика",
        "",
        f"- CSV в inventory: **{report['inventory']['files_found']}**",
        f"- Приняты bounded inventory: **{report['inventory']['files_accepted']}**",
        f"- Отклонены bounded inventory: **{report['inventory']['files_rejected']}**",
        f"- Принятых файлов обработано: **{completion['accepted_files_attempted']}**",
        f"- Успешно нормализовано: **{completion['accepted_files_successfully_normalized']}**",
        f"- Ошибки файловой нормализации: **{completion['accepted_files_with_file_errors']}**",
        f"- Вариантов заголовка в bounded inventory: **{report['inventory']['accepted_header_schema_variant_count']}**",
        f"- Вариантов заголовка при полном проходе: **{report['inventory']['actual_header_schema_variant_count_from_full_pass']}**",
        f"- Файлов с изменившимся заголовком: **{report['inventory']['files_with_header_changed_since_inventory']}**",
        f"- Уникальных путей inventory: **{report['inventory']['unique_relative_paths']}**",
        f"- Обработано ровно один раз: **{completion['accepted_files_attempted_exactly_once']}**",
        f"- Все inventory entries учтены: **{completion['all_inventory_entries_accounted']}**",
        "",
        "### Разделение знаменателей строк",
        "",
        "| Множество | Число строк | Доля от logical data records | Доля от valid Timestamp rows |",
        "|---|---:|---:|---:|",
        f"| Все непустые логические data records | {overall['logical_data_records']} | 100.00% | n/a |",
        f"| С корректным Timestamp | {overall['valid_timestamp_rows']} | {_format_pct(_percentage(overall['valid_timestamp_rows'], overall['logical_data_records']))} | 100.00% |",
        f"| С некорректным Timestamp | {overall['invalid_timestamp_rows']} | {_format_pct(_percentage(overall['invalid_timestamp_rows'], overall['logical_data_records']))} | n/a |",
        f"| Дубликаты Timestamp (отдельно исключены) | {overall['duplicate_timestamp_rows']} | {_format_pct(_percentage(overall['duplicate_timestamp_rows'], overall['logical_data_records']))} | {_format_pct(_percentage(overall['duplicate_timestamp_rows'], overall['valid_timestamp_rows']))} |",
        f"| Уникальные валидные Timestamp после dedup | {overall['unique_valid_timestamp_rows']} | {_format_pct(_percentage(overall['unique_valid_timestamp_rows'], overall['logical_data_records']))} | {_format_pct(_percentage(overall['unique_valid_timestamp_rows'], overall['valid_timestamp_rows']))} |",
        f"| Приняты после нормализации | {overall['accepted_rows']} | {_format_pct(_percentage(overall['accepted_rows'], overall['logical_data_records']))} | n/a |",
        f"| Отклонены нормализатором (включая invalid Timestamp) | {overall['rejected_rows']} | {_format_pct(_percentage(overall['rejected_rows'], overall['logical_data_records']))} | n/a |",
        "",
        f"- Физических строк файлов (с заголовками и multiline quoted fields): **{overall['physical_file_lines_including_headers']}**",
        f"- Пустых физических записей, пропущенных CSV reader: **{overall['blank_physical_records']}**",
        f"- Row rejection denominator: **{overall['logical_data_records']} logical data records**.",
        "",
        "## 2. Статистика по Pack",
        "",
        "| Pack | Файлов | Нормализовано | Ошибок | Data records | Valid Timestamp | Дубликаты | Принято | Отклонено |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["by_pack"]:
        lines.append(
            f"| {item['pack']} | {item['files_total']} | {item['files_normalized']} | "
            f"{item['files_with_errors']} | {item['logical_data_records']} | "
            f"{item['valid_timestamp_rows']} | {item['duplicate_timestamp_rows']} | "
            f"{item['accepted_rows']} | {item['rejected_rows']} |"
        )

    lines += [
        "",
        "### По Pack и experiment_class из manifest",
        "",
        "| Pack | experiment_class (manifest run_type) | Файлов | Data records | Принято | Отклонено | Ошибок |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in report["by_pack_and_experiment_class"]:
        lines.append(
            f"| {item['pack']} | {item['experiment_class_group']} | {item['files_total']} | "
            f"{item['logical_data_records']} | {item['accepted_rows']} | "
            f"{item['rejected_rows']} | {item['files_with_errors']} |"
        )

    lines += [
        "",
        "## 3. Фазы и циклы",
        "",
        "phase_label — метка фазы внутри measurement. experiment_class — run_type из manifest. Эти поля не смешиваются; никакой class mapping не применялся.",
        "",
        "| Pack | experiment_class | Файлов | Accepted rows (denominator) | air rows | analyte rows | purge rows | unknown rows | Файлов с пропущенными фазами | Файлов с неполными cycle groups |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["by_pack_and_experiment_class"]:
        phase = item["phase_counts"]
        lines.append(
            f"| {item['pack']} | {item['experiment_class_group']} | {item['files_normalized']} | "
            f"{item['accepted_rows']} | {phase.get('air', 0)} | {phase.get('analyte', 0)} | {phase.get('purge', 0)} | "
            f"{phase.get('unknown', 0)} | {item['files_missing_expected_phases']} | "
            f"{item['files_with_incomplete_cycles']} |"
        )

    lines += [
        "",
        "### Распределение циклов (знаменатель — accepted normalized rows)",
        "",
        "| Pack | experiment_class | Cycle | Accepted rows (denominator) | Cycle rows |",
        "|---|---|---|---:|---:|",
    ]
    for item in report["by_pack_and_experiment_class"]:
        for cycle, count in item["cycle_counts"].items():
            lines.append(
                f"| {item['pack']} | {item['experiment_class_group']} | {cycle} | "
                f"{item['accepted_rows']} | {count} |"
            )

    lines += [
        "",
        "### Порядок фазовых групп и отклонения",
        "",
        "| Файл | Experiment class | Group count | First-appearance order | Missing phases | Incomplete cycles |",
        "|---|---|---:|---|---|---|",
    ]
    for item in report["files"]:
        if not item.get("status", "").startswith("normalized"):
            continue
        phase = item["phase_cycle"]
        order = " → ".join(
            f"{group['phase_label']}[{group['group_label']}]/cycle={group['cycle']} ({group['row_count']})"
            for group in phase["phase_cycle_group_order"]
        )
        if phase["missing_expected_phases"] or phase["incomplete_cycles"] or phase["phase_cycle_group_count"] != len(EXPECTED_PHASES):
            lines.append(
                f"| {item['relative_path']} | {item.get('experiment_class') or UNKNOWN_EXPERIMENT_CLASS} | "
                f"{phase['phase_cycle_group_count']} | {order} | "
                f"{', '.join(phase['missing_expected_phases']) or 'none'} | "
                f"{len(phase['incomplete_cycles'])} |"
            )

    lines += [
        "",
        "## 4. Источники и качество температуры",
        "",
        "| Pack | experiment_class | Источник температуры | Успешно нормализованных файлов (знаменатель) | Source files |",
        "|---|---|---:|---:|---:|",
    ]
    for item in report["by_pack_and_experiment_class"]:
        for source, count in item["temperature_source_file_counts"].items():
            lines.append(
                f"| {item['pack']} | {item['experiment_class_group']} | {source} | "
                f"{item['files_normalized']} | {count} |"
            )
    lines += [
        "",
        "| Pack | experiment_class | Logical data rows (denominator) | Temperature valid | Missing | Invalid |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in report["by_pack_and_experiment_class"]:
        temp = item["temperature_raw_counts"]
        denominator = sum(temp.values())
        lines.append(
            f"| {item['pack']} | {item['experiment_class_group']} | {denominator} | "
            f"{temp.get('valid', 0)} | {temp.get('missing', 0)} | {temp.get('invalid', 0)} |"
        )

    lines += [
        "",
        "## 5. Покрытие каналов R1–R17",
        "",
        "Основной coverage = finite numeric values / all nonblank logical data records. "
        "Accepted coverage отдельно использует accepted normalized rows. Числовые значения вне ADC range остаются numeric и показаны отдельно; нормализатор ничего не обрезал и не заполнял.",
        "",
    ]
    for pack in report["by_pack"]:
        lines += [
            f"### {pack['pack']} — denominator {pack['logical_data_records']} raw data records",
            "",
            *_format_channel_table(pack["channels"]),
            "",
        ]
    for item in report["by_pack_and_experiment_class"]:
        lines += [
            f"### {item['pack']} / {item['experiment_class_group']} — denominator {item['logical_data_records']} raw data records",
            "",
            *_format_channel_table(item["channels"]),
            "",
        ]

    lines += [
        "### Покрытие по сенсору из manifest",
        "",
        "| Pack | experiment_class | Side | Sensor experiment | Файлов |",
        "|---|---|---|---|---:|",
    ]
    for item in report["by_sensor_experiment"]:
        lines.append(
            f"| {item['pack']} | {item['experiment_class'] or UNKNOWN_EXPERIMENT_CLASS} | "
            f"{item['sensor_side']} | {item['sensor_experiment_id']} | {item['files_normalized']} |"
        )
    for item in report["by_sensor_experiment"]:
        absences = item["channel_absence"]
        lines.append(
            f"- {item['pack']} / {item['experiment_class'] or UNKNOWN_EXPERIMENT_CLASS} / "
            f"{item['sensor_experiment_id']} ({item['sensor_side']}), "
            f"files_assessed={absences['files_assessed']}, "
            f"file_errors_not_assessed={absences['files_with_errors_not_assessed']}, "
            f"raw_record_denominator={absences['record_denominator']}: "
            f"all-records-missing={', '.join(absences['absent_or_blank_in_all_records']) or 'none'}; "
            f"header-absent={', '.join(absences['column_absent_in_every_successfully_normalized_file']) or 'none'}; "
            f"partial={', '.join(absences['partial_channels']) or 'none'}; "
            f"no-numeric={', '.join(absences['no_numeric_valid_values']) or 'none'}; "
            f"high-invalid={', '.join(absences['invalid_rate_at_or_above_warning_threshold']) or 'none'}; "
            f"out-of-ADC={', '.join(absences['out_of_adc_range_rate_at_or_above_warning_threshold']) or 'none'}."
        )
        lines += [
            "",
            f"#### {item['pack']} / {item['experiment_class'] or UNKNOWN_EXPERIMENT_CLASS} / "
            f"{item['sensor_experiment_id']} ({item['sensor_side']}) — "
            f"raw denominator {item['logical_data_records']}; "
            f"accepted denominator {item['accepted_rows']}",
            "",
            *_format_channel_table(item["channels"]),
            "",
        ]

    overall_absence = overall["channel_absence"]
    lines += [
        "",
        "### Каналы, отсутствующие в Pack",
        "",
    ]
    for item in report["by_pack"]:
        absence = item["channel_absence"]
        lines.append(
            f"- {item['pack']} (files assessed={absence['files_assessed']}, "
            f"file errors not assessed={absence['files_with_errors_not_assessed']}, "
            f"raw record denominator={absence['record_denominator']}): "
            f"absent/blank in all assessed records — "
            f"{', '.join(absence['absent_or_blank_in_all_records']) or 'none'}; "
            f"column absent in all successfully normalized files — "
            f"{', '.join(absence['column_absent_in_every_successfully_normalized_file']) or 'none'}; "
            f"no numeric valid values — {', '.join(absence['no_numeric_valid_values']) or 'none'}; "
            f"high-invalid (threshold {absence['invalid_warning_threshold_pct']}%) — "
            f"{', '.join(absence['invalid_rate_at_or_above_warning_threshold']) or 'none'}; "
            f"out-of-ADC (threshold {absence['out_of_range_warning_threshold_pct']}%) — "
            f"{', '.join(absence['out_of_adc_range_rate_at_or_above_warning_threshold']) or 'none'}."
        )
    lines += [
        "",
        "### Глобальное распределение отсутствующих каналов",
        "",
        f"- Channel absence assessed across successfully normalized files: **{overall_absence['files_assessed']}**; file errors not assessed: **{overall_absence['files_with_errors_not_assessed']}**; raw record denominator: **{overall_absence['record_denominator']}**.",
        f"- Absent/blank across all assessed records: {', '.join(overall_absence['absent_or_blank_in_all_records']) or 'none'}.",
        f"- Columns absent in every file: {', '.join(overall_absence['column_absent_in_every_successfully_normalized_file']) or 'none'}.",
        f"- Channels with partial numeric coverage: {', '.join(overall_absence['partial_channels']) or 'none'}.",
        "",
        "## 6. Проблемные файлы",
        "",
        "| Файл | Pack | Experiment class | Статус | Flags | Rejected rows |",
        "|---|---|---|---|---|---:|",
    ]
    for item in report["problem_files"]:
        reject_n = sum(item.get("rejected_by_reason", {}).values())
        lines.append(
            f"| {item['relative_path']} | {item.get('pack') or ''} | "
            f"{item.get('experiment_class') or UNKNOWN_EXPERIMENT_CLASS} | "
            f"{item.get('status')} | {', '.join(item.get('flags', []))} | {reject_n} |"
        )
    lines += [
        "",
        "### Файлы, отклонённые bounded inventory",
        "",
        "| Файл | Error type | Причина |",
        "|---|---|---|",
    ]
    for item in report["inventory_rejected_files"]:
        lines.append(
            f"| {item['relative_path']} | {item.get('error_type') or ''} | "
            f"{item.get('error') or ''} |"
        )

    lines += [
        "",
        "## 7. Строки, отклонённые нормализатором",
        "",
        "| Причина | Строк | % от всех logical data records |",
        "|---|---:|---:|",
    ]
    for reason, count in report["overall"]["row_rejection_reasons"].items():
        lines.append(
            f"| {reason} | {count} | "
            f"{_format_pct(_percentage(count, overall['logical_data_records']))} |"
        )
    lines += [
        "",
        "Дубликаты Timestamp не смешаны с rejected rows; это отдельная категория.",
        "",
        "## 8. Распределение отсутствующих и некорректных значений каналов",
        "",
        "Подробные знаменатели приведены в таблицах раздела 5. Missing — пустая/отсутствующая ячейка или отсутствующая колонка; invalid — non-numeric или non-finite. Значения вне ADC диапазона не считаются parse-invalid и отдельно посчитаны как below/above.",
        "",
        "## 9. Ошибки и предупреждения",
        "",
        f"- File-level normalization errors: **{len(report['file_errors'])}**",
        f"- Row-accounting failures: **{len(report['row_accounting_error_files'])}**",
        f"- Files with row rejections: **{sum('row_rejections_present' in x.get('flags', []) for x in report['files'])}**",
        f"- Files with short-series warning: **{sum('suspicious_short_series' in x.get('flags', []) for x in report['files'])}**",
        f"- Files with invalid-channel threshold warnings: **{sum('channel_invalid_rate_above_threshold' in x.get('flags', []) for x in report['files'])}**",
        f"- Files with out-of-ADC channel threshold warnings: **{sum('channel_out_of_adc_range_above_threshold' in x.get('flags', []) for x in report['files'])}**",
        f"- Invalid-channel warning threshold: **{report['algorithm_scope']['invalid_rate_warning_threshold_pct']}%** of raw data records per file.",
        f"- Out-of-ADC warning threshold: **{report['algorithm_scope']['out_of_adc_range_warning_threshold_pct']}%** of raw data records per file.",
        f"- Short-series warning: unique valid Timestamp rows after duplicate removal below **{report['algorithm_scope']['short_series_rule']['ratio']}×** cohort median; minimum cohort **{report['algorithm_scope']['short_series_rule']['minimum_reference_files']} files**; warning only, no exclusion.",
        f"- Files not mapped by the paired manifest: **{report['manifest']['accepted_inventory_files_not_in_manifest']}**. Их experiment_class оставлен unknown; он не выводился из имени файла.",
        "",
        "## 10. Заключение",
        "",
        f"- Audit coverage complete: **{readiness['audit_coverage_complete']}**",
        f"- All accepted CSV normalized: **{readiness['all_accepted_files_normalized']}**",
        f"- Row accounting checks pass: **{readiness['all_row_accounting_checks_pass']}**",
        f"- All read files match inventory file size and header: **{readiness['all_successfully_read_files_match_inventory_size_and_header']}**",
        f"- Files with inventory snapshot mismatch: **{readiness['files_with_inventory_snapshot_mismatch']}**",
        f"- Files whose snapshot could not be checked due to file error: **{readiness['files_without_snapshot_check_due_to_file_error']}**",
        f"- Feature pipeline ready: **{readiness['feature_pipeline_ready']}**",
        "",
        readiness["conclusion"],
        "",
        "Даже при полном успешном аудите этот отчёт не подтверждает preprocessing parity и не разблокирует feature/cache/BA. Нельзя менять compensation sign, channel validity, interpolation domain, monotonicity или filter edge policies на основании этого аудита.",
        "",
        "## Воспроизводимость и границы",
        "",
        f"- Audit schema version: {report['schema_version']}",
        f"- Inventory SHA-256: {report['inputs']['inventory_sha256']}",
        f"- Manifest SHA-256: {report['inputs']['manifest_sha256']}",
        f"- Competition protocol SHA-256: {report['inputs']['competition_protocol_sha256']}",
        "- Each accepted inventory path was scheduled for one normalization attempt within this audit run; the report records failed attempts separately.",
        "- No raw measurement values, sensor curves, sample-level tensors, or labels per individual row are written.",
        "- Temperature segmentation, filtering, interpolation, conductance, compensation, feature construction and training were not run.",
        "",
    ]
    return "\n".join(lines)


def inspect_normalized_files(
    data_root: Path,
    inventory_path: Path,
    *,
    start_index: int = 0,
    limit: int = 1,
    encoding: str | None = None,
) -> dict[str, Any]:
    """Existing bounded one-file smoke mode; kept for compatibility."""
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    if not isinstance(start_index, int) or start_index < 0:
        raise ValueError("start_index must be a non-negative integer.")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")

    inventory_file = inventory_path.expanduser().resolve()
    if not inventory_file.is_file():
        raise FileNotFoundError(f"Inventory report not found: {inventory_file}")
    inventory = json.loads(inventory_file.read_text(encoding="utf-8"))
    if inventory.get("inspection_mode") != "header_plus_bounded_sample":
        raise ValueError("Input JSON is not a bounded raw CSV inventory report.")

    accepted = [
        item for item in inventory.get("files", [])
        if item.get("status") == "header_and_sample_valid"
    ]
    selected = accepted[start_index : start_index + limit]
    if not selected:
        raise ValueError(
            f"No accepted inventory files in range [{start_index}, {start_index + limit})."
        )

    selected_encoding = encoding or inventory.get("encoding", "utf-8-sig")
    results: list[dict[str, Any]] = []
    for item in selected:
        relative = Path(str(item["relative_path"]))
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Inventory path escapes the data root: {item['relative_path']!r}."
            ) from exc
        try:
            normalized = normalize_raw_measurement_csv(
                path,
                encoding=selected_encoding,
                repair_policy="reject_malformed",
            )
            summary = normalized.summary
            label_counts = Counter(row.label for row in normalized.rows)
            label_cycle_counts = Counter(
                (row.label, row.cycle) for row in normalized.rows
            )
            rejected_by_reason = Counter(
                issue.reason_code for issue in normalized.rejected
            )
            results.append({
                "relative_path": relative.as_posix(),
                "status": "normalized",
                "input_rows": summary.input_rows,
                "valid_timestamp_rows": summary.valid_timestamp_rows,
                "duplicate_timestamp_rows": summary.duplicate_timestamp_rows,
                "accepted_rows": summary.accepted_rows,
                "rejected_rows": summary.rejected_rows,
                "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
                "temperature_source": summary.temperature_source,
                "label_counts": dict(sorted(label_counts.items())),
                "label_cycle_counts": [
                    {"label": label, "cycle": cycle, "count": count}
                    for (label, cycle), count in sorted(label_cycle_counts.items())
                ],
                "missing_resistance_columns": list(summary.missing_resistance_columns),
                "missing_resistance_values": {
                    channel: count
                    for channel, count in zip(
                        CHANNEL_NAMES, summary.missing_resistance_values
                    )
                },
                "invalid_resistance_values": {
                    channel: count
                    for channel, count in zip(
                        CHANNEL_NAMES, summary.invalid_resistance_values
                    )
                },
                "timestamp_order_policy": summary.timestamp_order_policy,
                "duplicate_timestamp_policy": summary.duplicate_timestamp_policy,
                "raw_measurement_values_included": False,
            })
        except Exception as exc:
            message = str(exc).replace(str(path), relative.as_posix())
            results.append({
                "relative_path": relative.as_posix(),
                "status": "normalization_error",
                "error_type": type(exc).__name__,
                "error": message,
                "raw_measurement_values_included": False,
            })

    return {
        "schema_version": 1,
        "inspection_mode": "full_file_row_normalization_metadata_only",
        "source_inventory": inventory_file.name,
        "data_root_directory_name": root.name,
        "encoding": selected_encoding,
        "accepted_inventory_files": len(accepted),
        "start_index": start_index,
        "requested_limit": limit,
        "files_inspected": len(results),
        "files_normalized": sum(item["status"] == "normalized" for item in results),
        "files_with_errors": sum(item["status"] != "normalized" for item in results),
        "raw_measurement_values_included": False,
        "files": results,
    }


def _write_report(path: Path, content: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect normalized MOX CSV data or run the full metadata-only audit."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--full-audit", action="store_true")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "reports" / "baseline" / "measurement_manifest.csv")
    parser.add_argument("--protocol", type=Path, default=REPO_ROOT / "configs" / "competition_transfer_protocol.json")
    parser.add_argument("--json-output", type=Path, default=Path("pt004d_normalization_full_audit.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("pt004d_normalization_full_audit.md"))
    parser.add_argument("--expected-accepted", type=int, default=6021)
    parser.add_argument("--expected-total", type=int, default=6040)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--invalid-warning-pct", type=float, default=1.0)
    parser.add_argument("--out-of-range-warning-pct", type=float, default=1.0)
    parser.add_argument("--short-series-ratio", type=float, default=0.5)
    parser.add_argument("--short-series-min-cohort", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Zero-based index among accepted files in the bounded smoke mode.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of complete files in the bounded smoke mode.",
    )
    parser.add_argument("--encoding", default=None)
    args = parser.parse_args()

    try:
        if args.full_audit:
            json_path = args.json_output.expanduser().resolve()
            markdown_path = args.markdown_output.expanduser().resolve()
            if not args.overwrite and (json_path.exists() or markdown_path.exists()):
                existing = [str(p) for p in (json_path, markdown_path) if p.exists()]
                raise FileExistsError("Refusing to overwrite existing report(s): " + ", ".join(existing))
            if json_path == markdown_path:
                raise ValueError("JSON and Markdown output paths must be different.")
            protected_inputs = {
                args.inventory.expanduser().resolve(),
                args.manifest.expanduser().resolve(),
                args.protocol.expanduser().resolve(),
            }
            if json_path in protected_inputs or markdown_path in protected_inputs:
                raise ValueError(
                    "Audit output paths must not overwrite inventory, manifest, or protocol inputs."
                )
            root = args.data_root.expanduser().resolve()
            for output in (json_path, markdown_path):
                try:
                    output.relative_to(root)
                except ValueError:
                    pass
                else:
                    raise ValueError("Audit reports must be outside --data-root.")
            report = audit_full_dataset(
                args.data_root,
                args.inventory,
                manifest_path=args.manifest,
                protocol_path=args.protocol,
                expected_accepted_files=args.expected_accepted,
                expected_inventory_files=args.expected_total,
                progress_every=args.progress_every,
                invalid_warning_pct=args.invalid_warning_pct,
                out_of_range_warning_pct=args.out_of_range_warning_pct,
                short_series_ratio=args.short_series_ratio,
                short_series_min_cohort=args.short_series_min_cohort,
            )
            report["outputs"] = {
                "json_file_name": json_path.name,
                "markdown_file_name": markdown_path.name,
            }
            markdown = render_full_audit_markdown(report)
            _write_report(
                json_path,
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                overwrite=args.overwrite,
            )
            _write_report(markdown_path, markdown, overwrite=args.overwrite)
            print(f"Accepted files attempted: {report['completion']['accepted_files_attempted']}")
            print(f"Successfully normalized: {report['completion']['accepted_files_successfully_normalized']}")
            print(f"File errors: {report['completion']['accepted_files_with_file_errors']}")
            print(f"Row accounting errors: {len(report['row_accounting_error_files'])}")
            print(f"JSON report: {json_path}")
            print(f"Markdown report: {markdown_path}")
            return 0 if (
                report["readiness"]["audit_coverage_complete"]
                and report["readiness"]["all_accepted_files_normalized"]
                and report["readiness"]["all_row_accounting_checks_pass"]
                and report["readiness"]["all_successfully_read_files_match_inventory_size_and_header"]
            ) else 1

        smoke = inspect_normalized_files(
            args.data_root,
            args.inventory,
            start_index=args.start_index,
            limit=args.limit,
            encoding=args.encoding,
        )
        print(json.dumps(smoke, ensure_ascii=False, indent=2))
        return 0 if smoke["files_with_errors"] == 0 else 1
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
