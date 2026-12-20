#!/usr/bin/env python3
"""Dataset-wide duplicate-Timestamp and UserLabel conflict audit.

This audit is separate from the PT-004D full normalization audit. It rereads
each accepted raw CSV once, groups rows by exact numeric Timestamp, and only
aggregates duplicate-Timestamp groups. It writes aggregate JSON/Markdown and
never writes raw measurement values.

Only Python Standard Library modules are used. The script does not import
PyTorch, NumPy, pandas, SciPy or scikit-learn, does not create feature caches,
and does not modify source CSV files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from operator import itemgetter
from pathlib import Path, PurePosixPath
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]

MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})
R_COLUMNS = tuple(f"R{index}" for index in range(1, 18))
CHIP_TEMPERATURE_COLUMNS = ("Chip_T(R1)", "Chip_T(R2)", "Chip_T0_C", "Chip_T1_C")
CHIP_TEMPERATURE_PRIMARY_COLUMNS = ("Chip_T0_C", "Chip_T1_C")
CHIP_TEMPERATURE_ALTERNATE_COLUMNS = ("Chip_T(R1)", "Chip_T(R2)")
REQUIRED_COLUMNS = ("Timestamp", "UserLabel", *R_COLUMNS, *CHIP_TEMPERATURE_COLUMNS)
STATE_VALUES = {"OPEN": 1.0, "CLOSE": 0.0, "ON": 1.0, "OFF": 0.0}
CYCLE_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
AUDIT_SCHEMA_VERSION = 1

INT_METRIC_KEYS = (
    "files_processed",
    "rows_total",
    "rows_valid_timestamp",
    "rows_invalid_timestamp",
    "unique_timestamps",
    "duplicate_groups_total",
    "rows_in_duplicate_groups",
    "duplicate_rows_removed_by_keep_first",
    "identical_userlabel_groups",
    "identical_blank_userlabel_groups",
    "identical_nonblank_userlabel_groups",
    "conflicting_userlabel_groups",
    "groups_with_blank_and_nonblank_userlabel",
    "groups_with_multiple_distinct_nonblank_userlabels",
    "groups_first_row_userlabel_blank",
    "groups_first_row_userlabel_nonblank",
    "groups_keep_first_retains_blank_discards_nonblank",
    "nonblank_userlabel_rows_discarded_by_keep_first",
    "groups_first_row_usable_label_blank",
    "groups_keep_first_retains_blank_usable_label_discards_nonblank",
    "nonblank_usable_label_rows_discarded_by_keep_first",
    "parsed_phase_key_conflict_groups",
    "groups_with_blank_and_nonblank_usable_label",
    "groups_with_multiple_distinct_nonblank_usable_labels",
    "groups_r1_r17_identical",
    "groups_r1_r17_differ",
    "groups_chip_temperature_identical",
    "groups_chip_temperature_differ",
    "groups_chip_t0_t1_differ",
    "groups_chip_tr1_tr2_differ",
    "groups_bme688_fields_differ",
    "groups_control_fields_differ",
    "groups_auxiliary_fields_differ",
    "groups_only_auxiliary_fields_differ",
    "groups_only_userlabel_differs",
    "groups_sensing_fields_identical",
    "groups_sensing_fields_identical_any_metadata_differ",
)

COUNTER_METRIC_KEYS = (
    "group_size_distribution",
    "first_row_label_distribution",
    "pattern_counts",
)


def _is_missing(value: str | None) -> bool:
    return value is None or value.strip().casefold() in MISSING_TOKENS


def _canonical_relative_path(value: str) -> str:
    normalized = str(value).strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe or empty relative path: {value!r}.")
    return path.as_posix()


def _safe_data_path(root: Path, relative_path: str) -> Path:
    relative = _canonical_relative_path(relative_path)
    path = (root / Path(*PurePosixPath(relative).parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes data root: {relative_path!r}.") from exc
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_timestamp(value: str) -> float | None:
    if _is_missing(value):
        return None
    try:
        timestamp = float(value.strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(timestamp):
        return None
    # Mirrors the documented Unix-milliseconds domain. The previous full
    # audit reports zero invalid Timestamp rows; this guard is kept so a
    # malformed file cannot silently enter duplicate grouping.
    if timestamp < -62135596800000.0 or timestamp > 253402300799999.0:
        return None
    return timestamp


def _raw_userlabel(value: str | None) -> str:
    if _is_missing(value):
        return ""
    return value.strip()


@lru_cache(maxsize=4096)
def _label_parts(value: str) -> tuple[str | None, str | None]:
    """Split UserLabel at its first comma, matching the row normalizer."""
    if _is_missing(value):
        return None, None
    parts = value.split(",", 1)
    label = parts[0].strip() or None
    embedded_cycle = parts[1].strip() if len(parts) > 1 else None
    return label, embedded_cycle


@lru_cache(maxsize=4096)
def _normalize_cycle(value: str | None) -> str | None:
    if _is_missing(value):
        return None
    text = value.strip().casefold()
    match = CYCLE_NUMBER.search(text)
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


def _numeric_key(value: str) -> tuple[int, Any]:
    """Canonical numeric comparison key for R and chip-temperature cells."""
    if _is_missing(value):
        return (0, None)
    text = value.strip()
    try:
        number = float(text)
    except (TypeError, ValueError):
        return (2, text)
    if not math.isfinite(number):
        return (2, text)
    return (1, number)


def _auxiliary_key(value: str) -> tuple[int, Any]:
    """Canonical comparison key for control/BME688 fields.

    Missing tokens are normalized, numeric fields compare numerically, and
    documented state tokens OPEN/CLOSE/ON/OFF use the same 1/0 mapping as the
    row normalizer.
    """
    if _is_missing(value):
        return (0, None)
    text = value.strip()
    upper = text.upper()
    if upper in STATE_VALUES:
        return (1, STATE_VALUES[upper])
    try:
        number = float(text)
    except (TypeError, ValueError):
        return (2, text)
    if not math.isfinite(number):
        return (2, text)
    return (1, number)


def _empty_metrics() -> dict[str, Any]:
    metrics: dict[str, Any] = {key: 0 for key in INT_METRIC_KEYS}
    for key in COUNTER_METRIC_KEYS:
        metrics[key] = Counter()
    return metrics


def _add_metrics(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in INT_METRIC_KEYS:
        target[key] += source[key]
    for key in COUNTER_METRIC_KEYS:
        target[key].update(source[key])


def _getter(indices: Sequence[int]):
    if not indices:
        return lambda row: ()
    if len(indices) == 1:
        return lambda row, index=indices[0]: (row[index],)
    return itemgetter(*indices)


def _load_inventory(
    path: Path,
    *,
    expected_accepted_files: int | None,
    expected_inventory_files: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("inspection_mode") != "header_plus_bounded_sample":
        raise ValueError("Input JSON is not the PT-004D bounded raw CSV inventory.")
    files = payload.get("files")
    if not isinstance(files, list):
        raise ValueError("Inventory has no files list.")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    statuses = Counter()
    seen_paths: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Inventory entry is not an object.")
        status = str(item.get("status", ""))
        statuses[status] += 1
        if status not in {"header_and_sample_valid", "rejected"}:
            raise ValueError(f"Inventory contains unknown status {status!r}.")
        relative = _canonical_relative_path(str(item.get("relative_path", "")))
        if relative in seen_paths:
            raise ValueError(f"Inventory contains duplicate path {relative!r}.")
        seen_paths.add(relative)
        if status == "header_and_sample_valid":
            columns = item.get("columns")
            if not isinstance(columns, list) or not columns:
                raise ValueError(f"Accepted inventory entry {relative!r} has no columns.")
            accepted.append(item)
        else:
            rejected.append(item)

    if len(accepted) + len(rejected) != len(files):
        raise ValueError("Inventory accepted/rejected counts do not sum to total.")
    if int(payload.get("files_found", len(files))) != len(files):
        raise ValueError("Inventory files_found does not match the files list.")
    if int(payload.get("files_accepted", len(accepted))) != len(accepted):
        raise ValueError("Inventory files_accepted does not match the files list.")
    if int(payload.get("files_rejected", len(rejected))) != len(rejected):
        raise ValueError("Inventory files_rejected does not match the files list.")
    if expected_accepted_files is not None and len(accepted) != expected_accepted_files:
        raise ValueError(
            f"Expected {expected_accepted_files} accepted files, got {len(accepted)}."
        )
    if expected_inventory_files is not None and len(files) != expected_inventory_files:
        raise ValueError(
            f"Expected {expected_inventory_files} inventory files, got {len(files)}."
        )
    return payload, accepted, rejected


def _load_manifest(path: Path | None) -> tuple[dict[str, dict[str, str]], int, bool]:
    if path is None or not path.is_file():
        return {}, 0, False
    index: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Manifest is empty.")
        required = {"pack", "run_type", "file_A", "file_B"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}.")
        rows = 0
        for row in reader:
            rows += 1
            pack = str(row.get("pack", "")).strip()
            run_type = str(row.get("run_type", "")).strip()
            for side, field in (("A", "file_A"), ("B", "file_B")):
                raw = str(row.get(field, "")).strip()
                if not raw:
                    continue
                relative = _canonical_relative_path(raw)
                if relative in index:
                    raise ValueError(f"Manifest contains duplicate path {relative!r}.")
                index[relative] = {
                    "pack": pack,
                    "experiment_class": run_type,
                    "sensor": side,
                }
    return index, rows, True


def _read_timestamp_buckets(
    path: Path,
    expected_columns: Sequence[str],
    encoding: str,
) -> tuple[dict[float, list[list[str]]], int, int, int, int]:
    """Read one CSV and group data records by exact numeric Timestamp.

    Records are retained in original file order inside each timestamp bucket.
    Blank physical records are skipped and counted, matching the existing
    strict reader. Row-width errors and malformed quoting raise and are
    reported as file-level errors by the caller.
    """
    with path.open("r", encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            raw_header = next(reader)
        except StopIteration as exc:
            raise ValueError("CSV is empty or has no header.") from exc
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV header: {exc}.") from exc
        header = [cell.strip() for cell in raw_header]
        if header:
            header[0] = header[0].removeprefix("\ufeff")
        expected = [str(column) for column in expected_columns]
        if header != expected:
            raise ValueError(
                f"Header mismatch: expected {len(expected)} columns, found {len(header)}."
            )
        index = {name: position for position, name in enumerate(header)}
        missing = [name for name in REQUIRED_COLUMNS if name not in index]
        if missing:
            raise ValueError(f"Required columns are absent: {missing}.")
        timestamp_index = index["Timestamp"]

        buckets: dict[float, list[list[str]]] = {}
        rows_total = 0
        valid_timestamp_rows = 0
        invalid_timestamp_rows = 0
        blank_rows = 0
        for line_number, record in enumerate(reader, start=2):
            if not record:
                blank_rows += 1
                continue
            if len(record) != len(header):
                raise ValueError(
                    f"Row width mismatch near physical line {line_number}: "
                    f"expected {len(header)} fields, found {len(record)}."
                )
            rows_total += 1
            timestamp = _parse_timestamp(record[timestamp_index])
            if timestamp is None:
                invalid_timestamp_rows += 1
                continue
            valid_timestamp_rows += 1
            buckets.setdefault(timestamp, []).append(record)
        if valid_timestamp_rows == 0:
            raise ValueError("CSV contains no rows with a valid Timestamp.")
    return buckets, rows_total, valid_timestamp_rows, invalid_timestamp_rows, blank_rows


def _analyze_file_groups(
    buckets: dict[float, list[list[str]]],
    index: dict[str, int],
    column_categories: dict[str, Any],
    channel_detail: dict[str, Counter],
) -> dict[str, Any]:
    """Analyze only Timestamp buckets containing two or more rows."""
    metrics = _empty_metrics()
    label_index = index["UserLabel"]

    r_names, r_indices = column_categories["r1_r17"]
    chip_names, chip_indices = column_categories["chip_temperature"]
    bme_names, bme_indices = column_categories["bme688"]
    control_names, control_indices = column_categories["control"]

    r_getter = _getter(r_indices)
    chip_getter = _getter(chip_indices)
    bme_getter = _getter(bme_indices)
    control_getter = _getter(control_indices)

    for rows in buckets.values():
        group_size = len(rows)
        if group_size < 2:
            continue

        metrics["duplicate_groups_total"] += 1
        metrics["rows_in_duplicate_groups"] += group_size
        metrics["duplicate_rows_removed_by_keep_first"] += group_size - 1
        metrics["group_size_distribution"][group_size] += 1

        labels_raw = [_raw_userlabel(row[label_index]) for row in rows]
        usable_labels = [_label_parts(row[label_index])[0] for row in rows]

        raw_label_set = set(labels_raw)
        usable_label_set = set(usable_labels)
        raw_nonblank = {label for label in raw_label_set if label}
        usable_nonblank = {label for label in usable_label_set if label is not None}

        label_conflict = len(raw_label_set) > 1
        first_raw_blank = labels_raw[0] == ""
        first_usable_blank = usable_labels[0] is None

        if not label_conflict:
            if first_raw_blank:
                metrics["identical_blank_userlabel_groups"] += 1
            else:
                metrics["identical_nonblank_userlabel_groups"] += 1
            metrics["identical_userlabel_groups"] += 1
        else:
            metrics["conflicting_userlabel_groups"] += 1

        if "" in raw_label_set and raw_nonblank:
            metrics["groups_with_blank_and_nonblank_userlabel"] += 1
        if len(raw_nonblank) > 1:
            metrics["groups_with_multiple_distinct_nonblank_userlabels"] += 1
        if None in usable_label_set and usable_nonblank:
            metrics["groups_with_blank_and_nonblank_usable_label"] += 1
        if len(usable_nonblank) > 1:
            metrics["groups_with_multiple_distinct_nonblank_usable_labels"] += 1

        if first_raw_blank:
            metrics["groups_first_row_userlabel_blank"] += 1
        else:
            metrics["groups_first_row_userlabel_nonblank"] += 1
        if first_usable_blank:
            metrics["groups_first_row_usable_label_blank"] += 1

        if first_raw_blank and any(labels_raw[1:]):
            metrics["groups_keep_first_retains_blank_discards_nonblank"] += 1
        metrics["nonblank_userlabel_rows_discarded_by_keep_first"] += sum(
            1 for label in labels_raw[1:] if label
        )
        if first_usable_blank and any(label is not None for label in usable_labels[1:]):
            metrics["groups_keep_first_retains_blank_usable_label_discards_nonblank"] += 1
        metrics["nonblank_usable_label_rows_discarded_by_keep_first"] += sum(
            1 for label in usable_labels[1:] if label is not None
        )

        if label_conflict:
            # Parse the embedded cycle only when raw labels actually conflict.
            phase_keys = set()
            for row in rows:
                label_value, embedded_cycle = _label_parts(row[label_index])
                phase_keys.add((label_value, _normalize_cycle(embedded_cycle)))
            if len(phase_keys) > 1:
                metrics["parsed_phase_key_conflict_groups"] += 1

        metrics["first_row_label_distribution"][labels_raw[0] or "<blank>"] += 1

        r_diff_channels: set[str] = set()
        first_r_raw = r_getter(rows[0])
        for row in rows[1:]:
            if r_getter(row) == first_r_raw:
                continue
            for name, position in zip(r_names, r_indices):
                if name in r_diff_channels:
                    continue
                if _numeric_key(rows[0][position]) != _numeric_key(row[position]):
                    r_diff_channels.add(name)
            if len(r_diff_channels) == len(r_indices):
                break
        r_diff = bool(r_diff_channels)

        chip_diff_channels: set[str] = set()
        first_chip_raw = chip_getter(rows[0])
        for row in rows[1:]:
            if chip_getter(row) == first_chip_raw:
                continue
            for name, position in zip(chip_names, chip_indices):
                if name in chip_diff_channels:
                    continue
                if _numeric_key(rows[0][position]) != _numeric_key(row[position]):
                    chip_diff_channels.add(name)
            if len(chip_diff_channels) == len(chip_indices):
                break
        chip_diff = bool(chip_diff_channels)
        chip_t0_t1_diff = any(
            name in chip_diff_channels for name in CHIP_TEMPERATURE_PRIMARY_COLUMNS
        )
        chip_tr1_tr2_diff = any(
            name in chip_diff_channels for name in CHIP_TEMPERATURE_ALTERNATE_COLUMNS
        )

        bme_diff_channels: set[str] = set()
        first_bme_raw = bme_getter(rows[0])
        for row in rows[1:]:
            if bme_getter(row) == first_bme_raw:
                continue
            for name, position in zip(bme_names, bme_indices):
                if name in bme_diff_channels:
                    continue
                if _auxiliary_key(rows[0][position]) != _auxiliary_key(row[position]):
                    bme_diff_channels.add(name)
            if len(bme_diff_channels) == len(bme_indices):
                break
        bme_diff = bool(bme_diff_channels)

        control_diff_channels: set[str] = set()
        first_control_raw = control_getter(rows[0])
        for row in rows[1:]:
            if control_getter(row) == first_control_raw:
                continue
            for name, position in zip(control_names, control_indices):
                if name in control_diff_channels:
                    continue
                if _auxiliary_key(rows[0][position]) != _auxiliary_key(row[position]):
                    control_diff_channels.add(name)
            if len(control_diff_channels) == len(control_indices):
                break
        control_diff = bool(control_diff_channels)
        # The auxiliary definition is exactly BME688 columns plus control
        # columns, so the union does not need a third full comparison pass.
        aux_diff_channels = bme_diff_channels | control_diff_channels
        aux_diff = bool(aux_diff_channels)

        for name in r_diff_channels:
            channel_detail["r1_r17"][name] += 1
        for name in chip_diff_channels:
            channel_detail["chip_temperature"][name] += 1
        for name in bme_diff_channels:
            channel_detail["bme688"][name] += 1
        for name in control_diff_channels:
            channel_detail["control"][name] += 1
        for name in aux_diff_channels:
            channel_detail["auxiliary"][name] += 1

        metrics["groups_r1_r17_identical"] += int(not r_diff)
        metrics["groups_r1_r17_differ"] += int(r_diff)
        metrics["groups_chip_temperature_identical"] += int(not chip_diff)
        metrics["groups_chip_temperature_differ"] += int(chip_diff)
        metrics["groups_chip_t0_t1_differ"] += int(chip_t0_t1_diff)
        metrics["groups_chip_tr1_tr2_differ"] += int(chip_tr1_tr2_diff)
        metrics["groups_bme688_fields_differ"] += int(bme_diff)
        metrics["groups_control_fields_differ"] += int(control_diff)
        metrics["groups_auxiliary_fields_differ"] += int(aux_diff)
        metrics["groups_only_auxiliary_fields_differ"] += int(
            not r_diff and not chip_diff and not label_conflict and aux_diff
        )
        metrics["groups_only_userlabel_differs"] += int(
            not r_diff and not chip_diff and label_conflict and not aux_diff
        )
        metrics["groups_sensing_fields_identical"] += int(not r_diff and not chip_diff)
        metrics["groups_sensing_fields_identical_any_metadata_differ"] += int(
            not r_diff and not chip_diff and (label_conflict or aux_diff)
        )

        pattern = (
            f"r{int(r_diff)}_chip_temp{int(chip_diff)}_"
            f"label{int(label_conflict)}_aux{int(aux_diff)}"
        )
        metrics["pattern_counts"][pattern] += 1

    return metrics


def _counter_quantiles(
    counter: Counter,
    probabilities: Sequence[float] = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99),
) -> dict[str, float]:
    total = sum(counter.values())
    if total <= 0:
        return {}
    items = sorted(counter.items())
    result: dict[str, float] = {}
    for probability in probabilities:
        threshold = total * probability
        cumulative = 0
        for value, count in items:
            cumulative += count
            if cumulative >= threshold:
                result[f"p{int(probability * 100):02d}"] = float(value)
                break
    return result


def _serialize_interval_distribution(
    counter: Counter,
    *,
    files_with_intervals: int,
) -> dict[str, Any]:
    total = sum(counter.values())
    top = [
        {
            "interval_ms": float(value),
            "count": int(count),
            "pct": (round(100.0 * count / total, 6) if total else None),
        }
        for value, count in counter.most_common(20)
    ]
    return {
        "files_with_two_or_more_unique_timestamps": files_with_intervals,
        "intervals_total": total,
        "min_ms": (float(min(counter)) if counter else None),
        "max_ms": (float(max(counter)) if counter else None),
        "quantiles_ms": _counter_quantiles(counter),
        "top_intervals_ms": top,
    }


def _serialize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in INT_METRIC_KEYS:
        result[key] = int(metrics[key])
    result["group_size_distribution"] = {
        str(size): int(count)
        for size, count in sorted(metrics["group_size_distribution"].items())
    }
    result["first_row_label_distribution"] = {
        str(label): int(count)
        for label, count in sorted(metrics["first_row_label_distribution"].items())
    }
    result["pattern_counts"] = {
        str(pattern): int(count)
        for pattern, count in sorted(metrics["pattern_counts"].items())
    }
    return result


def _column_categories(columns: Sequence[str]) -> dict[str, Any]:
    index = {name: position for position, name in enumerate(columns)}
    r_indices = [index[name] for name in R_COLUMNS if name in index]
    chip_indices = [index[name] for name in CHIP_TEMPERATURE_COLUMNS if name in index]
    ignored = {"Timestamp", "UserLabel", *R_COLUMNS, *CHIP_TEMPERATURE_COLUMNS}
    aux_names = [name for name in columns if name not in ignored]
    bme_names = [name for name in aux_names if name.startswith("BME688_")]
    control_names = [name for name in aux_names if name not in set(bme_names)]
    return {
        "r1_r17": (list(R_COLUMNS), r_indices),
        "chip_temperature": (list(CHIP_TEMPERATURE_COLUMNS), chip_indices),
        "bme688": (bme_names, [index[name] for name in bme_names]),
        "control": (control_names, [index[name] for name in control_names]),
        "auxiliary": (aux_names, [index[name] for name in aux_names]),
    }


def audit_duplicate_timestamp_conflicts(
    data_root: Path,
    inventory_path: Path,
    *,
    manifest_path: Path | None,
    expected_accepted_files: int | None = 6021,
    expected_inventory_files: int | None = 6040,
    progress_every: int = 250,
) -> dict[str, Any]:
    """Reread every accepted CSV once and aggregate duplicate Timestamp groups.

    A duplicate group is the set of data rows sharing the exact numeric
    Timestamp value. The first row of a group is the first in original file
    order, which is the row retained by stable sort + keep-first.
    """
    started = time.time()
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    inventory_file = inventory_path.expanduser().resolve()
    if not inventory_file.is_file():
        raise FileNotFoundError(f"Inventory not found: {inventory_file}")
    inventory, accepted_items, rejected_items = _load_inventory(
        inventory_file,
        expected_accepted_files=expected_accepted_files,
        expected_inventory_files=expected_inventory_files,
    )
    encoding = str(inventory.get("encoding", "utf-8-sig"))
    manifest_index, manifest_rows, manifest_available = _load_manifest(manifest_path)

    columns = [str(column) for column in accepted_items[0]["columns"]]
    if len(columns) != 59:
        raise ValueError(f"Expected the accepted 59-column schema, got {len(columns)}.")
    if "Cycle" in columns:
        raise ValueError("This audit expects the documented schema without a Cycle column.")
    categories = _column_categories(columns)
    r_names, _ = categories["r1_r17"]
    chip_names, _ = categories["chip_temperature"]
    bme_names, _ = categories["bme688"]
    control_names, _ = categories["control"]
    aux_names, _ = categories["auxiliary"]

    overall = _empty_metrics()
    by_pack: dict[str, dict[str, Any]] = {}
    by_sensor: dict[str, dict[str, Any]] = {
        "A": _empty_metrics(),
        "B": _empty_metrics(),
        "UNMAPPED": _empty_metrics(),
    }
    by_experiment_class: dict[str, dict[str, Any]] = {
        "UNMAPPED": _empty_metrics()
    }
    if manifest_available:
        for item in manifest_index.values():
            experiment_class = item["experiment_class"] or "UNMAPPED"
            by_experiment_class.setdefault(experiment_class, _empty_metrics())

    channel_detail = {
        "r1_r17": Counter(),
        "chip_temperature": Counter(),
        "bme688": Counter(),
        "control": Counter(),
        "auxiliary": Counter(),
    }
    file_errors: list[dict[str, str]] = []
    size_mismatches: list[dict[str, Any]] = []
    manifest_pack_mismatches: list[dict[str, str]] = []
    attempted_paths: set[str] = set()
    blank_records_total = 0
    files_with_valid_timestamp = 0
    interval_counters: dict[str, Counter] = defaultdict(Counter)
    interval_files: Counter = Counter()

    def target_metrics(mapping: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
        return mapping.setdefault(key, _empty_metrics())

    for position, item in enumerate(accepted_items, start=1):
        relative = _canonical_relative_path(str(item["relative_path"]))
        if relative in attempted_paths:
            raise RuntimeError(f"Accepted path would be processed twice: {relative}.")
        attempted_paths.add(relative)

        manifest_info = manifest_index.get(relative)
        if manifest_info is not None:
            pack = manifest_info["pack"] or (
                PurePosixPath(relative).parts[0]
                if relative.startswith("Pack_")
                else "UNKNOWN_PACK"
            )
            sensor = manifest_info["sensor"]
            experiment_class = manifest_info["experiment_class"] or "UNMAPPED"
            directory_pack = (
                PurePosixPath(relative).parts[0]
                if PurePosixPath(relative).parts
                and PurePosixPath(relative).parts[0].startswith("Pack_")
                else None
            )
            if directory_pack is not None and manifest_info["pack"] and directory_pack != manifest_info["pack"]:
                manifest_pack_mismatches.append(
                    {"relative_path": relative, "manifest_pack": manifest_info["pack"]}
                )
        else:
            parts = PurePosixPath(relative).parts
            pack = parts[0] if parts and parts[0].startswith("Pack_") else "UNKNOWN_PACK"
            sensor = "UNMAPPED"
            experiment_class = "UNMAPPED"

        try:
            path = _safe_data_path(root, relative)
            if not path.is_file():
                raise FileNotFoundError("File is missing.")
            actual_size = path.stat().st_size
            inventory_size = item.get("file_size_bytes")
            if isinstance(inventory_size, int) and actual_size != inventory_size:
                size_mismatches.append(
                    {
                        "relative_path": relative,
                        "inventory_file_size_bytes": inventory_size,
                        "actual_file_size_bytes": actual_size,
                    }
                )
            buckets, rows_total, valid_rows, invalid_rows, blank_rows = (
                _read_timestamp_buckets(path, columns, encoding)
            )
        except Exception as exc:
            file_errors.append(
                {
                    "relative_path": relative,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            if progress_every and (position % progress_every == 0 or position == len(accepted_items)):
                print(
                    f"Scanned {position}/{len(accepted_items)} files "
                    f"(successful={files_with_valid_timestamp}, errors={len(file_errors)})",
                    flush=True,
                )
            continue

        blank_records_total += blank_rows
        files_with_valid_timestamp += 1
        file_metrics = _analyze_file_groups(
            buckets,
            {name: index for index, name in enumerate(columns)},
            categories,
            channel_detail,
        )
        file_metrics["files_processed"] = 1
        file_metrics["rows_total"] = rows_total
        file_metrics["rows_valid_timestamp"] = valid_rows
        file_metrics["rows_invalid_timestamp"] = invalid_rows
        file_metrics["unique_timestamps"] = len(buckets)

        targets = [
            overall,
            target_metrics(by_pack, pack),
            target_metrics(by_sensor, sensor),
            target_metrics(by_experiment_class, experiment_class),
        ]
        for target in targets:
            _add_metrics(target, file_metrics)

        if len(buckets) >= 2:
            interval_files[pack] += 1
            timestamps = sorted(buckets)
            for left, right in zip(timestamps, timestamps[1:]):
                interval_counters[pack][round(right - left, 6)] += 1

        del buckets

        if progress_every and (position % progress_every == 0 or position == len(accepted_items)):
            print(
                f"Scanned {position}/{len(accepted_items)} files "
                f"(successful={files_with_valid_timestamp}, errors={len(file_errors)})",
                flush=True,
            )

    all_intervals = Counter()
    for counter in interval_counters.values():
        all_intervals.update(counter)
    interval_section = {
        "definition": (
            "Positive differences between consecutive ascending unique numeric "
            "Timestamp values within one file, after exact-Timestamp grouping. "
            "This is an observed cadence diagnostic, not a decision about the "
            "preprocessing filter sampling frequency."
        ),
        "overall": _serialize_interval_distribution(
            all_intervals,
            files_with_intervals=sum(interval_files.values()),
        ),
        "by_pack": {
            pack: _serialize_interval_distribution(
                counter,
                files_with_intervals=interval_files.get(pack, 0),
            )
            for pack, counter in sorted(interval_counters.items())
        },
    }

    files_processed = overall["files_processed"]
    attempted_exactly_once = (
        len(attempted_paths) == len(accepted_items)
        and len(attempted_paths) == len(set(attempted_paths))
    )
    all_accepted_files_processed = files_processed == len(accepted_items) and not file_errors
    accounting_ok = (
        overall["rows_valid_timestamp"] - overall["unique_timestamps"]
        == overall["duplicate_rows_removed_by_keep_first"]
    )

    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "audit_type": "pt004d_duplicate_timestamp_userlabel_conflict_audit",
        "raw_measurement_values_included": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "duplicate_group": (
                "All nonblank logical data records sharing the same exact numeric "
                "Timestamp value within one file, retained in original file order."
            ),
            "keep_first_retained_row": (
                "First row of a duplicate group in original file order; stable "
                "timestamp sort + keep-first preserves this row."
            ),
            "raw_userlabel_blank": (
                "Whole UserLabel cell is empty or one of the documented missing tokens "
                + str(sorted(MISSING_TOKENS))
            ),
            "raw_userlabel_conflict": (
                "Duplicate group has more than one distinct stripped raw UserLabel."
            ),
            "usable_label": (
                "Label part before the first comma of UserLabel, stripped; empty part is "
                "blank. This mirrors the row normalizer's label extraction."
            ),
            "parsed_phase_key": (
                "(usable_label, normalized embedded cycle) parsed from UserLabel; the "
                "accepted schema has no separate Cycle column."
            ),
            "comparison_canonicalization": (
                "R and chip-temperature cells are compared numerically (missing tokens "
                "as blank, non-finite/non-numeric as invalid). Auxiliary/control fields "
                "are compared after numeric normalization and documented state-token "
                "mapping OPEN/CLOSE/ON/OFF -> 1/0."
            ),
            "r_columns": list(r_names),
            "chip_temperature_columns": list(chip_names),
            "chip_temperature_primary_columns": list(CHIP_TEMPERATURE_PRIMARY_COLUMNS),
            "bme688_columns": list(bme_names),
            "control_columns": list(control_names),
            "auxiliary_columns": list(aux_names),
            "only_auxiliary_columns_differ": (
                "No R1-R17 difference, no chip-temperature difference, no raw "
                "UserLabel conflict, at least one auxiliary/control column differs."
            ),
            "sensing_fields_identical_any_metadata_differ": (
                "No R1-R17 difference and no chip-temperature difference, while raw "
                "UserLabel conflicts or auxiliary fields differ."
            ),
            "grouping": "Grouped by exact numeric Timestamp after finite-float parsing.",
            "timestamp_validity": (
                "Finite numeric Unix milliseconds within the UTC datetime representable "
                "range. The PT-004D prior audit reported zero invalid Timestamp rows."
            ),
        },
        "inputs": {
            "inventory_file_name": inventory_file.name,
            "inventory_sha256": _sha256_file(inventory_file),
            "manifest_file_name": (
                manifest_path.name if manifest_path is not None and manifest_path.is_file() else None
            ),
            "manifest_sha256": (
                _sha256_file(manifest_path)
                if manifest_path is not None and manifest_path.is_file()
                else None
            ),
            "manifest_available": manifest_available,
            "data_root_directory_name": root.name,
            "inventory_encoding": encoding,
        },
        "coverage": {
            "inventory_files_total": len(accepted_items) + len(rejected_items),
            "inventory_files_accepted": len(accepted_items),
            "inventory_files_rejected": len(rejected_items),
            "accepted_files_attempted": len(attempted_paths),
            "accepted_files_scanned_successfully": files_processed,
            "file_errors": len(file_errors),
            "accepted_files_attempted_exactly_once": attempted_exactly_once,
            "all_accepted_files_processed": all_accepted_files_processed,
            "rows_total": overall["rows_total"],
            "rows_valid_timestamp": overall["rows_valid_timestamp"],
            "rows_invalid_timestamp": overall["rows_invalid_timestamp"],
            "blank_physical_records_skipped": blank_records_total,
            "unique_timestamps": overall["unique_timestamps"],
            "duplicate_groups_total": overall["duplicate_groups_total"],
            "rows_in_duplicate_groups": overall["rows_in_duplicate_groups"],
            "duplicate_rows_removed_by_keep_first": overall[
                "duplicate_rows_removed_by_keep_first"
            ],
            "duplicate_rows_accounting_ok": accounting_ok,
            "manifest_rows": manifest_rows,
            "manifest_path_entries": len(manifest_index),
            "accepted_files_matched_to_manifest": sum(
                1 for item in accepted_items
                if _canonical_relative_path(str(item["relative_path"])) in manifest_index
            ),
            "accepted_files_unmapped_to_manifest": sum(
                1 for item in accepted_items
                if _canonical_relative_path(str(item["relative_path"])) not in manifest_index
            ),
            "manifest_pack_mismatch_files": len(manifest_pack_mismatches),
            "inventory_file_size_mismatch_files": len(size_mismatches),
        },
        "overall": _serialize_metrics(overall),
        "by_pack": {
            pack: _serialize_metrics(metrics)
            for pack, metrics in sorted(by_pack.items())
        },
        "by_sensor": {
            sensor: _serialize_metrics(metrics)
            for sensor, metrics in sorted(by_sensor.items())
        },
        "by_experiment_class": {
            experiment_class: _serialize_metrics(metrics)
            for experiment_class, metrics in sorted(by_experiment_class.items())
        },
        "channel_difference_details": {
            name: {
                channel: int(count)
                for channel, count in sorted(counter.items())
            }
            for name, counter in channel_detail.items()
        },
        "timestamp_interval_distribution": interval_section,
        "file_errors": file_errors,
        "inventory_file_size_mismatches": size_mismatches,
        "manifest_pack_mismatch_files": manifest_pack_mismatches,
        "notes": [
            "Every accepted inventory file was read once; rejected inventory files were not opened.",
            "Only aggregate duplicate-Timestamp group metadata is reported; no raw measurement values are stored.",
            "Duplicate group membership and keep-first retained rows are evaluated in original file order.",
            "The interval distribution is descriptive only and does not decide the preprocessing filter sampling frequency.",
            "Experiment class and sensor are taken from the baseline measurement manifest; unmapped files stay UNMAPPED.",
        ],
    }
    report["elapsed_seconds"] = round(time.time() - started, 3)
    return report


def _percentage(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return round(100.0 * float(numerator) / float(denominator), 6)


def _format_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _format_int(value: int | None) -> str:
    return "n/a" if value is None else f"{value:,}".replace(",", " ")


def _markdown_metric_rows(metrics: dict[str, Any]) -> list[str]:
    rows = [
        ("duplicate groups", metrics["duplicate_groups_total"]),
        ("rows in duplicate groups", metrics["rows_in_duplicate_groups"]),
        (
            "rows removed by keep-first",
            metrics["duplicate_rows_removed_by_keep_first"],
        ),
        ("identical UserLabel groups", metrics["identical_userlabel_groups"]),
        ("conflicting UserLabel groups", metrics["conflicting_userlabel_groups"]),
        (
            "blank + nonblank UserLabel groups",
            metrics["groups_with_blank_and_nonblank_userlabel"],
        ),
        (
            "multiple distinct nonblank UserLabel groups",
            metrics["groups_with_multiple_distinct_nonblank_userlabels"],
        ),
        (
            "first row blank / nonblank UserLabel",
            f"{metrics['groups_first_row_userlabel_blank']} / "
            f"{metrics['groups_first_row_userlabel_nonblank']}",
        ),
        (
            "keep-first: retained blank, discarded nonblank",
            metrics["groups_keep_first_retains_blank_discards_nonblank"],
        ),
        (
            "nonblank UserLabel rows discarded by keep-first",
            metrics["nonblank_userlabel_rows_discarded_by_keep_first"],
        ),
        ("groups with R1-R17 differences", metrics["groups_r1_r17_differ"]),
        ("groups with chip-temperature differences", metrics["groups_chip_temperature_differ"]),
        ("groups with BME688 differences", metrics["groups_bme688_fields_differ"]),
        ("groups with control-field differences", metrics["groups_control_fields_differ"]),
        ("groups with any auxiliary differences", metrics["groups_auxiliary_fields_differ"]),
        (
            "groups with only auxiliary differences",
            metrics["groups_only_auxiliary_fields_differ"],
        ),
        (
            "groups where only UserLabel differs",
            metrics["groups_only_userlabel_differs"],
        ),
        (
            "groups with sensing fields identical, any metadata differs",
            metrics["groups_sensing_fields_identical_any_metadata_differ"],
        ),
        ("groups where R1-R17 identical", metrics["groups_r1_r17_identical"]),
        ("groups where chip temperatures identical", metrics["groups_chip_temperature_identical"]),
    ]
    return [f"| {label} | {_format_int(value) if isinstance(value, int) else value} |" for label, value in rows]


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# PT-004D — dataset-wide duplicate Timestamp / UserLabel conflict audit",
        "",
        f"Создан: {report['created_at_utc']}",
        "",
        "Отчёт содержит только агрегаты; raw measurement values не включены.",
        "",
        "## 1. Покрытие",
        "",
        "| Показатель | Значение |",
        "|---|---:|",
    ]
    coverage = report["coverage"]
    coverage_keys = (
        "inventory_files_total",
        "inventory_files_accepted",
        "inventory_files_rejected",
        "accepted_files_attempted",
        "accepted_files_scanned_successfully",
        "file_errors",
        "accepted_files_attempted_exactly_once",
        "all_accepted_files_processed",
        "rows_total",
        "rows_valid_timestamp",
        "rows_invalid_timestamp",
        "unique_timestamps",
        "duplicate_groups_total",
        "rows_in_duplicate_groups",
        "duplicate_rows_removed_by_keep_first",
        "duplicate_rows_accounting_ok",
        "manifest_rows",
        "manifest_path_entries",
        "accepted_files_matched_to_manifest",
        "accepted_files_unmapped_to_manifest",
        "manifest_pack_mismatch_files",
        "inventory_file_size_mismatch_files",
    )
    for key in coverage_keys:
        value = coverage.get(key)
        lines.append(f"| `{key}` | {value if not isinstance(value, int) else _format_int(value)} |")

    lines += [
        "",
        "## 2. Общий результат по duplicate groups",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
    ]
    lines.extend(_markdown_metric_rows(report["overall"]))
    lines += [
        "",
        "### Распределение размеров групп",
        "",
        "| Размер группы | Число групп |",
        "|---:|---:|",
    ]
    for size, count in report["overall"]["group_size_distribution"].items():
        lines.append(f"| {size} | {_format_int(count)} |")
    lines += [
        "",
        "### Распределение UserLabel в первой строке группы",
        "",
        "| UserLabel первой строки | Число групп |",
        "|---|---:|",
    ]
    for label, count in report["overall"]["first_row_label_distribution"].items():
        lines.append(f"| {label} | {_format_int(count)} |")

    lines += [
        "",
        "### Pattern counts (R, chip temperature, label, auxiliary)",
        "",
        "| Pattern | Число групп |",
        "|---|---:|",
    ]
    for pattern, count in report["overall"]["pattern_counts"].items():
        lines.append(f"| `{pattern}` | {_format_int(count)} |")

    lines += [
        "",
        "## 3. По Pack",
        "",
        "| Pack | Groups | Duplicate Rows Removed | Identical Label | Conflicting Label | Blank+Nonblank | Multiple Nonblank | Keep-first Blank→Discard Nonblank | R1–R17 Differ | Chip Temp Differ | Only Aux Differ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pack, metrics in report["by_pack"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    pack,
                    _format_int(metrics["duplicate_groups_total"]),
                    _format_int(metrics["duplicate_rows_removed_by_keep_first"]),
                    _format_int(metrics["identical_userlabel_groups"]),
                    _format_int(metrics["conflicting_userlabel_groups"]),
                    _format_int(metrics["groups_with_blank_and_nonblank_userlabel"]),
                    _format_int(metrics["groups_with_multiple_distinct_nonblank_userlabels"]),
                    _format_int(metrics["groups_keep_first_retains_blank_discards_nonblank"]),
                    _format_int(metrics["groups_r1_r17_differ"]),
                    _format_int(metrics["groups_chip_temperature_differ"]),
                    _format_int(metrics["groups_only_auxiliary_fields_differ"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## 4. По sensor",
        "",
        "| Sensor | Groups | Identical Label | Conflicting Label | Blank+Nonblank | Keep-first Blank→Discard Nonblank | R1–R17 Differ | Chip Temp Differ | Only Aux Differ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sensor, metrics in report["by_sensor"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    sensor,
                    _format_int(metrics["duplicate_groups_total"]),
                    _format_int(metrics["identical_userlabel_groups"]),
                    _format_int(metrics["conflicting_userlabel_groups"]),
                    _format_int(metrics["groups_with_blank_and_nonblank_userlabel"]),
                    _format_int(metrics["groups_keep_first_retains_blank_discards_nonblank"]),
                    _format_int(metrics["groups_r1_r17_differ"]),
                    _format_int(metrics["groups_chip_temperature_differ"]),
                    _format_int(metrics["groups_only_auxiliary_fields_differ"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## 5. По experiment class (manifest `run_type`)",
        "",
        "| Experiment class | Groups | Identical Label | Conflicting Label | Blank+Nonblank | Keep-first Blank→Discard Nonblank | R1–R17 Differ | Chip Temp Differ | Only Aux Differ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for experiment_class, metrics in report["by_experiment_class"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    experiment_class,
                    _format_int(metrics["duplicate_groups_total"]),
                    _format_int(metrics["identical_userlabel_groups"]),
                    _format_int(metrics["conflicting_userlabel_groups"]),
                    _format_int(metrics["groups_with_blank_and_nonblank_userlabel"]),
                    _format_int(metrics["groups_keep_first_retains_blank_discards_nonblank"]),
                    _format_int(metrics["groups_r1_r17_differ"]),
                    _format_int(metrics["groups_chip_temperature_differ"]),
                    _format_int(metrics["groups_only_auxiliary_fields_differ"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## 6. Детализация различий по колонкам",
        "",
        "| Категория | Колонки с ненулевым числом групп |",
        "|---|---|",
    ]
    for category, values in report["channel_difference_details"].items():
        nonzero = ", ".join(
            f"{name}={count}" for name, count in values.items() if count
        )
        lines.append(f"| {category} | {nonzero or 'none'} |")

    lines += [
        "",
        "## 7. Распределение положительных интервалов между уникальными Timestamp",
        "",
        report["timestamp_interval_distribution"]["definition"],
        "",
        "| Pack | Файлов с ≥2 unique Timestamp | Интервалов | min ms | p50 ms | p95 ms | p99 ms | max ms | Топ-интервалы |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    distribution_sections = [("OVERALL", report["timestamp_interval_distribution"]["overall"])]
    distribution_sections.extend(report["timestamp_interval_distribution"]["by_pack"].items())
    for pack, section in distribution_sections:
        quantiles = section["quantiles_ms"]
        top = "; ".join(
            f"{entry['interval_ms']} ms × {_format_int(entry['count'])} "
            f"({_format_pct(entry['pct'])})"
            for entry in section["top_intervals_ms"][:8]
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    pack,
                    _format_int(section["files_with_two_or_more_unique_timestamps"]),
                    _format_int(section["intervals_total"]),
                    str(section["min_ms"]),
                    str(quantiles.get("p50")),
                    str(quantiles.get("p95")),
                    str(quantiles.get("p99")),
                    str(section["max_ms"]),
                    top or "n/a",
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## 8. Ошибки файлов",
        "",
        f"- File-level errors: **{len(report['file_errors'])}**",
        f"- Inventory file-size mismatches: **{len(report['inventory_file_size_mismatches'])}**",
        f"- Manifest pack mismatches: **{len(report['manifest_pack_mismatch_files'])}**",
        "",
    ]
    if report["file_errors"]:
        for item in report["file_errors"][:50]:
            lines.append(
                f"- `{item['relative_path']}`: {item['error_type']}: {item['error']}"
            )
    if report["inventory_file_size_mismatches"]:
        for item in report["inventory_file_size_mismatches"][:50]:
            lines.append(
                f"- size mismatch `{item['relative_path']}`: "
                f"{item['inventory_file_size_bytes']} -> {item['actual_file_size_bytes']}"
            )
    if report["manifest_pack_mismatch_files"]:
        for item in report["manifest_pack_mismatch_files"][:50]:
            lines.append(
                f"- pack mismatch `{item['relative_path']}`: manifest {item['manifest_pack']}"
            )

    lines += [
        "",
        "## 9. Ограничения",
        "",
    ]
    lines.extend(f"- {note}" for note in report["notes"])
    lines += [
        "- Одинаковые R1–R17 и температуры чипа проверяются по числовой канонизации; "
        "для вспомогательных полей учитываются state tokens OPEN/CLOSE/ON/OFF.",
        "- Отчёт не решает вопросы compensation direction, interpolation domain, "
        "monotonicity, filter edge/short-series, channel validity или UserLabel repair.",
    ]
    return "\n".join(lines) + "\n"


def _write_report(path: Path, content: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Dataset-wide duplicate-Timestamp / UserLabel conflict audit for "
            "PT-004D accepted raw CSV files."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "reports" / "baseline" / "measurement_manifest.csv",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pt004d_duplicate_conflict_audit.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pt004d_duplicate_conflict_audit.md",
    )
    parser.add_argument("--expected-accepted", type=int, default=6021)
    parser.add_argument("--expected-total", type=int, default=6040)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        if args.expected_accepted < 0 or args.expected_total < 0:
            raise ValueError("Expected counts must be non-negative.")
        if args.progress_every < 0:
            raise ValueError("progress_every must be non-negative.")
        json_path = args.json_output.expanduser().resolve()
        markdown_path = args.markdown_output.expanduser().resolve()
        if json_path == markdown_path:
            raise ValueError("JSON and Markdown output paths must differ.")
        if not args.overwrite and (json_path.exists() or markdown_path.exists()):
            existing = [str(path) for path in (json_path, markdown_path) if path.exists()]
            raise FileExistsError("Refusing to overwrite existing report(s): " + ", ".join(existing))
        root = args.data_root.expanduser().resolve()
        for output in (json_path, markdown_path):
            try:
                output.relative_to(root)
            except ValueError:
                pass
            else:
                raise ValueError("Audit reports must be written outside --data-root.")
        report = audit_duplicate_timestamp_conflicts(
            args.data_root,
            args.inventory,
            manifest_path=args.manifest,
            expected_accepted_files=args.expected_accepted,
            expected_inventory_files=args.expected_total,
            progress_every=args.progress_every,
        )
        report["outputs"] = {
            "json_file_name": json_path.name,
            "markdown_file_name": markdown_path.name,
        }
        markdown = render_markdown(report)
        _write_report(json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n", overwrite=args.overwrite)
        _write_report(markdown_path, markdown, overwrite=args.overwrite)
        print(f"Files attempted: {report['coverage']['accepted_files_attempted']}")
        print(f"Files scanned successfully: {report['coverage']['accepted_files_scanned_successfully']}")
        print(f"File errors: {report['coverage']['file_errors']}")
        print(f"Duplicate groups: {report['overall']['duplicate_groups_total']}")
        print(f"Duplicate rows removed by keep-first: {report['overall']['duplicate_rows_removed_by_keep_first']}")
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {markdown_path}")
        complete = (
            report["coverage"]["all_accepted_files_processed"]
            and report["coverage"]["accepted_files_attempted_exactly_once"]
            and report["coverage"]["duplicate_rows_accounting_ok"]
        )
        return 0 if complete else 1
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
