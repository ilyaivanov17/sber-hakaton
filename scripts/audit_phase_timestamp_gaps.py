#!/usr/bin/env python3
"""Read-only Timestamp interval audit inside contiguous phase/Cycle labels.

No production max_timestamp_gap_ms is selected. UNLABELED/AMBIGUOUS groups,
phase changes and Cycle changes always break a block before time thresholds
are considered.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import heapq
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.torch_native.preprocessing.normalization import (  # noqa: E402
    AnnotationStatus,
    OBSERVED_PHASE_ORDER,
    TimestampGroup,
    normalize_timestamp_groups_csv,
)

DIAGNOSTIC_THRESHOLDS_MS = (50, 75, 100, 150, 200, 300, 500, 1000, 2000, 5000)
TOP_GAPS_LIMIT = 50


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
        raise ValueError(f"Inventory path escapes data root: {relative_path!r}.") from exc
    return path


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
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Inventory entry is not an object.")
        status = str(item.get("status", ""))
        if status not in {"header_and_sample_valid", "rejected"}:
            raise ValueError(f"Unknown inventory status {status!r}.")
        relative = _canonical_relative_path(str(item.get("relative_path", "")))
        if relative in seen:
            raise ValueError(f"Duplicate inventory path {relative!r}.")
        seen.add(relative)
        if status == "header_and_sample_valid":
            if not isinstance(item.get("columns"), list) or not item["columns"]:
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
        raise ValueError(f"Expected {expected_accepted_files} accepted files, got {len(accepted)}.")
    if expected_inventory_files is not None and len(files) != expected_inventory_files:
        raise ValueError(f"Expected {expected_inventory_files} inventory files, got {len(files)}.")
    return payload, accepted, rejected


def _load_manifest(path: Path) -> tuple[dict[str, dict[str, str]], int]:
    if not path.is_file():
        raise FileNotFoundError(f"Measurement manifest not found: {path}")
    import csv

    index: dict[str, dict[str, str]] = {}
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Measurement manifest is empty.")
        required = {"pack", "run_type", "file_A", "file_B"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}.")
        for row in reader:
            rows += 1
            pack = str(row.get("pack", "")).strip() or "UNMAPPED"
            experiment_class = str(row.get("run_type", "")).strip() or "UNMAPPED"
            for sensor, field_name in (("A", "file_A"), ("B", "file_B")):
                raw = str(row.get(field_name, "")).strip()
                if not raw:
                    continue
                relative = _canonical_relative_path(raw)
                if relative in index:
                    raise ValueError(f"Manifest path is not unique: {relative!r}.")
                index[relative] = {
                    "pack": pack,
                    "experiment_class": experiment_class,
                    "sensor": sensor,
                }
    return index, rows


@dataclass
class SequenceSummary:
    group_count: int = 0
    annotation_counts: Counter[str] = field(default_factory=Counter)
    labeled_groups_by_phase: Counter[str] = field(default_factory=Counter)
    intervals_by_phase: dict[str, Counter[float]] = field(default_factory=lambda: defaultdict(Counter))
    segments_by_phase: Counter[str] = field(default_factory=Counter)
    segment_lengths_by_phase: dict[str, Counter[int]] = field(default_factory=lambda: defaultdict(Counter))
    boundary_counts: Counter[str] = field(default_factory=Counter)

    @property
    def interval_count(self) -> int:
        return sum(sum(counter.values()) for counter in self.intervals_by_phase.values())


def summarize_group_sequence(groups: Iterable[TimestampGroup]) -> SequenceSummary:
    """Summarize adjacent timestamps in contiguous LABELED same-phase/Cycle blocks."""
    result = SequenceSummary()
    current_key: tuple[str, str] | None = None
    current_phase: str | None = None
    previous_timestamp: float | None = None
    current_length = 0

    def flush() -> None:
        nonlocal current_key, current_phase, previous_timestamp, current_length
        if current_key is not None:
            assert current_phase is not None
            result.segments_by_phase[current_phase] += 1
            result.segment_lengths_by_phase[current_phase][current_length] += 1
        current_key = None
        current_phase = None
        previous_timestamp = None
        current_length = 0

    for group in groups:
        result.group_count += 1
        annotation = group.annotation
        status = annotation.status
        result.annotation_counts[status.value] += 1
        if status is not AnnotationStatus.LABELED:
            if current_key is not None:
                result.boundary_counts[f"{status.value.lower()}_interruptions"] += 1
            flush()
            continue

        phase, cycle = annotation.phase, annotation.cycle
        if phase is None or cycle is None:
            raise ValueError("LABELED annotation has no normalized phase/Cycle.")
        if phase not in OBSERVED_PHASE_ORDER:
            raise ValueError(f"Unknown nonempty phase label in LABELED annotation: {phase!r}.")
        key = (phase, str(cycle))
        result.labeled_groups_by_phase[phase] += 1

        if current_key == key:
            assert previous_timestamp is not None
            timestamp = float(group.numeric.timestamp_ms)
            gap = timestamp - previous_timestamp
            if not math.isfinite(gap) or gap <= 0:
                raise ValueError("Timestamp groups are not strictly increasing.")
            result.intervals_by_phase[phase][round(gap, 6)] += 1
            current_length += 1
            previous_timestamp = timestamp
            continue

        if current_key is not None:
            if current_key[0] != phase:
                result.boundary_counts["phase_changes"] += 1
            elif current_key[1] != str(cycle):
                result.boundary_counts["cycle_changes"] += 1
            flush()

        current_key = key
        current_phase = phase
        current_length = 1
        previous_timestamp = float(group.numeric.timestamp_ms)

    flush()
    return result


@dataclass
class Aggregate:
    files_scanned: int = 0
    files_with_intervals: int = 0
    timestamp_groups: int = 0
    annotation_counts: Counter[str] = field(default_factory=Counter)
    labeled_groups_by_phase: Counter[str] = field(default_factory=Counter)
    intervals_by_phase: dict[str, Counter[float]] = field(default_factory=lambda: defaultdict(Counter))
    segments_by_phase: Counter[str] = field(default_factory=Counter)
    segment_lengths_by_phase: dict[str, Counter[int]] = field(default_factory=lambda: defaultdict(Counter))
    boundary_counts: Counter[str] = field(default_factory=Counter)

    def add(self, summary: SequenceSummary) -> None:
        self.files_scanned += 1
        self.files_with_intervals += int(summary.interval_count > 0)
        self.timestamp_groups += summary.group_count
        self.annotation_counts.update(summary.annotation_counts)
        self.labeled_groups_by_phase.update(summary.labeled_groups_by_phase)
        self.segments_by_phase.update(summary.segments_by_phase)
        self.boundary_counts.update(summary.boundary_counts)
        for phase, values in summary.intervals_by_phase.items():
            self.intervals_by_phase[phase].update(values)
        for phase, values in summary.segment_lengths_by_phase.items():
            self.segment_lengths_by_phase[phase].update(values)


def _weighted_quantile(counter: Counter, probability: float) -> float | None:
    total = sum(counter.values())
    if not total:
        return None
    target = max(1, math.ceil(total * probability))
    cumulative = 0
    for value, count in sorted(counter.items()):
        cumulative += count
        if cumulative >= target:
            return float(value)
    return float(max(counter))


def _serialize_counter(counter: Counter) -> dict[str, Any]:
    return {
        "count": int(sum(counter.values())),
        "min_ms": float(min(counter)) if counter else None,
        "p50_ms": _weighted_quantile(counter, 0.50),
        "p90_ms": _weighted_quantile(counter, 0.90),
        "p95_ms": _weighted_quantile(counter, 0.95),
        "p99_ms": _weighted_quantile(counter, 0.99),
        "p99_9_ms": _weighted_quantile(counter, 0.999),
        "max_ms": float(max(counter)) if counter else None,
        "top_intervals_ms": [
            {"interval_ms": float(value), "count": int(count)}
            for value, count in counter.most_common(15)
        ],
    }


def _serialize_aggregate(aggregate: Aggregate) -> dict[str, Any]:
    intervals: dict[str, Any] = {}
    segments: dict[str, Any] = {}
    phases = set(aggregate.intervals_by_phase) | set(aggregate.segments_by_phase)
    for phase in sorted(phases):
        values = aggregate.intervals_by_phase.get(phase, Counter())
        base_segments = int(aggregate.segments_by_phase.get(phase, 0))
        impact = {}
        for threshold in DIAGNOSTIC_THRESHOLDS_MS:
            splits = sum(count for gap, count in values.items() if gap > threshold)
            impact[str(threshold)] = {
                "intervals_over_threshold": int(splits),
                "segments_after_threshold": base_segments + int(splits),
            }
        intervals[phase] = {
            **_serialize_counter(values),
            "candidate_threshold_impact": impact,
        }
        lengths = aggregate.segment_lengths_by_phase.get(phase, Counter())
        segments[phase] = {
            "segment_count_before_time_cutoff": base_segments,
            "segment_length_distribution_groups": {
                str(length): int(count) for length, count in sorted(lengths.items())
            },
            "segment_length_p50_groups": _weighted_quantile(lengths, 0.50),
            "segment_length_p95_groups": _weighted_quantile(lengths, 0.95),
            "segment_length_max_groups": int(max(lengths)) if lengths else None,
        }
    return {
        "files_scanned": aggregate.files_scanned,
        "files_with_within_phase_intervals": aggregate.files_with_intervals,
        "timestamp_groups": aggregate.timestamp_groups,
        "annotation_status_counts": dict(sorted(aggregate.annotation_counts.items())),
        "labeled_groups_by_phase": dict(sorted(aggregate.labeled_groups_by_phase.items())),
        "within_phase_intervals_by_phase": intervals,
        "contiguous_segments_by_phase": segments,
        "boundary_counts": dict(sorted(aggregate.boundary_counts.items())),
    }


def audit_phase_timestamp_gaps(
    data_root: Path,
    inventory_path: Path,
    *,
    manifest_path: Path,
    expected_accepted_files: int | None = 6021,
    expected_inventory_files: int | None = 6040,
    progress_every: int = 250,
) -> dict[str, Any]:
    started = time.time()
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    inventory_file = inventory_path.expanduser().resolve()
    if not inventory_file.is_file():
        raise FileNotFoundError(f"Inventory not found: {inventory_file}")
    inventory, accepted, rejected = _load_inventory(
        inventory_file,
        expected_accepted_files=expected_accepted_files,
        expected_inventory_files=expected_inventory_files,
    )
    manifest, manifest_rows = _load_manifest(manifest_path.expanduser().resolve())
    encoding = str(inventory.get("encoding", "utf-8-sig"))

    overall = Aggregate()
    by_pack: dict[str, Aggregate] = defaultdict(Aggregate)
    by_sensor: dict[str, Aggregate] = defaultdict(Aggregate)
    by_pack_sensor: dict[str, Aggregate] = defaultdict(Aggregate)
    by_experiment_class: dict[str, Aggregate] = defaultdict(Aggregate)
    file_errors: list[dict[str, str]] = []
    rejected_rows = 0
    mapped_files = 0
    scanned = 0
    largest: list[tuple[float, int, dict[str, Any]]] = []
    sequence_number = 0

    for item in accepted:
        relative = _canonical_relative_path(str(item["relative_path"]))
        metadata = manifest.get(relative, {
            "pack": "UNMAPPED", "sensor": "UNMAPPED", "experiment_class": "UNMAPPED"
        })
        if metadata["pack"] != "UNMAPPED" and metadata["sensor"] in {"A", "B"}:
            mapped_files += 1
        try:
            path = _safe_data_path(root, relative)
            if not path.is_file():
                raise FileNotFoundError(f"CSV file not found: {path}")
            grouped = normalize_timestamp_groups_csv(path, encoding=encoding)
            summary = summarize_group_sequence(grouped.groups)
            rejected_rows += grouped.summary.rejected_rows
            for aggregate in (
                overall,
                by_pack[metadata["pack"]],
                by_sensor[metadata["sensor"]],
                by_pack_sensor[f"{metadata['pack']}|{metadata['sensor']}"],
                by_experiment_class[metadata["experiment_class"]],
            ):
                aggregate.add(summary)

            for phase, counter in summary.intervals_by_phase.items():
                for gap, count in counter.items():
                    sequence_number += count
                    detail = {
                        "relative_path": relative,
                        "pack": metadata["pack"],
                        "sensor": metadata["sensor"],
                        "experiment_class": metadata["experiment_class"],
                        "phase": phase,
                        "gap_ms": float(gap),
                    }
                    entry = (float(gap), sequence_number, detail)
                    if len(largest) < TOP_GAPS_LIMIT:
                        heapq.heappush(largest, entry)
                    elif entry[0] > largest[0][0]:
                        heapq.heapreplace(largest, entry)
            scanned += 1
        except Exception as exc:
            file_errors.append({
                "relative_path": relative,
                "error": f"{type(exc).__name__}: {exc}",
            })
        if progress_every and scanned and scanned % progress_every == 0:
            print(f"Processed {scanned}/{len(accepted)} accepted files...", flush=True)

    def serialize_map(values: dict[str, Aggregate]) -> dict[str, Any]:
        return {key: _serialize_aggregate(value) for key, value in sorted(values.items())}

    return {
        "audit": "PT-004 phase-conditioned Timestamp gap audit",
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "normalizer": "normalize_timestamp_groups_csv",
            "interval_definition": (
                "Adjacent unique Timestamp groups, both LABELED, same canonical phase and Cycle, "
                "with no intervening UNLABELED/AMBIGUOUS group or phase/Cycle transition."
            ),
            "time_cutoff_applied_during_measurement": False,
            "diagnostic_candidate_thresholds_ms": list(DIAGNOSTIC_THRESHOLDS_MS),
            "candidate_thresholds_are_not_recommendations": True,
            "ambiguous_and_unlabeled_groups_break_blocks": True,
            "numeric_sensor_values_written_to_report": False,
        },
        "coverage": {
            "inventory_files": len(inventory.get("files", [])),
            "accepted_files_expected": len(accepted),
            "accepted_files_scanned": scanned,
            "accepted_files_mapped_to_pack_sensor": mapped_files,
            "accepted_files_unmapped": len(accepted) - mapped_files,
            "rejected_inventory_files": len(rejected),
            "manifest_rows": manifest_rows,
            "normalization_rejected_rows": rejected_rows,
            "file_errors": len(file_errors),
            "all_accepted_files_scanned": scanned == len(accepted),
        },
        "overall": _serialize_aggregate(overall),
        "by_pack": serialize_map(by_pack),
        "by_sensor": serialize_map(by_sensor),
        "by_pack_sensor": serialize_map(by_pack_sensor),
        "by_experiment_class": serialize_map(by_experiment_class),
        "largest_within_phase_gaps": [
            entry[2] for entry in sorted(largest, key=lambda value: value[0], reverse=True)
        ],
        "file_errors": file_errors,
        "runtime_seconds": round(time.time() - started, 3),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PT-004 phase-conditioned Timestamp gap audit",
        "",
        f"- Created: {report['created_at_utc']}",
        f"- Accepted files scanned: {report['coverage']['accepted_files_scanned']}/"
        f"{report['coverage']['accepted_files_expected']}",
        f"- Mapped to Pack/sensor: {report['coverage']['accepted_files_mapped_to_pack_sensor']}",
        f"- Normalization rejected rows: {report['coverage']['normalization_rejected_rows']}",
        f"- File errors: {report['coverage']['file_errors']}",
        f"- Runtime: {report['runtime_seconds']} s",
        "",
        "## Overall intervals inside contiguous LABELED phase/Cycle blocks",
        "",
        "| Phase | Intervals | Min ms | P50 ms | P90 ms | P95 ms | P99 ms | P99.9 ms | Max ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overall = report["overall"]
    for phase, values in overall["within_phase_intervals_by_phase"].items():
        lines.append(
            f"| {phase} | {values['count']} | {values['min_ms']} | {values['p50_ms']} | "
            f"{values['p90_ms']} | {values['p95_ms']} | {values['p99_ms']} | "
            f"{values['p99_9_ms']} | {values['max_ms']} |"
        )
    lines.extend(["", "## Effect of diagnostic candidate thresholds", ""])
    lines.append(
        "Intervals are counted when strictly greater than the candidate threshold. "
        "These values are diagnostic only and do not select a production threshold."
    )
    lines.extend([
        "",
        "| Phase | Threshold ms | Intervals over threshold | Segments after split |",
        "|---|---:|---:|---:|",
    ])
    for phase, values in overall["within_phase_intervals_by_phase"].items():
        for threshold, impact in values["candidate_threshold_impact"].items():
            lines.append(
                f"| {phase} | {threshold} | {impact['intervals_over_threshold']} | "
                f"{impact['segments_after_threshold']} |"
            )
    lines.extend([
        "",
        "## Pack × sensor results",
        "",
        "| Pack | Sensor | Phase | Intervals | P50 ms | P95 ms | P99 ms | Max ms |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for key, aggregate in report["by_pack_sensor"].items():
        pack, sensor = key.split("|", 1)
        for phase, values in aggregate["within_phase_intervals_by_phase"].items():
            lines.append(
                f"| {pack} | {sensor} | {phase} | {values['count']} | {values['p50_ms']} | "
                f"{values['p95_ms']} | {values['p99_ms']} | {values['max_ms']} |"
            )
    lines.extend([
        "",
        "## Largest observed within-phase gaps",
        "",
        "| Gap ms | Pack | Sensor | Phase | Experiment class | Relative file |",
        "|---:|---|---|---|---|---|",
    ])
    for item in report["largest_within_phase_gaps"]:
        lines.append(
            f"| {item['gap_ms']} | {item['pack']} | {item['sensor']} | {item['phase']} | "
            f"{item['experiment_class']} | {item['relative_path']} |"
        )
    lines.extend([
        "",
        "## Interpretation guardrails",
        "",
        "- No production max_timestamp_gap_ms is selected by this audit.",
        "- UNLABELED and AMBIGUOUS groups are hard boundaries; intervals are not computed across them.",
        "- Phase and Cycle changes are hard boundaries.",
        "- Candidate thresholds show how many same-phase intervals they would split.",
        "- Review Pack × sensor differences and the largest-gap examples before deciding a versioned policy.",
        "- This audit does not filter, interpolate, construct features, create a cache, or train a model.",
        "",
    ])
    if report["file_errors"]:
        lines.extend(["## File errors", ""])
        for error in report["file_errors"]:
            lines.append(f"- {error['relative_path']} — {error['error']}")
    return "\n".join(lines)


def _write_report(path: Path, content: str, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only phase/Cycle-conditioned Timestamp interval audit."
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
        default=Path(tempfile.gettempdir()) / "pt004d_phase_timestamp_gap_audit.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pt004d_phase_timestamp_gap_audit.md",
    )
    parser.add_argument("--expected-accepted", type=int, default=6021)
    parser.add_argument("--expected-total", type=int, default=6040)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        if args.expected_accepted < 0 or args.expected_total < 0 or args.progress_every < 0:
            raise ValueError("Expected file counts and progress interval must be non-negative.")
        json_path = args.json_output.expanduser().resolve()
        markdown_path = args.markdown_output.expanduser().resolve()
        if json_path == markdown_path:
            raise ValueError("JSON and Markdown output paths must differ.")
        root = args.data_root.expanduser().resolve()
        for output in (json_path, markdown_path):
            try:
                output.relative_to(root)
            except ValueError:
                pass
            else:
                raise ValueError("Reports must be written outside --data-root.")
        if not args.overwrite and (json_path.exists() or markdown_path.exists()):
            existing = [str(path) for path in (json_path, markdown_path) if path.exists()]
            raise FileExistsError("Refusing to overwrite existing report(s): " + ", ".join(existing))

        report = audit_phase_timestamp_gaps(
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
        _write_report(json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n", overwrite=args.overwrite)
        _write_report(markdown_path, render_markdown(report), overwrite=args.overwrite)
        print(f"Accepted files scanned: {report['coverage']['accepted_files_scanned']}")
        print(f"Pack/sensor mapped files: {report['coverage']['accepted_files_mapped_to_pack_sensor']}")
        print(f"Normalization rejected rows: {report['coverage']['normalization_rejected_rows']}")
        print(f"File errors: {report['coverage']['file_errors']}")
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {markdown_path}")
        complete = (
            report["coverage"]["all_accepted_files_scanned"]
            and report["coverage"]["file_errors"] == 0
            and report["coverage"]["normalization_rejected_rows"] == 0
        )
        return 0 if complete else 1
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
