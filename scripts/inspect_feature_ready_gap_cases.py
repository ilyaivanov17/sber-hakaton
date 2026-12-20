#!/usr/bin/env python3
"""Inspect exact same-phase Timestamp gaps behind P2.3 readiness losses.

This is a read-only diagnostic. It reads only files listed as newly ineligible
by the full-data gap-policy audit, emits relative paths and timestamp metadata,
and never writes raw resistance or temperature measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

# Direct execution sets sys.path[0] to the scripts/ directory, not the repo root.
# Add the project root so both `scripts.*` and `src.*` imports work from any CWD.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_feature_ready_gap_policies import (
    canonical_relative_path,
    load_inventory,
    load_manifest,
    safe_data_path,
)
from src.torch_native.preprocessing.normalization import (
    AnnotationStatus,
    TimestampGroup,
    normalize_timestamp_groups_csv,
)

INSPECTED_POLICIES = (
    "cadence_3x",
    "cadence_4x",
    "cadence_5x",
    "cadence_10x",
)


def _utc(value: datetime) -> str:
    normalized = value.astimezone(timezone.utc).isoformat(timespec="milliseconds")
    return normalized.replace("+00:00", "Z")


def extract_same_phase_gap_events(
    groups: Sequence[TimestampGroup],
    thresholds_ms: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Return adjacent LABELED same-phase/Cycle gaps strictly above a threshold."""
    if not thresholds_ms:
        raise ValueError("At least one named threshold is required.")
    normalized_thresholds: dict[str, float] = {}
    for name, value in thresholds_ms.items():
        key = str(name).strip()
        number = float(value)
        if not key or not math.isfinite(number) or number <= 0:
            raise ValueError("Threshold names and values must be valid and positive.")
        normalized_thresholds[key] = number

    events: list[dict[str, Any]] = []
    for previous, current in zip(groups, groups[1:]):
        left = previous.annotation
        right = current.annotation
        if (
            left.status is not AnnotationStatus.LABELED
            or right.status is not AnnotationStatus.LABELED
            or left.phase != right.phase
            or left.cycle != right.cycle
        ):
            continue

        gap_ms = current.numeric.timestamp_ms - previous.numeric.timestamp_ms
        if not math.isfinite(gap_ms) or gap_ms <= 0:
            raise ValueError("Normalized Timestamp groups must be strictly increasing.")

        exceeded = {
            name: gap_ms > threshold
            for name, threshold in normalized_thresholds.items()
        }
        if not any(exceeded.values()):
            continue

        events.append({
            "phase": left.phase,
            "cycle": left.cycle,
            "previous_timestamp_ms": previous.numeric.timestamp_ms,
            "current_timestamp_ms": current.numeric.timestamp_ms,
            "previous_timestamp_utc": _utc(previous.numeric.time_utc),
            "current_timestamp_utc": _utc(current.numeric.time_utc),
            "gap_ms": round(float(gap_ms), 6),
            "previous_source_line": previous.numeric.source_line_number,
            "current_source_line": current.numeric.source_line_number,
            "previous_group_size": previous.group_size,
            "current_group_size": current.group_size,
            "thresholds_exceeded": exceeded,
        })
    return events


def collect_affected_files(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    policies = audit.get("policies")
    if not isinstance(policies, dict):
        raise ValueError("Audit JSON has no policies object.")
    affected: dict[str, dict[str, Any]] = {}
    for policy_name in INSPECTED_POLICIES:
        policy = policies.get(policy_name)
        if not isinstance(policy, dict):
            raise ValueError(f"Audit JSON is missing policy {policy_name!r}.")
        files = policy.get("files", {}).get("newly_ineligible_files")
        if not isinstance(files, list):
            raise ValueError(f"Policy {policy_name!r} has no newly_ineligible_files list.")
        for item in files:
            relative = canonical_relative_path(str(item.get("relative_path", "")))
            entry = affected.setdefault(relative, {
                "pack": str(item.get("pack", "UNMAPPED")),
                "sensor": str(item.get("sensor", "UNMAPPED")),
                "experiment_class": str(item.get("experiment_class", "UNMAPPED")),
                "policies": {},
            })
            if (
                entry["pack"] != str(item.get("pack", "UNMAPPED"))
                or entry["sensor"] != str(item.get("sensor", "UNMAPPED"))
            ):
                raise ValueError(f"Inconsistent audit metadata for {relative!r}.")
            entry["policies"][policy_name] = {
                "threshold_ms": float(item["threshold_ms"]),
                "added_segments_by_phase": {
                    str(phase): int(count)
                    for phase, count in item.get("added_segments_by_phase", {}).items()
                },
            }
    if not affected:
        raise ValueError("No newly ineligible files found for the selected policies.")
    return affected


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PT-004 P2.3 exact gap-case inspection",
        "",
        f"- Created: {report['created_at_utc']}",
        f"- Affected files inspected: {report['coverage']['affected_files_inspected']}/"
        f"{report['coverage']['affected_files_expected']}",
        f"- Exact same-phase/Cycle gap events: {report['coverage']['gap_events']}",
        f"- Event-count consistency mismatches: {report['coverage']['consistency_mismatches']}",
        f"- File errors: {report['coverage']['file_errors']}",
        "",
        "This report contains relative file paths, phase/Cycle labels, timestamp boundaries, "
        "source line numbers and gap durations. It does not contain resistance or temperature values.",
        "",
        "## Exact gaps",
        "",
        "| Pack | Sensor | Class | Relative file | Phase | Cycle | Previous UTC | Current UTC | Gap (ms) | Policies exceeded |",
        "|---|---|---|---|---|---|---|---|---:|---|",
    ]
    for file_item in report["files"]:
        for event in file_item["gap_events"]:
            exceeded = ", ".join(
                f"{name} ({threshold:g} ms)"
                for name, threshold in event["thresholds_ms"].items()
                if event["thresholds_exceeded"][name]
            )
            lines.append(
                f"| {file_item['pack']} | {file_item['sensor']} | {file_item['experiment_class']} "
                f"| {file_item['relative_path']} | {event['phase']} | {event['cycle']} "
                f"| {event['previous_timestamp_utc']} | {event['current_timestamp_utc']} "
                f"| {event['gap_ms']:g} | {exceeded} |"
            )
    lines.extend(["", "## Causality consistency check", ""])
    lines.append(
        "For each file and each policy, the number of adjacent same-phase/Cycle gaps "
        "strictly exceeding the policy threshold is compared with the audit's "
        "`added_segments_by_phase`. A mismatch is a diagnostic requiring investigation."
    )
    lines.extend([
        "",
        "| Relative file | Policy | Recomputed added segments by phase | Audit added segments by phase | Match |",
        "|---|---|---|---|---|",
    ])
    for file_item in report["files"]:
        for policy, check in file_item["consistency"].items():
            lines.append(
                f"| {file_item['relative_path']} | {policy} | "
                f"{check['recomputed_added_segments_by_phase']} | "
                f"{check['audit_added_segments_by_phase']} | {check['matches']} |"
            )
    lines.extend([
        "",
        "## Guardrails",
        "",
        "- A gap is counted only between adjacent Timestamp groups whose annotations are both LABELED and have the same normalized phase and Cycle.",
        "- The split condition is strict: gap milliseconds must be greater than the threshold.",
        "- UNLABELED/AMBIGUOUS groups and phase/Cycle transitions already create independent boundaries and are not represented as time-gap events.",
        "- The report is read-only. It does not choose a production cutoff or change preprocessing behavior.",
        "",
    ])
    if report["file_errors"]:
        lines.extend(["## File errors", ""])
        for error in report["file_errors"]:
            lines.append(f"- {error['relative_path']}: {error['error']}")
    return "\n".join(lines)


def inspect_gap_cases(
    *,
    data_root: Path,
    inventory_path: Path,
    audit_json_path: Path,
    manifest_path: Path,
    expected_accepted: int = 6021,
    expected_total: int = 6040,
) -> dict[str, Any]:
    audit = json.loads(audit_json_path.read_text(encoding="utf-8"))
    affected = collect_affected_files(audit)
    inventory, accepted, _ = load_inventory(
        inventory_path,
        expected_accepted_files=expected_accepted,
        expected_inventory_files=expected_total,
    )
    accepted_paths = {
        canonical_relative_path(str(item["relative_path"]))
        for item in accepted
    }
    missing_paths = sorted(set(affected) - accepted_paths)
    if missing_paths:
        raise ValueError(
            "Affected paths absent from accepted inventory: " + ", ".join(missing_paths)
        )

    manifest_rows, manifest_index = load_manifest(manifest_path)
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    encoding = str(inventory.get("encoding", "utf-8-sig"))
    files: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    event_counts: Counter[str] = Counter()
    mismatches = 0

    for relative, metadata in sorted(affected.items()):
        try:
            path = safe_data_path(root, relative)
            grouped = normalize_timestamp_groups_csv(path, encoding=encoding)
            manifest_metadata = manifest_index.get(relative, {})
            pack = str(metadata["pack"])
            thresholds = {
                policy_name: float(audit["policies"][policy_name]["threshold_ms_by_pack"][pack])
                for policy_name in INSPECTED_POLICIES
            }
            events = extract_same_phase_gap_events(grouped.groups, thresholds)
            for event in events:
                for policy_name, exceeded in event["thresholds_exceeded"].items():
                    if exceeded:
                        event_counts[policy_name] += 1

            consistency: dict[str, Any] = {}
            for policy_name, threshold in thresholds.items():
                recomputed: Counter[str] = Counter(
                    event["phase"]
                    for event in events
                    if event["thresholds_exceeded"][policy_name]
                )
                audit_added = metadata["policies"].get(policy_name, {}).get(
                    "added_segments_by_phase", {}
                )
                recomputed_dict = dict(sorted(recomputed.items()))
                audit_dict = dict(sorted(audit_added.items()))
                matches = recomputed_dict == audit_dict
                mismatches += int(not matches)
                consistency[policy_name] = {
                    "recomputed_added_segments_by_phase": recomputed_dict,
                    "audit_added_segments_by_phase": audit_dict,
                    "matches": matches,
                }

            event_rows = []
            for event in events:
                event_rows.append({
                    **event,
                    "thresholds_ms": thresholds,
                })
            files.append({
                "relative_path": relative,
                "pack": pack,
                "sensor": str(metadata["sensor"]),
                "experiment_class": str(metadata["experiment_class"]),
                "sample_id": str(manifest_metadata.get("sample_id", "")),
                "group_count": grouped.group_count,
                "gap_events": event_rows,
                "consistency": consistency,
            })
        except Exception as exc:
            errors.append({
                "relative_path": relative,
                "error": f"{type(exc).__name__}: {exc}",
            })

    return {
        "audit": "PT-004 P2.3 exact gap-case inspection",
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "coverage": {
            "affected_files_expected": len(affected),
            "affected_files_inspected": len(files),
            "gap_events": sum(len(item["gap_events"]) for item in files),
            "gap_event_counts_by_policy": dict(sorted(event_counts.items())),
            "consistency_mismatches": mismatches,
            "file_errors": len(errors),
            "all_affected_files_inspected": len(files) == len(affected),
        },
        "method": {
            "policies": list(INSPECTED_POLICIES),
            "strict_comparison": "gap_ms > threshold_ms",
            "gap_definition": "adjacent Timestamp groups, both LABELED, same phase and same normalized Cycle",
            "raw_sensor_values_written": False,
            "feature_transformation_or_model_training": False,
        },
        "files": files,
        "file_errors": errors,
    }


def write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect exact Timestamp gaps behind P2.3 readiness losses."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "reports" / "baseline" / "measurement_manifest.csv",
    )
    parser.add_argument("--expected-accepted", type=int, default=6021)
    parser.add_argument("--expected-total", type=int, default=6040)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pt004d_gap_case_inspection.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pt004d_gap_case_inspection.md",
    )
    args = parser.parse_args()
    try:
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

        report = inspect_gap_cases(
            data_root=args.data_root,
            inventory_path=args.inventory,
            audit_json_path=args.audit_json,
            manifest_path=args.manifest,
            expected_accepted=args.expected_accepted,
            expected_total=args.expected_total,
        )
        report["outputs"] = {
            "json_file_name": json_path.name,
            "markdown_file_name": markdown_path.name,
        }
        write_report(
            json_path,
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        )
        write_report(markdown_path, render_markdown(report))
        coverage = report["coverage"]
        print(
            f"Affected files inspected: {coverage['affected_files_inspected']}/"
            f"{coverage['affected_files_expected']}"
        )
        print(f"Same-phase/Cycle gap events: {coverage['gap_events']}")
        print(f"Events by policy: {coverage['gap_event_counts_by_policy']}")
        print(f"Consistency mismatches: {coverage['consistency_mismatches']}")
        print(f"File errors: {coverage['file_errors']}")
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {markdown_path}")
        complete = (
            coverage["all_affected_files_inspected"]
            and coverage["file_errors"] == 0
            and coverage["consistency_mismatches"] == 0
        )
        return 0 if complete else 1
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
