#!/usr/bin/env python3
"""Read-only full-data audit of Timestamp gap policies and feature readiness.

The script compares the exact production PhaseSegmentationResult.feature_ready
contract against a no-time-cutoff reference and a small set of cadence-relative
gap policies. It reports both individual sensor files and paired manifest rows.
No raw sensor values are written to the report.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.torch_native.preprocessing.normalization import (  # noqa: E402
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.segmentation import (  # noqa: E402
    PhaseSegmentationResult,
    segment_timestamp_groups,
)

# The medians come from the phase-conditioned timestamp-gap audit.
# Pack_1..3: 100 ms; Pack_4: 50 ms; non-manifest files: 51 ms.
NOMINAL_INTERVAL_MS = {
    "Pack_1": 100.0,
    "Pack_2": 100.0,
    "Pack_3": 100.0,
    "Pack_4": 50.0,
    "UNMAPPED": 51.0,
}
POLICY_MULTIPLIERS = {
    "cadence_1_5x": 1.5,
    "cadence_2x": 2.0,
    "cadence_3x": 3.0,
    "cadence_4x": 4.0,
    "cadence_5x": 5.0,
    "cadence_10x": 10.0,
}
NO_TIME_CUTOFF_MS = 1.0e300
TIE_BREAK_POLICY = "earliest"
DIRECTION_THRESHOLD_C = 0.2


def canonical_relative_path(value: str) -> str:
    normalized = str(value).strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe or empty relative path: {value!r}.")
    return path.as_posix()


def safe_data_path(root: Path, relative_path: str) -> Path:
    relative = canonical_relative_path(relative_path)
    path = (root / Path(*PurePosixPath(relative).parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Inventory path escapes data root: {relative_path!r}.") from exc
    return path


def load_inventory(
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
        relative = canonical_relative_path(str(item.get("relative_path", "")))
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
        raise ValueError("Inventory files_found does not match files list.")
    if int(payload.get("files_accepted", len(accepted))) != len(accepted):
        raise ValueError("Inventory files_accepted does not match files list.")
    if int(payload.get("files_rejected", len(rejected))) != len(rejected):
        raise ValueError("Inventory files_rejected does not match files list.")
    if expected_accepted_files is not None and len(accepted) != expected_accepted_files:
        raise ValueError(
            f"Expected {expected_accepted_files} accepted files, got {len(accepted)}."
        )
    if expected_inventory_files is not None and len(files) != expected_inventory_files:
        raise ValueError(
            f"Expected {expected_inventory_files} inventory files, got {len(files)}."
        )
    return payload, accepted, rejected


def load_manifest(path: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Measurement manifest not found: {path}")
    rows: list[dict[str, str]] = []
    file_index: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Measurement manifest is empty.")
        required = {"sample_id", "pack", "run_type", "file_A", "file_B"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}.")
        for row_number, raw in enumerate(reader, start=2):
            pack = str(raw.get("pack", "")).strip() or "UNMAPPED"
            experiment_class = str(raw.get("run_type", "")).strip() or "UNMAPPED"
            sample_id = str(raw.get("sample_id", "")).strip()
            files: dict[str, str] = {}
            for sensor, field_name in (("A", "file_A"), ("B", "file_B")):
                value = str(raw.get(field_name, "")).strip()
                if value:
                    relative = canonical_relative_path(value)
                    files[sensor] = relative
                    if relative in file_index:
                        raise ValueError(
                            f"Manifest path is not unique: {relative!r} (row {row_number})."
                        )
                    file_index[relative] = {
                        "pack": pack,
                        "sensor": sensor,
                        "experiment_class": experiment_class,
                        "sample_id": sample_id,
                    }
            rows.append({
                "sample_id": sample_id,
                "pack": pack,
                "experiment_class": experiment_class,
                "file_A": files.get("A", ""),
                "file_B": files.get("B", ""),
            })
    return rows, file_index


def policy_threshold_ms(policy_name: str, pack: str) -> float:
    """Return the predeclared cadence-multiple threshold for one Pack."""
    if policy_name not in POLICY_MULTIPLIERS:
        raise KeyError(f"Unknown gap policy: {policy_name}.")
    cadence = NOMINAL_INTERVAL_MS.get(pack, NOMINAL_INTERVAL_MS["UNMAPPED"])
    return cadence * POLICY_MULTIPLIERS[policy_name]


def summarize_segmentation(result: PhaseSegmentationResult) -> dict[str, Any]:
    phase_counts: Counter[str] = Counter(segment.phase for segment in result.segments)
    incomplete_by_phase: Counter[str] = Counter(
        segment.phase for segment in result.segments if not segment.feature_ready
    )
    reasons: list[str] = []
    if not result.phase_order_valid:
        reasons.append("phase_order_invalid")
    if not result.cycle_consistent:
        reasons.append("cycle_inconsistent")
    if result.segment_count != 3:
        reasons.append("segment_count_not_3")
    if incomplete_by_phase:
        reasons.append("segment_sweep_incomplete")
    return {
        "feature_ready": bool(result.feature_ready),
        "reason_codes": reasons,
        "phase_order_valid": bool(result.phase_order_valid),
        "cycle_consistent": bool(result.cycle_consistent),
        "segment_count": int(result.segment_count),
        "phase_segment_counts": dict(sorted(phase_counts.items())),
        "sweep_incomplete_segments_by_phase": dict(sorted(incomplete_by_phase.items())),
    }


def compare_segmentation_results(
    baseline: PhaseSegmentationResult,
    candidate: PhaseSegmentationResult,
    *,
    threshold_ms: float,
) -> dict[str, Any]:
    """Compare a cutoff run to the same measurement segmented without a cutoff."""
    before = summarize_segmentation(baseline)
    after = summarize_segmentation(candidate)
    phases = set(before["phase_segment_counts"]) | set(after["phase_segment_counts"])
    added: dict[str, int] = {}
    for phase in sorted(phases):
        delta = (
            after["phase_segment_counts"].get(phase, 0)
            - before["phase_segment_counts"].get(phase, 0)
        )
        if delta < 0:
            raise ValueError(
                f"Gap cutoff unexpectedly reduced {phase!r} segment count by {-delta}."
            )
        if delta:
            added[phase] = delta
    newly_ineligible = before["feature_ready"] and not after["feature_ready"]
    return {
        "threshold_ms": float(threshold_ms),
        "feature_ready": after["feature_ready"],
        "reason_codes": after["reason_codes"],
        "phase_order_valid": after["phase_order_valid"],
        "cycle_consistent": after["cycle_consistent"],
        "segment_count": after["segment_count"],
        "phase_segment_counts": after["phase_segment_counts"],
        "sweep_incomplete_segments_by_phase": after[
            "sweep_incomplete_segments_by_phase"
        ],
        "added_segments_by_phase": added,
        "added_segment_count": int(sum(added.values())),
        "newly_ineligible": bool(newly_ineligible),
        "baseline_feature_ready": before["feature_ready"],
    }


def _new_metric() -> dict[str, Any]:
    return {
        "records_evaluated": 0,
        "baseline_feature_ready": 0,
        "candidate_feature_ready": 0,
        "baseline_not_ready": 0,
        "candidate_not_ready": 0,
        "newly_ineligible": 0,
        "retained_baseline_ready": 0,
        "added_segments": 0,
        "reason_counts": Counter(),
    }


def _add_metric(
    metric: dict[str, Any],
    *,
    baseline_ready: bool,
    candidate_ready: bool,
    candidate_reasons: list[str],
    added_segments: int = 0,
) -> None:
    metric["records_evaluated"] += 1
    metric["baseline_feature_ready"] += int(baseline_ready)
    metric["candidate_feature_ready"] += int(candidate_ready)
    metric["baseline_not_ready"] += int(not baseline_ready)
    metric["candidate_not_ready"] += int(not candidate_ready)
    lost = baseline_ready and not candidate_ready
    metric["newly_ineligible"] += int(lost)
    metric["retained_baseline_ready"] += int(baseline_ready and candidate_ready)
    metric["added_segments"] += int(added_segments)
    if not candidate_ready:
        metric["reason_counts"].update(candidate_reasons)


def _serialize_metric(metric: dict[str, Any]) -> dict[str, Any]:
    baseline_ready = int(metric["baseline_feature_ready"])
    retained = int(metric["retained_baseline_ready"])
    return {
        **{key: int(value) for key, value in metric.items() if key != "reason_counts"},
        "retention_pct_of_baseline_ready": (
            round(100.0 * retained / baseline_ready, 4) if baseline_ready else None
        ),
        "not_ready_reason_counts": dict(sorted(metric["reason_counts"].items())),
    }


def _serialize_metric_map(values: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {key: _serialize_metric(metric) for key, metric in sorted(values.items())}


def _new_policy_aggregate() -> dict[str, Any]:
    return {
        "overall": _new_metric(),
        "by_pack_sensor": defaultdict(_new_metric),
        "by_experiment_class": defaultdict(_new_metric),
        "newly_ineligible_files": [],
    }


def _new_pair_aggregate() -> dict[str, Any]:
    return {
        "overall": _new_metric(),
        "by_pack": defaultdict(_new_metric),
        "by_experiment_class": defaultdict(_new_metric),
        "newly_ineligible_pairs": [],
    }


def audit_feature_ready_gap_policies(
    data_root: Path,
    inventory_path: Path,
    *,
    manifest_path: Path,
    expected_accepted_files: int | None = 6021,
    expected_inventory_files: int | None = 6040,
    progress_every: int = 100,
) -> dict[str, Any]:
    started = time.time()
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    inventory_file = inventory_path.expanduser().resolve()
    if not inventory_file.is_file():
        raise FileNotFoundError(f"Inventory not found: {inventory_file}")

    inventory, accepted, rejected = load_inventory(
        inventory_file,
        expected_accepted_files=expected_accepted_files,
        expected_inventory_files=expected_inventory_files,
    )
    manifest_rows, manifest_index = load_manifest(manifest_path.expanduser().resolve())
    encoding = str(inventory.get("encoding", "utf-8-sig"))

    baseline_overall = _new_metric()
    baseline_by_pack_sensor: dict[str, dict[str, Any]] = defaultdict(_new_metric)
    baseline_by_experiment_class: dict[str, dict[str, Any]] = defaultdict(_new_metric)
    policy_aggregates = {name: _new_policy_aggregate() for name in POLICY_MULTIPLIERS}
    file_evaluations: dict[str, dict[str, Any]] = {}
    file_errors: list[dict[str, str]] = []
    normalization_rejected_rows = 0
    accepted_scanned = 0
    mapped_files = 0

    for item in accepted:
        relative = canonical_relative_path(str(item["relative_path"]))
        metadata = manifest_index.get(relative, {
            "pack": "UNMAPPED",
            "sensor": "UNMAPPED",
            "experiment_class": "UNMAPPED",
            "sample_id": "",
        })
        if metadata["sensor"] in {"A", "B"} and metadata["pack"] != "UNMAPPED":
            mapped_files += 1
        try:
            csv_path = safe_data_path(root, relative)
            if not csv_path.is_file():
                raise FileNotFoundError(f"CSV file not found: {csv_path}")
            grouped = normalize_timestamp_groups_csv(csv_path, encoding=encoding)
            normalization_rejected_rows += int(grouped.summary.rejected_rows)
            baseline_result = segment_timestamp_groups(
                grouped,
                tie_break_policy=TIE_BREAK_POLICY,
                max_timestamp_gap_ms=NO_TIME_CUTOFF_MS,
                threshold_c=DIRECTION_THRESHOLD_C,
            )
            baseline_summary = summarize_segmentation(baseline_result)
            pack_sensor = f"{metadata['pack']}|{metadata['sensor']}"

            # Complete all scenario runs before mutating aggregates, so one
            # failed candidate cannot leave partially counted file totals.
            policy_results: dict[str, dict[str, Any]] = {}
            for policy_name in POLICY_MULTIPLIERS:
                threshold = policy_threshold_ms(policy_name, metadata["pack"])
                candidate = segment_timestamp_groups(
                    grouped,
                    tie_break_policy=TIE_BREAK_POLICY,
                    max_timestamp_gap_ms=threshold,
                    threshold_c=DIRECTION_THRESHOLD_C,
                )
                policy_results[policy_name] = compare_segmentation_results(
                    baseline_result,
                    candidate,
                    threshold_ms=threshold,
                )

            _add_metric(
                baseline_overall,
                baseline_ready=baseline_summary["feature_ready"],
                candidate_ready=baseline_summary["feature_ready"],
                candidate_reasons=baseline_summary["reason_codes"],
            )
            for target in (
                baseline_by_pack_sensor[pack_sensor],
                baseline_by_experiment_class[metadata["experiment_class"]],
            ):
                _add_metric(
                    target,
                    baseline_ready=baseline_summary["feature_ready"],
                    candidate_ready=baseline_summary["feature_ready"],
                    candidate_reasons=baseline_summary["reason_codes"],
                )

            for policy_name, comparison in policy_results.items():
                aggregate = policy_aggregates[policy_name]
                threshold = comparison["threshold_ms"]
                added_count = comparison["added_segment_count"]
                for target in (
                    aggregate["overall"],
                    aggregate["by_pack_sensor"][pack_sensor],
                    aggregate["by_experiment_class"][metadata["experiment_class"]],
                ):
                    _add_metric(
                        target,
                        baseline_ready=baseline_summary["feature_ready"],
                        candidate_ready=comparison["feature_ready"],
                        candidate_reasons=comparison["reason_codes"],
                        added_segments=added_count,
                    )
                if comparison["newly_ineligible"]:
                    aggregate["newly_ineligible_files"].append({
                        "relative_path": relative,
                        "pack": metadata["pack"],
                        "sensor": metadata["sensor"],
                        "experiment_class": metadata["experiment_class"],
                        "threshold_ms": threshold,
                        "added_segments_by_phase": comparison["added_segments_by_phase"],
                        "segment_count_before": baseline_summary["segment_count"],
                        "segment_count_after": comparison["segment_count"],
                    })

            file_evaluations[relative] = {
                "metadata": metadata,
                "baseline": baseline_summary,
                "policies": policy_results,
                "annotation_status_counts": dict(Counter(
                    group.annotation.status.value for group in grouped.groups
                )),
            }
            accepted_scanned += 1
        except Exception as exc:
            file_errors.append({
                "relative_path": relative,
                "stage": "normalization_or_segmentation",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if progress_every and accepted_scanned and accepted_scanned % progress_every == 0:
            print(
                f"Evaluated {accepted_scanned}/{len(accepted)} accepted files...",
                flush=True,
            )

    # Evaluate paired records independently: a pair is ready only when both
    # sensor-specific files are feature_ready under the same policy.
    pair_aggregates = {name: _new_pair_aggregate() for name in POLICY_MULTIPLIERS}
    pair_rows_baseline_evaluable = 0
    pair_policy_evaluable = Counter()
    pair_rows_missing_file = 0
    for row in manifest_rows:
        path_a, path_b = row["file_A"], row["file_B"]
        file_a = file_evaluations.get(path_a) if path_a else None
        file_b = file_evaluations.get(path_b) if path_b else None
        if file_a is None or file_b is None:
            pair_rows_missing_file += 1
            continue
        pair_rows_baseline_evaluable += 1
        baseline_a = bool(file_a["baseline"]["feature_ready"])
        baseline_b = bool(file_b["baseline"]["feature_ready"])
        baseline_pair_ready = baseline_a and baseline_b
        pair_key_pack = row["pack"]
        class_key = row["experiment_class"]
        for policy_name, aggregate in pair_aggregates.items():
            outcome_a = file_a["policies"].get(policy_name)
            outcome_b = file_b["policies"].get(policy_name)
            if outcome_a is None or outcome_b is None:
                continue
            pair_policy_evaluable[policy_name] += 1
            candidate_a = bool(outcome_a["feature_ready"])
            candidate_b = bool(outcome_b["feature_ready"])
            candidate_pair_ready = candidate_a and candidate_b
            reasons: list[str] = []
            if not candidate_a:
                reasons.extend(f"sensor_A:{code}" for code in outcome_a["reason_codes"])
            if not candidate_b:
                reasons.extend(f"sensor_B:{code}" for code in outcome_b["reason_codes"])
            added_count = (
                int(outcome_a["added_segment_count"])
                + int(outcome_b["added_segment_count"])
            )
            for target in (
                aggregate["overall"],
                aggregate["by_pack"][pair_key_pack],
                aggregate["by_experiment_class"][class_key],
            ):
                _add_metric(
                    target,
                    baseline_ready=baseline_pair_ready,
                    candidate_ready=candidate_pair_ready,
                    candidate_reasons=reasons,
                    added_segments=added_count,
                )
            if baseline_pair_ready and not candidate_pair_ready:
                lost_sensors = []
                if not candidate_a:
                    lost_sensors.append("A")
                if not candidate_b:
                    lost_sensors.append("B")
                aggregate["newly_ineligible_pairs"].append({
                    "sample_id": row["sample_id"],
                    "pack": pair_key_pack,
                    "experiment_class": class_key,
                    "file_A": path_a,
                    "file_B": path_b,
                    "lost_sensors": lost_sensors,
                    "threshold_ms": policy_threshold_ms(policy_name, pair_key_pack),
                    "added_segments_A_by_phase": outcome_a["added_segments_by_phase"],
                    "added_segments_B_by_phase": outcome_b["added_segments_by_phase"],
                })

    def baseline_metric_dict() -> dict[str, Any]:
        return {
            "overall": _serialize_metric(baseline_overall),
            "by_pack_sensor": _serialize_metric_map(baseline_by_pack_sensor),
            "by_experiment_class": _serialize_metric_map(baseline_by_experiment_class),
        }

    serialized_policies: dict[str, Any] = {}
    for name, aggregate in policy_aggregates.items():
        serialized_policies[name] = {
            "multiplier": POLICY_MULTIPLIERS[name],
            "threshold_ms_by_pack": {
                pack: policy_threshold_ms(name, pack)
                for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4", "UNMAPPED")
            },
            "files": {
                "overall": _serialize_metric(aggregate["overall"]),
                "by_pack_sensor": _serialize_metric_map(aggregate["by_pack_sensor"]),
                "by_experiment_class": _serialize_metric_map(
                    aggregate["by_experiment_class"]
                ),
                "newly_ineligible_files": aggregate["newly_ineligible_files"],
            },
            "paired_records": {
                "overall": _serialize_metric(pair_aggregates[name]["overall"]),
                "by_pack": _serialize_metric_map(pair_aggregates[name]["by_pack"]),
                "by_experiment_class": _serialize_metric_map(
                    pair_aggregates[name]["by_experiment_class"]
                ),
                "newly_ineligible_pairs": pair_aggregates[name][
                    "newly_ineligible_pairs"
                ],
            },
        }

    return {
        "audit": "PT-004 feature_ready gap-policy impact audit",
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "baseline": (
                "segment_timestamp_groups with a finite 1e300 ms sentinel, which acts "
                "as no practical time cutoff; UNLABELED, AMBIGUOUS, phase and Cycle "
                "boundaries remain active."
            ),
            "candidate_segmentation": "segment_timestamp_groups from the project implementation",
            "feature_ready_definition": (
                "PhaseSegmentationResult.feature_ready without a reimplementation: "
                "valid purge->analyte->air order, exactly three segments sharing one Cycle, "
                "and both cooling/heating sweeps ready in every segment."
            ),
            "time_cutoff_comparison": "A segment is split only when adjacent LABELED same-phase/Cycle Timestamp delta is strictly greater than max_timestamp_gap_ms.",
            "sweep_direction_threshold_c": DIRECTION_THRESHOLD_C,
            "sweep_tie_break_policy": TIE_BREAK_POLICY,
            "policy_multipliers": POLICY_MULTIPLIERS,
            "nominal_interval_ms_by_pack": NOMINAL_INTERVAL_MS,
            "unmapped_nominal_interval_note": (
                "UNMAPPED files use the observed 51 ms median cadence from the prior gap audit; "
                "this is a diagnostic grouping, not a manifest assignment."
            ),
            "raw_sensor_values_written_to_report": False,
            "feature_transformation_or_model_training": False,
        },
        "coverage": {
            "inventory_files": len(inventory.get("files", [])),
            "accepted_files_expected": len(accepted),
            "accepted_files_evaluated": accepted_scanned,
            "accepted_files_mapped_to_pack_sensor": mapped_files,
            "accepted_files_unmapped": len(accepted) - mapped_files,
            "rejected_inventory_files": len(rejected),
            "manifest_pair_rows": len(manifest_rows),
            "pair_rows_baseline_evaluable": pair_rows_baseline_evaluable,
            "pair_rows_missing_or_unscanned_files": pair_rows_missing_file,
            "pair_rows_evaluable_by_policy": dict(pair_policy_evaluable),
            "normalization_rejected_rows": normalization_rejected_rows,
            "file_errors": len(file_errors),
            "all_accepted_files_evaluated": accepted_scanned == len(accepted),
        },
        "baseline_no_time_cutoff": baseline_metric_dict(),
        "policies": serialized_policies,
        "file_errors": file_errors,
        "runtime_seconds": round(time.time() - started, 3),
        "outputs": {},
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PT-004 feature_ready gap-policy impact audit",
        "",
        f"- Created: {report['created_at_utc']}",
        f"- Accepted files evaluated: {report['coverage']['accepted_files_evaluated']}/"
        f"{report['coverage']['accepted_files_expected']}",
        f"- Paired manifest rows: {report['coverage']['pair_rows_baseline_evaluable']}/"
        f"{report['coverage']['manifest_pair_rows']}",
        f"- File errors: {report['coverage']['file_errors']}",
        f"- Normalization rejected rows: {report['coverage']['normalization_rejected_rows']}",
        f"- Runtime: {report['runtime_seconds']} s",
        "",
        "## Baseline without time cutoff",
        "",
    ]
    baseline = report["baseline_no_time_cutoff"]["overall"]
    pair_baseline = None
    if report["policies"]:
        first = next(iter(report["policies"].values()))
        pair_baseline = first["paired_records"]["overall"]["baseline_feature_ready"]
    lines.extend([
        f"- Sensor files feature_ready: {baseline['baseline_feature_ready']} / {baseline['records_evaluated']}",
        f"- Sensor files not ready before time cutoff: {baseline['baseline_not_ready']}",
        f"- Paired records feature_ready before time cutoff: {pair_baseline}",
        "",
        "## Overall policy impact",
        "",
        "| Policy | File threshold Pack_1–3 / Pack_4 / unmapped (ms) | Files ready | Files newly lost | File retention | Paired records ready | Pairs newly lost | Pair retention |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, policy in report["policies"].items():
        f = policy["files"]["overall"]
        p = policy["paired_records"]["overall"]
        thresholds = policy["threshold_ms_by_pack"]
        lines.append(
            f"| {name} | {thresholds['Pack_1']} / {thresholds['Pack_4']} / {thresholds['UNMAPPED']} | "
            f"{f['candidate_feature_ready']} | {f['newly_ineligible']} | "
            f"{f['retention_pct_of_baseline_ready']}% | {p['candidate_feature_ready']} | "
            f"{p['newly_ineligible']} | {p['retention_pct_of_baseline_ready']}% |"
        )
    lines.extend([
        "",
        "## Newly ineligible paired records by Pack",
        "",
        "| Policy | Pack | Baseline-ready pairs | Newly lost pairs | Retention |",
        "|---|---|---:|---:|---:|",
    ])
    for name, policy in report["policies"].items():
        for pack, values in policy["paired_records"]["by_pack"].items():
            lines.append(
                f"| {name} | {pack} | {values['baseline_feature_ready']} | "
                f"{values['newly_ineligible']} | {values['retention_pct_of_baseline_ready']}% |"
            )
    lines.extend([
        "",
        "## Newly ineligible sensor files (first 100 per policy)",
        "",
        "| Policy | Pack | Sensor | Class | Added segments by phase | Relative file |",
        "|---|---|---|---|---|---|",
    ])
    for name, policy in report["policies"].items():
        lost = policy["files"]["newly_ineligible_files"]
        for item in lost[:100]:
            lines.append(
                f"| {name} | {item['pack']} | {item['sensor']} | "
                f"{item['experiment_class']} | {item['added_segments_by_phase']} | "
                f"{item['relative_path']} |"
            )
        if len(lost) > 100:
            lines.append(f"| {name} | … | … | … | … | {len(lost) - 100} more in JSON |")
    lines.extend([
        "",
        "## Interpretation guardrails",
        "",
        "- A paired manifest record is ready only when both sensor A and sensor B files are feature_ready.",
        "- Newly lost means baseline-ready before the cutoff and not feature_ready under the candidate policy.",
        "- A file that was already not ready in the no-cutoff baseline is not counted as lost due to the policy.",
        "- Policy thresholds are diagnostic candidates scaled from the observed Pack-specific median cadence; none is adopted by production code.",
        "- The report contains paths and status counts, not raw sensor values; no feature cache or model is created.",
        "",
    ])
    if report["file_errors"]:
        lines.extend(["## File errors", ""])
        for error in report["file_errors"]:
            lines.append(
                f"- {error['relative_path']} ({error['stage']}) — {error['error']}"
            )
    return "\n".join(lines)


def write_report(path: Path, content: str, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit how cadence-relative Timestamp gap cutoffs affect feature_ready."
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
        default=Path(tempfile.gettempdir()) / "pt004d_feature_ready_gap_policy_audit.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pt004d_feature_ready_gap_policy_audit.md",
    )
    parser.add_argument("--expected-accepted", type=int, default=6021)
    parser.add_argument("--expected-total", type=int, default=6040)
    parser.add_argument("--progress-every", type=int, default=100)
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

        report = audit_feature_ready_gap_policies(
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
        write_report(
            json_path,
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            overwrite=args.overwrite,
        )
        write_report(
            markdown_path,
            render_markdown(report),
            overwrite=args.overwrite,
        )
        print(f"Accepted files evaluated: {report['coverage']['accepted_files_evaluated']}")
        print(f"Manifest pairs evaluated: {report['coverage']['pair_rows_baseline_evaluable']}")
        print(f"Normalization rejected rows: {report['coverage']['normalization_rejected_rows']}")
        print(f"File errors: {report['coverage']['file_errors']}")
        for name, policy in report["policies"].items():
            files = policy["files"]["overall"]
            pairs = policy["paired_records"]["overall"]
            print(
                f"{name}: newly ineligible files={files['newly_ineligible']}, "
                f"newly ineligible pairs={pairs['newly_ineligible']}"
            )
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {markdown_path}")
        complete = (
            report["coverage"]["all_accepted_files_evaluated"]
            and report["coverage"]["file_errors"] == 0
            and report["coverage"]["normalization_rejected_rows"] == 0
            and report["coverage"]["pair_rows_baseline_evaluable"] == report["coverage"]["manifest_pair_rows"]
            and all(
                count == report["coverage"]["manifest_pair_rows"]
                for count in report["coverage"]["pair_rows_evaluable_by_policy"].values()
            )
        )
        return 0 if complete else 1
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
