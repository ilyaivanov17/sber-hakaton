#!/usr/bin/env python
"""Integrity-audit a completed PT-005 Source cache without rebuilding features."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.pt005_source_cache import (  # noqa: E402
    PACKS,
    PT005SourceCacheError,
    _load_and_validate_entry,
    _run_fingerprint,
    build_source_file_tasks,
    discover_data_root,
    read_jsonl_with_tail_repair,
    sha256_file,
)
from src.torch_native.preprocessing.paired_vcycle import load_paired_vcycle_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/competition_transfer_protocol.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pt005_paired_vcycle_pipeline.json")
    parser.add_argument("--reference-rows", type=Path, default=ROOT / "reports/pt005_source_pilot_20261225/full_source_feature_rows_v2.jsonl")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json")
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        data_root = args.data_root.expanduser().resolve() if args.data_root else discover_data_root()
        cache_dir = args.cache_dir.expanduser().resolve()
        manifest = args.manifest.expanduser().resolve()
        protocol = args.protocol.expanduser().resolve()
        config_path = args.config.expanduser().resolve()
        reference_path = args.reference_rows.expanduser().resolve()
        if not reference_path.is_file():
            raise PT005SourceCacheError(f"Existing full Source audit rows are missing: {reference_path}")

        reference_rows: list[dict] = []
        with reference_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("reference row must be an object")
                    reference_rows.append(value)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise PT005SourceCacheError(
                        f"Invalid reference Source audit row at line {line_number}."
                    ) from exc

        run_manifest_path = cache_dir / "run_manifest.json"
        records_path = cache_dir / "records.jsonl"
        final_summary_path = cache_dir / "final_summary.json"
        for required in (run_manifest_path, records_path, final_summary_path):
            if not required.is_file():
                raise PT005SourceCacheError(f"Completed cache artifact is missing: {required}")

        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
        records = read_jsonl_with_tail_repair(records_path)
        tasks = build_source_file_tasks(
            repo_root=ROOT,
            data_root=data_root,
            manifest_path=manifest,
            protocol_path=protocol,
        )

        pt005_config = load_paired_vcycle_config(config_path)
        fingerprint, components = _run_fingerprint(
            repo_root=ROOT,
            manifest_path=manifest,
            protocol_path=protocol,
            config_path=config_path,
            config_fingerprint=pt005_config.fingerprint,
            tasks=tasks,
        )
        expected_fingerprint = str(run_manifest.get("run_fingerprint", ""))
        if fingerprint != expected_fingerprint:
            raise PT005SourceCacheError(
                "Current input/code fingerprint differs from the cache run manifest; "
                "do not relabel or silently reuse this cache."
            )
        if run_manifest.get("source_file_tasks") != len(tasks):
            raise PT005SourceCacheError("Run-manifest task count differs from current M13 SourceTrainPlan.")
        expected_ids_by_pack = {
            pack: len({task["sample_id"] for task in tasks if task["pack"] == pack})
            for pack in PACKS
        }
        if run_manifest.get("source_ids_by_pack") != expected_ids_by_pack:
            raise PT005SourceCacheError("Per-Pack Source ID counts differ from the run manifest.")

        latest: dict[str, dict] = {}
        for record in records:
            key = str(record.get("task_key", ""))
            if not key:
                raise PT005SourceCacheError("Cache ledger contains a record without task_key.")
            latest[key] = record
        task_map = {task["task_key"]: task for task in tasks}
        missing_records = sorted(set(task_map) - set(latest))
        extra_records = sorted(set(latest) - set(task_map))

        reference_by_key: dict[tuple[str, str, str], dict] = {}
        reference_duplicates = 0
        for row in reference_rows:
            reference_key = (
                str(row.get("pack", "")),
                str(row.get("sample_id", "")),
                str(row.get("sensor", "")),
            )
            if reference_key in reference_by_key:
                reference_duplicates += 1
            reference_by_key[reference_key] = row
        task_by_reference_key = {
            (task["pack"], task["sample_id"], task["sensor"]): task
            for task in tasks
        }
        missing_reference_keys = sorted(set(task_by_reference_key) - set(reference_by_key))
        extra_reference_keys = sorted(set(reference_by_key) - set(task_by_reference_key))
        reference_mismatch_fields: Counter[str] = Counter()
        reference_mismatch_examples: list[dict[str, Any]] = []
        reference_fields = (
            "status",
            "feature_ready",
            "classification_eligible",
            "no_feature_support",
            "phase_sequence",
            "cycle_sequence",
            "diagnostic_detail",
        )
        for reference_key, task in task_by_reference_key.items():
            reference = reference_by_key.get(reference_key)
            cache_record = latest.get(task["task_key"])
            if reference is None or cache_record is None:
                continue
            mismatched = []
            for field in reference_fields:
                left = reference.get(field)
                right = cache_record.get(field)
                if field == "diagnostic_detail":
                    left = str(left or "")[:1000]
                    right = str(right or "")[:1000]
                if left != right:
                    mismatched.append(field)
                    reference_mismatch_fields[field] += 1
            if reference.get("feature_ready"):
                for field in ("feature_shape", "feature_mask_shape"):
                    if reference.get(field) != cache_record.get(field):
                        mismatched.append(field)
                        reference_mismatch_fields[field] += 1
            if mismatched and len(reference_mismatch_examples) < 20:
                reference_mismatch_examples.append({
                    "task_key": task["task_key"],
                    "mismatched_fields": mismatched,
                })
        reference_parity = (
            len(reference_rows) == len(tasks)
            and reference_duplicates == 0
            and not missing_reference_keys
            and not extra_reference_keys
            and not reference_mismatch_fields
        )

        status_by_pack: dict[str, Counter[str]] = {pack: Counter() for pack in PACKS}
        rejection_by_pack: dict[str, Counter[str]] = {pack: Counter() for pack in PACKS}
        ready_by_pack: Counter[str] = Counter()
        failures: list[dict[str, str]] = []
        raw_hashes_checked = 0
        entries_checked = 0
        ready_total = 0
        eligible_total = 0

        for key, task in task_map.items():
            record = latest.get(key)
            if record is None:
                continue
            status = str(record.get("status", "missing_status"))
            status_by_pack[task["pack"]][status] += 1
            if status != "feature_ready":
                detail = str(record.get("diagnostic_detail") or "").strip()
                reason = status if not detail else f"{status}: {detail}"
                rejection_by_pack[task["pack"]][reason] += 1
            if bool(record.get("feature_ready")) != (status == "feature_ready"):
                failures.append({"task_key": key, "reason": "feature_ready_flag_status_mismatch"})
            if status != "feature_ready" and bool(record.get("classification_eligible")):
                failures.append({"task_key": key, "reason": "rejected_record_marked_classification_eligible"})

            source_path = Path(task["source_path"])
            if not source_path.is_file():
                failures.append({"task_key": key, "reason": "source_file_missing"})
                continue
            raw_digest = sha256_file(source_path)
            raw_hashes_checked += 1
            if record.get("raw_sha256") != raw_digest:
                failures.append({"task_key": key, "reason": "raw_sha256_mismatch"})
                continue
            if record.get("run_fingerprint") != fingerprint:
                failures.append({"task_key": key, "reason": "record_run_fingerprint_mismatch"})
                continue
            if record.get("pack") != task["pack"] or record.get("sample_id") != task["sample_id"]:
                failures.append({"task_key": key, "reason": "record_source_identity_mismatch"})
                continue
            if record.get("sensor") != task["sensor"] or record.get("class_label") != task["class_label"]:
                failures.append({"task_key": key, "reason": "record_sensor_or_class_mismatch"})
                continue

            if status == "feature_ready":
                relative_entry = record.get("entry_path")
                if not relative_entry:
                    failures.append({"task_key": key, "reason": "feature_ready_without_entry_path"})
                    continue
                try:
                    entry_path = (cache_dir / Path(str(relative_entry))).resolve()
                    entry_path.relative_to(cache_dir)
                except (OSError, ValueError):
                    failures.append({"task_key": key, "reason": "entry_path_outside_cache"})
                    continue
                if not entry_path.is_file():
                    failures.append({"task_key": key, "reason": "entry_file_missing"})
                    continue
                if sha256_file(entry_path) != record.get("entry_file_sha256"):
                    failures.append({"task_key": key, "reason": "entry_file_sha256_mismatch"})
                    continue
                if not _load_and_validate_entry(
                    entry_path,
                    task=task,
                    raw_sha=raw_digest,
                    run_fingerprint=fingerprint,
                    expected_tensor_sha=str(record.get("tensor_sha256", "")),
                ):
                    failures.append({"task_key": key, "reason": "tensor_or_mask_contract_mismatch"})
                    continue
                if record.get("feature_shape") != [36, 100]:
                    failures.append({"task_key": key, "reason": "feature_shape_metadata_mismatch"})
                    continue
                if record.get("feature_mask_shape") != [2, 17, 100]:
                    failures.append({"task_key": key, "reason": "mask_shape_metadata_mismatch"})
                    continue
                if not bool(record.get("classification_eligible")):
                    failures.append({"task_key": key, "reason": "feature_ready_not_classification_eligible"})
                    continue
                entries_checked += 1
                ready_total += 1
                eligible_total += 1
                ready_by_pack[task["pack"]] += 1
            else:
                if bool(record.get("feature_ready")) or record.get("entry_path"):
                    failures.append({"task_key": key, "reason": "non_ready_record_has_feature_entry"})
                if status == "audit_exception":
                    failures.append({"task_key": key, "reason": "processing_audit_exception"})

        status_counts = Counter(
            status
            for pack_counts in status_by_pack.values()
            for status, count in pack_counts.items()
            for _ in range(count)
        )
        per_pack = {
            pack: {
                "files": sum(status_by_pack[pack].values()),
                "feature_ready": ready_by_pack[pack],
                "status_counts": dict(sorted(status_by_pack[pack].items())),
                "rejection_reasons": dict(sorted(rejection_by_pack[pack].items())),
            }
            for pack in PACKS
        }

        summary_consistent = (
            final_summary.get("run_fingerprint") == fingerprint
            and final_summary.get("planned_files") == len(tasks)
            and final_summary.get("completed_records") == len(tasks)
            and final_summary.get("feature_ready_files") == ready_total
            and final_summary.get("classification_eligible_files") == eligible_total
            and final_summary.get("status_counts") == dict(sorted(status_counts.items()))
        )
        if not summary_consistent:
            failures.append({"task_key": "SUMMARY", "reason": "final_summary_mismatch"})

        report = {
            "schema_version": 1,
            "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "run_fingerprint": fingerprint,
            "cache_dir": str(cache_dir),
            "planned_source_files": len(tasks),
            "ledger_rows": len(records),
            "unique_task_records": len(latest),
            "superseded_ledger_rows": len(records) - len(latest),
            "missing_records": len(missing_records),
            "extra_records": len(extra_records),
            "reference_rows_file": str(reference_path),
            "reference_rows_sha256": sha256_file(reference_path),
            "reference_rows": len(reference_rows),
            "reference_duplicate_keys": reference_duplicates,
            "missing_reference_keys": len(missing_reference_keys),
            "extra_reference_keys": len(extra_reference_keys),
            "reference_mismatch_fields": dict(sorted(reference_mismatch_fields.items())),
            "reference_mismatch_examples": reference_mismatch_examples,
            "reference_exact_parity": reference_parity,
            "raw_file_hashes_checked": raw_hashes_checked,
            "tensor_entries_checked": entries_checked,
            "feature_ready_files": ready_total,
            "classification_eligible_files": eligible_total,
            "status_counts": dict(sorted(status_counts.items())),
            "per_pack": per_pack,
            "summary_consistent": summary_consistent,
            "failure_count": len(failures) + len(missing_records) + len(extra_records) + len(missing_reference_keys) + len(extra_reference_keys) + reference_duplicates + sum(reference_mismatch_fields.values()),
            "failure_examples": failures[:25],
            "input_fingerprint_components": components,
            "target_access": "none",
            "training_performed": False,
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
        report["success"] = (
            report["failure_count"] == 0
            and len(missing_records) == 0
            and len(extra_records) == 0
            and reference_parity
            and raw_hashes_checked == len(tasks)
            and entries_checked == ready_total
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"audit_report: {args.report}", flush=True)
        return 0 if report["success"] else 1

    except (PT005SourceCacheError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
