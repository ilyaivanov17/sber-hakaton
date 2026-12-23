#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit the complete Pack_4 source_only TRAIN selection and its unpaired rows.

Mirrors scripts/run_7class_transfer_eval.py:
  * measurement rows are filtered by pack == Pack_4 and primary_cv_eligible=true;
  * protocol exclude_dates_from_primary_cv are removed;
  * source features are loaded from sensor_feature_manifest.csv (including
    unpaired IDs), while paired TEST IDs come from feature_manifest.csv.

The audit compares all 635-style source-plan IDs against both sensor manifests,
checks referenced cache files and preprocessing versions, and tags the 143
one-sided no_feature_support cases from the previous audit. It is read-only:
no raw CSVs are opened, no tensors are deserialized, no cache/model is changed.
Existing output files are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PACK = "Pack_4"
SENSORS = ("A", "B")
CLASS_NAMES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing required columns {sorted(missing)}")
        return [dict(row) for row in reader]


def count_map(counter: Counter[str]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items())}


def file_exists(root: Path, relative_or_absolute: str) -> bool:
    value = str(relative_or_absolute or "").strip()
    if not value:
        return False
    path = Path(value)
    return (path if path.is_absolute() else root / path).is_file()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counterpart-csv", required=True,
                        help="CSV output from audit_pack4_counterpart_coverage.py")
    parser.add_argument("--measurement-manifest", required=True)
    parser.add_argument("--feature-manifest", required=True,
                        help="Pack_4 eligible paired feature_manifest.csv")
    parser.add_argument("--sensor-manifest", required=True,
                        help="Pack_4 sensor_feature_manifest.csv")
    parser.add_argument("--config", required=True,
                        help="configs/competition_transfer_protocol.json")
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--csv-out", required=True)
    args = parser.parse_args()

    counterpart_path = Path(args.counterpart_csv)
    measurement_path = Path(args.measurement_manifest)
    feature_path = Path(args.feature_manifest)
    sensor_path = Path(args.sensor_manifest)
    config_path = Path(args.config)
    json_path = Path(args.json_out)
    csv_path = Path(args.csv_out)
    for output in (json_path, csv_path):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    counterpart_rows = read_csv(counterpart_path, {
        "sample_id", "class_label", "measurement_date", "no_support_sensor",
        "counterpart_sensor", "counterpart_status", "pair_outcome",
    })
    measurement_rows = read_csv(measurement_path, {
        "sample_id", "pack", "run_type", "class_label", "measurement_date",
        "primary_cv_eligible", "excluded_reason",
    })
    feature_rows = read_csv(feature_path, {
        "sample_id", "pack", "class_label", "measurement_date", "status",
    })
    sensor_rows = read_csv(sensor_path, {
        "sample_id", "pack", "measurement_date", "sensor", "status",
        "feature_file", "feature_mask_file", "preprocessing_version",
    })

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    excluded_dates = {
        str(value).strip()
        for value in config.get("exclude_dates_from_primary_cv", {}).get(PACK, [])
    }
    if any(not value for value in excluded_dates):
        raise ValueError("Protocol config contains an empty excluded date.")

    cache_root = sensor_path.parent
    metadata_path = cache_root / "cache_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Expected cache metadata beside sensor manifest: {metadata_path}")
    cache_metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    try:
        expected_version = str(cache_metadata["pack_preprocessing_versions"][PACK]).strip()
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Could not read preprocessing version for {PACK} from {metadata_path}") from exc
    if not expected_version:
        raise ValueError("Expected preprocessing version is empty.")

    measurement_by_id: dict[str, dict[str, str]] = {}
    source_plan: dict[str, dict[str, str]] = {}
    for row in measurement_rows:
        sid = row["sample_id"].strip()
        if sid in measurement_by_id:
            raise ValueError(f"Duplicate sample_id in measurement manifest: {sid}")
        measurement_by_id[sid] = row
        if row["pack"].strip() != PACK:
            continue
        primary_flag = row["primary_cv_eligible"].strip().lower()
        if primary_flag not in {"true", "false"}:
            raise ValueError(f"{sid}: primary_cv_eligible must be true/false, got {primary_flag!r}")
        if primary_flag == "true":
            if row["excluded_reason"].strip():
                raise ValueError(f"{sid}: primary_cv_eligible=true conflicts with excluded_reason")
            if row["measurement_date"].strip() not in excluded_dates:
                source_plan[sid] = row

    paired_by_id: dict[str, dict[str, str]] = {}
    for row in feature_rows:
        if row["pack"].strip() != PACK:
            continue
        sid = row["sample_id"].strip()
        if sid in paired_by_id:
            raise ValueError(f"Duplicate paired feature ID: {sid}")
        if row["status"].strip().lower() != "ok":
            raise ValueError(f"Non-ok row in eligible feature manifest: {sid}")
        paired_by_id[sid] = row

    sensor_by_key: dict[tuple[str, str], dict[str, str]] = {}
    sensor_row_counts: Counter[str] = Counter()
    for row in sensor_rows:
        if row["pack"].strip() != PACK:
            continue
        sid = row["sample_id"].strip()
        sensor = row["sensor"].strip().upper()
        if sensor not in SENSORS:
            raise ValueError(f"Unexpected sensor {sensor!r} for {sid}")
        key = (sid, sensor)
        if key in sensor_by_key:
            raise ValueError(f"Duplicate sensor manifest key: {key}")
        sensor_by_key[key] = row
        sensor_row_counts[sensor] += 1

    candidates: dict[str, dict[str, str]] = {}
    for row in counterpart_rows:
        if row["pair_outcome"].strip() != "one_sensor_no_support_counterpart_ok":
            continue
        sid = row["sample_id"].strip()
        if sid in candidates:
            raise ValueError(f"Duplicate one-sided no_support candidate: {sid}")
        no_support = row["no_support_sensor"].strip().upper()
        counterpart = row["counterpart_sensor"].strip().upper()
        if no_support not in SENSORS or counterpart not in SENSORS or no_support == counterpart:
            raise ValueError(f"Invalid sensor mapping for candidate {sid}")
        if row["counterpart_status"].strip().lower() != "ok":
            raise ValueError(f"Counterpart status is not ok for candidate {sid}")
        candidates[sid] = row
    if len(candidates) != 143:
        raise ValueError(f"Expected 143 one-sided candidates; found {len(candidates)}")

    # Each eligible source-plan measurement is considered once for A and once for B.
    detail_rows: list[dict[str, Any]] = []
    by_sensor: dict[str, Counter[str]] = {sensor: Counter() for sensor in SENSORS}
    by_sensor_class_loaded: dict[str, Counter[str]] = {sensor: Counter() for sensor in SENSORS}
    unpaired_loadable_by_opposite_status: dict[str, Counter[str]] = {sensor: Counter() for sensor in SENSORS}
    candidate_outcomes: Counter[str] = Counter()
    unpaired_examples: list[dict[str, Any]] = []

    for sid, measurement in sorted(source_plan.items()):
        run_type = measurement["run_type"].strip()
        if run_type not in CLASS_NAMES:
            raise ValueError(f"Non-canonical Pack_4 run_type {run_type!r} for {sid}")
        class_label = f"{PACK}::{run_type}"
        manifest_label = measurement["class_label"].strip()
        if manifest_label and manifest_label != class_label:
            raise ValueError(f"Class label mismatch for {sid}: {manifest_label!r} != {class_label!r}")
        measurement_date = measurement["measurement_date"].strip()
        is_paired = sid in paired_by_id
        candidate = candidates.get(sid)

        for source_sensor in SENSORS:
            opposite_sensor = "B" if source_sensor == "A" else "A"
            source_row = sensor_by_key.get((sid, source_sensor))
            opposite_row = sensor_by_key.get((sid, opposite_sensor))
            source_status = source_row["status"].strip().lower() if source_row else "missing"
            opposite_status = opposite_row["status"].strip().lower() if opposite_row else "missing"
            version_ok = bool(source_row) and source_row["preprocessing_version"].strip() == expected_version
            feature_ok = bool(source_row) and file_exists(cache_root, source_row.get("feature_file", ""))
            mask_ok = bool(source_row) and file_exists(cache_root, source_row.get("feature_mask_file", ""))
            loadable = source_status == "ok" and version_ok and feature_ok and mask_ok
            is_candidate_side = bool(candidate and candidate["counterpart_sensor"].strip().upper() == source_sensor)
            direction = f"{source_sensor}_to_{opposite_sensor}"

            if is_paired and loadable:
                outcome = "paired_source_record_expected_loaded"
            elif is_paired:
                outcome = "paired_source_record_not_loadable"
            elif loadable:
                outcome = "unpaired_source_record_expected_loaded"
            else:
                outcome = "unpaired_source_record_not_loaded"

            by_sensor[source_sensor][outcome] += 1
            if loadable:
                by_sensor_class_loaded[source_sensor][class_label] += 1
            if not is_paired and loadable:
                unpaired_loadable_by_opposite_status[source_sensor][opposite_status] += 1
                unpaired_examples.append({
                    "sample_id": sid,
                    "class_label": class_label,
                    "measurement_date": measurement_date,
                    "source_sensor": source_sensor,
                    "direction": direction,
                    "opposite_sensor_status": opposite_status,
                    "is_one_sided_no_support_candidate": is_candidate_side,
                })

            if is_candidate_side:
                if not is_paired and loadable and opposite_status == "no_feature_support":
                    candidate_outcome = "candidate_expected_in_source_only_train"
                elif sid not in source_plan:
                    candidate_outcome = "candidate_not_in_source_plan"
                elif not loadable:
                    candidate_outcome = f"candidate_source_side_not_loadable:{source_status}"
                else:
                    candidate_outcome = "candidate_unexpected_pair_or_opposite_status"
                candidate_outcomes[candidate_outcome] += 1

            detail_rows.append({
                "sample_id": sid,
                "class_label": class_label,
                "measurement_date": measurement_date,
                "source_sensor": source_sensor,
                "direction": direction,
                "is_paired_feature_id": is_paired,
                "is_one_sided_no_support_candidate": is_candidate_side,
                "opposite_sensor_status": opposite_status,
                "primary_cv_eligible": measurement["primary_cv_eligible"].strip().lower(),
                "source_sensor_manifest_status": source_status,
                "source_preprocessing_version_ok": version_ok,
                "source_feature_file_exists": feature_ok,
                "source_feature_mask_file_exists": mask_ok,
                "expected_loaded_by_source_only_loader": loadable,
                "outcome": outcome,
            })

    # Add any one-sided candidates excluded from source_plan so their reason is visible.
    for sid, candidate in sorted(candidates.items()):
        if sid in source_plan:
            continue
        measurement = measurement_by_id.get(sid)
        if measurement is None:
            raise ValueError(f"Candidate {sid} is absent from measurement manifest")
        source_sensor = candidate["counterpart_sensor"].strip().upper()
        no_support_sensor = candidate["no_support_sensor"].strip().upper()
        reason = measurement["excluded_reason"].strip() or "primary_cv_eligible_false_or_not_selected"
        candidate_outcomes[f"candidate_not_in_source_plan:{reason}"] += 1
        detail_rows.append({
            "sample_id": sid,
            "class_label": candidate["class_label"].strip(),
            "measurement_date": measurement["measurement_date"].strip(),
            "source_sensor": source_sensor,
            "direction": f"{source_sensor}_to_{no_support_sensor}",
            "is_paired_feature_id": sid in paired_by_id,
            "is_one_sided_no_support_candidate": True,
            "opposite_sensor_status": "no_feature_support",
            "primary_cv_eligible": measurement["primary_cv_eligible"].strip().lower(),
            "source_sensor_manifest_status": (
                sensor_by_key.get((sid, source_sensor), {}).get("status", "missing").strip().lower()
                if sensor_by_key.get((sid, source_sensor)) else "missing"
            ),
            "source_preprocessing_version_ok": False,
            "source_feature_file_exists": False,
            "source_feature_mask_file_exists": False,
            "expected_loaded_by_source_only_loader": False,
            "outcome": "candidate_not_in_source_plan",
        })

    # Candidate IDs should be absent from the paired TEST manifest under this audit.
    candidate_in_paired = sorted(set(candidates) & set(paired_by_id))
    if candidate_in_paired:
        raise ValueError(f"One-sided no_support candidates unexpectedly present in paired manifest: {candidate_in_paired[:10]}")

    direction_summary: dict[str, Any] = {}
    for sensor in SENSORS:
        direction = f"{sensor}_to_{'B' if sensor == 'A' else 'A'}"
        direction_summary[direction] = {
            "source_plan_ids": len(source_plan),
            "paired_source_rows_expected_loaded": by_sensor[sensor]["paired_source_record_expected_loaded"],
            "unpaired_source_rows_expected_loaded": by_sensor[sensor]["unpaired_source_record_expected_loaded"],
            "total_source_rows_expected_loaded": (
                by_sensor[sensor]["paired_source_record_expected_loaded"]
                + by_sensor[sensor]["unpaired_source_record_expected_loaded"]
            ),
            "source_rows_not_loaded": (
                by_sensor[sensor]["paired_source_record_not_loadable"]
                + by_sensor[sensor]["unpaired_source_record_not_loaded"]
            ),
            "unpaired_loaded_by_opposite_sensor_status": count_map(unpaired_loadable_by_opposite_status[sensor]),
            "loaded_by_class": count_map(by_sensor_class_loaded[sensor]),
        }

    summary = {
        "pack": PACK,
        "scope": "Full source_only source-plan membership for both sensors, with the 143 one-sided no_support cases tagged",
        "selection_mirrors": "scripts/run_7class_transfer_eval.py: primary_cv_eligible=true rows, Pack-scoped configured date exclusions, sensor_feature_manifest source loading",
        "expected_preprocessing_version": expected_version,
        "protocol_excluded_dates": sorted(excluded_dates),
        "source_plan_sample_ids": len(source_plan),
        "eligible_paired_feature_ids": len(paired_by_id),
        "sensor_manifest_rows_by_sensor": count_map(sensor_row_counts),
        "one_sided_no_support_candidates": len(candidates),
        "candidate_ids_in_source_plan": len(set(candidates) & set(source_plan)),
        "candidate_ids_in_paired_feature_manifest": len(candidate_in_paired),
        "candidate_outcomes": count_map(candidate_outcomes),
        "source_only_by_direction": direction_summary,
        "unpaired_loadable_examples_not_in_143_candidates": [
            row for row in unpaired_examples if not row["is_one_sided_no_support_candidate"]
        ],
        "historical_2026_12_20_report_reference": {
            "A_to_B_source_only_n_source_loaded": 497,
            "B_to_A_source_only_n_source_loaded": 617,
            "n_source_plan": 635,
            "n_target": 485,
            "note": "Reference values read from reports/competition_transfer_7class_eval_20261220/report.md; comparison is informational, not an assertion that this local cache is identical.",
        },
        "limitations": [
            "This checks source-plan membership, manifest status, preprocessing version and cached file existence. It does not deserialize tensors or run the training loader.",
            "The historical report's source_only runs are evidence that the code path included unpaired source rows, but this audit does not prove byte-for-byte identity with the historical cache.",
            "The organizer's exact official source TRAIN/held-out and target evaluation split remains unresolved; these are project-internal source_only selections, not an organizer-approved split.",
            "Rows in this audit are source-only candidates; they are not added to paired target TEST and must not be used to redefine target evaluation IDs.",
        ],
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "records": detail_rows}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = list(detail_rows[0].keys()) if detail_rows else []
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(detail_rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote: {json_path}")
    print(f"Wrote: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
