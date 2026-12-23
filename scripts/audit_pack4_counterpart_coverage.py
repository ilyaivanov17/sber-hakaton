#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only Pack_4 counterpart coverage audit for no_feature_support records.

Joins the existing sensor-level cache manifest, eligible paired feature manifest,
and measurement manifest. It does not read raw CSV, load tensors, alter cache,
fit models, or modify source files. Outputs a metadata-only JSON summary and a
row-per-problem-sensor CSV. Existing outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [dict(row) for row in reader]


def count_map(counter: Counter[str]) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(counter.items())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-manifest", required=True, help="Pack_4 sensor_feature_manifest.csv")
    parser.add_argument("--feature-manifest", required=True, help="Pack_4 eligible feature_manifest.csv")
    parser.add_argument("--measurement-manifest", required=True, help="Full competition measurement_manifest.csv")
    parser.add_argument("--diagnostic-json", required=True, help="Previous p6_pack4_no_support_census JSON")
    parser.add_argument("--json-out", required=True, help="New JSON output path")
    parser.add_argument("--csv-out", required=True, help="New CSV output path")
    args = parser.parse_args()

    sensor_path = Path(args.sensor_manifest)
    feature_path = Path(args.feature_manifest)
    measurement_path = Path(args.measurement_manifest)
    diagnostic_path = Path(args.diagnostic_json)
    json_path = Path(args.json_out)
    csv_path = Path(args.csv_out)
    for path in (json_path, csv_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    sensor_rows = read_csv(
        sensor_path,
        {"sample_id", "pack", "measurement_date", "sensor", "status"},
    )
    feature_rows = read_csv(
        feature_path,
        {"sample_id", "pack", "class_label", "measurement_date", "status"},
    )
    measurement_rows = read_csv(
        measurement_path,
        {"sample_id", "pack", "measurement_date"},
    )
    diagnostic_payload = json.loads(diagnostic_path.read_text(encoding="utf-8-sig"))
    diagnostic_records = diagnostic_payload.get("records")
    if not isinstance(diagnostic_records, list):
        raise ValueError(f"Diagnostic JSON has no records list: {diagnostic_path}")

    sensor_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for row in sensor_rows:
        if row["pack"].strip() != "Pack_4":
            continue
        key = (row["sample_id"].strip(), row["sensor"].strip().upper())
        if key in sensor_by_key:
            raise ValueError(f"Duplicate sensor manifest key: {key}")
        status = row["status"].strip()
        if status not in {"ok", "no_feature_support"}:
            raise ValueError(f"Unexpected sensor status {status!r} for {key}")
        sensor_by_key[key] = row

    eligible_pairs: dict[str, dict[str, str]] = {}
    for row in feature_rows:
        if row["pack"].strip() != "Pack_4":
            continue
        sample_id = row["sample_id"].strip()
        if sample_id in eligible_pairs:
            raise ValueError(f"Duplicate eligible feature pair: {sample_id}")
        if row["status"].strip() != "ok":
            raise ValueError(f"Non-ok row found in eligible feature manifest for {sample_id}")
        eligible_pairs[sample_id] = row

    measurements: dict[str, dict[str, str]] = {}
    for row in measurement_rows:
        if row["pack"].strip() != "Pack_4":
            continue
        sample_id = row["sample_id"].strip()
        if sample_id in measurements:
            raise ValueError(f"Duplicate measurement manifest sample_id: {sample_id}")
        measurements[sample_id] = row

    problem_keys = [key for key, row in sensor_by_key.items() if row["status"].strip() == "no_feature_support"]
    if not problem_keys:
        raise ValueError("No Pack_4 no_feature_support rows found in sensor manifest.")

    detail_rows: list[dict[str, Any]] = []
    counterpart_status_counts: Counter[str] = Counter()
    pair_outcome_counts: Counter[str] = Counter()
    class_sensor_counts: dict[str, Counter[str]] = defaultdict(Counter)
    sample_no_support_sensors: dict[str, set[str]] = defaultdict(set)
    for sample_id, sensor in sorted(problem_keys):
        opposite = "B" if sensor == "A" else "A"
        own = sensor_by_key[(sample_id, sensor)]
        other = sensor_by_key.get((sample_id, opposite))
        opposite_status = other["status"].strip() if other else "missing"
        eligible_pair = sample_id in eligible_pairs
        if opposite_status == "no_feature_support":
            outcome = "both_sensors_no_feature_support"
        elif opposite_status == "ok":
            outcome = "one_sensor_no_support_counterpart_ok"
        else:
            outcome = "counterpart_missing_from_sensor_manifest"
        measurement = measurements.get(sample_id, {})
        class_label = (measurement.get("class_label") or measurement.get("run_type") or
                       (eligible_pairs.get(sample_id, {}).get("class_label", "")) or "UNKNOWN")
        detail = {
            "sample_id": sample_id,
            "class_label": class_label,
            "measurement_date": own.get("measurement_date", ""),
            "no_support_sensor": sensor,
            "counterpart_sensor": opposite,
            "counterpart_status": opposite_status,
            "pair_in_eligible_feature_manifest": eligible_pair,
            "pair_outcome": outcome,
        }
        detail_rows.append(detail)
        counterpart_status_counts[opposite_status] += 1
        pair_outcome_counts[outcome] += 1
        class_sensor_counts[f"{sensor}:{class_label}"][outcome] += 1
        sample_no_support_sensors[sample_id].add(sensor)

    ids = set(sample_no_support_sensors)
    both_no_support_ids = sum(len(sensors) == 2 for sensors in sample_no_support_sensors.values())
    summary = {
        "pack": "Pack_4",
        "sensor_manifest_rows": len(sensor_by_key),
        "problem_sensor_records": len(problem_keys),
        "unique_sample_ids_with_no_support": len(ids),
        "samples_with_both_sensors_no_support": int(both_no_support_ids),
        "samples_with_one_sensor_no_support": int(len(ids) - both_no_support_ids),
        "counterpart_status_counts": count_map(counterpart_status_counts),
        "pair_outcome_counts": count_map(pair_outcome_counts),
        "problem_records_by_sensor_and_class_outcome": {
            key: count_map(value) for key, value in sorted(class_sensor_counts.items())
        },
        "eligible_paired_feature_manifest_rows": len(eligible_pairs),
        "problem_sample_ids_present_in_eligible_feature_manifest": sum(
            sample_id in eligible_pairs for sample_id in ids
        ),

    }
    payload = {
        "title": "Pack_4 no_feature_support counterpart coverage audit",
        "scope": "Metadata-only join of existing Pack_4 sensor, paired-feature, and measurement manifests.",
        "inputs": {
            "sensor_manifest": str(sensor_path),
            "eligible_feature_manifest": str(feature_path),
            "measurement_manifest": str(measurement_path),
            "previous_diagnostic_json": str(diagnostic_path),
        },
        "summary": summary,
        "records": detail_rows,
        "limitations": [
            "A counterpart status of ok means the sensor row was cached and classification-eligible under the current provisional configuration; it does not establish official evaluation inclusion.",
            "A missing counterpart row means it is absent from the sensor-level cache manifest; the reason requires separate technical-status diagnostics.",
            "This audit does not read raw data, alter preprocessing, build caches, or fit models.",
        ],
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = [
        "sample_id", "class_label", "measurement_date", "no_support_sensor",
        "counterpart_sensor", "counterpart_status", "pair_in_eligible_feature_manifest", "pair_outcome",
    ]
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
