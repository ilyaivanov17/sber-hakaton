#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only census of Pack_4 sensor records marked no_feature_support.

Run from the repository root. This reuses the existing per-record diagnostic
logic in scripts/diagnose_pack4_support.py. It reads raw CSV files and the
existing sensor feature manifest, writes only a metadata/temperature-support
JSON summary, and never changes raw data, cache tensors, or configs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.diagnose_pack4_support import _record_audit  # noqa: E402
from src.torch_native.preprocessing.pipeline import load_feature_pipeline_config  # noqa: E402
from src.torch_native.source_plan import read_measurement_manifest  # noqa: E402


def _read_sensor_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "sample_id", "pack", "measurement_date", "sensor", "status",
        }
        if reader.fieldnames is None:
            raise ValueError(f"Empty sensor manifest: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [dict(row) for row in reader]


def _counter_dict(counter: Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda x: str(x[0]))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Local root containing Pack_1..Pack_4 raw CSVs.")
    parser.add_argument(
        "--sensor-manifest",
        default="data/processed/pt004_7class_Pack_4_20261220/sensor_feature_manifest.csv",
        help="Pack_4 sensor_feature_manifest.csv from the existing cache.",
    )
    parser.add_argument(
        "--manifest",
        default="reports/competition_transfer_7class/measurement_manifest.csv",
        help="Full measurement manifest used to identify the paired raw CSV paths/classes.",
    )
    parser.add_argument("--config", default="configs/pt004_provisional_pipeline.json")
    parser.add_argument(
        "--out",
        default="reports/p6_pack4_no_support_census_20261221.json",
        help="New local JSON output; existing files are never overwritten.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    sensor_manifest_path = Path(args.sensor_manifest)
    measurement_manifest_path = Path(args.manifest)
    config_path = Path(args.config)
    output_path = Path(args.out)

    for required_path in (sensor_manifest_path, measurement_manifest_path, config_path):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    sensor_rows = _read_sensor_manifest(sensor_manifest_path)
    candidates = [
        row for row in sensor_rows
        if row["pack"].strip() == "Pack_4"
        and row["status"].strip() == "no_feature_support"
    ]
    if not candidates:
        raise ValueError("No Pack_4 sensor rows with status=no_feature_support were found.")

    keys = [(row["sample_id"].strip(), row["sensor"].strip().upper()) for row in candidates]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (sample_id, sensor) rows in the Pack_4 no-support cohort.")
    if any(sensor not in {"A", "B"} for _, sensor in keys):
        raise ValueError("Unexpected sensor name in Pack_4 sensor manifest.")

    measurement_rows = read_measurement_manifest(measurement_manifest_path)
    measurement_by_id = {row["sample_id"]: row for row in measurement_rows}
    missing_ids = sorted({sample_id for sample_id, _ in keys} - set(measurement_by_id))
    if missing_ids:
        raise ValueError(f"No-support sample IDs missing from measurement manifest: {missing_ids[:10]}")

    config = load_feature_pipeline_config(str(config_path))
    audits: list[dict[str, Any]] = []
    for index, (sample_id, sensor) in enumerate(keys, start=1):
        if index == 1 or index % 10 == 0 or index == len(keys):
            print(f"Auditing {index}/{len(keys)}: {sample_id}:{sensor}", flush=True)
        audit = _record_audit(
            f"{sample_id}:{sensor}",
            measurement_by_id,
            data_root,
            config,
        )
        source_row = measurement_by_id[sample_id]
        audit["class_label"] = source_row.get("class_label", source_row.get("run_type", ""))
        audit["manifest_status"] = "no_feature_support"
        audits.append(audit)

    by_sensor = Counter(sensor for _, sensor in keys)
    by_class_sensor: dict[str, Counter] = defaultdict(Counter)
    by_direction_sensor: dict[str, Counter] = defaultdict(Counter)
    joint_loss_sensor: dict[str, Counter] = defaultdict(Counter)
    by_class_joint: dict[str, Counter] = defaultdict(Counter)
    for audit in audits:
        sensor = audit["sensor"]
        class_label = audit.get("class_label") or "UNKNOWN"
        by_class_sensor[sensor][class_label] += 1
        cooling = audit["directions"]["cooling"]["summary"]["loss_stage"]
        heating = audit["directions"]["heating"]["summary"]["loss_stage"]
        by_direction_sensor[f"{sensor}:cooling"][cooling] += 1
        by_direction_sensor[f"{sensor}:heating"][heating] += 1
        pair = f"cooling={cooling};heating={heating}"
        joint_loss_sensor[sensor][pair] += 1
        by_class_joint[f"{sensor}:{class_label}"][pair] += 1

    pair_ids = {sample_id for sample_id, _ in keys}
    sensors_by_pair: dict[str, set[str]] = defaultdict(set)
    for sample_id, sensor in keys:
        sensors_by_pair[sample_id].add(sensor)

    summary = {
        "pack": "Pack_4",
        "config_fingerprint": config.fingerprint,
        "candidate_sensor_records": len(candidates),
        "unique_sample_ids": len(pair_ids),
        "sensor_record_counts": _counter_dict(by_sensor),
        "samples_with_both_sensors_no_support": sum(len(value) == 2 for value in sensors_by_pair.values()),
        "samples_with_one_sensor_no_support": sum(len(value) == 1 for value in sensors_by_pair.values()),
        "no_support_records_by_class_and_sensor": {
            sensor: _counter_dict(counter) for sensor, counter in sorted(by_class_sensor.items())
        },
        "loss_stage_by_direction_and_sensor": {
            key: _counter_dict(counter) for key, counter in sorted(by_direction_sensor.items())
        },
        "joint_cooling_heating_loss_stage_by_sensor": {
            sensor: _counter_dict(counter) for sensor, counter in sorted(joint_loss_sensor.items())
        },
        "joint_loss_stage_by_class_and_sensor": {
            key: _counter_dict(counter) for key, counter in sorted(by_class_joint.items())
        },
    }
    payload = {
        "title": "Read-only Pack_4 no_feature_support census",
        "scope": "Only sensor-level rows marked no_feature_support in the supplied existing cache manifest.",
        "data_root": str(data_root),
        "sensor_manifest": str(sensor_manifest_path),
        "measurement_manifest": str(measurement_manifest_path),
        "config": str(config_path),
        "summary": summary,
        "records": audits,
        "limitations": [
            "This diagnoses the current provisional preprocessing configuration; it does not establish official preprocessing parity.",
            "It does not decide whether these records should be excluded from the organizer's official metric.",
            "No model fitting, target-label use, cache writing, or raw-data modification is performed.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote local diagnostic report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
