#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only Pack_4 source_only loader smoke test (no model fitting).

Mirrors the actual source-loading path in scripts/run_7class_transfer_eval.py:
  - build the Pack_4 source plan from measurement_manifest.csv and protocol exclusions;
  - load selected-sensor TRAIN tensors using sensor_feature_manifest.csv;
  - leave target sensor features and labels out of the loader call;
  - compare actually loaded IDs against paired and 143 one-sided candidates.

This DOES deserialize the cached feature tensors/masks through the project's
normal loader, but it does not read raw CSVs, fit a model, write to the cache,
or touch the paired evaluation set. Outputs are new JSON/CSV files only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PACK = "Pack_4"
SENSORS = ("A", "B")


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [dict(row) for row in reader]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty detail CSV: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement-manifest", required=True)
    parser.add_argument("--feature-manifest", required=True)
    parser.add_argument("--sensor-manifest", required=True)
    parser.add_argument("--counterpart-csv", required=True,
                        help="p6_pack4_counterpart_coverage_20261221.csv")
    parser.add_argument("--config", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--csv-out", required=True)
    args = parser.parse_args()

    measurement_path = Path(args.measurement_manifest)
    feature_path = Path(args.feature_manifest)
    sensor_path = Path(args.sensor_manifest)
    counterpart_path = Path(args.counterpart_csv)
    config_path = Path(args.config)
    json_path = Path(args.json_out)
    csv_path = Path(args.csv_out)
    for output in (json_path, csv_path):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    # Import project code only after CLI/path checks. The script is intended to
    # run from the repository root in the project's tested Python environment.
    project_root = Path.cwd()
    if not (project_root / "src" / "torch_native").is_dir():
        raise RuntimeError("Run this script from the repository root (src/torch_native not found).")
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.torch_native.contracts import pack_class_order
    from src.torch_native.dataset import load_sensor_source_train_batch
    from src.torch_native.io import read_feature_manifest, read_sensor_feature_manifest
    from src.torch_native.source_plan import (
        build_source_train_plan_from_measurements,
        read_measurement_manifest,
    )

    measurement_rows = read_measurement_manifest(measurement_path)
    feature_rows = read_feature_manifest(feature_path)
    sensor_rows = read_sensor_feature_manifest(sensor_path)
    counterpart_rows = read_csv(counterpart_path, {
        "sample_id", "no_support_sensor", "counterpart_sensor", "pair_outcome",
        "counterpart_status",
    })
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    metadata_path = sensor_path.parent / "cache_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Cache metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    try:
        preprocessing_version = str(metadata["pack_preprocessing_versions"][PACK]).strip()
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing Pack_4 preprocessing version in {metadata_path}") from exc
    if not preprocessing_version:
        raise ValueError("Empty Pack_4 preprocessing version.")

    excluded_dates = tuple(
        str(value).strip()
        for value in config.get("exclude_dates_from_primary_cv", {}).get(PACK, [])
    )
    source_plan = build_source_train_plan_from_measurements(
        measurement_rows,
        pack=PACK,
        excluded_dates=excluded_dates,
    )
    source_plan_ids = set(source_plan.train_sample_ids)
    if len(source_plan_ids) != len(source_plan.train_sample_ids):
        raise ValueError("Source plan contains duplicate sample IDs.")

    paired_ids = {
        row["sample_id"]
        for row in feature_rows
        if row.get("pack") == PACK and row.get("status", "").lower() in {"ok", "cached"}
    }
    paired_in_plan = paired_ids & source_plan_ids
    if paired_in_plan != paired_ids:
        outside = sorted(paired_ids - source_plan_ids)
        raise ValueError(
            "Paired eligible feature IDs are not a subset of the Pack_4 source plan; "
            f"first IDs outside plan: {outside[:10]}"
        )

    candidates: dict[str, dict[str, str]] = {}
    for row in counterpart_rows:
        if row["pair_outcome"].strip() != "one_sensor_no_support_counterpart_ok":
            continue
        sid = row["sample_id"].strip()
        if sid in candidates:
            raise ValueError(f"Duplicate one-sided candidate sample_id: {sid}")
        if row["counterpart_status"].strip().lower() != "ok":
            raise ValueError(f"Candidate counterpart is not ok: {sid}")
        candidates[sid] = row
    if len(candidates) != 143:
        raise ValueError(f"Expected 143 candidates from prior audit; found {len(candidates)}")
    candidate_ids = set(candidates)
    if not candidate_ids <= source_plan_ids:
        raise ValueError(
            f"{len(candidate_ids - source_plan_ids)} counterpart candidates are outside source plan."
        )

    detail_rows: list[dict[str, Any]] = []
    result_by_sensor: dict[str, dict[str, Any]] = {}
    class_order = pack_class_order(PACK)
    for source_sensor in SENSORS:
        batch = load_sensor_source_train_batch(
            sensor_path.parent,
            sensor_rows,
            source_plan=source_plan,
            sensor=source_sensor,
            class_order=class_order,
            expected_preprocessing_version=preprocessing_version,
        )
        loaded_ids = set(batch.sample_ids)
        if len(loaded_ids) != len(batch.sample_ids):
            raise ValueError(f"Duplicate IDs returned by actual loader for sensor {source_sensor}.")
        if len(batch.sample_ids) != int(batch.features.shape[0]):
            raise ValueError(f"Feature tensor count mismatch for source sensor {source_sensor}.")
        if len(batch.sample_ids) != int(batch.feature_masks.shape[0]):
            raise ValueError(f"Feature-mask count mismatch for source sensor {source_sensor}.")
        if len(batch.sample_ids) != int(batch.labels.shape[0]):
            raise ValueError(f"Label count mismatch for source sensor {source_sensor}.")

        unpaired_loaded = loaded_ids - paired_ids
        candidate_loaded = loaded_ids & candidate_ids
        expected_candidate_side = {
            sid for sid, row in candidates.items()
            if row["counterpart_sensor"].strip().upper() == source_sensor
        }
        if candidate_loaded != expected_candidate_side:
            missing = sorted(expected_candidate_side - candidate_loaded)
            unexpected = sorted(candidate_loaded - expected_candidate_side)
            raise ValueError(
                f"Candidate loader mismatch for {source_sensor}: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

        class_counts = Counter(batch.class_labels)
        if set(class_counts) != set(class_order):
            raise ValueError(f"Actual loader for {source_sensor} did not load all 7 classes.")

        result_by_sensor[source_sensor] = {
            "source_sensor": source_sensor,
            "direction": f"{source_sensor}_to_{'B' if source_sensor == 'A' else 'A'}",
            "source_plan_ids": len(source_plan_ids),
            "paired_ids_loaded": len(loaded_ids & paired_ids),
            "unpaired_ids_loaded": len(unpaired_loaded),
            "total_ids_loaded": len(loaded_ids),
            "candidate_ids_expected_from_manifest": len(expected_candidate_side),
            "candidate_ids_actually_loaded": len(candidate_loaded),
            "unpaired_ids_not_in_143_candidates": sorted(unpaired_loaded - candidate_ids),
            "loaded_by_class": {label: int(class_counts.get(label, 0)) for label in class_order},
            "feature_tensor_shape": list(batch.features.shape),
            "feature_mask_shape": list(batch.feature_masks.shape),
            "label_tensor_shape": list(batch.labels.shape),
        }

        measurement_by_id = {row["sample_id"]: row for row in measurement_rows}
        candidate_row = candidates
        sensor_row_by_key = {
            (row["sample_id"], row["sensor"]): row for row in sensor_rows
        }
        for sid in sorted(loaded_ids):
            m = measurement_by_id[sid]
            opposite_sensor = "B" if source_sensor == "A" else "A"
            opposite = sensor_row_by_key.get((sid, opposite_sensor))
            candidate = candidate_row.get(sid)
            detail_rows.append({
                "sample_id": sid,
                "class_label": f"{PACK}::{m['run_type']}",
                "measurement_date": m["measurement_date"],
                "source_sensor": source_sensor,
                "direction": result_by_sensor[source_sensor]["direction"],
                "is_paired_feature_id": sid in paired_ids,
                "is_one_sided_no_support_candidate": sid in candidate_ids,
                "opposite_sensor_status": opposite["status"] if opposite else "missing",
                "loaded_by_actual_project_loader": True,
            })

    # Explicitly document that no target sensor tensors/labels were passed to
    # load_sensor_source_train_batch; this is a source-side loader check only.
    summary = {
        "pack": PACK,
        "status": "actual_source_loader_smoke_passed",
        "source_plan_sample_ids": len(source_plan_ids),
        "eligible_paired_feature_ids": len(paired_ids),
        "one_sided_no_support_candidates": len(candidate_ids),
        "candidate_ids_in_source_plan": len(candidate_ids & source_plan_ids),
        "preprocessing_version": preprocessing_version,
        "excluded_dates": list(excluded_dates),
        "source_only_by_direction": result_by_sensor,
        "historical_report_reference": {
            "A_to_B_total_source_loaded": 497,
            "B_to_A_total_source_loaded": 617,
            "note": "Comparison target is the committed 2026-12-20 report; actual loader results above are measured in this run.",
        },
        "scope_and_limits": [
            "The project's actual load_sensor_source_train_batch loader deserialized source feature tensors and masks.",
            "No model was instantiated or fitted; no training or target evaluation was run.",
            "No target sensor tensors or labels were passed to the source loader.",
            "No raw CSVs were read; cache files were read-only.",
            "This does not certify the organizer's unresolved official TRAIN/held-out/TEST split.",
        ],
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(csv_path, detail_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote: {json_path}")
    print(f"Wrote: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
