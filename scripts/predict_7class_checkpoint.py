#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline 7-class inference from a saved source-only checkpoint (no retraining).

Input modes:
  --csv FILE [--csv FILE ...]   raw measurement CSV files (feature pipeline runs here)
  --cache-dir DIR               label-free sensor feature cache

For cache input, only sensor_feature_manifest.csv is read. No paired plan or
class_label field is accessed. Optional --sample-ids-file restricts inference
to a newline-delimited set of sample IDs (for reproducible smoke comparisons).

Raw CSV inference follows the currently implemented phase reconstruction and
therefore requires the phase/cycle annotations expected by that pipeline
(including UserLabel). No annotation is guessed or reconstructed from labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import re
import sys
from pathlib import Path, PureWindowsPath
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.checkpoint import (  # noqa: E402
    load_training_checkpoint,
    read_training_checkpoint_metadata,
)
from src.torch_native.checkpoint_inference import predict_with_loaded_checkpoint  # noqa: E402
from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.io import (  # noqa: E402
    load_sensor_feature_record_by_reference,
    read_sensor_feature_manifest,
)
from src.torch_native.preprocessing.pipeline import (  # noqa: E402
    build_feature_sample_from_csv,
    load_feature_pipeline_config,
)


OUTPUT_FIELDS = (
    "sample_id",
    "input_file",
    "pack",
    "source_sensor",
    "measurement_sensor",
    "model_architecture",
    "preprocessing_version",
    "status",
    "predicted_class",
    "predicted_index",
    "diagnostic_detail",
)
MANIFEST_SCHEMA = "p6_checkpoint_manifest_v1"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="Local .pt inference checkpoint path.")
    source.add_argument(
        "--checkpoint-manifest",
        help="checkpoint_manifest.json written by run_7class_transfer_eval.py.",
    )
    parser.add_argument("--run-id", help="Required with --checkpoint-manifest.")
    parser.add_argument(
        "--config",
        default="configs/pt004_provisional_pipeline.json",
        help="Preprocessing config used for raw CSV inference and version validation.",
    )
    inputs = parser.add_mutually_exclusive_group(required=False)
    inputs.add_argument(
        "--cache-dir",
        help=(
            "Sensor-level feature cache; by default selects all records for the "
            "checkpoint Pack and target sensor. Use --sample-ids-file to restrict "
            "the cohort. No class labels are read."
        ),
    )
    inputs.add_argument(
        "--csv",
        action="append",
        default=[],
        help="Raw measurement CSV path; repeatable.",
    )
    parser.add_argument("--csv-list", help="Text file with one raw CSV path per line.")
    parser.add_argument(
        "--sample-ids-file",
        help=(
            "Optional newline-delimited sample IDs to select from --cache-dir. "
            "The file must contain IDs only, one per line."
        ),
    )
    parser.add_argument(
        "--measurement-sensor",
        choices=("A", "B"),
        default=None,
        help=(
            "Sensor of input measurements. For manifest checkpoints it must match "
            "the manifest target sensor; raw input with --checkpoint requires it."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output predictions CSV (must not exist unless --overwrite).",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def _safe_manifest_checkpoint_path(
    manifest_path: Path,
    entry: dict[str, Any],
) -> Path:
    raw_name = entry.get("checkpoint_file")
    if (
        not isinstance(raw_name, str)
        or not raw_name.strip()
        or Path(raw_name).is_absolute()
        or PureWindowsPath(raw_name).is_absolute()
        or PureWindowsPath(raw_name).drive
        or "/" in raw_name
        or "\\" in raw_name
        or raw_name in {".", ".."}
        or not raw_name.lower().endswith(".pt")
    ):
        raise ValueError("Manifest checkpoint_file must be a plain local .pt filename.")

    root = manifest_path.parent.resolve()
    candidate = (root / raw_name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Checkpoint path resolves outside the manifest directory.") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Checkpoint file referenced by manifest is missing: {candidate}")

    expected_digest = entry.get("checkpoint_sha256")
    if not isinstance(expected_digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected_digest) is None:
        raise ValueError("Manifest entry has no valid 64-character checkpoint_sha256.")
    actual_digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if not hmac.compare_digest(actual_digest.lower(), expected_digest.lower()):
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {candidate.name}: "
            f"expected {expected_digest}, got {actual_digest}."
        )
    return candidate


def _load_checkpoint_selection(
    args: argparse.Namespace,
) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        metadata = read_training_checkpoint_metadata(checkpoint_path)
        return checkpoint_path, metadata, None

    if not args.run_id:
        raise ValueError("--run-id is required with --checkpoint-manifest.")

    manifest_path = Path(args.checkpoint_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported checkpoint manifest schema; expected {MANIFEST_SCHEMA!r}.")
    manifest_entries = manifest.get("checkpoints")
    if not isinstance(manifest_entries, list):
        raise ValueError("Checkpoint manifest 'checkpoints' must be a list.")

    entries = [
        item for item in manifest_entries
        if isinstance(item, dict) and item.get("run_id") == args.run_id
    ]
    if len(entries) != 1:
        raise ValueError(
            f"Expected one checkpoint manifest entry for run_id {args.run_id!r}, "
            f"found {len(entries)}."
        )
    entry = entries[0]
    checkpoint_path = _safe_manifest_checkpoint_path(manifest_path, entry)
    metadata = read_training_checkpoint_metadata(checkpoint_path)

    source_sensor = metadata.get("sensor")
    target_sensor = entry.get("target_sensor")
    if source_sensor not in {"A", "B"} or target_sensor not in {"A", "B"}:
        raise ValueError("Checkpoint manifest/metadata must identify source and target sensors A/B.")
    if target_sensor == source_sensor:
        raise ValueError("Checkpoint manifest target_sensor must differ from source sensor.")
    expected_direction = f"{source_sensor}_to_{target_sensor}"
    if entry.get("direction") != expected_direction:
        raise ValueError(
            f"Checkpoint manifest direction mismatch: expected {expected_direction!r}, "
            f"got {entry.get('direction')!r}."
        )
    if entry.get("variant") not in {"primary_paired", "source_only"}:
        raise ValueError("Checkpoint manifest has an unsupported transfer variant.")

    checks = (
        ("pack", "pack"),
        ("source_sensor", "sensor"),
        ("model_architecture", "model_architecture"),
        ("preprocessing_version", "preprocessing_version"),
    )
    for manifest_key, metadata_key in checks:
        if entry.get(manifest_key) != metadata.get(metadata_key):
            raise ValueError(
                f"Checkpoint manifest/metadata mismatch for {manifest_key!r}: "
                f"{entry.get(manifest_key)!r} vs {metadata.get(metadata_key)!r}."
            )
    return checkpoint_path, metadata, entry


def _resolve_measurement_sensor(
    args: argparse.Namespace,
    metadata: dict[str, Any],
    entry: dict[str, Any] | None,
) -> str | None:
    source_sensor = metadata.get("sensor")
    if source_sensor not in {"A", "B"}:
        raise ValueError(f"Invalid checkpoint source sensor: {source_sensor!r}.")

    if entry is not None:
        expected_target = entry.get("target_sensor")
        if expected_target not in {"A", "B"} or expected_target == source_sensor:
            raise ValueError("Manifest checkpoint has an invalid target_sensor.")
        if args.measurement_sensor is not None and args.measurement_sensor != expected_target:
            raise ValueError(
                f"--measurement-sensor {args.measurement_sensor} conflicts with checkpoint "
                f"target sensor {expected_target}."
            )
        return expected_target

    if args.measurement_sensor is not None:
        if args.measurement_sensor == source_sensor:
            raise ValueError("Measurement sensor must differ from checkpoint source sensor.")
        return args.measurement_sensor

    if args.cache_dir:
        return "B" if source_sensor == "A" else "A"

    return None


def _read_sample_ids_file(path: str | None) -> set[str] | None:
    if path is None:
        return None
    values: list[str] = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        value = raw.strip()
        if not value or value.startswith("#"):
            continue
        if any(char in value for char in "\t,"):
            raise ValueError(
                f"Sample ID file must contain one ID per line; invalid line {line_number}."
            )
        values.append(value)
    if not values:
        raise ValueError("Sample ID file contains no IDs.")
    if len(values) != len(set(values)):
        raise ValueError("Sample ID file contains duplicate IDs.")
    return set(values)


def _cache_predictions(
    args: argparse.Namespace,
    result,
    metadata: dict[str, Any],
    measurement_sensor: str,
    requested_sample_ids: set[str] | None,
) -> list[dict[str, Any]]:
    cache_dir = Path(args.cache_dir)
    # This is deliberately the sensor-level manifest: it contains no class_label
    # and lets inference work when paired labels/other-sensor rows are absent.
    sensor_rows = read_sensor_feature_manifest(cache_dir / "sensor_feature_manifest.csv")
    selected = [
        row for row in sensor_rows
        if row["pack"] == metadata["pack"] and row["sensor"] == measurement_sensor
    ]
    selected.sort(key=lambda row: row["sample_id"])

    if requested_sample_ids is not None:
        present_ids = {row["sample_id"] for row in selected}
        missing_ids = sorted(requested_sample_ids - present_ids)
        if missing_ids:
            raise ValueError(
                "Requested sample IDs are absent from this Pack/sensor cache: "
                + ", ".join(missing_ids[:10])
            )
        selected = [row for row in selected if row["sample_id"] in requested_sample_ids]

    if not selected:
        raise ValueError(
            f"No cache records found for Pack {metadata['pack']} sensor {measurement_sensor}."
        )

    output_rows: list[dict[str, Any]] = []
    eligible_features: list[torch.Tensor] = []
    eligible_masks: list[torch.Tensor] = []
    eligible_ids: list[str] = []

    for row in selected:
        if row["preprocessing_version"] != metadata["preprocessing_version"]:
            raise ValueError(
                f"Preprocessing version mismatch for {row['sample_id']!r}: "
                f"checkpoint={metadata['preprocessing_version']!r}, "
                f"cache={row['preprocessing_version']!r}."
            )
        base = {
            "sample_id": row["sample_id"],
            "input_file": "",
            "pack": metadata["pack"],
            "source_sensor": metadata["sensor"],
            "measurement_sensor": measurement_sensor,
            "model_architecture": metadata["model_architecture"],
            "preprocessing_version": metadata["preprocessing_version"],
            "status": row["status"],
            "predicted_class": "",
            "predicted_index": "",
            "diagnostic_detail": "",
        }
        if row["status"] == "no_feature_support":
            base["diagnostic_detail"] = "Sensor manifest marks this measurement as no_feature_support."
            output_rows.append(base)
            continue

        features, feature_mask = load_sensor_feature_record_by_reference(
            cache_dir,
            expected_sample_id=row["sample_id"],
            expected_sensor=measurement_sensor,
            feature_relative_path=row["feature_file"],
            feature_mask_relative_path_value=row["feature_mask_file"],
            expected_preprocessing_version=row["preprocessing_version"],
            require_feature_support=True,
        )
        eligible_ids.append(row["sample_id"])
        eligible_features.append(features)
        eligible_masks.append(feature_mask)
        output_rows.append(base)

    if eligible_features:
        prediction = predict_with_loaded_checkpoint(
            result,
            torch.stack(eligible_features, dim=0),
            torch.stack(eligible_masks, dim=0),
            sample_ids=eligible_ids,
        )
        index_by_id = {
            sample_id: int(index)
            for sample_id, index in zip(
                prediction.sample_ids,
                prediction.predicted_class_indices.tolist(),
            )
        }
        for row in output_rows:
            if row["sample_id"] in index_by_id:
                predicted_index = index_by_id[row["sample_id"]]
                row["status"] = "predicted"
                row["predicted_class"] = prediction.class_order[predicted_index]
                row["predicted_index"] = predicted_index
    return output_rows


def _raw_input_paths(args: argparse.Namespace) -> list[Path]:
    paths = [Path(value) for value in args.csv]
    if args.csv_list:
        for line in Path(args.csv_list).read_text(encoding="utf-8-sig").splitlines():
            value = line.strip()
            if value and not value.startswith("#"):
                paths.append(Path(value))
    if not paths:
        raise ValueError("Raw inference requires --csv and/or --csv-list entries.")
    return paths


def _raw_predictions(
    args: argparse.Namespace,
    result,
    metadata: dict[str, Any],
    measurement_sensor: str,
    resolved_config,
) -> list[dict[str, Any]]:
    paths = _raw_input_paths(args)
    sample_ids = [path.stem for path in paths]
    seen_ids: set[str] = set()
    duplicate_ids: set[str] = set()
    for sample_id in sample_ids:
        if sample_id in seen_ids:
            duplicate_ids.add(sample_id)
        seen_ids.add(sample_id)
    if duplicate_ids:
        raise ValueError(
            "Raw CSV inputs produce duplicate sample IDs from filename stems: "
            + ", ".join(sorted(duplicate_ids)[:10])
            + ". Rename files so their stems are unique."
        )
    rows: list[dict[str, Any]] = []
    eligible_predictions: list[dict[str, Any]] = []
    eligible_features: list[torch.Tensor] = []
    eligible_masks: list[torch.Tensor] = []

    for path in paths:
        build = build_feature_sample_from_csv(path, resolved_config)
        diagnostic = build.diagnostic_detail
        status = build.eligibility_status if build.feature_ready else build.status.value
        # Current raw preprocessing uses UserLabel/Cycle to identify the
        # purge/analyte/air phases. Do not infer or fabricate missing annotations.
        if not build.feature_ready and "UserLabel" in diagnostic:
            status = "requires_phase_annotation_UserLabel"

        row: dict[str, Any] = {
            "sample_id": path.stem,
            "input_file": str(path),
            "pack": metadata["pack"],
            "source_sensor": metadata["sensor"],
            "measurement_sensor": measurement_sensor,
            "model_architecture": metadata["model_architecture"],
            "preprocessing_version": metadata["preprocessing_version"],
            "status": status,
            "predicted_class": "",
            "predicted_index": "",
            "diagnostic_detail": diagnostic,
        }
        if (
            build.feature_ready
            and build.classification_eligible
            and build.features is not None
            and build.feature_mask is not None
        ):
            eligible_predictions.append(
                {"row_index": len(rows), "sample_id": row["sample_id"]}
            )
            eligible_features.append(build.features)
            eligible_masks.append(build.feature_mask)
        rows.append(row)

    if eligible_features:
        prediction = predict_with_loaded_checkpoint(
            result,
            torch.stack(eligible_features, dim=0),
            torch.stack(eligible_masks, dim=0),
            sample_ids=[item["sample_id"] for item in eligible_predictions],
        )
        for item, predicted_index in zip(
            eligible_predictions,
            prediction.predicted_class_indices.tolist(),
        ):
            target_row = rows[item["row_index"]]
            target_row["status"] = "predicted"
            target_row["predicted_class"] = prediction.class_order[predicted_index]
            target_row["predicted_index"] = predicted_index
    return rows


def _write_output(path: Path, rows: list[dict[str, Any]], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing predictions: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parse_args()
    torch.set_num_threads(max(1, args.threads))
    try:
        if args.cache_dir and args.csv_list:
            raise ValueError("--csv-list cannot be combined with --cache-dir.")
        if args.sample_ids_file and not args.cache_dir:
            raise ValueError("--sample-ids-file can only be used with --cache-dir.")
        if not args.cache_dir and not args.csv and not args.csv_list:
            raise ValueError("An input mode is required: --cache-dir, --csv, or --csv-list.")

        checkpoint_path, metadata, entry = _load_checkpoint_selection(args)
        config = load_feature_pipeline_config(args.config)
        resolved = config.resolve_for_pack(metadata["pack"])
        if resolved.cache_identity != metadata["preprocessing_version"]:
            raise ValueError(
                "Checkpoint preprocessing version does not match resolved pipeline config for "
                f"{metadata['pack']}: checkpoint={metadata['preprocessing_version']!r}, "
                f"config={resolved.cache_identity!r}."
            )

        measurement_sensor = _resolve_measurement_sensor(args, metadata, entry)
        if measurement_sensor is None:
            raise ValueError(
                "Raw CSV inference with --checkpoint requires --measurement-sensor A or B; "
                "a direct checkpoint file does not encode its transfer target sensor."
            )
        if measurement_sensor == metadata["sensor"]:
            raise ValueError("Measurement sensor must differ from checkpoint source sensor.")

        expected_class_order = tuple(pack_class_order(metadata["pack"]))
        checkpoint_class_order = tuple(metadata["class_order"])
        if checkpoint_class_order != expected_class_order:
            raise ValueError(
                "Checkpoint class_order does not match canonical pack class order: "
                f"checkpoint={checkpoint_class_order!r}, "
                f"expected={expected_class_order!r}."
            )

        result = load_training_checkpoint(
            checkpoint_path,
            expected_pack=metadata["pack"],
            expected_class_order=expected_class_order,
            expected_sensor=metadata["sensor"],
            expected_preprocessing_version=metadata["preprocessing_version"],
            device=args.device,
        )

        if args.cache_dir:
            requested_ids = _read_sample_ids_file(args.sample_ids_file)
            rows = _cache_predictions(
                args,
                result,
                metadata,
                measurement_sensor,
                requested_ids,
            )
        else:
            rows = _raw_predictions(
                args,
                result,
                metadata,
                measurement_sensor,
                resolved,
            )

        output_path = Path(args.out)
        _write_output(output_path, rows, overwrite=args.overwrite)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    predicted = sum(row["status"] == "predicted" for row in rows)
    print(
        json.dumps(
            {
                "output": str(Path(args.out)),
                "rows": len(rows),
                "predicted": predicted,
                "checkpoint": str(checkpoint_path),
                "pack": metadata["pack"],
                "source_sensor": metadata["sensor"],
                "measurement_sensor": measurement_sensor,
                "model_architecture": metadata["model_architecture"],
                "preprocessing_version": metadata["preprocessing_version"],
                "label_free_cache_manifest": bool(args.cache_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
