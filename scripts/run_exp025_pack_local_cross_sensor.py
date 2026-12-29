#!/usr/bin/env python
"""EXP-025: Pack-local, date-held-out cross-sensor Source validation.

This is a research proxy for cross-sensor transfer, not official Target scoring.
For each Pack/date outer fold, fit only on TRAIN rows from one sensor side and
predict the opposite side on held-out TEST IDs. TEST class labels are not read
until all prediction files have been written and locked by SHA-256.

PyTorch + Python standard library only. No target dataset or target labels.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import statistics
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import CLASS_NAMES, encode_labels, pack_class_order, validate_feature_mask, validate_feature_sample
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.model import predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.preprocessing.pt005_source_cache import (
    canonical_sha256,
    sha256_file,
    task_key,
    tensor_sha256,
)
from src.torch_native.target_eval import read_measurement_metadata_without_labels
from src.torch_native.target_eval import read_source_measurement_rows
from src.torch_native.training import TrainingConfig, train_source_model


EXPERIMENT_ID = "exp025_pack_local_cross_sensor_date_holdout_pt005_v1"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B", "A_to_B"), ("B", "A", "B_to_A"))
SEEDS = (42, 43, 44)
FIXED_EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.20
PREPROCESSING_VERSION = "pt005_paired_vcycle_pipeline_v2"
DEFAULT_CACHE_DIR = (
    Path.home() / "AppData" / "Local" / "mox_pt005_source_cache_v2" / "50d14f5d67895cc3"
)
DEFAULT_FOLD_ASSIGNMENTS = ROOT / "reports" / "competition_transfer_7class" / "fold_assignments.csv"
DEFAULT_MEASUREMENT_MANIFEST = ROOT / "reports" / "competition_transfer_7class" / "measurement_manifest.csv"
DEFAULT_PREREGISTRATION = ROOT / "experiments" / "exp025_pack_local_cross_sensor_pt005_preregistration.md"
DEFAULT_OUTPUT = ROOT / "artifacts" / "exp025_pack_local_cross_sensor_pt005_registered_20261225"


class EXP025Error(RuntimeError):
    """Raised when EXP-025 inputs, split contracts or artifacts are invalid."""


@dataclass(frozen=True)
class OuterFold:
    fold_id: str
    pack: str
    test_date: str
    train_ids: tuple[str, ...]
    train_labels: tuple[str, ...]
    test_ids: tuple[str, ...]


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def read_outer_folds(path: str | Path) -> tuple[OuterFold, ...]:
    """Read only TRAIN labels; TEST class_label fields are never accessed."""
    assignments = Path(path)
    if not assignments.is_file():
        raise FileNotFoundError(assignments)
    required = {"fold_id", "pack", "test_date", "sample_id", "class_label", "split"}
    groups: dict[str, dict[str, Any]] = {}
    cohort_by_pack: dict[str, set[str]] = defaultdict(set)
    test_counts: Counter[str] = Counter()

    with assignments.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise EXP025Error("fold_assignments.csv has no header.")
        missing = required - set(reader.fieldnames)
        if missing:
            raise EXP025Error(f"fold_assignments.csv missing fields: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            fold_id = str(row.get("fold_id", "")).strip()
            pack = str(row.get("pack", "")).strip()
            test_date = str(row.get("test_date", "")).strip()
            sample_id = str(row.get("sample_id", "")).strip()
            split = str(row.get("split", "")).strip().upper()
            if not all((fold_id, pack, test_date, sample_id)):
                raise EXP025Error(f"Fold row {line_number} has empty required metadata.")
            if pack not in PACKS:
                raise EXP025Error(f"Unexpected Pack in fold row {line_number}: {pack!r}")
            expected_fold = f"{pack}_leave_date_{test_date}"
            if fold_id != expected_fold:
                raise EXP025Error(
                    f"Fold row {line_number}: expected fold_id {expected_fold!r}, got {fold_id!r}."
                )
            group = groups.setdefault(
                fold_id,
                {"pack": pack, "test_date": test_date, "seen": set(), "train": [], "test": []},
            )
            if group["pack"] != pack or group["test_date"] != test_date:
                raise EXP025Error(f"Inconsistent metadata in fold {fold_id!r}.")
            if sample_id in group["seen"]:
                raise EXP025Error(f"Duplicate sample_id {sample_id!r} in fold {fold_id!r}.")
            group["seen"].add(sample_id)
            cohort_by_pack[pack].add(sample_id)

            if split == "TRAIN":
                # This is the only branch allowed to access the class_label field.
                class_label = str(row.get("class_label", "")).strip()
                if not class_label.startswith(pack + "::"):
                    raise EXP025Error(
                        f"Unscoped or empty TRAIN class label for {sample_id!r}: {class_label!r}"
                    )
                group["train"].append((sample_id, class_label))
            elif split == "TEST":
                # Deliberately do not read row["class_label"] on this branch.
                group["test"].append(sample_id)
                test_counts[sample_id] += 1
            else:
                raise EXP025Error(f"Invalid split {split!r} in fold row {line_number}.")

    if not groups:
        raise EXP025Error("No outer folds were found.")

    plans: list[OuterFold] = []
    for fold_id in sorted(groups):
        group = groups[fold_id]
        train_records = sorted(group["train"])
        test_ids = tuple(sorted(group["test"]))
        train_ids = tuple(item[0] for item in train_records)
        train_labels = tuple(item[1] for item in train_records)
        if not train_ids or not test_ids:
            raise EXP025Error(f"Fold {fold_id!r} has an empty partition.")
        expected_classes = set(pack_class_order(group["pack"]))
        if set(train_labels) != expected_classes:
            missing = sorted(expected_classes - set(train_labels))
            raise EXP025Error(f"Fold {fold_id!r} TRAIN misses classes: {missing}")
        if set(train_ids) & set(test_ids):
            raise EXP025Error(f"Fold {fold_id!r} TRAIN/TEST overlap.")
        if set(train_ids) | set(test_ids) != group["seen"]:
            raise EXP025Error(f"Fold {fold_id!r} does not partition its cohort.")
        if group["seen"] != cohort_by_pack[group["pack"]]:
            raise EXP025Error(f"Fold {fold_id!r} does not cover the complete Pack cohort.")
        plans.append(
            OuterFold(
                fold_id=fold_id,
                pack=group["pack"],
                test_date=group["test_date"],
                train_ids=train_ids,
                train_labels=train_labels,
                test_ids=test_ids,
            )
        )

    for pack, cohort in cohort_by_pack.items():
        bad = {sample_id: test_counts[sample_id] for sample_id in cohort if test_counts[sample_id] != 1}
        if bad:
            raise EXP025Error(
                f"Every {pack} sample must appear as outer TEST exactly once; bad={len(bad)}."
            )
    return tuple(plans)


def read_cache_records(cache_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    records_path = cache_dir / "records.jsonl"
    if not records_path.is_file():
        raise EXP025Error(f"Cache records file missing: {records_path}")
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    with records_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            # Class labels are supplied by the fold plan only for TRAIN rows.
            record.pop("class_label", None)
            key = (
                str(record.get("pack", "")),
                str(record.get("sample_id", "")),
                str(record.get("sensor", "")),
            )
            if key in records:
                # The append-only ledger may contain multiple records after resume.
                records[key] = record
            else:
                records[key] = record
    return records


def load_feature_cache(
    cache_dir: Path,
    *,
    expected_run_fingerprint: str,
    task_records: Mapping[tuple[str, str, str], Mapping[str, Any]],
    verify_hashes: bool = True,
) -> dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]]:
    """Load feature/mask tensors only; never inspect a cache class_label field."""
    output: dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for key, record in sorted(task_records.items()):
        if record.get("run_fingerprint") != expected_run_fingerprint:
            raise EXP025Error(f"Run fingerprint mismatch in cache ledger for {key}.")
        if record.get("status") != "feature_ready" or not record.get("classification_eligible"):
            continue
        relative = str(record.get("entry_path", "")).strip()
        if not relative:
            raise EXP025Error(f"Feature-ready record has no entry_path: {key}")
        relative_path = Path(relative.replace("/", os.sep))
        if relative_path.is_absolute() or any(part in {"..", "."} for part in PurePosixPath(relative.replace("\\", "/")).parts):
            raise EXP025Error(f"Unsafe cache entry path: {relative}")
        entry_path = (cache_dir / relative_path).resolve()
        try:
            entry_path.relative_to(cache_dir.resolve())
        except ValueError as exc:
            raise EXP025Error(f"Cache entry escapes root: {relative}") from exc
        if not entry_path.is_file():
            raise EXP025Error(f"Cache tensor entry missing: {relative}")
        if verify_hashes and sha256_file(entry_path) != record.get("entry_file_sha256"):
            raise EXP025Error(f"Cache tensor file SHA-256 mismatch: {relative}")

        payload = torch.load(entry_path, map_location="cpu", weights_only=True)
        # Discard this label-bearing metadata field without reading its value.
        payload.pop("class_label", None)
        if (
            payload.get("schema_version") != 1
            or payload.get("run_fingerprint") != expected_run_fingerprint
            or payload.get("task_key") != record.get("task_key")
            or payload.get("sample_id") != key[1]
            or payload.get("pack") != key[0]
            or payload.get("sensor") != key[2]
            or payload.get("raw_sha256") != record.get("raw_sha256")
        ):
            raise EXP025Error(f"Tensor entry identity mismatch: {relative}")
        features = payload.get("features")
        mask = payload.get("feature_mask")
        if not isinstance(features, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise EXP025Error(f"Tensor entry lacks features/mask: {relative}")
        validate_feature_sample(features, sample_id=key[1], sensor=key[2])
        validate_feature_mask(mask, features=features, sample_id=key[1], sensor=key[2])
        actual_tensor_hash = tensor_sha256(features) + ":" + tensor_sha256(mask)
        if verify_hashes and actual_tensor_hash != record.get("tensor_sha256"):
            raise EXP025Error(f"Tensor content digest mismatch: {relative}")
        output[key] = (features, mask)
    return output


def build_preflight_report(
    plans: Sequence[OuterFold],
    records: Mapping[tuple[str, str, str], Mapping[str, Any]],
    *,
    cache_manifest: Mapping[str, Any],
    cache_dir: Path,
) -> dict[str, Any]:
    pack_fold_counts = Counter(plan.pack for plan in plans)
    fold_rows: list[dict[str, Any]] = []
    for plan in plans:
        train_class_counts = Counter(plan.train_labels)
        for source_sensor, target_sensor, direction in DIRECTIONS:
            train_ready_by_class: Counter[str] = Counter()
            train_ready = 0
            test_ready = 0
            train_missing = 0
            test_missing = 0
            for sample_id, class_label in zip(plan.train_ids, plan.train_labels, strict=True):
                record = records.get((plan.pack, sample_id, source_sensor))
                if record and record.get("status") == "feature_ready" and record.get("classification_eligible"):
                    train_ready += 1
                    train_ready_by_class[class_label] += 1
                else:
                    train_missing += 1
            for sample_id in plan.test_ids:
                record = records.get((plan.pack, sample_id, target_sensor))
                if record and record.get("status") == "feature_ready" and record.get("classification_eligible"):
                    test_ready += 1
                else:
                    test_missing += 1
            missing_classes = sorted(
                set(pack_class_order(plan.pack)) - set(train_ready_by_class)
            )
            if missing_classes:
                raise EXP025Error(
                    f"{plan.fold_id}/{direction} Source TRAIN loses classes after feature readiness: "
                    f"{missing_classes}"
                )
            fold_rows.append({
                "fold_id": plan.fold_id,
                "pack": plan.pack,
                "test_date": plan.test_date,
                "direction": direction,
                "source_sensor": source_sensor,
                "test_sensor": target_sensor,
                "train_ids_manifest": len(plan.train_ids),
                "train_ids_feature_ready": train_ready,
                "train_ids_not_ready": train_missing,
                "test_ids_manifest": len(plan.test_ids),
                "test_ids_feature_ready": test_ready,
                "test_ids_not_ready": test_missing,
                "minimum_train_class_count_after_readiness": min(train_ready_by_class.values()),
                "train_class_counts_before_feature_filter": dict(sorted(train_class_counts.items())),
                "train_class_counts_after_feature_filter": dict(sorted(train_ready_by_class.items())),
            })
            if test_ready == 0:
                raise EXP025Error(f"{plan.fold_id}/{direction} has no feature-ready outer TEST records.")

    return {
        "experiment_id": EXPERIMENT_ID,
        "status": "PREFLIGHT_PASS",
        "scope": "Source manifest only; date-held-out cross-sensor proxy; no Target data/labels",
        "outer_folds": len(plans),
        "folds_per_pack": dict(sorted(pack_fold_counts.items())),
        "directions": [item[2] for item in DIRECTIONS],
        "seeds": list(SEEDS),
        "planned_fit_count": len(plans) * len(DIRECTIONS) * len(SEEDS),
        "outer_test_label_accessed": False,
        "cache_run_fingerprint": cache_manifest.get("run_fingerprint"),
        "cache_path": str(cache_dir),
        "fixed_training_budget": {
            "epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
            "selection": "fixed 30 epochs in all Packs; no outer TEST early stopping or model selection",
        },
        "folds": fold_rows,
    }


def experiment_input_fingerprint(
    *,
    cache_manifest: Mapping[str, Any],
    fold_path: Path,
    script_path: Path,
    preregistration_path: Path,
) -> tuple[str, dict[str, Any]]:
    components = {
        "experiment_id": EXPERIMENT_ID,
        "cache_run_fingerprint": cache_manifest["run_fingerprint"],
        "fold_assignments_sha256": sha256_file(fold_path),
        "preregistration_sha256": sha256_file(preregistration_path),
        "runner_sha256": sha256_file(script_path),
        "training_py_sha256": sha256_file(ROOT / "src/torch_native/training.py"),
        "model_py_sha256": sha256_file(ROOT / "src/torch_native/model.py"),
        "normalization_py_sha256": sha256_file(ROOT / "src/torch_native/normalization.py"),
        "contracts_py_sha256": sha256_file(ROOT / "src/torch_native/contracts.py"),
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "fixed_epochs": FIXED_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "seeds": list(SEEDS),
        "packs": list(PACKS),
        "directions": [item[2] for item in DIRECTIONS],
        "outer_split": "existing fold_assignments.csv; outer test by Pack and measurement_date",
        "feature_policy": "PT-005 cache; source TRAIN normalizer only; no target-batch adaptation",
    }
    return canonical_sha256(components), components


def read_run_prediction_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def make_run_id(plan: OuterFold, direction: str, seed: int) -> str:
    return f"{plan.pack}__{plan.test_date}__{direction}__seed{seed}"


def predict_one_run(
    plan: OuterFold,
    *,
    source_sensor: str,
    target_sensor: str,
    direction: str,
    seed: int,
    features: Mapping[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]],
    output_dir: Path,
    input_fingerprint: str,
    preprocessing_version: str,
    threads: int,
) -> dict[str, Any]:
    run_id = make_run_id(plan, direction, seed)
    prediction_path = output_dir / "predictions" / f"{run_id}.csv"
    metadata_path = output_dir / "run_metadata" / f"{run_id}.json"

    if prediction_path.exists() or metadata_path.exists():
        if not (prediction_path.is_file() and metadata_path.is_file()):
            raise EXP025Error(f"Incomplete existing run artifacts for {run_id}; inspect before resume.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("input_fingerprint") != input_fingerprint:
            raise EXP025Error(f"Input fingerprint changed for saved run {run_id}.")
        actual_hash = sha256_file(prediction_path)
        if actual_hash != metadata.get("prediction_sha256"):
            raise EXP025Error(f"Saved prediction hash mismatch for {run_id}.")
        return metadata

    train_features: list[torch.Tensor] = []
    train_masks: list[torch.Tensor] = []
    train_labels: list[str] = []
    train_ids: list[str] = []
    for sample_id, class_label in zip(plan.train_ids, plan.train_labels, strict=True):
        item = features.get((plan.pack, sample_id, source_sensor))
        if item is None:
            continue
        feature_tensor, mask_tensor = item
        train_ids.append(sample_id)
        train_labels.append(class_label)
        train_features.append(feature_tensor)
        train_masks.append(mask_tensor)
    if not train_features:
        raise EXP025Error(f"No usable Source TRAIN tensors for {run_id}.")
    classes = pack_class_order(plan.pack)
    encoded_train = encode_labels(train_labels, classes)
    observed = set(train_labels)
    if observed != set(classes):
        raise EXP025Error(f"{run_id} source training data lacks all seven classes.")

    test_features: list[torch.Tensor] = []
    test_masks: list[torch.Tensor] = []
    test_ids: list[str] = []
    for sample_id in plan.test_ids:
        item = features.get((plan.pack, sample_id, target_sensor))
        if item is None:
            continue
        feature_tensor, mask_tensor = item
        test_ids.append(sample_id)
        test_features.append(feature_tensor)
        test_masks.append(mask_tensor)
    if not test_features:
        raise EXP025Error(f"No usable outer TEST tensors for {run_id}.")

    train_x = torch.stack(train_features, dim=0).contiguous()
    train_mask = torch.stack(train_masks, dim=0).contiguous()
    test_x = torch.stack(test_features, dim=0).contiguous()
    test_mask = torch.stack(test_masks, dim=0).contiguous()

    config = TrainingConfig(
        max_epochs=FIXED_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        dropout=DROPOUT,
        patience=6,
        min_delta=0.0,
        seed=seed,
    )
    trained = train_source_model(
        train_x,
        encoded_train,
        pack=plan.pack,
        class_order=classes,
        sensor=source_sensor,
        preprocessing_version=preprocessing_version,
        config=config,
        feature_mask=train_mask,
        device="cpu",
    )
    normalized_test = apply_normalizer(
        test_x,
        trained.normalizer,
        feature_mask=test_mask,
    )
    predicted = predict_classes(trained.model, normalized_test, feature_mask=test_mask)
    pred_values = [int(value) for value in predicted.tolist()]

    prediction_rows = [
        {
            "run_id": run_id,
            "pack": plan.pack,
            "fold_id": plan.fold_id,
            "test_date": plan.test_date,
            "direction": direction,
            "seed": seed,
            "source_sensor": source_sensor,
            "test_sensor": target_sensor,
            "sample_id": sample_id,
            "pred_index": pred_index,
        }
        for sample_id, pred_index in zip(test_ids, pred_values, strict=True)
    ]
    prediction_rows.sort(key=lambda row: row["sample_id"])
    atomic_write_csv(
        prediction_path,
        (
            "run_id", "pack", "fold_id", "test_date", "direction", "seed",
            "source_sensor", "test_sensor", "sample_id", "pred_index",
        ),
        prediction_rows,
    )
    prediction_hash = sha256_file(prediction_path)
    metadata = {
        "experiment_id": EXPERIMENT_ID,
        "input_fingerprint": input_fingerprint,
        "run_id": run_id,
        "pack": plan.pack,
        "fold_id": plan.fold_id,
        "test_date": plan.test_date,
        "direction": direction,
        "seed": seed,
        "source_sensor": source_sensor,
        "test_sensor": target_sensor,
        "source_train_ids_in_manifest": len(plan.train_ids),
        "source_train_ids_used": len(train_ids),
        "source_train_excluded_not_ready": len(plan.train_ids) - len(train_ids),
        "source_train_class_counts": dict(sorted(Counter(train_labels).items())),
        "outer_test_ids_in_manifest": len(plan.test_ids),
        "outer_test_ids_predicted": len(test_ids),
        "outer_test_ids_excluded_not_ready": len(plan.test_ids) - len(test_ids),
        "test_ids_sha256": canonical_sha256(sorted(test_ids)),
        "prediction_rows": len(prediction_rows),
        "prediction_sha256": prediction_hash,
        "epochs_run": len(trained.history),
        "best_epoch": trained.best_epoch,
        "best_validation_balanced_accuracy": None,
        "normalizer_fit_scope": "source TRAIN only",
        "outer_test_labels_accessed": False,
        "training_config": {
            "max_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
            "seed": seed,
        },
    }
    atomic_write_json(metadata_path, metadata)
    return metadata


def create_prediction_lock(output_dir: Path, input_fingerprint: str, expected_run_ids: Sequence[str]) -> dict[str, Any]:
    run_files: list[dict[str, Any]] = []
    total_rows = 0
    for run_id in expected_run_ids:
        prediction_path = output_dir / "predictions" / f"{run_id}.csv"
        metadata_path = output_dir / "run_metadata" / f"{run_id}.json"
        if not prediction_path.is_file() or not metadata_path.is_file():
            raise EXP025Error(f"Missing prediction run artifacts for {run_id}.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("input_fingerprint") != input_fingerprint:
            raise EXP025Error(f"Run input fingerprint mismatch for {run_id}.")
        digest = sha256_file(prediction_path)
        if digest != metadata.get("prediction_sha256"):
            raise EXP025Error(f"Prediction digest mismatch for {run_id}.")
        rows = read_run_prediction_csv(prediction_path)
        if len(rows) != int(metadata.get("prediction_rows", -1)):
            raise EXP025Error(f"Prediction row-count mismatch for {run_id}.")
        total_rows += len(rows)
        run_files.append({
            "run_id": run_id,
            "path": str(prediction_path.relative_to(output_dir)).replace("\\", "/"),
            "sha256": digest,
            "rows": len(rows),
        })
    lock = {
        "experiment_id": EXPERIMENT_ID,
        "input_fingerprint": input_fingerprint,
        "prediction_file_count": len(run_files),
        "prediction_row_count": total_rows,
        "run_files": run_files,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_labels_accessed": False,
        "lock_status": "PREDICTIONS_FIXED_AND_HASHED",
    }
    lock["lock_sha256"] = canonical_sha256(lock)
    atomic_write_json(output_dir / "predictions_lock.json", lock)
    return lock


def verify_prediction_lock(output_dir: Path, expected_fingerprint: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    path = output_dir / "predictions_lock.json"
    if not path.is_file():
        raise EXP025Error("Prediction lock not found; score phase is forbidden.")
    lock = json.loads(path.read_text(encoding="utf-8"))
    lock_sha = lock.pop("lock_sha256", None)
    if lock.get("input_fingerprint") != expected_fingerprint:
        raise EXP025Error("Prediction lock belongs to a different experiment input fingerprint.")
    if canonical_sha256(lock) != lock_sha:
        raise EXP025Error("Prediction lock JSON content hash mismatch.")
    all_rows: list[dict[str, str]] = []
    for item in lock["run_files"]:
        prediction_path = (output_dir / Path(item["path"])).resolve()
        prediction_path.relative_to(output_dir.resolve())
        if not prediction_path.is_file() or sha256_file(prediction_path) != item["sha256"]:
            raise EXP025Error(f"Locked prediction file is missing or changed: {item['path']}")
        rows = read_run_prediction_csv(prediction_path)
        if len(rows) != int(item["rows"]):
            raise EXP025Error(f"Locked prediction row count changed: {item['path']}")
        all_rows.extend(rows)
    lock["lock_sha256"] = lock_sha
    return lock, all_rows


def score_locked_predictions(
    output_dir: Path,
    *,
    input_fingerprint: str,
    measurement_manifest: Path,
) -> dict[str, Any]:
    lock, rows = verify_prediction_lock(output_dir, input_fingerprint)
    sample_ids = {row["sample_id"] for row in rows}
    if not sample_ids:
        raise EXP025Error("No locked predictions are available for scoring.")

    # This is the first point in the program that reads outer TEST class labels.
    source_labels = read_source_measurement_rows(
        measurement_manifest,
        expected_source_ids=sample_ids,
    )
    label_by_id = {row["sample_id"]: row["run_type"] for row in source_labels}
    if set(label_by_id) != sample_ids:
        raise EXP025Error("Post-hash Source TEST label key coverage mismatch.")

    predictions_by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        predictions_by_run[row["run_id"]].append(row)

    metrics_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    invalid_runs: list[str] = []
    for run_id in sorted(predictions_by_run):
        run_rows = sorted(predictions_by_run[run_id], key=lambda row: row["sample_id"])
        packs = {row["pack"] for row in run_rows}
        if len(packs) != 1:
            raise EXP025Error(f"Run {run_id} contains multiple Packs.")
        pack = next(iter(packs))
        class_order = pack_class_order(pack)
        y_true = encode_labels([f"{pack}::{label_by_id[row['sample_id']]}" for row in run_rows], class_order)
        y_pred = torch.tensor([int(row["pred_index"]) for row in run_rows], dtype=torch.int64)
        metric = compute_classification_metrics(
            y_true,
            y_pred,
            require_all_true_classes=False,
        )
        confusion = metric.confusion_matrix
        support = confusion.sum(dim=1)
        recall = metric.per_class_recall
        precision = metric.per_class_precision
        f1_values = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
        all_classes_present = bool((support > 0).all().item())
        if not all_classes_present:
            invalid_runs.append(run_id)
        common = run_rows[0]
        metrics_rows.append({
            "run_id": run_id,
            "pack": pack,
            "fold_id": common["fold_id"],
            "test_date": common["test_date"],
            "direction": common["direction"],
            "seed": int(common["seed"]),
            "n_test": len(run_rows),
            "all_seven_true_classes_present": all_classes_present,
            "balanced_accuracy_7class": float(metric.balanced_accuracy.item()),
            "macro_f1_7class": float(f1_values.mean().item()),
            "macro_precision_7class": float(metric.precision_macro.item()),
            "macro_recall_7class": float(metric.recall_macro.item()),
            "confusion_matrix": json.dumps(confusion.tolist(), separators=(",", ":")),
            "class_support": json.dumps([int(x) for x in support.tolist()], separators=(",", ":")),
            "per_class_recall": json.dumps([round(float(x), 8) for x in recall.tolist()], separators=(",", ":")),
        })
        for index, class_label in enumerate(class_order):
            class_rows.append({
                "run_id": run_id,
                "pack": pack,
                "fold_id": common["fold_id"],
                "test_date": common["test_date"],
                "direction": common["direction"],
                "seed": int(common["seed"]),
                "class_label": class_label,
                "support": int(support[index].item()),
                "recall": float(recall[index].item()),
                "precision": float(precision[index].item()),
                "f1": float(f1_values[index].item()),
            })

    metrics_rows.sort(key=lambda row: (PACKS.index(row["pack"]), row["test_date"], row["direction"], row["seed"]))
    class_rows.sort(key=lambda row: (PACKS.index(row["pack"]), row["test_date"], row["direction"], row["seed"], row["class_label"]))
    metrics_dir = output_dir / "metrics"
    atomic_write_csv(
        metrics_dir / "exp025_run_metrics.csv",
        (
            "run_id", "pack", "fold_id", "test_date", "direction", "seed", "n_test",
            "all_seven_true_classes_present", "balanced_accuracy_7class", "macro_f1_7class",
            "macro_precision_7class", "macro_recall_7class", "confusion_matrix",
            "class_support", "per_class_recall",
        ),
        metrics_rows,
    )
    atomic_write_csv(
        metrics_dir / "exp025_per_class_metrics.csv",
        ("run_id", "pack", "fold_id", "test_date", "direction", "seed", "class_label", "support", "recall", "precision", "f1"),
        class_rows,
    )

    context_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    context_macro_f1: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in metrics_rows:
        if row["all_seven_true_classes_present"]:
            context_values[(row["pack"], row["direction"])].append(float(row["balanced_accuracy_7class"]))
            context_macro_f1[(row["pack"], row["direction"])].append(float(row["macro_f1_7class"]))
    context_summary = []
    for pack in PACKS:
        for _, _, direction in DIRECTIONS:
            key = (pack, direction)
            values = context_values.get(key, [])
            f1_values = context_macro_f1.get(key, [])
            context_summary.append({
                "pack": pack,
                "direction": direction,
                "valid_run_count": len(values),
                "balanced_accuracy_mean": statistics.mean(values) if values else None,
                "balanced_accuracy_stdev": statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None),
                "macro_f1_mean": statistics.mean(f1_values) if f1_values else None,
            })
    valid_context_means = [
        row["balanced_accuracy_mean"] for row in context_summary
        if row["balanced_accuracy_mean"] is not None
    ]
    all_contexts_complete = len(valid_context_means) == 8
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "status": "SCORED_DIAGNOSTIC" if not invalid_runs and all_contexts_complete else "INCOMPLETE_OR_UNSCORABLE",
        "prediction_lock_sha256": lock["lock_sha256"],
        "prediction_file_count": lock["prediction_file_count"],
        "prediction_row_count": lock["prediction_row_count"],
        "scored_run_count": len(metrics_rows),
        "all_seven_true_classes_present_in_every_run": not invalid_runs,
        "runs_missing_one_or_more_true_classes": invalid_runs,
        "pack_direction_contexts": context_summary,
        "equal_weight_mean_of_8_pack_direction_contexts_bacc": statistics.mean(valid_context_means) if all_contexts_complete else None,
        "mean_across_valid_run_rows_bacc": statistics.mean(
            [float(row["balanced_accuracy_7class"]) for row in metrics_rows]
        ) if metrics_rows else None,
        "interpretation": (
            "Source-derived cross-sensor, date-held-out validation proxy. "
            "Not the official Target BACC, not an untouched independent test, and not a competition aggregate."
        ),
        "target_data_or_labels_accessed": False,
        "source_outer_test_labels_accessed_after_prediction_lock": True,
        "production_changed": False,
        "invalid_runs": invalid_runs,
    }
    atomic_write_json(metrics_dir / "exp025_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "predict", "score", "all"), default="preflight")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--fold-assignments", type=Path, default=DEFAULT_FOLD_ASSIGNMENTS)
    parser.add_argument("--measurement-manifest", type=Path, default=DEFAULT_MEASUREMENT_MANIFEST)
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREGISTRATION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-runs", type=int, default=0, help="Bounded smoke limit; 0 means all 72 runs.")
    parser.add_argument("--no-verify-cache-hashes", action="store_true", help="Only for a bounded diagnostic smoke; never for the registered full run.")
    args = parser.parse_args()

    try:
        if args.threads < 1:
            raise ValueError("--threads must be >= 1.")
        torch.set_num_threads(args.threads)
        cache_dir = args.cache_dir.expanduser().resolve()
        fold_path = args.fold_assignments.expanduser().resolve()
        manifest_path = args.measurement_manifest.expanduser().resolve()
        preregistration_path = args.preregistration.expanduser().resolve()
        output_dir = args.out.expanduser().resolve()
        if not preregistration_path.is_file():
            raise EXP025Error(f"Preregistration file not found: {preregistration_path}")

        cache_manifest_path = cache_dir / "run_manifest.json"
        if not cache_manifest_path.is_file():
            raise EXP025Error(f"PT-005 cache manifest missing: {cache_manifest_path}")
        cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
        if cache_manifest.get("source_file_tasks") != 5736:
            raise EXP025Error("Unexpected PT-005 Source cache task count.")
        if cache_manifest.get("preprocessing") != "PT-005 paired V-cycle v2; independent per-phase native cadence; no resampling":
            raise EXP025Error("Unexpected PT-005 cache preprocessing identity.")

        plans = read_outer_folds(fold_path)
        records = read_cache_records(cache_dir)
        preflight = build_preflight_report(
            plans,
            records,
            cache_manifest=cache_manifest,
            cache_dir=cache_dir,
        )
        input_fingerprint, fingerprint_components = experiment_input_fingerprint(
            cache_manifest=cache_manifest,
            fold_path=fold_path,
            script_path=Path(__file__).resolve(),
            preregistration_path=preregistration_path,
        )
        preflight["input_fingerprint"] = input_fingerprint
        preflight["preregistration_path"] = str(preregistration_path)
        preflight["fingerprint_components"] = fingerprint_components
        preflight["cache_records"] = len(records)
        preflight["prediction_rows_expected_before_feature_rejections"] = sum(
            len(plan.test_ids) for plan in plans
        ) * len(DIRECTIONS) * len(SEEDS)
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output_dir / "preflight_report.json", preflight)
        print(json.dumps(preflight, ensure_ascii=False, indent=2), flush=True)

        if args.stage == "preflight":
            return 0
        if args.max_runs and args.max_runs < 1:
            raise ValueError("--max-runs must be >= 1.")

        if args.stage in {"predict", "all"}:
            run_manifest_path = output_dir / "run_manifest.json"
            run_manifest = {
                "experiment_id": EXPERIMENT_ID,
                "input_fingerprint": input_fingerprint,
                "fingerprint_components": fingerprint_components,
                "cache_dir": str(cache_dir),
                "cache_run_fingerprint": cache_manifest["run_fingerprint"],
                "planned_runs": len(plans) * len(DIRECTIONS) * len(SEEDS),
                "outer_fold_count": len(plans),
                "direction_count": len(DIRECTIONS),
                "seed_count": len(SEEDS),
                "fixed_training_budget": preflight["fixed_training_budget"],
                "outer_test_label_accessed": False,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if run_manifest_path.exists():
                existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
                if existing.get("input_fingerprint") != input_fingerprint:
                    raise EXP025Error("Existing EXP-025 output belongs to different inputs/configuration.")
            else:
                if any(output_dir.iterdir()):
                    permitted = {"preflight_report.json"}
                    unexpected = [item.name for item in output_dir.iterdir() if item.name not in permitted]
                    if unexpected:
                        raise EXP025Error(f"Output directory contains unexpected files: {unexpected}")
                atomic_write_json(run_manifest_path, run_manifest)

            features = load_feature_cache(
                cache_dir,
                expected_run_fingerprint=str(cache_manifest["run_fingerprint"]),
                task_records=records,
                verify_hashes=not args.no_verify_cache_hashes,
            )
            print(json.dumps({"event": "cache_loaded", "feature_ready_tensors": len(features)}), flush=True)

            run_specs = [
                (plan, source_sensor, target_sensor, direction, seed)
                for plan in plans
                for source_sensor, target_sensor, direction in DIRECTIONS
                for seed in SEEDS
            ]
            if args.max_runs:
                run_specs = run_specs[:args.max_runs]
            run_metadata = []
            for index, (plan, source_sensor, target_sensor, direction, seed) in enumerate(run_specs, start=1):
                started = time.perf_counter()
                metadata = predict_one_run(
                    plan,
                    source_sensor=source_sensor,
                    target_sensor=target_sensor,
                    direction=direction,
                    seed=seed,
                    features=features,
                    output_dir=output_dir,
                    input_fingerprint=input_fingerprint,
                    preprocessing_version=(
                        f"pt005_paired_vcycle_pipeline_v2:"
                        f"{cache_manifest['fingerprint_components']['pt005_config_fingerprint'][:16]}"
                    ),
                    threads=args.threads,
                )
                run_metadata.append(metadata)
                print(json.dumps({
                    "event": "run_complete",
                    "run": index,
                    "run_total_in_this_invocation": len(run_specs),
                    "run_id": metadata["run_id"],
                    "prediction_rows": metadata["prediction_rows"],
                    "epochs": metadata["epochs_run"],
                    "elapsed_s": round(time.perf_counter() - started, 2),
                }), flush=True)

            if args.max_runs:
                print("SMOKE_LIMIT_REACHED: prediction lock and scoring intentionally not created.", flush=True)
                return 0

            expected_run_ids = [
                make_run_id(plan, direction, seed)
                for plan in plans
                for _, _, direction in DIRECTIONS
                for seed in SEEDS
            ]
            create_prediction_lock(output_dir, input_fingerprint, expected_run_ids)
            print("PREDICTIONS_FIXED_AND_HASHED", flush=True)

        if args.stage in {"score", "all"}:
            if args.max_runs:
                raise EXP025Error("Scoring is forbidden for --max-runs smoke output.")
            summary = score_locked_predictions(
                output_dir,
                input_fingerprint=input_fingerprint,
                measurement_manifest=manifest_path,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
