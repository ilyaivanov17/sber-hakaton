"""Leakage-aware feature batch loading for one outer transfer fold."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import torch

from src.torch_native.contracts import (
    CLASS_COUNT,
    NoFeatureSupportError,
    encode_labels,
    validate_feature_batch,
    validate_feature_mask_batch,
    validate_label_tensor,
)
from src.torch_native.folds import FoldPlan
from src.torch_native.io import load_sensor_feature_record


@dataclass(frozen=True)
class SourceTrainBatch:
    """Selected-sensor source TRAIN features, masks and labels aligned to sample_ids."""

    sample_ids: tuple[str, ...]
    class_labels: tuple[str, ...]
    features: torch.Tensor
    feature_masks: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class TargetTestBatch:
    """Selected-sensor target TEST features/masks; deliberately contains no labels."""

    sample_ids: tuple[str, ...]
    features: torch.Tensor
    feature_masks: torch.Tensor


def _required_text(row: Mapping[str, Any], field: str, sample_id: str) -> str:
    try:
        value = row[field]
    except KeyError as exc:
        raise ValueError(
            f"Feature manifest row for {sample_id!r} is missing {field!r}."
        ) from exc
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Feature manifest field {field!r} for {sample_id!r} must be non-empty."
        )
    return value.strip()


def _validate_sensor(sensor: str) -> str:
    if not isinstance(sensor, str) or sensor.strip().upper() not in {"A", "B"}:
        raise ValueError("sensor must be 'A' or 'B'.")
    return sensor.strip().upper()


def _validate_plan(fold_plan: FoldPlan) -> None:
    if not isinstance(fold_plan, FoldPlan):
        raise TypeError("fold_plan must be a FoldPlan.")
    if not fold_plan.pack or not fold_plan.fold_id or not fold_plan.test_date:
        raise ValueError("FoldPlan identity fields must be non-empty.")
    try:
        parsed = date.fromisoformat(fold_plan.test_date)
    except ValueError as exc:
        raise ValueError("FoldPlan test_date must use YYYY-MM-DD.") from exc
    if parsed.isoformat() != fold_plan.test_date:
        raise ValueError("FoldPlan test_date must use YYYY-MM-DD.")
    if fold_plan.fold_id != f"{fold_plan.pack}_leave_date_{fold_plan.test_date}":
        raise ValueError("FoldPlan fold_id does not match Pack/test_date.")
    if not fold_plan.train_sample_ids or not fold_plan.test_sample_ids:
        raise ValueError("FoldPlan must contain non-empty TRAIN and TEST partitions.")
    if len(fold_plan.train_sample_ids) != len(fold_plan.train_class_labels):
        raise ValueError("FoldPlan TRAIN sample IDs and labels must be aligned.")
    if len(set(fold_plan.train_sample_ids)) != len(fold_plan.train_sample_ids):
        raise ValueError("FoldPlan contains duplicate TRAIN sample IDs.")
    if len(set(fold_plan.test_sample_ids)) != len(fold_plan.test_sample_ids):
        raise ValueError("FoldPlan contains duplicate TEST sample IDs.")
    if set(fold_plan.train_sample_ids).intersection(fold_plan.test_sample_ids):
        raise ValueError("FoldPlan TRAIN and TEST partitions overlap.")


def _index_manifest_rows(
    feature_manifest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Index sample IDs only; do not inspect labels or either sensor path here."""
    if not feature_manifest_rows:
        raise ValueError("feature_manifest_rows must not be empty.")
    indexed: dict[str, Mapping[str, Any]] = {}
    for position, row in enumerate(feature_manifest_rows, start=2):
        if not isinstance(row, Mapping):
            raise TypeError(f"Feature manifest row {position} must be a mapping.")
        try:
            sample_id = row["sample_id"]
        except KeyError as exc:
            raise ValueError(
                f"Feature manifest row {position} is missing 'sample_id'."
            ) from exc
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(
                f"Feature manifest row {position} has an invalid sample_id."
            )
        sample_id = sample_id.strip()
        if sample_id in indexed:
            raise ValueError(f"Duplicate sample_id in feature manifest: {sample_id!r}.")
        indexed[sample_id] = row
    return indexed


def _load_partition(
    feature_root: str | Path,
    indexed_rows: Mapping[str, Mapping[str, Any]],
    *,
    sample_ids: tuple[str, ...],
    fold_plan: FoldPlan,
    sensor: str,
    expected_preprocessing_version: str,
    partition: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    sensor = _validate_sensor(sensor)
    if not isinstance(expected_preprocessing_version, str) or not expected_preprocessing_version.strip():
        raise ValueError("expected_preprocessing_version must be non-empty.")
    if partition not in {"TRAIN", "TEST"}:
        raise ValueError("partition must be TRAIN or TEST.")

    tensors: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    selected_path_field = f"feature_file_{sensor}"
    for sample_id in sample_ids:
        row = indexed_rows.get(sample_id)
        if row is None:
            raise ValueError(
                f"Sample {sample_id!r} from fold {partition} is absent from feature manifest."
            )

        pack = _required_text(row, "pack", sample_id)
        if pack != fold_plan.pack:
            raise ValueError(
                f"Pack mismatch for {sample_id!r}: expected {fold_plan.pack!r}, got {pack!r}."
            )

        measurement_date = _required_text(row, "measurement_date", sample_id)
        try:
            parsed_date = date.fromisoformat(measurement_date)
        except ValueError as exc:
            raise ValueError(
                f"Invalid measurement_date for sample {sample_id!r}."
            ) from exc
        if parsed_date.isoformat() != measurement_date:
            raise ValueError(
                f"measurement_date for sample {sample_id!r} must use YYYY-MM-DD."
            )
        expected_date = (
            fold_plan.test_date if partition == "TEST" else None
        )
        if partition == "TEST" and measurement_date != expected_date:
            raise ValueError(
                f"TEST sample {sample_id!r} is not from fold test_date {fold_plan.test_date}."
            )
        if partition == "TRAIN" and measurement_date == fold_plan.test_date:
            raise ValueError(
                f"TRAIN sample {sample_id!r} belongs to the held-out test_date."
            )

        status = _required_text(row, "status", sample_id).lower()
        if status == "no_feature_support":
            raise NoFeatureSupportError(
                f"Sample {sample_id!r} is marked no_feature_support and is not "
                "eligible for ML batches."
            )
        if status not in {"ok", "cached"}:
            raise ValueError(f"Invalid feature status {status!r} for {sample_id!r}.")

        preprocessing_version = _required_text(
            row,
            "preprocessing_version",
            sample_id,
        )
        if preprocessing_version != expected_preprocessing_version:
            raise ValueError(
                f"Preprocessing version mismatch for {sample_id!r}: expected "
                f"{expected_preprocessing_version!r}, got {preprocessing_version!r}."
            )
        _required_text(row, selected_path_field, sample_id)
        features_item, mask_item = load_sensor_feature_record(
            feature_root,
            row,
            sensor,
        )
        tensors.append(features_item)
        masks.append(mask_item)

    features = torch.stack(tensors, dim=0)
    feature_masks = torch.stack(masks, dim=0)
    validate_feature_batch(features, sample_ids=sample_ids, sensor=sensor)
    validate_feature_mask_batch(
        feature_masks,
        features=features,
        sample_ids=sample_ids,
        sensor=sensor,
        require_support=True,
    )
    return features, feature_masks


def load_source_train_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    fold_plan: FoldPlan,
    *,
    sensor: str,
    class_order: Sequence[str],
    expected_preprocessing_version: str,
) -> SourceTrainBatch:
    """Load one sensor's source TRAIN files and labels only from the FoldPlan.

    Manifest class_label values are never accessed. The source labels come from
    the parser-validated, ID-aligned FoldPlan.train_class_labels.
    """
    _validate_plan(fold_plan)
    sensor = _validate_sensor(sensor)
    classes = tuple(str(value).strip() for value in class_order)
    if len(classes) != CLASS_COUNT or len(set(classes)) != CLASS_COUNT:
        raise ValueError(f"class_order must contain {CLASS_COUNT} unique classes.")
    if any(not label or not label.startswith(f"{fold_plan.pack}::") for label in classes):
        raise ValueError("Every class_order label must be scoped to the fold Pack.")

    labels = encode_labels(fold_plan.train_class_labels, classes)
    validate_label_tensor(
        labels,
        class_count=CLASS_COUNT,
        expected_count=len(fold_plan.train_sample_ids),
        require_all_classes=True,
    )
    indexed = _index_manifest_rows(feature_manifest_rows)
    features, feature_masks = _load_partition(
        feature_root,
        indexed,
        sample_ids=fold_plan.train_sample_ids,
        fold_plan=fold_plan,
        sensor=sensor,
        expected_preprocessing_version=expected_preprocessing_version,
        partition="TRAIN",
    )
    return SourceTrainBatch(
        sample_ids=fold_plan.train_sample_ids,
        class_labels=fold_plan.train_class_labels,
        features=features,
        feature_masks=feature_masks,
        labels=labels,
    )


def load_target_test_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    fold_plan: FoldPlan,
    *,
    sensor: str,
    expected_preprocessing_version: str,
) -> TargetTestBatch:
    """Load a single selected target sensor for outer TEST IDs, with no labels.

    Only sample_id, Pack/date/status, preprocessing version, and the selected
    sensor path are inspected. No TRAIN tensor or opposite-sensor path is opened.
    """
    _validate_plan(fold_plan)
    sensor = _validate_sensor(sensor)
    indexed = _index_manifest_rows(feature_manifest_rows)
    features, feature_masks = _load_partition(
        feature_root,
        indexed,
        sample_ids=fold_plan.test_sample_ids,
        fold_plan=fold_plan,
        sensor=sensor,
        expected_preprocessing_version=expected_preprocessing_version,
        partition="TEST",
    )
    return TargetTestBatch(
        sample_ids=fold_plan.test_sample_ids,
        features=features,
        feature_masks=feature_masks,
    )
