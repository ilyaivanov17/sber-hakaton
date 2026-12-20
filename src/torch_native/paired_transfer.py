"""Paired zero-shot cross-sensor training and evaluation.

A paired sample ID intentionally appears in source TRAIN and target TEST roles:
the two records are different sensor files from the same synchronized physical
measurement. Pair IDs are used only for alignment/evaluation, never as model
inputs. Target features are loaded only after source-only fitting.
"""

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
    pack_class_order,
    validate_feature_batch,
    validate_feature_mask_batch,
    validate_label_tensor,
)
from src.torch_native.dataset import SourceTrainBatch, TargetTestBatch, _index_manifest_rows, _required_text, _validate_sensor
from src.torch_native.io import load_sensor_feature_record, validate_feature_manifest_rows
from src.torch_native.metrics import ClassificationMetrics, compute_classification_metrics
from src.torch_native.model import predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.training import TrainingConfig, TrainingResult, train_source_model


@dataclass(frozen=True)
class PairedTransferPlan:
    """Metadata-only plan for paired zero-shot transfer in one Pack/direction.

    sample_ids identify synchronized A/B measurement pairs. The same IDs are
    used for source TRAIN sensor files and target TEST sensor files. Only the
    source-side labels are stored; there is no target-label field.
    """

    pack: str
    source_sensor: str
    target_sensor: str
    sample_ids: tuple[str, ...]
    source_class_labels: tuple[str, ...]
    preprocessing_version: str
    excluded_dates: tuple[str, ...] = ()

    @property
    def plan_id(self) -> str:
        return f"{self.pack}_paired_zero_shot_{self.source_sensor}_to_{self.target_sensor}"

    @property
    def class_order(self) -> tuple[str, ...]:
        return pack_class_order(self.pack)


@dataclass(frozen=True)
class PairedTransferInferenceResult:
    """Target predictions only; target truth is deliberately not included."""

    plan_id: str
    pack: str
    source_sensor: str
    target_sensor: str
    sample_ids: tuple[str, ...]
    predicted_class_indices: torch.Tensor
    training_result: TrainingResult


def _validate_direction(source_sensor: str, target_sensor: str) -> tuple[str, str]:
    source = _validate_sensor(source_sensor)
    target = _validate_sensor(target_sensor)
    if source == target:
        raise ValueError("Paired transfer requires different source and target sensors.")
    return source, target


def build_paired_transfer_plan(
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    *,
    pack: str,
    source_sensor: str,
    target_sensor: str,
    expected_preprocessing_version: str,
    excluded_dates: Sequence[str] = (),
) -> PairedTransferPlan:
    """Build a reproducible pair-ID plan without opening feature tensors.

    Only rows with both sensor references are accepted by the current paired
    manifest schema. Date exclusions are explicit and Pack-local. The exact
    seven canonical Pack-scoped classes must all be represented.
    """
    if not isinstance(pack, str) or not pack.strip():
        raise ValueError("pack must be a non-empty string.")
    pack = pack.strip()
    source, target = _validate_direction(source_sensor, target_sensor)
    if not isinstance(expected_preprocessing_version, str) or not expected_preprocessing_version.strip():
        raise ValueError("expected_preprocessing_version must be non-empty.")
    preprocessing_version = expected_preprocessing_version.strip()

    canonical_excluded: list[str] = []
    for value in excluded_dates:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("excluded_dates entries must be non-empty ISO dates.")
        try:
            parsed = date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid excluded date {value!r}.") from exc
        if parsed.isoformat() != value.strip():
            raise ValueError(f"Excluded date {value!r} must use YYYY-MM-DD.")
        canonical_excluded.append(parsed.isoformat())
    excluded = tuple(sorted(set(canonical_excluded)))

    validated = validate_feature_manifest_rows(feature_manifest_rows)
    selected: list[dict[str, str]] = []
    for row in validated:
        if row["pack"] != pack:
            continue
        if row["measurement_date"] in excluded:
            continue
        if row["status"] == "no_feature_support":
            continue
        if row["preprocessing_version"] != preprocessing_version:
            raise ValueError(
                f"Preprocessing version mismatch for {row['sample_id']!r}: "
                f"expected {preprocessing_version!r}, got {row['preprocessing_version']!r}."
            )
        selected.append(row)

    if not selected:
        raise ValueError(f"No paired feature manifest rows remain for {pack!r}.")

    expected_order = pack_class_order(pack)
    expected_set = set(expected_order)
    unexpected = sorted({row["class_label"] for row in selected} - expected_set)
    observed = {row["class_label"] for row in selected}
    missing = sorted(expected_set - observed)
    if unexpected or missing:
        raise ValueError(
            f"{pack}: paired class coverage mismatch; missing={missing}, unexpected={unexpected}."
        )

    selected.sort(key=lambda row: row["sample_id"])
    sample_ids = tuple(row["sample_id"] for row in selected)
    labels = tuple(row["class_label"] for row in selected)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Paired transfer plan contains duplicate sample IDs.")
    return PairedTransferPlan(
        pack=pack,
        source_sensor=source,
        target_sensor=target,
        sample_ids=sample_ids,
        source_class_labels=labels,
        preprocessing_version=preprocessing_version,
        excluded_dates=excluded,
    )


def _load_plan_sensor_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
    sensor: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one sensor's files and masks for plan IDs without manifest labels."""
    indexed = _index_manifest_rows(feature_manifest_rows)
    tensors: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    sensor = _validate_sensor(sensor)
    path_field = f"feature_file_{sensor}"

    for sample_id in plan.sample_ids:
        row = indexed.get(sample_id)
        if row is None:
            raise ValueError(f"Paired sample {sample_id!r} is absent from feature manifest.")
        row_pack = _required_text(row, "pack", sample_id)
        if row_pack != plan.pack:
            raise ValueError(f"Pack mismatch for paired sample {sample_id!r}.")
        measurement_date = _required_text(row, "measurement_date", sample_id)
        try:
            parsed_date = date.fromisoformat(measurement_date)
        except ValueError as exc:
            raise ValueError(f"Invalid measurement date for paired sample {sample_id!r}.") from exc
        if parsed_date.isoformat() != measurement_date:
            raise ValueError(f"Measurement date for {sample_id!r} must use YYYY-MM-DD.")
        if measurement_date in plan.excluded_dates:
            raise ValueError(f"Excluded date found in paired plan sample {sample_id!r}.")
        status = _required_text(row, "status", sample_id).lower()
        if status == "no_feature_support":
            raise NoFeatureSupportError(
                f"Paired sample {sample_id!r} is marked no_feature_support and is "
                "not eligible for ML batches."
            )
        if status not in {"ok", "cached"}:
            raise ValueError(f"Invalid feature status {status!r} for {sample_id!r}.")
        row_version = _required_text(row, "preprocessing_version", sample_id)
        if row_version != plan.preprocessing_version:
            raise ValueError(f"Preprocessing version mismatch for {sample_id!r}.")
        _required_text(row, path_field, sample_id)
        features_item, mask_item = load_sensor_feature_record(
            feature_root,
            row,
            sensor,
        )
        tensors.append(features_item)
        masks.append(mask_item)

    batch = torch.stack(tensors, dim=0)
    batch_masks = torch.stack(masks, dim=0)
    validate_feature_batch(batch, sample_ids=plan.sample_ids, sensor=sensor)
    validate_feature_mask_batch(
        batch_masks,
        features=batch,
        sample_ids=plan.sample_ids,
        sensor=sensor,
        require_support=True,
    )
    return batch, batch_masks


def load_paired_source_train_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
) -> SourceTrainBatch:
    """Load only the source sensor's files and source-side labels."""
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    features, feature_masks = _load_plan_sensor_batch(
        feature_root, feature_manifest_rows, plan, plan.source_sensor
    )
    labels = encode_labels(plan.source_class_labels, plan.class_order)
    validate_label_tensor(
        labels,
        class_count=CLASS_COUNT,
        expected_count=len(plan.sample_ids),
        require_all_classes=True,
    )
    return SourceTrainBatch(
        sample_ids=plan.sample_ids,
        class_labels=plan.source_class_labels,
        features=features,
        feature_masks=feature_masks,
        labels=labels,
    )


def load_paired_target_test_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
) -> TargetTestBatch:
    """Load only target sensor tensors for the same pair IDs; no labels are returned."""
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    features, feature_masks = _load_plan_sensor_batch(
        feature_root, feature_manifest_rows, plan, plan.target_sensor
    )
    return TargetTestBatch(
        sample_ids=plan.sample_ids,
        features=features,
        feature_masks=feature_masks,
    )


def run_paired_transfer_inference(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
    *,
    config: TrainingConfig = TrainingConfig(),
    device: torch.device | str | None = None,
) -> PairedTransferInferenceResult:
    """Fit on source sensor only, then predict synchronized target sensor files.

    The exact same pair IDs appear in source TRAIN and target TEST because each
    ID denotes two sensor files from one physical measurement. Target tensors
    are not opened until source fitting finishes. The API accepts no target
    labels and no opposite-sensor paired features as model inputs.
    """
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    source_batch = load_paired_source_train_batch(
        feature_root, feature_manifest_rows, plan
    )
    training_result = train_source_model(
        source_batch.features,
        source_batch.labels,
        pack=plan.pack,
        class_order=plan.class_order,
        sensor=plan.source_sensor,
        preprocessing_version=plan.preprocessing_version,
        config=config,
        feature_mask=source_batch.feature_masks,
        device=device,
    )

    target_batch = load_paired_target_test_batch(
        feature_root, feature_manifest_rows, plan
    )
    model_device = next(training_result.model.parameters()).device
    target_features = target_batch.features.to(device=model_device)
    target_masks = target_batch.feature_masks.to(device=model_device)
    normalized_target = apply_normalizer(
        target_features,
        training_result.normalizer,
        feature_mask=target_masks,
    )
    predictions = predict_classes(
        training_result.model,
        normalized_target,
        feature_mask=target_masks,
    ).detach().to(device="cpu")
    validate_label_tensor(
        predictions,
        class_count=CLASS_COUNT,
        expected_count=len(plan.sample_ids),
    )

    return PairedTransferInferenceResult(
        plan_id=plan.plan_id,
        pack=plan.pack,
        source_sensor=plan.source_sensor,
        target_sensor=plan.target_sensor,
        sample_ids=target_batch.sample_ids,
        predicted_class_indices=predictions,
        training_result=training_result,
    )


def evaluate_paired_transfer_result(
    plan: PairedTransferPlan,
    result: PairedTransferInferenceResult,
) -> ClassificationMetrics:
    """Score paired target predictions after inference using source-pair truth.

    Each source label is the known analyte/air identity of the synchronized
    target measurement. This evaluator-only function is called after all target
    predictions are fixed; labels are never supplied to training or inference.
    """
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    if not isinstance(result, PairedTransferInferenceResult):
        raise TypeError("result must be a PairedTransferInferenceResult.")
    if (
        result.plan_id != plan.plan_id
        or result.pack != plan.pack
        or result.source_sensor != plan.source_sensor
        or result.target_sensor != plan.target_sensor
        or result.sample_ids != plan.sample_ids
    ):
        raise ValueError("Paired inference result identity does not match the evaluation plan.")
    y_true = encode_labels(plan.source_class_labels, plan.class_order)
    y_pred = result.predicted_class_indices
    if y_true.device != y_pred.device:
        y_true = y_true.to(y_pred.device)
    return compute_classification_metrics(
        y_true,
        y_pred,
        class_count=CLASS_COUNT,
        require_all_true_classes=True,
    )
