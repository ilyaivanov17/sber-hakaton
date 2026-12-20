"""Single-fold source-only training followed by target-TEST-only inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from src.torch_native.contracts import CLASS_COUNT, validate_label_tensor
from src.torch_native.dataset import (
    load_source_train_batch,
    load_target_test_batch,
)
from src.torch_native.folds import FoldPlan
from src.torch_native.model import predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.training import TrainingConfig, TrainingResult, train_source_model


@dataclass(frozen=True)
class TransferInferenceResult:
    """Predictions and fit artifact for one source-to-target outer fold."""

    fold_id: str
    pack: str
    source_sensor: str
    target_sensor: str
    sample_ids: tuple[str, ...]
    predicted_class_indices: torch.Tensor
    training_result: TrainingResult


def run_transfer_inference(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    fold_plan: FoldPlan,
    *,
    class_order: Sequence[str],
    source_sensor: str,
    target_sensor: str,
    preprocessing_version: str,
    config: TrainingConfig = TrainingConfig(),
    device: torch.device | str | None = None,
) -> TransferInferenceResult:
    """Train on source TRAIN, then predict only target TEST for A->B or B->A.

    This deliberately does not accept target labels, target TRAIN features,
    validation labels, or a paired target sensor. The target TEST batch is
    loaded only after source-only fitting has completed.
    """
    if not isinstance(source_sensor, str) or not isinstance(target_sensor, str):
        raise TypeError("source_sensor and target_sensor must be strings.")
    source = source_sensor.strip().upper()
    target = target_sensor.strip().upper()
    if source not in {"A", "B"} or target not in {"A", "B"}:
        raise ValueError("source_sensor and target_sensor must be 'A' or 'B'.")
    if source == target:
        raise ValueError("Transfer inference requires different source and target sensors.")

    source_batch = load_source_train_batch(
        feature_root,
        feature_manifest_rows,
        fold_plan,
        sensor=source,
        class_order=class_order,
        expected_preprocessing_version=preprocessing_version,
    )
    training_result = train_source_model(
        source_batch.features,
        source_batch.labels,
        pack=fold_plan.pack,
        class_order=class_order,
        sensor=source,
        preprocessing_version=preprocessing_version,
        config=config,
        feature_mask=source_batch.feature_masks,
        device=device,
    )

    # Do not request target sensor TEST files until source-only fitting is complete.
    target_batch = load_target_test_batch(
        feature_root,
        feature_manifest_rows,
        fold_plan,
        sensor=target,
        expected_preprocessing_version=preprocessing_version,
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
    ).detach().to("cpu")
    validate_label_tensor(
        predictions,
        class_count=CLASS_COUNT,
        expected_count=len(target_batch.sample_ids),
    )

    return TransferInferenceResult(
        fold_id=fold_plan.fold_id,
        pack=fold_plan.pack,
        source_sensor=source,
        target_sensor=target,
        sample_ids=target_batch.sample_ids,
        predicted_class_indices=predictions,
        training_result=training_result,
    )
