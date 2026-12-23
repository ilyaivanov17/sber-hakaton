"""Unified P7 inference modes (M0 strict, M2 unlabeled batch, M3 one-analyte few-shot).

Reuses the existing checkpoint/model/normalizer infrastructure and the
leakage-safe helpers in adaptation_protocol. Target labels are never read here;
M3 receives only explicitly supplied calibration labels for one known analyte.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from src.torch_native.adaptation_protocol import (
    CALIBRATION_ANALYTES,
    align_target_to_source,
    target_batch_statistics,
)
from src.torch_native.checkpoint_inference import predict_with_loaded_checkpoint
from src.torch_native.model import predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.training import TrainingResult

SUPPORTED_MODES = ("M0", "M2", "M3")


@dataclass(frozen=True)
class ModeInferenceResult:
    mode: str
    predicted_ids: tuple[str, ...]
    predicted_class_indices: torch.Tensor
    evaluation_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    calibration_analyte: str | None
    batch_statistics_rows: int
    class_order: tuple[str, ...]
    metadata: dict[str, Any]


def validate_mode_inputs(
    features: torch.Tensor,
    feature_mask: torch.Tensor,
    sample_ids: Sequence[str],
    *,
    mode: str,
    calibration_labels: Mapping[str, str] | None,
    calibration_analyte: str | None,
) -> tuple[str, dict[str, str]]:
    """Validate common inputs and M3 calibration-label contract without target-label reads."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"mode must be one of {SUPPORTED_MODES}.")
    if not isinstance(features, torch.Tensor) or not isinstance(feature_mask, torch.Tensor):
        raise TypeError("features and feature_mask must be torch tensors.")
    if features.ndim != 3 or tuple(features.shape[1:]) != (36, 100):
        raise ValueError("features must have shape [N, 36, 100].")
    if feature_mask.ndim != 4 or tuple(feature_mask.shape[1:]) != (2, 17, 100):
        raise ValueError("feature_mask must have shape [N, 2, 17, 100].")
    if int(features.shape[0]) != int(feature_mask.shape[0]) or int(features.shape[0]) != len(sample_ids):
        raise ValueError("features, feature_mask and sample_ids must share batch size.")
    ids = tuple(sample_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be unique.")
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in ids):
        raise ValueError("sample_ids must be non-empty strings.")
    if mode in ("M0", "M2"):
        if calibration_labels is not None:
            raise ValueError(f"{mode} does not accept calibration labels.")
        return mode, {}
    # M3: only one explicitly declared known analyte is allowed.
    if calibration_labels is None:
        raise ValueError("M3 requires explicit calibration labels for one known analyte.")
    if calibration_analyte not in CALIBRATION_ANALYTES:
        raise ValueError(
            f"calibration_analyte must be one of {CALIBRATION_ANALYTES}; got {calibration_analyte!r}."
        )
    labels = dict(calibration_labels)
    if not labels:
        raise ValueError("M3 calibration manifest is empty.")
    if len(labels) != len(calibration_labels):
        raise ValueError("M3 calibration labels contain duplicate sample IDs.")
    id_set = set(ids)
    for sample_id, class_name in labels.items():
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("Calibration sample_id must be a non-empty string.")
        if sample_id not in id_set:
            raise ValueError(f"Calibration sample {sample_id!r} is not present in the target batch.")
        if class_name != calibration_analyte:
            raise ValueError(
                "M3 supports exactly one known calibration analyte: "
                f"expected all labels {calibration_analyte!r}, got {class_name!r} for {sample_id!r}."
            )
    return mode, labels


def run_mode_inference(
    result: TrainingResult,
    features: torch.Tensor,
    feature_mask: torch.Tensor,
    sample_ids: Sequence[str],
    *,
    mode: str = "M0",
    calibration_labels: Mapping[str, str] | None = None,
    calibration_analyte: str | None = None,
) -> ModeInferenceResult:
    """Run M0, M2 or M3 using only features/masks and explicit M3 calibration labels."""
    if not isinstance(result, TrainingResult):
        raise TypeError("result must be a TrainingResult.")
    mode, labels = validate_mode_inputs(
        features,
        feature_mask,
        sample_ids,
        mode=mode,
        calibration_labels=calibration_labels,
        calibration_analyte=calibration_analyte,
    )
    ids = tuple(sample_ids)
    model_device = next(result.model.parameters()).device
    device_features = features.to(device=model_device)
    device_masks = feature_mask.to(device=model_device)
    class_order = tuple(result.class_order)
    if mode == "M0":
        prediction = predict_with_loaded_checkpoint(
            result,
            device_features,
            device_masks,
            sample_ids=ids,
        )
        return ModeInferenceResult(
            mode="M0",
            predicted_ids=ids,
            predicted_class_indices=prediction.predicted_class_indices.cpu(),
            evaluation_ids=ids,
            calibration_ids=(),
            calibration_analyte=None,
            batch_statistics_rows=0,
            class_order=class_order,
            metadata={
                "mode": "M0",
                "strict_zero_shot": True,
                "target_statistics_used": False,
                "calibration_labels_used": False,
                "target_batch_statistics_rows": 0,
            },
        )
    if mode == "M2":
        all_indices = list(range(len(ids)))
        stats = target_batch_statistics(device_features, device_masks, all_indices)
        aligned = align_target_to_source(
            device_features, device_masks, stats, result.normalizer
        )
        normalized = apply_normalizer(
            aligned, result.normalizer, feature_mask=device_masks
        )
        predictions = predict_classes(
            result.model, normalized, feature_mask=device_masks
        ).detach().to(device="cpu")
        return ModeInferenceResult(
            mode="M2",
            predicted_ids=ids,
            predicted_class_indices=predictions,
            evaluation_ids=ids,
            calibration_ids=(),
            calibration_analyte=None,
            batch_statistics_rows=len(ids),
            class_order=class_order,
            metadata={
                "mode": "M2",
                "strict_zero_shot": False,
                "transductive_target_batch": True,
                "target_statistics_used": True,
                "target_statistics_source": "unlabeled target batch features/masks only",
                "calibration_labels_used": False,
                "target_batch_statistics_rows": len(ids),
            },
        )
    calibration_ids = tuple(sample_id for sample_id in ids if sample_id in labels)
    evaluation_ids = tuple(sample_id for sample_id in ids if sample_id not in labels)
    if not calibration_ids:
        raise ValueError("M3 has no calibration rows in the target batch.")
    if not evaluation_ids:
        raise ValueError("M3 calibration covers the whole target batch; no evaluation rows remain.")
    if set(calibration_ids) & set(evaluation_ids):
        raise ValueError("Calibration and evaluation IDs overlap.")
    index_by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    calibration_indices = [index_by_id[sample_id] for sample_id in calibration_ids]
    evaluation_indices = [index_by_id[sample_id] for sample_id in evaluation_ids]
    stats = target_batch_statistics(device_features, device_masks, calibration_indices)
    evaluation_index_tensor = torch.tensor(evaluation_indices, dtype=torch.long, device=model_device)
    evaluation_features = device_features.index_select(0, evaluation_index_tensor)
    evaluation_masks = device_masks.index_select(0, evaluation_index_tensor)
    aligned = align_target_to_source(
        evaluation_features, evaluation_masks, stats, result.normalizer
    )
    normalized = apply_normalizer(
        aligned, result.normalizer, feature_mask=evaluation_masks
    )
    predictions = predict_classes(
        result.model, normalized, feature_mask=evaluation_masks
    ).detach().to(device="cpu")
    return ModeInferenceResult(
        mode="M3",
        predicted_ids=evaluation_ids,
        predicted_class_indices=predictions,
        evaluation_ids=evaluation_ids,
        calibration_ids=calibration_ids,
        calibration_analyte=str(calibration_analyte),
        batch_statistics_rows=len(calibration_ids),
        class_order=class_order,
        metadata={
            "mode": "M3",
            "strict_zero_shot": False,
            "transductive_target_batch": False,
            "target_statistics_used": True,
            "target_statistics_source": "explicit one-analyte calibration rows only",
            "calibration_labels_used": True,
            "calibration_analyte": str(calibration_analyte),
            "calibration_ids": list(calibration_ids),
            "evaluation_ids": list(evaluation_ids),
            "target_batch_statistics_rows": len(calibration_ids),
            "calibration_rows_excluded_from_evaluation": True,
        },
    )


__all__ = [
    "ModeInferenceResult",
    "SUPPORTED_MODES",
    "run_mode_inference",
    "validate_mode_inputs",
]
