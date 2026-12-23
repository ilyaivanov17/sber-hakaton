"""Label-free inference from a validated source-only training checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from src.torch_native.model import predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.training import TrainingResult


@dataclass(frozen=True)
class CheckpointPrediction:
    """Predictions produced without retraining and without target labels."""

    sample_ids: tuple[str, ...]
    predicted_class_indices: torch.Tensor
    class_order: tuple[str, ...]
    pack: str
    source_sensor: str
    model_architecture: str
    preprocessing_version: str


def predict_with_loaded_checkpoint(
    result: TrainingResult,
    features: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
    *,
    sample_ids: Sequence[str] | None = None,
) -> CheckpointPrediction:
    """Apply checkpoint normalizer/model to one sensor batch without fitting.

    ``result`` must come from ``load_training_checkpoint`` (or training); target
    labels are neither accepted nor read. Mask-aware checkpoints require the
    per-channel M_feature batch, matching the training/inference contract.
    """
    if not isinstance(result, TrainingResult):
        raise TypeError("result must be a TrainingResult.")
    if not isinstance(features, torch.Tensor):
        raise TypeError("features must be a torch.Tensor.")
    if result.model.use_feature_mask and feature_mask is None:
        raise ValueError("feature_mask is required for a mask-aware checkpoint.")
    if feature_mask is not None and not isinstance(feature_mask, torch.Tensor):
        raise TypeError("feature_mask must be a torch.Tensor or None.")
    sample_count = int(features.shape[0])
    if sample_ids is None:
        normalized_ids = tuple(str(index) for index in range(sample_count))
    else:
        normalized_ids = tuple(sample_ids)
        if len(normalized_ids) != sample_count:
            raise ValueError("sample_ids length must match features batch size.")
        if any(
            not isinstance(sample_id, str) or not sample_id.strip()
            for sample_id in normalized_ids
        ):
            raise ValueError("sample_ids must contain non-empty strings.")
        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError("sample_ids must be unique within an inference batch.")

    model = result.model
    model_device = next(model.parameters()).device
    feature_device = features.to(device=model_device)
    mask_device = feature_mask.to(device=model_device) if feature_mask is not None else None
    was_training = model.training
    model.eval()
    try:
        # Inference must be deterministic even when the caller passes a model
        # that was left in training mode (for example, with dropout enabled).
        with torch.inference_mode():
            normalized = apply_normalizer(
                feature_device,
                result.normalizer,
                feature_mask=mask_device,
            )
            predictions = predict_classes(
                model,
                normalized,
                feature_mask=mask_device if model.use_feature_mask else None,
            ).detach().to(device="cpu")
    finally:
        # Do not leave a caller-owned TrainingResult in a different mode.
        model.train(was_training)
    if predictions.numel() != sample_count:
        raise ValueError("Checkpoint predictions length does not match sample count.")
    return CheckpointPrediction(
        sample_ids=normalized_ids,
        predicted_class_indices=predictions,
        class_order=tuple(result.class_order),
        pack=result.pack,
        source_sensor=result.sensor,
        model_architecture=result.model.architecture,
        preprocessing_version=result.preprocessing_version,
    )


__all__ = ["CheckpointPrediction", "predict_with_loaded_checkpoint"]
