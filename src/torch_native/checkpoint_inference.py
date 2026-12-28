"""Label-free inference from a validated source-only training checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torch import nn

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




@dataclass(frozen=True)
class ProbabilityPrediction:
    """Probability-bearing inference result for few-shot and ensemble composition."""

    sample_ids: tuple[str, ...]
    probabilities: torch.Tensor
    predicted_class_indices: torch.Tensor
    class_order: tuple[str, ...]
    pack: str
    source_sensor: str
    inference_sensor: str
    model_architecture: str
    preprocessing_version: str
    adapter: str
    probability_status: str = "softmax_uncalibrated"


def _validated_probability_prediction_identity(
    result: TrainingResult,
    sample_ids: Sequence[str],
    sample_count: int,
    inference_sensor: str,
) -> tuple[str, ...]:
    if not isinstance(result, TrainingResult):
        raise TypeError("result must be a TrainingResult.")
    normalized_ids = tuple(sample_ids)
    if len(normalized_ids) != sample_count:
        raise ValueError("sample_ids length must match features batch size.")
    if any(not isinstance(value, str) or not value.strip() for value in normalized_ids):
        raise ValueError("sample_ids must contain non-empty strings.")
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("sample_ids must be unique within an inference batch.")
    if inference_sensor not in {"A", "B"}:
        raise ValueError("inference_sensor must be 'A' or 'B'.")
    if len(result.class_order) != 7:
        raise ValueError("Inference requires the canonical seven-class order.")
    return normalized_ids


def predict_probabilities_with_loaded_checkpoint(
    result: TrainingResult,
    features: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
    *,
    sample_ids: Sequence[str],
    inference_sensor: str,
) -> ProbabilityPrediction:
    """Return calibrated-by-softmax baseline probabilities from a loaded checkpoint."""
    if not isinstance(features, torch.Tensor) or features.ndim != 3:
        raise TypeError("features must be a [N,C,T] torch.Tensor.")
    sample_count = int(features.shape[0])
    ids = _validated_probability_prediction_identity(
        result, sample_ids, sample_count, inference_sensor
    )
    if result.model.use_feature_mask and feature_mask is None:
        raise ValueError("feature_mask is required for a mask-aware checkpoint.")
    if feature_mask is not None and not isinstance(feature_mask, torch.Tensor):
        raise TypeError("feature_mask must be a torch.Tensor or None.")

    model = result.model
    device = next(model.parameters()).device
    x = features.to(device=device)
    mask = feature_mask.to(device=device) if feature_mask is not None else None
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            normalized = apply_normalizer(x, result.normalizer, feature_mask=mask)
            logits = model(
                normalized,
                feature_mask=mask if model.use_feature_mask else None,
            )
            probabilities = torch.softmax(logits, dim=1)
            if probabilities.shape != (sample_count, len(result.class_order)):
                raise ValueError("Checkpoint probability shape does not match the seven-class contract.")
            if not bool(torch.isfinite(probabilities).all().item()):
                raise FloatingPointError("Checkpoint produced non-finite probabilities.")
            probabilities = probabilities.detach().to(device="cpu", dtype=torch.float32)
            predictions = probabilities.argmax(dim=1)
    finally:
        model.train(was_training)

    return ProbabilityPrediction(
        sample_ids=ids,
        probabilities=probabilities,
        predicted_class_indices=predictions,
        class_order=tuple(result.class_order),
        pack=result.pack,
        source_sensor=result.sensor,
        inference_sensor=inference_sensor,
        model_architecture=result.model.architecture,
        preprocessing_version=result.preprocessing_version,
        adapter="source_checkpoint",
        probability_status="softmax_uncalibrated",
    )


def predict_probabilities_with_fewshot_head(
    result: TrainingResult,
    head: nn.Linear,
    features: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
    *,
    sample_ids: Sequence[str],
    inference_sensor: str,
) -> ProbabilityPrediction:
    """Apply a previously fitted sparse few-shot head through the checkpoint pipeline.

    This function performs inference only. It accepts no target labels and does
    not fit or update the supplied head.
    """
    from src.torch_native.m6_fewshot import extract_embeddings

    if not isinstance(features, torch.Tensor) or features.ndim != 3:
        raise TypeError("features must be a [N,C,T] torch.Tensor.")
    if not isinstance(head, nn.Linear):
        raise TypeError("head must be a torch.nn.Linear few-shot classifier.")
    sample_count = int(features.shape[0])
    ids = _validated_probability_prediction_identity(
        result, sample_ids, sample_count, inference_sensor
    )
    if result.model.use_feature_mask and feature_mask is None:
        raise ValueError("feature_mask is required for a mask-aware checkpoint.")
    if feature_mask is not None and not isinstance(feature_mask, torch.Tensor):
        raise TypeError("feature_mask must be a torch.Tensor or None.")
    model = result.model
    model_device = next(model.parameters()).device
    head_device = next(head.parameters()).device
    if head_device != model_device:
        raise ValueError("Few-shot head and checkpoint model must share one device.")

    x = features.to(device=model_device)
    mask = feature_mask.to(device=model_device) if feature_mask is not None else None
    was_model_training = model.training
    was_head_training = head.training
    model.eval()
    head.eval()
    try:
        with torch.inference_mode():
            normalized = apply_normalizer(x, result.normalizer, feature_mask=mask)
            embeddings = extract_embeddings(
                model,
                normalized,
                feature_mask=mask if model.use_feature_mask else None,
            ).to(device=head_device)
            if head.in_features != embeddings.shape[1] or head.out_features != len(result.class_order):
                raise ValueError("Few-shot head dimensions do not match checkpoint embeddings and class order.")
            logits = head(embeddings)
            probabilities = torch.softmax(logits, dim=1)
            if probabilities.shape != (sample_count, len(result.class_order)):
                raise ValueError("Few-shot probability shape does not match the seven-class contract.")
            if not bool(torch.isfinite(probabilities).all().item()):
                raise FloatingPointError("Few-shot head produced non-finite probabilities.")
            probabilities = probabilities.detach().to(device="cpu", dtype=torch.float32)
            predictions = probabilities.argmax(dim=1)
    finally:
        model.train(was_model_training)
        head.train(was_head_training)

    return ProbabilityPrediction(
        sample_ids=ids,
        probabilities=probabilities,
        predicted_class_indices=predictions,
        class_order=tuple(result.class_order),
        pack=result.pack,
        source_sensor=result.sensor,
        inference_sensor=inference_sensor,
        model_architecture=result.model.architecture,
        preprocessing_version=result.preprocessing_version,
        adapter="sparse_fewshot_linear_head",
        probability_status="softmax_uncalibrated",
    )


__all__ = [
    "CheckpointPrediction",
    "ProbabilityPrediction",
    "predict_probabilities_with_fewshot_head",
    "predict_probabilities_with_loaded_checkpoint",
    "predict_with_loaded_checkpoint",
]
