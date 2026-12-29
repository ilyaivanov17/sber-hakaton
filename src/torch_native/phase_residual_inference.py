"""Per-file target inference for a fitted phase-residual source model.

Only one target measurement is accepted. No target labels, paired source
measurement, target batch statistics or fitting operation are available here.
The caller must provide phase curves already screened by the applicable
competition-eligible feature builder (including Q40 event exclusions).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.torch_native.phase_residual import build_phase_residual_representation
from src.torch_native.phase_residual_normalization import (
    apply_phase_residual_normalizer,
)
from src.torch_native.phase_residual_training import PhaseResidualTrainingResult


@dataclass(frozen=True)
class PhaseResidualPrediction:
    """One-file prediction plus enough metadata to interpret its class index."""

    sample_id: str
    pack: str
    source_sensor: str
    target_sensor: str
    class_order: tuple[str, ...]
    predicted_class_index: int
    predicted_class: str
    logits: torch.Tensor
    probabilities: torch.Tensor
    supported_feature_count: int
    total_feature_count: int


def predict_phase_residual_file(
    training_result: PhaseResidualTrainingResult,
    phase_curves: torch.Tensor,
    phase_masks: torch.Tensor,
    *,
    sample_id: str,
    target_sensor: str,
    preprocessing_version: str,
) -> PhaseResidualPrediction:
    """Predict exactly one target measurement using a frozen Source fit.

    phase_curves and phase_masks are unbatched [3,2,17,100] tensors for one
    file in semantic phase order purge -> analyte -> air. This API has no
    target-label or target-training input and cannot fit any statistics.
    sample_id is returned as metadata only and is never passed to the model.
    """
    if not isinstance(training_result, PhaseResidualTrainingResult):
        raise TypeError("training_result must be a PhaseResidualTrainingResult.")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be a non-empty string.")
    if not isinstance(target_sensor, str):
        raise TypeError("target_sensor must be a string.")
    target_value = target_sensor.strip().upper()
    if target_value not in {"A", "B"}:
        raise ValueError("target_sensor must be 'A' or 'B'.")
    if target_value == training_result.sensor:
        raise ValueError("Target sensor must differ from the fitted Source sensor.")
    if (
        not isinstance(preprocessing_version, str)
        or preprocessing_version.strip() != training_result.preprocessing_version
    ):
        raise ValueError(
            "preprocessing_version does not match the fitted Source model."
        )

    expected_shape = (3, 2, 17, 100)
    if not isinstance(phase_curves, torch.Tensor):
        raise TypeError("phase_curves must be a torch.Tensor.")
    if tuple(phase_curves.shape) != expected_shape:
        raise ValueError(
            f"One-file phase_curves must have shape {expected_shape}, "
            f"got {tuple(phase_curves.shape)}."
        )
    if not isinstance(phase_masks, torch.Tensor):
        raise TypeError("phase_masks must be a torch.Tensor.")
    if tuple(phase_masks.shape) != expected_shape:
        raise ValueError(
            f"One-file phase_masks must have shape {expected_shape}, "
            f"got {tuple(phase_masks.shape)}."
        )

    try:
        model_device = next(training_result.model.parameters()).device
    except StopIteration as exc:
        raise ValueError("PhaseResidualMLP has no parameters.") from exc

    raw_curves = phase_curves.unsqueeze(0).to(device=model_device)
    raw_masks = phase_masks.unsqueeze(0).to(device=model_device)
    features, feature_mask = build_phase_residual_representation(
        raw_curves,
        raw_masks,
    )
    normalized, normalized_mask = apply_phase_residual_normalizer(
        features,
        feature_mask,
        training_result.normalizer,
    )

    was_training = training_result.model.training
    training_result.model.eval()
    try:
        with torch.inference_mode():
            logits = training_result.model(normalized, normalized_mask)
            probabilities = torch.softmax(logits, dim=1)
            predicted_index = int(logits.argmax(dim=1)[0].item())
    finally:
        training_result.model.train(was_training)

    class_order = training_result.class_order
    if len(class_order) != 7 or predicted_index >= len(class_order):
        raise ValueError("Fitted Source class-order contract is invalid.")

    return PhaseResidualPrediction(
        sample_id=sample_id.strip(),
        pack=training_result.pack,
        source_sensor=training_result.sensor,
        target_sensor=target_value,
        class_order=class_order,
        predicted_class_index=predicted_index,
        predicted_class=class_order[predicted_index],
        logits=logits[0].detach().to(device="cpu"),
        probabilities=probabilities[0].detach().to(device="cpu"),
        supported_feature_count=int(normalized_mask.sum().item()),
        total_feature_count=int(normalized_mask[0].numel()),
    )


__all__ = [
    "PhaseResidualPrediction",
    "predict_phase_residual_file",
]
