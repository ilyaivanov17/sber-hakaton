"""Shared inference composition for source, few-shot and ensemble predictions.

All entry points are label-free at inference time. Few-shot fitting remains a
separate calibration operation; this module only applies an already fitted head.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch

from src.torch_native.checkpoint_inference import ProbabilityPrediction
from src.torch_native.ensemble import align_probability_roster, weighted_soft_vote


def fuse_probability_predictions(
    predictions: Mapping[str, ProbabilityPrediction],
    weights: Mapping[str, float],
) -> ProbabilityPrediction:
    """Fuse probability-bearing member predictions after strict task/ID alignment.

    The caller must provide externally frozen weights. Every member must refer
    to the same Pack, class ontology, preprocessing version and physical
    inference sensor. Source training sensors may differ.
    """
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError("predictions must be a non-empty mapping.")
    names = tuple(predictions)
    first = predictions[names[0]]
    if not isinstance(first, ProbabilityPrediction):
        raise TypeError("Every ensemble member must be a ProbabilityPrediction.")

    canonical_ids = first.sample_ids
    roster: dict[str, tuple[tuple[str, ...], torch.Tensor]] = {}
    for name, prediction in predictions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Ensemble member names must be non-empty strings.")
        if not isinstance(prediction, ProbabilityPrediction):
            raise TypeError(f"Ensemble member {name!r} is not a ProbabilityPrediction.")
        if prediction.pack != first.pack:
            raise ValueError("Ensemble members must belong to the same Pack.")
        if prediction.class_order != first.class_order:
            raise ValueError("Ensemble members must use the exact same class order.")
        if prediction.preprocessing_version != first.preprocessing_version:
            raise ValueError("Ensemble members must use the same preprocessing version.")
        if prediction.inference_sensor != first.inference_sensor:
            raise ValueError("Ensemble members must refer to the same inference sensor.")
        if prediction.probability_status != first.probability_status:
            raise ValueError("Ensemble members must use the same probability calibration status.")
        roster[name] = (prediction.sample_ids, prediction.probabilities)

    aligned = align_probability_roster(
        roster,
        canonical_ids,
        expected_classes=len(first.class_order),
    )
    fused, predicted = weighted_soft_vote(
        aligned,
        weights,
        expected_classes=len(first.class_order),
    )
    return ProbabilityPrediction(
        sample_ids=tuple(canonical_ids),
        probabilities=fused.detach().to(device="cpu"),
        predicted_class_indices=predicted.detach().to(device="cpu"),
        class_order=tuple(first.class_order),
        pack=first.pack,
        source_sensor="ENSEMBLE",
        inference_sensor=first.inference_sensor,
        model_architecture=f"weighted_soft_vote[{','.join(names)}]",
        preprocessing_version=first.preprocessing_version,
        adapter="weighted_soft_vote",
        probability_status=first.probability_status,
    )


__all__ = ["fuse_probability_predictions"]
