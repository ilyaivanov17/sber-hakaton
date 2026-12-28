"""Reusable, label-free ensemble fusion primitives.

This module deliberately contains no fitting or weight-selection procedure.
Weights must be frozen from an authorized Source inner-validation/OOF protocol
before calling weighted_soft_vote. Runtime implementation is PyTorch-only.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch


def validate_probability_matrix(
    probabilities: torch.Tensor,
    *,
    expected_rows: int | None = None,
    expected_classes: int | None = 7,
    name: str = "probabilities",
    atol: float = 1e-6,
) -> torch.Tensor:
    if not isinstance(probabilities, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if probabilities.ndim != 2:
        raise ValueError(f"{name} must be a 2-D matrix.")
    if not probabilities.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype.")
    if probabilities.shape[0] == 0 or probabilities.shape[1] < 2:
        raise ValueError(f"{name} must have non-empty rows and at least two classes.")
    if expected_rows is not None and probabilities.shape[0] != expected_rows:
        raise ValueError(f"{name} row count does not match expected_rows.")
    if expected_classes is not None and probabilities.shape[1] != expected_classes:
        raise ValueError(f"{name} class count does not match expected_classes.")
    if not bool(torch.isfinite(probabilities).all().item()):
        raise ValueError(f"{name} contains non-finite values.")
    if bool((probabilities < 0.0).any().item()):
        raise ValueError(f"{name} contains negative probabilities.")
    work = probabilities.to(dtype=torch.float64 if probabilities.dtype == torch.float64 else torch.float32)
    row_sums = work.sum(dim=1)
    expected = torch.ones_like(row_sums)
    if not torch.allclose(row_sums, expected, rtol=0.0, atol=atol):
        raise ValueError(f"{name} rows must sum to one within atol.")
    return probabilities


def align_probability_roster(
    roster: Mapping[str, tuple[Sequence[str], torch.Tensor]],
    canonical_sample_ids: Sequence[str],
    *,
    expected_classes: int = 7,
) -> dict[str, torch.Tensor]:
    """Align each model's probabilities to canonical IDs; reject roster drift."""
    canonical = tuple(canonical_sample_ids)
    if not canonical or any(not isinstance(value, str) or not value.strip() for value in canonical):
        raise ValueError("canonical_sample_ids must contain non-empty strings.")
    if len(set(canonical)) != len(canonical):
        raise ValueError("canonical_sample_ids contain duplicates.")
    if not roster:
        raise ValueError("roster must contain at least one model.")
    aligned: dict[str, torch.Tensor] = {}
    canonical_set = set(canonical)
    for model_name, (sample_ids, probabilities) in roster.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model names must be non-empty strings.")
        ids = tuple(sample_ids)
        if any(not isinstance(value, str) or not value.strip() for value in ids):
            raise ValueError(f"{model_name} sample IDs must be non-empty strings.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{model_name} sample IDs contain duplicates.")
        if set(ids) != canonical_set:
            missing = sorted(canonical_set - set(ids))
            extra = sorted(set(ids) - canonical_set)
            raise ValueError(f"{model_name} roster mismatch: missing={missing[:5]}, extra={extra[:5]}.")
        matrix = validate_probability_matrix(
            probabilities, expected_rows=len(ids), expected_classes=expected_classes,
            name=f"{model_name} probabilities",
        )
        index = {sample_id: row for row, sample_id in enumerate(ids)}
        order = torch.tensor(
            [index[sample_id] for sample_id in canonical],
            dtype=torch.long,
            device=matrix.device,
        )
        aligned[model_name] = matrix.index_select(0, order)
    return aligned


def _validated_weights(
    model_names: Sequence[str],
    weights: Mapping[str, float],
) -> dict[str, float]:
    names = tuple(model_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("model_names must be non-empty and unique.")
    if set(weights) != set(names):
        raise ValueError("Weight keys must exactly match selected model names.")
    result: dict[str, float] = {}
    for name in names:
        value = weights[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Weight for {name} must be numeric.")
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Weight for {name} must be finite and non-negative.")
        result[name] = value
    total = sum(result.values())
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Frozen ensemble weights must sum to 1.0.")
    return result


def weighted_soft_vote(
    probabilities: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    *,
    expected_classes: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse normalized member probability matrices using externally frozen weights.

    This function validates normalization, not statistical calibration. Callers
    must preserve and audit calibration provenance before using the result as
    a deployment-quality ensemble.
    """
    if not probabilities:
        raise ValueError("At least one probability matrix is required.")
    names = tuple(probabilities.keys())
    normalized_weights = _validated_weights(names, weights)
    matrices = {
        name: validate_probability_matrix(
            probabilities[name], expected_classes=expected_classes, name=f"{name} probabilities"
        )
        for name in names
    }
    shapes = {tuple(matrix.shape) for matrix in matrices.values()}
    devices = {matrix.device for matrix in matrices.values()}
    if len(shapes) != 1:
        raise ValueError("All member probability matrices must have identical shapes.")
    if len(devices) != 1:
        raise ValueError("All member probability matrices must be on the same device.")
    first = next(iter(matrices.values()))
    work_dtype = torch.float64 if any(matrix.dtype == torch.float64 for matrix in matrices.values()) else torch.float32
    fused = torch.zeros_like(first, dtype=work_dtype)
    for name in names:
        fused = fused + normalized_weights[name] * matrices[name].to(dtype=work_dtype)
    validate_probability_matrix(
        fused, expected_classes=expected_classes, name="fused probabilities"
    )
    return fused, fused.argmax(dim=1)


def deterministic_hard_vote(
    predictions: Mapping[str, torch.Tensor],
    priority: Sequence[str],
    *,
    expected_classes: int = 7,
) -> torch.Tensor:
    """Majority vote with an explicit, stable priority for ties."""
    names = tuple(priority)
    if not names or len(set(names)) != len(names) or set(names) != set(predictions):
        raise ValueError("priority must list every selected model exactly once.")
    arrays: dict[str, torch.Tensor] = {}
    devices = set()
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    for name in names:
        values = predictions[name]
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{name} predictions must be torch.Tensor.")
        if values.ndim != 1 or values.numel() == 0:
            raise ValueError(f"{name} predictions must be a non-empty vector.")
        if values.dtype not in integer_dtypes:
            raise ValueError(f"{name} predictions must contain integer class indices.")
        if bool(((values < 0) | (values >= expected_classes)).any().item()):
            raise ValueError(f"{name} predictions contain out-of-range class indices.")
        arrays[name] = values.to(dtype=torch.long)
        devices.add(values.device)
    if len(devices) != 1:
        raise ValueError("Member prediction tensors must be on the same device.")
    lengths = {value.shape[0] for value in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Member prediction lengths differ.")
    stacked = torch.stack([arrays[name] for name in names], dim=0)
    result = torch.empty(stacked.shape[1], dtype=torch.long, device=stacked.device)
    for row in range(stacked.shape[1]):
        class_ids = torch.arange(expected_classes, device=stacked.device, dtype=torch.long)
        counts = (stacked[:, row].unsqueeze(1) == class_ids.unsqueeze(0)).sum(dim=0)
        maximum = counts.max()
        for member_index in range(stacked.shape[0]):
            candidate = stacked[member_index, row]
            if counts[candidate] == maximum:
                result[row] = candidate
                break
    return result


__all__ = [
    "align_probability_roster",
    "deterministic_hard_vote",
    "validate_probability_matrix",
    "weighted_soft_vote",
]
