"""Reusable, label-free ensemble fusion primitives.

This module deliberately contains no fitting or weight-selection procedure.
Weights must be frozen from an authorized Source inner-validation/OOF protocol
before calling weighted_soft_vote.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import math

import numpy as np


def validate_probability_matrix(
    probabilities: np.ndarray,
    *,
    expected_rows: int | None = None,
    expected_classes: int | None = 7,
    name: str = "probabilities",
    atol: float = 1e-6,
) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a 2-D matrix.")
    if values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError(f"{name} must have non-empty rows and at least two classes.")
    if expected_rows is not None and values.shape[0] != expected_rows:
        raise ValueError(f"{name} row count does not match expected_rows.")
    if expected_classes is not None and values.shape[1] != expected_classes:
        raise ValueError(f"{name} class count does not match expected_classes.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")
    if (values < 0.0).any():
        raise ValueError(f"{name} contains negative probabilities.")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=atol):
        raise ValueError(f"{name} rows must sum to one within atol.")
    return values


def align_probability_roster(
    roster: Mapping[str, tuple[Sequence[str], np.ndarray]],
    canonical_sample_ids: Sequence[str],
    *,
    expected_classes: int = 7,
) -> dict[str, np.ndarray]:
    """Align each model's probabilities to canonical IDs; reject roster drift."""
    canonical = tuple(canonical_sample_ids)
    if not canonical or any(not isinstance(value, str) or not value.strip() for value in canonical):
        raise ValueError("canonical_sample_ids must contain non-empty strings.")
    if len(set(canonical)) != len(canonical):
        raise ValueError("canonical_sample_ids contain duplicates.")
    if not roster:
        raise ValueError("roster must contain at least one model.")
    aligned: dict[str, np.ndarray] = {}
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
        order = np.asarray([index[sample_id] for sample_id in canonical], dtype=np.int64)
        aligned[model_name] = matrix[order]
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
    probabilities: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    *,
    expected_classes: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse calibrated member probabilities using externally frozen weights."""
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
    shapes = {matrix.shape for matrix in matrices.values()}
    if len(shapes) != 1:
        raise ValueError("All member probability matrices must have identical shapes.")
    fused = np.zeros_like(next(iter(matrices.values())), dtype=np.float64)
    for name in names:
        fused += normalized_weights[name] * matrices[name]
    fused = validate_probability_matrix(
        fused, expected_classes=expected_classes, name="fused probabilities"
    )
    return fused, fused.argmax(axis=1).astype(np.int64)


def deterministic_hard_vote(
    predictions: Mapping[str, np.ndarray],
    priority: Sequence[str],
    *,
    expected_classes: int = 7,
) -> np.ndarray:
    """Majority vote with an explicit, stable priority for ties."""
    names = tuple(priority)
    if not names or len(set(names)) != len(names) or set(names) != set(predictions):
        raise ValueError("priority must list every selected model exactly once.")
    arrays = {}
    for name in names:
        values = np.asarray(predictions[name])
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} predictions must be a non-empty vector.")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} predictions must contain integer class indices.")
        if (values < 0).any() or (values >= expected_classes).any():
            raise ValueError(f"{name} predictions contain out-of-range class indices.")
        arrays[name] = values.astype(np.int64, copy=False)
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Member prediction lengths differ.")
    result = np.empty(next(iter(lengths)), dtype=np.int64)
    for row in range(len(result)):
        votes = [int(arrays[name][row]) for name in names]
        counts = Counter(votes)
        max_count = max(counts.values())
        result[row] = next(value for value in votes if counts[value] == max_count)
    return result


__all__ = [
    "align_probability_roster",
    "deterministic_hard_vote",
    "validate_probability_matrix",
    "weighted_soft_vote",
]
