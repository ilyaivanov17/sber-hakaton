"""Reusable, label-free ensemble fusion primitives.

This module deliberately contains no fitting or weight-selection procedure.
Weights must be frozen from an authorized Source inner-validation/OOF protocol
before calling weighted_soft_vote. Runtime implementation is PyTorch-only.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import os
import tempfile
from pathlib import Path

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
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Ensemble member names must be non-empty strings.")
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


def _simplex_integer_compositions(total: int, parts: int):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for remainder in _simplex_integer_compositions(total - first, parts - 1):
            yield (first, *remainder)


def select_source_oof_weights(
    roster: Mapping[str, tuple[Sequence[str], torch.Tensor]],
    canonical_sample_ids: Sequence[str],
    source_labels: torch.Tensor,
    fold_ids: Sequence[str],
    *,
    grid_step: float = 0.1,
    expected_classes: int = 7,
) -> dict[str, object]:
    """Deterministic simplex-grid selection using Source OOF predictions only.

    The returned score is a selection objective on the supplied OOF folds,
    not an unbiased final estimate. Final performance requires an untouched
    outer fold or other independent evaluation.
    """
    if not isinstance(source_labels, torch.Tensor) or source_labels.ndim != 1:
        raise TypeError("source_labels must be a one-dimensional torch.Tensor.")
    ids = tuple(canonical_sample_ids)
    folds = tuple(fold_ids)
    if len(ids) != source_labels.numel() or len(folds) != len(ids):
        raise ValueError("sample IDs, labels and fold IDs must have equal lengths.")
    if len(set(ids)) != len(ids) or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("canonical Source OOF sample IDs must be unique non-empty strings.")
    if any(not isinstance(value, str) or not value.strip() for value in folds):
        raise ValueError("fold_ids must contain non-empty strings.")
    unique_folds = tuple(sorted(set(folds)))
    if len(unique_folds) < 2:
        raise ValueError("Source OOF weight selection requires at least two folds.")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if source_labels.dtype not in integer_dtypes:
        raise TypeError("source_labels must use an integer dtype.")
    if bool(((source_labels < 0) | (source_labels >= expected_classes)).any().item()):
        raise ValueError("source_labels contain an invalid class index.")
    if set(source_labels.detach().cpu().tolist()) != set(range(expected_classes)):
        raise ValueError("Source OOF labels must cover all expected classes.")
    if isinstance(grid_step, bool) or not isinstance(grid_step, (int, float)):
        raise TypeError("grid_step must be numeric.")
    step = float(grid_step)
    if not math.isfinite(step) or step <= 0.0 or step > 1.0:
        raise ValueError("grid_step must be finite and in (0, 1].")
    grid_units = round(1.0 / step)
    if not math.isclose(grid_units * step, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("grid_step must divide 1.0 exactly within tolerance.")
    names = tuple(sorted(roster))
    if not names or len(names) > 5:
        raise ValueError("Source OOF selector supports between one and five ensemble members.")
    if grid_units > 20:
        raise ValueError("grid_step finer than 0.05 is not supported.")
    aligned = align_probability_roster(roster, ids, expected_classes=expected_classes)
    devices = {matrix.device for matrix in aligned.values()}
    if len(devices) != 1 or source_labels.device not in devices:
        raise ValueError("All Source OOF predictions and labels must share one device.")
    labels = source_labels.to(dtype=torch.long)
    best_weights = None
    best_score = -math.inf
    best_equal_distance = math.inf
    best_active_count = math.inf
    for units in _simplex_integer_compositions(grid_units, len(names)):
        weights = {name: units[index] / grid_units for index, name in enumerate(names)}
        fused, predicted = weighted_soft_vote(aligned, weights, expected_classes=expected_classes)
        fold_scores = []
        for fold in unique_folds:
            mask = torch.tensor([value == fold for value in folds], dtype=torch.bool, device=labels.device)
            fold_labels = labels[mask]
            fold_predictions = predicted[mask]
            present_classes = torch.unique(fold_labels)
            recalls = []
            for class_index in present_classes:
                class_mask = fold_labels == class_index
                recalls.append((fold_predictions[class_mask] == class_index).float().mean())
            fold_scores.append(torch.stack(recalls).mean())
        score = float(torch.stack(fold_scores).mean().item())
        equal_distance = sum((value - 1.0 / len(names)) ** 2 for value in weights.values())
        active_count = sum(value > 0.0 for value in weights.values())
        if (
            score > best_score + 1e-12
            or (
                abs(score - best_score) <= 1e-12
                and (
                    active_count < best_active_count
                    or (
                        active_count == best_active_count
                        and equal_distance < best_equal_distance - 1e-12
                    )
                )
            )
        ):
            best_score = score
            best_equal_distance = equal_distance
            best_active_count = active_count
            best_weights = weights
    if best_weights is None:
        raise RuntimeError("No valid ensemble weight candidate was evaluated.")
    return {
        "weights": best_weights,
        "selection_objective": "mean_fold_balanced_accuracy_on_source_oof",
        "selection_score": best_score,
        "fold_count": len(unique_folds),
        "sample_count": len(ids),
        "model_names": list(names),
        "grid_step": step,
        "data_scope": "source_inner_validation_or_oof_only",
        "target_data_used": False,
        "evaluation_labels_used": False,
        "score_is_unbiased_estimate": False,
        "requires_outer_evaluation": True,
    }


_WEIGHT_MANIFEST_SCHEMA = 1
_WEIGHT_MANIFEST_TYPE = "mox_source_oof_ensemble_weights"
_HASH_FIELDS = (
    "source_validation_roster_sha256",
    "source_fold_manifest_sha256",
    "oof_prediction_sha256",
)


def _require_sha256(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest.")
    return value


def build_ensemble_weight_manifest(
    *,
    weights: Mapping[str, float],
    model_artifact_sha256: Mapping[str, str],
    task_identity: Mapping[str, object],
    source_validation_roster_sha256: str,
    source_fold_manifest_sha256: str,
    oof_prediction_sha256: str,
    selection_method: str,
    selection_objective: str,
    selection_seed: int,
    code_revision: str,
) -> dict[str, object]:
    """Build a frozen, provenance-bound Source-OOF ensemble weight manifest.

    This function records weights selected elsewhere; it never fits weights.
    Target data, labels, calibration and evaluation predictions are outside
    this contract.
    """
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("weights must be a non-empty mapping.")
    if not isinstance(task_identity, Mapping) or set(task_identity) != {
        "pack", "class_order", "source_sensor", "preprocessing_version"
    }:
        raise ValueError("task_identity must contain pack, class_order, source_sensor and preprocessing_version.")
    if not isinstance(task_identity["pack"], str) or not task_identity["pack"]:
        raise ValueError("task_identity.pack must be non-empty.")
    class_order = task_identity["class_order"]
    if (
        not isinstance(class_order, (list, tuple))
        or len(class_order) != 7
        or any(not isinstance(value, str) or not value.strip() for value in class_order)
        or len(set(class_order)) != 7
    ):
        raise ValueError("task_identity.class_order must contain seven unique non-empty strings.")
    for key in ("source_sensor", "preprocessing_version"):
        if not isinstance(task_identity[key], str) or not task_identity[key]:
            raise ValueError(f"task_identity.{key} must be non-empty.")
    if not isinstance(model_artifact_sha256, Mapping) or set(model_artifact_sha256) != set(weights):
        raise ValueError("model_artifact_sha256 keys must exactly match ensemble weights.")
    normalized_weights = _validated_weights(tuple(weights), weights)
    model_hashes = {
        name: _require_sha256(model_artifact_sha256[name], f"model_artifact_sha256[{name!r}]")
        for name in normalized_weights
    }
    hashes = {
        name: _require_sha256(value, name)
        for name, value in (
            ("source_validation_roster_sha256", source_validation_roster_sha256),
            ("source_fold_manifest_sha256", source_fold_manifest_sha256),
            ("oof_prediction_sha256", oof_prediction_sha256),
        )
    }
    if not isinstance(selection_method, str) or not selection_method.strip():
        raise ValueError("selection_method must be explicit.")
    if not isinstance(selection_objective, str) or not selection_objective.strip():
        raise ValueError("selection_objective must be explicit.")
    if isinstance(selection_seed, bool) or not isinstance(selection_seed, int) or selection_seed < 0:
        raise ValueError("selection_seed must be a non-negative integer.")
    if not isinstance(code_revision, str) or not code_revision.strip():
        raise ValueError("code_revision must identify the selection code revision.")
    return {
        "schema_version": _WEIGHT_MANIFEST_SCHEMA,
        "manifest_type": _WEIGHT_MANIFEST_TYPE,
        "status": "frozen_source_oof",
        "task_identity": {
            "pack": task_identity["pack"],
            "class_order": list(class_order),
            "source_sensor": task_identity["source_sensor"],
            "preprocessing_version": task_identity["preprocessing_version"],
        },
        "weights": normalized_weights,
        "model_artifact_sha256": model_hashes,
        **hashes,
        "selection": {
            "method": selection_method,
            "objective": selection_objective,
            "seed": selection_seed,
            "code_revision": code_revision,
            "data_scope": "source_inner_validation_or_oof_only",
            "target_data_used": False,
            "evaluation_labels_used": False,
        },
    }


def validate_ensemble_weight_manifest(
    manifest: Mapping[str, object],
    *,
    expected_task_identity: Mapping[str, object],
    expected_model_artifact_sha256: Mapping[str, str],
) -> dict[str, object]:
    """Fail closed unless a frozen weight manifest matches task/model hashes."""
    required = {
        "schema_version", "manifest_type", "status", "task_identity", "weights",
        "model_artifact_sha256", *_HASH_FIELDS, "selection",
    }
    if not isinstance(manifest, Mapping) or set(manifest) != required:
        raise ValueError("Ensemble weight manifest has an invalid schema.")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != _WEIGHT_MANIFEST_SCHEMA:
        raise ValueError("Unsupported ensemble weight manifest schema.")
    if manifest["manifest_type"] != _WEIGHT_MANIFEST_TYPE or manifest["status"] != "frozen_source_oof":
        raise ValueError("Ensemble weights are not a frozen Source-OOF manifest.")
    if manifest["task_identity"] != dict(expected_task_identity):
        raise ValueError("Ensemble weight task identity mismatch.")
    weights = manifest["weights"]
    model_hashes = manifest["model_artifact_sha256"]
    if not isinstance(weights, Mapping) or not isinstance(model_hashes, Mapping):
        raise ValueError("Ensemble weights and model hashes must be mappings.")
    validated = _validated_weights(tuple(weights), weights)
    if set(expected_model_artifact_sha256) != set(validated) or set(model_hashes) != set(validated):
        raise ValueError("Expected and recorded model artifact rosters must exactly match ensemble members.")
    for name in validated:
        recorded = _require_sha256(model_hashes.get(name), f"model_artifact_sha256[{name!r}]")
        expected = _require_sha256(expected_model_artifact_sha256[name], f"expected_model_artifact_sha256[{name!r}]")
        if recorded != expected:
            raise ValueError(f"Ensemble member {name!r} artifact SHA-256 mismatch.")
    for field in _HASH_FIELDS:
        _require_sha256(manifest[field], field)
    selection = manifest["selection"]
    if not isinstance(selection, Mapping) or set(selection) != {
        "method", "objective", "seed", "code_revision", "data_scope",
        "target_data_used", "evaluation_labels_used"
    }:
        raise ValueError("Ensemble selection provenance has an invalid schema.")
    if (
        not isinstance(selection["method"], str) or not selection["method"]
        or not isinstance(selection["objective"], str) or not selection["objective"]
        or not isinstance(selection["code_revision"], str) or not selection["code_revision"]
        or type(selection["seed"]) is not int or selection["seed"] < 0
        or selection["data_scope"] != "source_inner_validation_or_oof_only"
        or selection["target_data_used"] is not False
        or selection["evaluation_labels_used"] is not False
    ):
        raise ValueError("Ensemble selection provenance violates Source-only rules.")
    return dict(manifest)


def save_ensemble_weight_manifest(path: str | Path, manifest: Mapping[str, object]) -> Path:
    """Persist a validated-shape JSON weight manifest without silent overwrite."""
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite ensemble weight manifest: {destination}")
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(manifest),
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                ) + "\n"
            )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Refusing to overwrite ensemble weight manifest: {destination}")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def load_ensemble_weight_manifest(
    path: str | Path,
    *,
    expected_task_identity: Mapping[str, object],
    expected_model_artifact_sha256: Mapping[str, str],
) -> dict[str, object]:
    source = Path(path)
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"Ensemble weight manifest is missing or not a regular file: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Ensemble weight manifest is invalid JSON: {exc}") from exc
    return validate_ensemble_weight_manifest(
        payload,
        expected_task_identity=expected_task_identity,
        expected_model_artifact_sha256=expected_model_artifact_sha256,
    )


__all__ = [
    "align_probability_roster",
    "build_ensemble_weight_manifest",
    "load_ensemble_weight_manifest",
    "save_ensemble_weight_manifest",
    "select_source_oof_weights",
    "deterministic_hard_vote",
    "validate_probability_matrix",
    "weighted_soft_vote",
    "validate_ensemble_weight_manifest",
]
