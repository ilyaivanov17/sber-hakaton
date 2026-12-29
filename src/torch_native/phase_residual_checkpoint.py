"""Safe, versioned inference checkpoints for the phase-residual candidate."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import torch

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.phase_residual import (
    PHASE_RESIDUAL_MODEL_ARCHITECTURE,
    PHASE_RESIDUAL_SHAPE,
    PhaseResidualMLP,
)
from src.torch_native.phase_residual_normalization import (
    PhaseResidualNormalizerState,
)
from src.torch_native.phase_residual_training import (
    PhaseResidualTrainingResult,
    _validate_identity,
)
from src.torch_native.training import EpochRecord, TrainingConfig


CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_TYPE = "mox_phase_residual_inference_checkpoint"
PAYLOAD_FIELDS = {
    "schema_version",
    "checkpoint_type",
    "metadata",
    "model_state",
    "normalizer_state",
}
METADATA_FIELDS = {
    "pack",
    "class_order",
    "sensor",
    "preprocessing_version",
    "training_config",
    "history",
    "best_epoch",
    "best_validation_balanced_accuracy",
    "model_dropout",
    "model_architecture",
}
NORMALIZER_FIELDS = {
    "means",
    "scales",
    "valid_counts",
    "source_train_count",
}


def _require_exact_keys(
    value: Any,
    expected: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{context} keys must be exactly {sorted(expected)}.")
    return value


def _validate_normalizer_state(state: PhaseResidualNormalizerState) -> None:
    if not isinstance(state, PhaseResidualNormalizerState):
        raise TypeError("result.normalizer must be a PhaseResidualNormalizerState.")
    if (
        isinstance(state.source_train_count, bool)
        or not isinstance(state.source_train_count, int)
        or state.source_train_count < 1
    ):
        raise ValueError("normalizer source_train_count must be a positive integer.")

    for name, value in (("means", state.means), ("scales", state.scales)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"normalizer {name} must be a tensor.")
        if value.layout != torch.strided:
            raise ValueError(f"normalizer {name} must be a dense tensor.")
        if tuple(value.shape) != PHASE_RESIDUAL_SHAPE:
            raise ValueError(
                f"normalizer {name} must have shape {PHASE_RESIDUAL_SHAPE}."
            )
        if value.dtype != torch.float32:
            raise ValueError(f"normalizer {name} must be float32.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"normalizer {name} contains non-finite values.")

    counts = state.valid_counts
    if not isinstance(counts, torch.Tensor):
        raise TypeError("normalizer valid_counts must be a tensor.")
    if counts.layout != torch.strided:
        raise ValueError("normalizer valid_counts must be a dense tensor.")
    if tuple(counts.shape) != PHASE_RESIDUAL_SHAPE or counts.dtype != torch.int64:
        raise ValueError("normalizer valid_counts has invalid shape or dtype.")
    if bool((counts < 0).any().item()):
        raise ValueError("normalizer valid_counts cannot be negative.")
    if bool((counts > state.source_train_count).any().item()):
        raise ValueError("normalizer valid_counts exceeds Source TRAIN size.")
    if not bool((counts > 0).any().item()):
        raise ValueError("normalizer has no Source TRAIN support.")
    if not bool((state.scales > 0).all().item()):
        raise ValueError("normalizer scales must be strictly positive.")

    unsupported = counts == 0
    if bool((state.means[unsupported].abs() > 1e-6).any().item()):
        raise ValueError("unsupported normalizer positions must have zero means.")
    if bool((state.scales[unsupported] != 1.0).any().item()):
        raise ValueError("unsupported normalizer positions must have unit scales.")
    if state.means.device != state.scales.device or counts.device != state.means.device:
        raise ValueError("normalizer tensors must share a device.")


def _serialize_history(
    history: tuple[EpochRecord, ...],
    best_epoch: int,
    best_validation_ba: float | None,
) -> list[dict[str, int | float | None]]:
    if not history:
        raise ValueError("Training history must contain at least one epoch.")
    if type(best_epoch) is not int:
        raise ValueError("best_epoch must be an integer.")
    if best_validation_ba is not None and (
        type(best_validation_ba) not in {int, float}
        or not math.isfinite(float(best_validation_ba))
        or not 0.0 <= float(best_validation_ba) <= 1.0
    ):
        raise ValueError("best validation BA must be finite and in [0,1].")

    output: list[dict[str, int | float | None]] = []
    validation_scores: dict[int, float] = {}
    for expected_epoch, record in enumerate(history, start=1):
        if not isinstance(record, EpochRecord) or record.epoch != expected_epoch:
            raise ValueError("Training history must have contiguous EpochRecord entries.")
        if (
            type(record.train_loss) not in {int, float}
            or not math.isfinite(float(record.train_loss))
            or float(record.train_loss) < 0
        ):
            raise ValueError("Training history has invalid train_loss.")
        score = record.validation_balanced_accuracy
        if score is not None:
            if (
                type(score) not in {int, float}
                or not math.isfinite(float(score))
                or not 0.0 <= float(score) <= 1.0
            ):
                raise ValueError("Training history has invalid validation BA.")
            validation_scores[expected_epoch] = float(score)
        output.append(
            {
                "epoch": int(expected_epoch),
                "train_loss": float(record.train_loss),
                "validation_balanced_accuracy": (
                    None if score is None else float(score)
                ),
            }
        )

    if validation_scores:
        if len(validation_scores) != len(history):
            raise ValueError("Validation BA must be present for every epoch or none.")
        if best_epoch not in validation_scores:
            raise ValueError("best_epoch is not present in the validation history.")
        if best_validation_ba is None or (
            float(best_validation_ba) != validation_scores[best_epoch]
        ):
            raise ValueError("best validation BA does not match best_epoch.")
    elif best_validation_ba is not None or best_epoch != len(history):
        raise ValueError("Without validation, best_epoch must be final and score must be None.")
    return output


def _validate_result(result: PhaseResidualTrainingResult) -> dict[str, Any]:
    if not isinstance(result, PhaseResidualTrainingResult):
        raise TypeError("result must be a PhaseResidualTrainingResult.")
    if not isinstance(result.model, PhaseResidualMLP):
        raise TypeError("result.model must be a PhaseResidualMLP.")
    if not isinstance(result.config, TrainingConfig):
        raise TypeError("result.config must be a TrainingConfig.")
    pack, class_order, sensor, preprocessing = _validate_identity(
        result.pack,
        result.class_order,
        result.sensor,
        result.preprocessing_version,
    )
    if result.model.architecture != PHASE_RESIDUAL_MODEL_ARCHITECTURE:
        raise ValueError("Unsupported phase-residual model architecture.")
    if result.model.dropout_probability != result.config.dropout:
        raise ValueError("Model dropout does not match TrainingConfig.dropout.")
    _validate_normalizer_state(result.normalizer)
    model_device = next(result.model.parameters()).device
    if result.normalizer.means.device != model_device:
        raise ValueError("Model and normalizer must share a device.")

    history = _serialize_history(
        result.history,
        result.best_epoch,
        result.best_validation_balanced_accuracy,
    )
    model_state: dict[str, torch.Tensor] = {}
    for name, value in result.model.state_dict().items():
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError(f"Model state {name!r} must be a dense tensor.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Model state {name!r} contains non-finite values.")
        model_state[name] = value.detach().to("cpu").contiguous().clone()

    normalizer_state = {
        "means": result.normalizer.means.detach().to("cpu").contiguous().clone(),
        "scales": result.normalizer.scales.detach().to("cpu").contiguous().clone(),
        "valid_counts": result.normalizer.valid_counts.detach().to("cpu").contiguous().clone(),
        "source_train_count": int(result.normalizer.source_train_count),
    }
    metadata = {
        "pack": pack,
        "class_order": list(class_order),
        "sensor": sensor,
        "preprocessing_version": preprocessing,
        "training_config": asdict(result.config),
        "history": history,
        "best_epoch": int(result.best_epoch),
        "best_validation_balanced_accuracy": (
            None
            if result.best_validation_balanced_accuracy is None
            else float(result.best_validation_balanced_accuracy)
        ),
        "model_dropout": float(result.model.dropout_probability),
        "model_architecture": result.model.architecture,
    }
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_type": CHECKPOINT_TYPE,
        "metadata": metadata,
        "model_state": model_state,
        "normalizer_state": normalizer_state,
    }


def save_phase_residual_checkpoint(
    path: str | Path,
    result: PhaseResidualTrainingResult,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save an inference artifact; no optimizer or sample data."""
    payload = _validate_result(result)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite checkpoint: {destination}")

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite checkpoint: {destination}")
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def _load_history(value: Any) -> tuple[EpochRecord, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("Checkpoint history must be a non-empty list.")
    records: list[EpochRecord] = []
    for index, item in enumerate(value, start=1):
        record = _require_exact_keys(
            item,
            {"epoch", "train_loss", "validation_balanced_accuracy"},
            f"history item {index}",
        )
        epoch = record["epoch"]
        loss = record["train_loss"]
        score = record["validation_balanced_accuracy"]
        if type(epoch) is not int or epoch != index:
            raise ValueError("Checkpoint history epochs must be contiguous.")
        if (
            type(loss) not in {int, float}
            or not math.isfinite(float(loss))
            or float(loss) < 0
        ):
            raise ValueError("Checkpoint history has invalid train_loss.")
        if score is not None and (
            type(score) not in {int, float}
            or not math.isfinite(float(score))
            or not 0.0 <= float(score) <= 1.0
        ):
            raise ValueError("Checkpoint history has invalid validation BA.")
        records.append(
            EpochRecord(
                epoch=epoch,
                train_loss=float(loss),
                validation_balanced_accuracy=None if score is None else float(score),
            )
        )
    return tuple(records)


def read_phase_residual_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Safely inspect checkpoint metadata without instantiating the model."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not safely load checkpoint {source}: {exc}") from exc
    payload = _require_exact_keys(payload, PAYLOAD_FIELDS, "checkpoint payload")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema version.")
    if payload["checkpoint_type"] != CHECKPOINT_TYPE:
        raise ValueError("Unsupported checkpoint type.")
    metadata = _require_exact_keys(payload["metadata"], METADATA_FIELDS, "checkpoint metadata")
    if metadata["model_architecture"] != PHASE_RESIDUAL_MODEL_ARCHITECTURE:
        raise ValueError("Unsupported checkpoint architecture.")
    return {
        key: (list(value) if isinstance(value, list) else value)
        for key, value in metadata.items()
    }


def load_phase_residual_checkpoint(
    path: str | Path,
    *,
    expected_pack: str,
    expected_class_order: Sequence[str],
    expected_sensor: str,
    expected_preprocessing_version: str,
    device: torch.device | str = "cpu",
) -> PhaseResidualTrainingResult:
    """Load weights_only checkpoint and enforce explicit Pack/sensor identity."""
    expected = _validate_identity(
        expected_pack,
        expected_class_order,
        expected_sensor,
        expected_preprocessing_version,
    )
    expected_pack, expected_classes, expected_sensor, expected_preprocessing = expected

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not safely load checkpoint {source}: {exc}") from exc
    payload = _require_exact_keys(payload, PAYLOAD_FIELDS, "checkpoint payload")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema version.")
    if payload["checkpoint_type"] != CHECKPOINT_TYPE:
        raise ValueError("Unsupported checkpoint type.")

    metadata = _require_exact_keys(payload["metadata"], METADATA_FIELDS, "checkpoint metadata")
    if metadata["model_architecture"] != PHASE_RESIDUAL_MODEL_ARCHITECTURE:
        raise ValueError("Unsupported phase-residual checkpoint architecture.")
    if (
        metadata["pack"] != expected_pack
        or metadata["class_order"] != list(expected_classes)
        or metadata["sensor"] != expected_sensor
        or metadata["preprocessing_version"] != expected_preprocessing
    ):
        raise ValueError("Checkpoint task identity mismatch (Pack/classes/sensor/preprocessing).")

    config_data = metadata["training_config"]
    if not isinstance(config_data, dict) or set(config_data) != {
        field.name for field in fields(TrainingConfig)
    }:
        raise ValueError("Checkpoint TrainingConfig fields do not match.")
    try:
        config = TrainingConfig(**config_data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid TrainingConfig in checkpoint: {exc}") from exc

    dropout = metadata["model_dropout"]
    if type(dropout) not in {int, float} or not math.isfinite(float(dropout)):
        raise ValueError("Checkpoint model_dropout must be finite numeric.")
    if float(dropout) != config.dropout:
        raise ValueError("Checkpoint dropout does not match TrainingConfig.")

    history = _load_history(metadata["history"])
    best_epoch = metadata["best_epoch"]
    best_validation_ba = metadata["best_validation_balanced_accuracy"]
    serialized_history = _serialize_history(history, best_epoch, best_validation_ba)

    raw_state = payload["model_state"]
    if not isinstance(raw_state, dict):
        raise ValueError("Checkpoint model_state must be a dictionary.")
    model = PhaseResidualMLP(dropout=float(dropout))
    expected_state = model.state_dict()
    if set(raw_state) != set(expected_state):
        raise ValueError("Checkpoint model_state keys do not match architecture.")
    safe_state: dict[str, torch.Tensor] = {}
    for name, template in expected_state.items():
        value = raw_state[name]
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError(f"Checkpoint model state {name!r} must be a dense tensor.")
        if value.device.type != "cpu" or value.dtype != template.dtype or value.shape != template.shape:
            raise ValueError(f"Checkpoint model state {name!r} has invalid device/dtype/shape.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Checkpoint model state {name!r} is non-finite.")
        safe_state[name] = value

    normalizer_payload = _require_exact_keys(
        payload["normalizer_state"],
        NORMALIZER_FIELDS,
        "checkpoint normalizer_state",
    )
    normalizer = PhaseResidualNormalizerState(
        means=normalizer_payload["means"],
        scales=normalizer_payload["scales"],
        valid_counts=normalizer_payload["valid_counts"],
        source_train_count=normalizer_payload["source_train_count"],
    )
    _validate_normalizer_state(normalizer)

    target_device = torch.device(device)
    model.load_state_dict(safe_state, strict=True)
    model.to(target_device)
    model.eval()
    normalizer = PhaseResidualNormalizerState(
        means=normalizer.means.to(target_device),
        scales=normalizer.scales.to(target_device),
        valid_counts=normalizer.valid_counts.to(target_device),
        source_train_count=normalizer.source_train_count,
    )

    return PhaseResidualTrainingResult(
        model=model,
        normalizer=normalizer,
        pack=expected_pack,
        class_order=expected_classes,
        sensor=expected_sensor,
        preprocessing_version=expected_preprocessing,
        config=config,
        history=history,
        best_epoch=best_epoch,
        best_validation_balanced_accuracy=(
            None if best_validation_ba is None else float(best_validation_ba)
        ),
    )


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CHECKPOINT_TYPE",
    "load_phase_residual_checkpoint",
    "read_phase_residual_checkpoint_metadata",
    "save_phase_residual_checkpoint",
]
