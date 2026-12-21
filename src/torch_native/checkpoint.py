"""Safe, versioned PyTorch inference checkpoints for source-only training results."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import torch

from src.torch_native.contracts import INPUT_SHAPE, MASK_ROWS, SIGNAL_ROWS
from src.torch_native.model import (
    CNN_MODEL_ARCHITECTURE,
    MASK_AWARE_MODEL_ARCHITECTURE,
    MODEL_ARCHITECTURE,
    MaskedCNN1D,
    MLPClassifier,
)
from src.torch_native.normalization import NormalizerState
from src.torch_native.training import EpochRecord, TrainingConfig, TrainingResult, _validate_run_identity


CHECKPOINT_SCHEMA_VERSION = 2
CHECKPOINT_TYPE = "mox_torch_native_inference_checkpoint"
SUPPORTED_MODEL_ARCHITECTURES = {
    MODEL_ARCHITECTURE: False,
    MASK_AWARE_MODEL_ARCHITECTURE: True,
    CNN_MODEL_ARCHITECTURE: True,
}
PAYLOAD_FIELDS = {"schema_version", "checkpoint_type", "metadata", "model_state", "normalizer_state"}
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
NORMALIZER_FIELDS = {"means", "scales", "valid_counts"}


def _validate_normalizer_state(state: NormalizerState) -> None:
    if not isinstance(state, NormalizerState):
        raise TypeError("result.normalizer must be a NormalizerState.")
    for name, value in (("means", state.means), ("scales", state.scales)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"normalizer {name} must be a torch.Tensor.")
        if value.layout != torch.strided:
            raise ValueError(f"normalizer {name} must be a dense tensor.")
        if tuple(value.shape) != (INPUT_SHAPE[0],) or value.dtype != torch.float32:
            raise ValueError(f"normalizer {name} must be float32 with shape [36].")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"normalizer {name} contains NaN or infinity.")
    if state.means.device != state.scales.device:
        raise ValueError("normalizer means and scales must share a device.")
    if bool((state.scales <= 0).any().item()):
        raise ValueError("normalizer scales must be strictly positive.")

    if not isinstance(state.valid_counts, torch.Tensor):
        raise TypeError("normalizer valid_counts must be a torch.Tensor.")
    if state.valid_counts.layout != torch.strided:
        raise ValueError("normalizer valid_counts must be a dense tensor.")
    if tuple(state.valid_counts.shape) != (INPUT_SHAPE[0],) or state.valid_counts.dtype != torch.int64:
        raise ValueError("normalizer valid_counts must be int64 with shape [36].")
    if state.valid_counts.device != state.means.device:
        raise ValueError("normalizer tensors must share a device.")
    if bool((state.valid_counts < 0).any().item()):
        raise ValueError("normalizer valid_counts cannot be negative.")
    signal_counts = state.valid_counts[list(SIGNAL_ROWS)]
    if not bool((signal_counts > 0).any().item()):
        raise ValueError("normalizer must have at least one supported signal row.")
    unsupported = signal_counts == 0
    if bool(unsupported.any().item()):
        if bool((state.means[list(SIGNAL_ROWS)][unsupported].abs() > 1e-6).any().item()):
            raise ValueError("normalizer unsupported signal rows must keep zero means.")
        if bool((state.scales[list(SIGNAL_ROWS)][unsupported] != 1).any().item()):
            raise ValueError("normalizer unsupported signal rows must keep unit scales.")
    if bool((state.valid_counts[list(MASK_ROWS)] != 0).any().item()):
        raise ValueError("normalizer mask rows must have zero valid_counts.")
    if bool((state.means[list(MASK_ROWS)] != 0).any().item()):
        raise ValueError("normalizer mask-row means must remain zero.")
    if bool((state.scales[list(MASK_ROWS)] != 1).any().item()):
        raise ValueError("normalizer mask-row scales must remain one.")


def _validate_history(
    history: Sequence[EpochRecord],
    best_epoch: int,
    best_validation_ba: float | None,
) -> list[dict[str, int | float | None]]:
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int):
        raise ValueError("best_epoch must be an integer.")
    if best_validation_ba is not None and (
        isinstance(best_validation_ba, bool)
        or not isinstance(best_validation_ba, (int, float))
        or not math.isfinite(float(best_validation_ba))
    ):
        raise ValueError("best_validation_balanced_accuracy must be finite numeric or None.")
    if not history:
        raise ValueError("Training history must contain at least one epoch.")
    serialized: list[dict[str, int | float | None]] = []
    validation_scores: dict[int, float] = {}

    for expected_epoch, record in enumerate(history, start=1):
        if not isinstance(record, EpochRecord):
            raise TypeError("Training history entries must be EpochRecord values.")
        if type(record.epoch) is not int or record.epoch != expected_epoch:
            raise ValueError("Training history epochs must be contiguous integers and start at one.")
        if (
            type(record.train_loss) not in {int, float}
            or not math.isfinite(float(record.train_loss))
            or record.train_loss < 0
        ):
            raise ValueError("Training history contains invalid train_loss.")
        score = record.validation_balanced_accuracy
        if score is not None:
            if (
                type(score) not in {int, float}
                or not math.isfinite(float(score))
                or not 0.0 <= float(score) <= 1.0
            ):
                raise ValueError("Training history contains invalid validation Balanced Accuracy.")
            validation_scores[record.epoch] = float(score)
        serialized.append(
            {
                "epoch": int(record.epoch),
                "train_loss": float(record.train_loss),
                "validation_balanced_accuracy": (
                    None if score is None else float(score)
                ),
            }
        )

    if validation_scores:
        if len(validation_scores) != len(history):
            raise ValueError("Validation Balanced Accuracy must be present for every epoch or none.")
        if best_epoch not in validation_scores:
            raise ValueError("best_epoch must identify an epoch in the validation history.")
        if best_validation_ba is None or not math.isfinite(float(best_validation_ba)):
            raise ValueError("best_validation_balanced_accuracy is required when validation was used.")
        if float(best_validation_ba) != validation_scores[best_epoch]:
            raise ValueError("Best validation score does not match the selected best_epoch.")
    else:
        if best_validation_ba is not None:
            raise ValueError("best_validation_balanced_accuracy must be None without validation.")
        if best_epoch != len(history):
            raise ValueError("Without validation, best_epoch must equal the final completed epoch.")

    return serialized


def _model_for_architecture(architecture: str, dropout: float):
    if architecture == CNN_MODEL_ARCHITECTURE:
        return MaskedCNN1D(dropout=dropout)
    if architecture == MASK_AWARE_MODEL_ARCHITECTURE:
        return MLPClassifier(dropout=dropout, use_feature_mask=True)
    if architecture == MODEL_ARCHITECTURE:
        return MLPClassifier(dropout=dropout, use_feature_mask=False)
    raise ValueError("Checkpoint model architecture is not supported.")


def _validate_result(result: TrainingResult) -> dict[str, Any]:
    if not isinstance(result, TrainingResult):
        raise TypeError("result must be a TrainingResult.")
    if not isinstance(result.model, (MLPClassifier, MaskedCNN1D)):
        raise TypeError("result.model must be an MLPClassifier or MaskedCNN1D.")
    if not isinstance(result.config, TrainingConfig):
        raise TypeError("result.config must be a TrainingConfig.")

    pack, class_order, sensor, preprocessing_version = _validate_run_identity(
        result.pack,
        result.class_order,
        result.sensor,
        result.preprocessing_version,
    )
    if result.model.dropout_probability != result.config.dropout:
        raise ValueError("Model dropout does not match TrainingConfig.dropout.")
    if result.model.architecture not in SUPPORTED_MODEL_ARCHITECTURES:
        raise ValueError(f"Unsupported model architecture: {result.model.architecture!r}.")
    _validate_normalizer_state(result.normalizer)
    if result.normalizer.means.device != next(result.model.parameters()).device:
        raise ValueError("Model and normalizer state must be on the same device.")

    history = _validate_history(
        result.history,
        result.best_epoch,
        result.best_validation_balanced_accuracy,
    )
    model_state: dict[str, torch.Tensor] = {}
    for name, value in result.model.state_dict().items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Model state {name!r} is not a tensor.")
        if value.layout != torch.strided:
            raise ValueError(f"Model state {name!r} must be a dense tensor.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Model state {name!r} contains NaN or infinity.")
        model_state[name] = value.detach().to(device="cpu").contiguous().clone()

    normalizer_state = {
        "means": result.normalizer.means.detach().to(device="cpu").contiguous().clone(),
        "scales": result.normalizer.scales.detach().to(device="cpu").contiguous().clone(),
        "valid_counts": result.normalizer.valid_counts.detach().to(device="cpu").contiguous().clone(),
    }
    metadata = {
        "pack": pack,
        "class_order": list(class_order),
        "sensor": sensor,
        "preprocessing_version": preprocessing_version,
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


def save_training_checkpoint(
    path: str | Path,
    result: TrainingResult,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save an inference checkpoint using tensors and primitive values only.

    The payload intentionally excludes optimizer state and sample-level data.
    It is an inference artifact, not a resumable optimizer/training-session dump.
    """
    payload = _validate_result(result)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {destination}")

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
            raise FileExistsError(f"Refusing to overwrite existing checkpoint: {destination}")
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def _require_exact_keys(value: Any, expected: set[str], context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{context} keys must be exactly {sorted(expected)}.")
    return value


def read_training_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Read validated metadata from a weights-only checkpoint load on CPU.

    ``torch.load(..., weights_only=True)`` loads the checkpoint payload, including
    state-dict tensors, into CPU memory. This helper does not instantiate the model
    or move its weights to the requested inference device.

    Callers still must pass the returned identity to load_training_checkpoint();
    this helper is intended for checkpoint selection/inference CLIs.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not safely load checkpoint {source}: {exc}") from exc
    payload = _require_exact_keys(payload, PAYLOAD_FIELDS, "checkpoint payload")
    if type(payload["schema_version"]) is not int:
        raise ValueError("Checkpoint schema_version must be an integer.")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version {payload['schema_version']!r}.")
    if payload["checkpoint_type"] != CHECKPOINT_TYPE:
        raise ValueError("Checkpoint type is not a supported inference checkpoint.")
    metadata = _require_exact_keys(payload["metadata"], METADATA_FIELDS, "checkpoint metadata")
    if metadata["model_architecture"] not in SUPPORTED_MODEL_ARCHITECTURES:
        raise ValueError("Checkpoint model architecture is not supported.")
    return {
        key: (list(value) if isinstance(value, list) else value)
        for key, value in metadata.items()
    }


def _load_history(value: Any) -> tuple[EpochRecord, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("Checkpoint metadata history must be a non-empty list.")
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
            raise ValueError("Checkpoint history epochs must be contiguous and start at one.")
        if type(loss) not in {int, float} or not math.isfinite(float(loss)) or loss < 0:
            raise ValueError(f"Checkpoint history item {index} has invalid train_loss.")
        if score is not None and (
            type(score) not in {int, float}
            or not math.isfinite(float(score))
            or not 0.0 <= float(score) <= 1.0
        ):
            raise ValueError(f"Checkpoint history item {index} has invalid validation score.")
        records.append(
            EpochRecord(
                epoch=epoch,
                train_loss=float(loss),
                validation_balanced_accuracy=None if score is None else float(score),
            )
        )
    return tuple(records)


def load_training_checkpoint(
    path: str | Path,
    *,
    expected_pack: str,
    expected_class_order: Sequence[str],
    expected_sensor: str,
    expected_preprocessing_version: str,
    device: torch.device | str = "cpu",
) -> TrainingResult:
    """Safely load a checkpoint and require the caller to confirm task identity.

    torch.load is always called with weights_only=True and first maps data to CPU.
    Expected Pack, class mapping, sensor and preprocessing version are mandatory,
    so a valid file cannot be silently applied to a different transfer direction.
    """
    expected = _validate_run_identity(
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
    if type(payload["schema_version"]) is not int:
        raise ValueError("Checkpoint schema_version must be an integer.")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version {payload['schema_version']!r}.")
    if payload["checkpoint_type"] != CHECKPOINT_TYPE:
        raise ValueError("Checkpoint type is not a supported inference checkpoint.")

    metadata = _require_exact_keys(payload["metadata"], METADATA_FIELDS, "checkpoint metadata")
    architecture = metadata["model_architecture"]
    if architecture not in SUPPORTED_MODEL_ARCHITECTURES:
        raise ValueError("Checkpoint model architecture is not supported.")
    if (
        metadata["pack"] != expected_pack
        or metadata["class_order"] != list(expected_classes)
        or metadata["sensor"] != expected_sensor
        or metadata["preprocessing_version"] != expected_preprocessing
    ):
        raise ValueError("Checkpoint task identity mismatch (Pack/classes/sensor/preprocessing).")

    config_data = metadata["training_config"]
    if not isinstance(config_data, dict):
        raise ValueError("Checkpoint training_config must be a plain dictionary.")
    expected_config_keys = {item.name for item in fields(TrainingConfig)}
    if set(config_data) != expected_config_keys:
        raise ValueError("Checkpoint training_config keys do not match TrainingConfig.")
    try:
        config = TrainingConfig(**config_data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Checkpoint contains invalid TrainingConfig: {exc}") from exc

    dropout = metadata["model_dropout"]
    if type(dropout) not in {int, float} or not math.isfinite(float(dropout)):
        raise ValueError("Checkpoint model_dropout must be finite numeric.")
    if float(dropout) != config.dropout:
        raise ValueError("Checkpoint model_dropout does not match TrainingConfig.dropout.")

    history = _load_history(metadata["history"])
    best_epoch = metadata["best_epoch"]
    best_validation_ba = metadata["best_validation_balanced_accuracy"]
    # Reuse the same semantic checks as the save path.
    _validate_history(history, best_epoch, best_validation_ba)

    raw_state = payload["model_state"]
    if not isinstance(raw_state, dict):
        raise ValueError("Checkpoint model_state must be a plain tensor dictionary.")
    model = _model_for_architecture(architecture, float(dropout))
    expected_state = model.state_dict()
    if set(raw_state) != set(expected_state):
        raise ValueError("Checkpoint model_state keys do not match model architecture.")
    safe_state: dict[str, torch.Tensor] = {}
    for name, template in expected_state.items():
        value = raw_state[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Checkpoint model state {name!r} is not a tensor.")
        if value.layout != torch.strided:
            raise ValueError(f"Checkpoint model state {name!r} must be a dense tensor.")
        if value.device.type != "cpu" or value.dtype != template.dtype or value.shape != template.shape:
            raise ValueError(f"Checkpoint model state {name!r} has invalid device/dtype/shape.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Checkpoint model state {name!r} contains non-finite values.")
        safe_state[name] = value

    normalizer_payload = _require_exact_keys(
        payload["normalizer_state"],
        NORMALIZER_FIELDS,
        "checkpoint normalizer_state",
    )
    normalizer = NormalizerState(
        means=normalizer_payload["means"],
        scales=normalizer_payload["scales"],
        valid_counts=normalizer_payload["valid_counts"],
    )
    _validate_normalizer_state(normalizer)

    target_device = torch.device(device)
    model.load_state_dict(safe_state, strict=True)
    model.to(target_device)
    model.eval()
    normalizer = NormalizerState(
        means=normalizer.means.to(device=target_device),
        scales=normalizer.scales.to(device=target_device),
        valid_counts=normalizer.valid_counts.to(device=target_device),
    )

    return TrainingResult(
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
