"""Tensor and label contracts for the final PyTorch-only pipeline."""

from __future__ import annotations

from collections.abc import Sequence

import torch


CLASS_NAMES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
CLASS_COUNT = len(CLASS_NAMES)
INPUT_SHAPE = (36, 100)
FEATURE_MASK_SHAPE = (2, 17, 100)
MASK_ROWS = (17, 35)
SIGNAL_ROWS = tuple(range(17)) + tuple(range(18, 35))
COOLING_SIGNAL_ROWS = tuple(range(17))
HEATING_SIGNAL_ROWS = tuple(range(18, 35))
MASK_ATOL = 1e-6
FEATURE_MASK_SENTINEL = 0.0


class NoFeatureSupportError(ValueError):
    """Raised when a technically processed sample has no usable feature points."""


def _context(sample_id: str | None, sensor: str | None) -> str:
    parts = []
    if sample_id:
        parts.append(str(sample_id))
    if sensor:
        parts.append(f"sensor={sensor}")
    return f"[{', '.join(parts)}] " if parts else ""


def _require_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}.")


def validate_feature_sample(
    features: torch.Tensor,
    sample_id: str | None = None,
    sensor: str | None = None,
) -> torch.Tensor:
    """Validate one single-sensor feature tensor with shape [36, 100]."""
    _require_tensor(features, "features")
    prefix = _context(sample_id, sensor)

    if features.dtype != torch.float32:
        raise TypeError(f"{prefix}features must have dtype torch.float32, got {features.dtype}.")
    if tuple(features.shape) != INPUT_SHAPE:
        raise ValueError(f"{prefix}expected feature shape {INPUT_SHAPE}, got {tuple(features.shape)}.")
    if not bool(torch.isfinite(features).all().item()):
        raise ValueError(f"{prefix}features contain NaN or infinity.")

    for mask_row in MASK_ROWS:
        mask = features[mask_row]
        is_binary = (mask.abs() <= MASK_ATOL) | ((mask - 1.0).abs() <= MASK_ATOL)
        if not bool(is_binary.all().item()):
            raise ValueError(f"{prefix}validity mask row {mask_row} must contain only 0/1.")

    return features


def validate_feature_mask(
    feature_mask: torch.Tensor,
    features: torch.Tensor | None = None,
    sample_id: str | None = None,
    sensor: str | None = None,
    *,
    require_support: bool = False,
) -> torch.Tensor:
    """Validate the per-channel feature-usable mask and its pairing with X.

    The mask is bool[2,17,100] in (cooling, heating) x R1..R17 x grid order.
    When X is supplied, mask-true positions must be inside the corresponding
    shared temperature-support row, and mask-false signal positions must hold
    the deterministic zero sentinel. The shared mask rows remain temperature
    support only and are not reinterpreted as per-channel usability.
    """
    _require_tensor(feature_mask, "feature_mask")
    prefix = _context(sample_id, sensor)
    if feature_mask.dtype != torch.bool:
        raise TypeError(f"{prefix}feature_mask must have dtype torch.bool.")
    if tuple(feature_mask.shape) != FEATURE_MASK_SHAPE:
        raise ValueError(
            f"{prefix}expected feature_mask shape {FEATURE_MASK_SHAPE}, "
            f"got {tuple(feature_mask.shape)}."
        )
    if features is not None:
        validate_feature_sample(features, sample_id=sample_id, sensor=sensor)
        if feature_mask.device != features.device:
            raise ValueError(f"{prefix}feature_mask and features must share a device.")
        for direction, (mask_row, signal_rows) in enumerate(
            ((MASK_ROWS[0], COOLING_SIGNAL_ROWS), (MASK_ROWS[1], HEATING_SIGNAL_ROWS))
        ):
            direction_mask = feature_mask[direction]
            shared_support = features[mask_row] > 0.5
            if bool((direction_mask.any(dim=0) & ~shared_support).any().item()):
                raise ValueError(
                    f"{prefix}feature_mask[{direction}] is true outside the shared "
                    "temperature-support mask."
                )
            invalid = ~direction_mask
            if bool((features[list(signal_rows)][invalid].abs() > MASK_ATOL).any().item()):
                raise ValueError(
                    f"{prefix}feature_mask[{direction}] is false at a non-sentinel "
                    "signal value."
                )
    if require_support and not bool(feature_mask.any().item()):
        raise NoFeatureSupportError(
            f"{prefix}measurement has no feature support (M_feature is all false)."
        )
    return feature_mask


def validate_feature_mask_batch(
    feature_mask: torch.Tensor,
    features: torch.Tensor | None = None,
    sample_ids: Sequence[str] | None = None,
    sensor: str | None = None,
    *,
    require_support: bool = False,
) -> torch.Tensor:
    """Validate a batch of per-channel masks with shape [N, 2, 17, 100]."""
    _require_tensor(feature_mask, "feature_mask")
    if feature_mask.ndim != 4 or tuple(feature_mask.shape[1:]) != FEATURE_MASK_SHAPE:
        raise ValueError(
            "Expected feature_mask batch shape "
            f"[N, {FEATURE_MASK_SHAPE[0]}, {FEATURE_MASK_SHAPE[1]}, {FEATURE_MASK_SHAPE[2]}], "
            f"got {tuple(feature_mask.shape)}."
        )
    if feature_mask.shape[0] == 0:
        raise ValueError("Feature mask batch must contain at least one measurement.")
    if feature_mask.dtype != torch.bool:
        raise TypeError("Feature mask batch must have dtype torch.bool.")
    if sample_ids is not None and len(sample_ids) != feature_mask.shape[0]:
        raise ValueError(
            f"sample_ids length {len(sample_ids)} does not match mask batch size "
            f"{feature_mask.shape[0]}."
        )
    if features is None:
        if require_support:
            unsupported = ~feature_mask.flatten(1).any(dim=1)
            if bool(unsupported.any().item()):
                index = int(torch.nonzero(unsupported, as_tuple=False)[0, 0].item())
                sample_id = sample_ids[index] if sample_ids is not None else None
                raise NoFeatureSupportError(
                    f"{_context(sample_id, sensor)}measurement has no feature support "
                    "(M_feature is all false)."
                )
        return feature_mask

    validate_feature_batch(features, sample_ids=sample_ids, sensor=sensor)
    if feature_mask.shape[0] != features.shape[0]:
        raise ValueError("feature_mask batch size must match features batch size.")
    if feature_mask.device != features.device:
        raise ValueError("feature_mask and features must share a device.")
    for direction, (mask_row, signal_rows) in enumerate(
        ((MASK_ROWS[0], COOLING_SIGNAL_ROWS), (MASK_ROWS[1], HEATING_SIGNAL_ROWS))
    ):
        direction_mask = feature_mask[:, direction]
        shared_support = features[:, mask_row, :] > 0.5
        if bool((direction_mask.any(dim=1) & ~shared_support).any().item()):
            raise ValueError(
                f"feature_mask[{direction}] is true outside the shared "
                "temperature-support mask."
            )
        invalid = ~direction_mask
        if bool((features[:, list(signal_rows), :][invalid].abs() > MASK_ATOL).any().item()):
            raise ValueError(
                f"feature_mask[{direction}] is false at a non-sentinel signal value."
            )
    if require_support:
        supported = feature_mask.flatten(1).any(dim=1)
        if not bool(supported.all().item()):
            unsupported = ~supported
            index = int(torch.nonzero(unsupported, as_tuple=False)[0, 0].item())
            sample_id = None
            if sample_ids is not None and index < len(sample_ids):
                sample_id = sample_ids[index]
            raise NoFeatureSupportError(
                f"{_context(sample_id, sensor)}measurement has no feature support "
                "(M_feature is all false)."
            )
    return feature_mask


def validate_feature_batch(
    features: torch.Tensor,
    sample_ids: Sequence[str] | None = None,
    sensor: str | None = None,
) -> torch.Tensor:
    """Validate a batch of single-sensor features with shape [N, 36, 100]."""
    _require_tensor(features, "features")
    if features.ndim != 3 or tuple(features.shape[1:]) != INPUT_SHAPE:
        raise ValueError(
            f"Expected feature batch shape [N, {INPUT_SHAPE[0]}, {INPUT_SHAPE[1]}], "
            f"got {tuple(features.shape)}."
        )
    if features.shape[0] == 0:
        raise ValueError("Feature batch must contain at least one measurement.")
    if features.dtype != torch.float32:
        raise TypeError(f"Feature batch must have dtype torch.float32, got {features.dtype}.")
    if not bool(torch.isfinite(features).all().item()):
        raise ValueError("Feature batch contains NaN or infinity.")

    for mask_row in MASK_ROWS:
        mask = features[:, mask_row, :]
        is_binary = (mask.abs() <= MASK_ATOL) | ((mask - 1.0).abs() <= MASK_ATOL)
        invalid = ~is_binary
        if bool(invalid.any().item()):
            bad_sample = int(torch.nonzero(invalid.any(dim=1), as_tuple=False)[0, 0].item())
            sample_id = None
            if sample_ids is not None and bad_sample < len(sample_ids):
                sample_id = sample_ids[bad_sample]
            prefix = _context(sample_id, sensor)
            raise ValueError(
                f"{prefix}validity mask row {mask_row} must contain only 0/1."
            )

    if sample_ids is not None and len(sample_ids) != features.shape[0]:
        raise ValueError(
            f"sample_ids length {len(sample_ids)} does not match batch size {features.shape[0]}."
        )
    return features


def _count_class_indices(labels: torch.Tensor, class_count: int) -> torch.Tensor:
    """Count class occurrences using deterministic equality and integer reduction."""
    class_indices = torch.arange(class_count, dtype=torch.int64, device=labels.device)
    return (labels.unsqueeze(1) == class_indices.unsqueeze(0)).sum(dim=0, dtype=torch.int64)


def validate_label_tensor(
    labels: torch.Tensor,
    class_count: int = CLASS_COUNT,
    expected_count: int | None = None,
    require_all_classes: bool = False,
) -> torch.Tensor:
    """Validate integer class indices; class meanings remain Pack-scoped."""
    _require_tensor(labels, "labels")
    if labels.dtype != torch.int64:
        raise TypeError(f"labels must have dtype torch.int64, got {labels.dtype}.")
    if labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("labels must be a non-empty 1D tensor.")
    if class_count < 2:
        raise ValueError("class_count must be at least 2.")
    if expected_count is not None and labels.numel() != expected_count:
        raise ValueError(
            f"Expected {expected_count} labels, received {labels.numel()}."
        )
    if bool(((labels < 0) | (labels >= class_count)).any().item()):
        raise ValueError(f"labels must be in the range [0, {class_count - 1}].")
    if require_all_classes:
        counts = _count_class_indices(labels, class_count)
        if bool((counts == 0).any().item()):
            missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
            raise ValueError(f"labels are missing required classes: {missing}.")
    return labels


def pack_class_order(pack: str) -> tuple[str, ...]:
    """Return the canonical seven-class label order for one Pack."""
    if not isinstance(pack, str) or not pack.strip() or "::" in pack:
        raise ValueError("pack must be a non-empty Pack identifier without '::'.")
    canonical_pack = pack.strip()
    return tuple(f"{canonical_pack}::{name}" for name in CLASS_NAMES)


def encode_labels(
    labels: Sequence[str],
    class_order: Sequence[str],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Encode labels using an explicit class order for exactly one Pack."""
    if len(class_order) != CLASS_COUNT:
        raise ValueError(f"class_order must contain exactly {CLASS_COUNT} Pack-scoped classes.")
    if len(class_order) != len(set(class_order)):
        raise ValueError("class_order contains duplicate class names.")
    first = str(class_order[0]) if class_order else ""
    if "::" not in first:
        raise ValueError("class_order labels must be Pack-scoped.")
    pack = first.split("::", 1)[0]
    if tuple(class_order) != pack_class_order(pack):
        raise ValueError("class_order must follow the canonical order: air, Analyte_1..Analyte_6.")
    if not labels:
        raise ValueError("labels must not be empty.")

    mapping = {name: index for index, name in enumerate(class_order)}
    unknown = sorted({str(label) for label in labels} - set(mapping))
    if unknown:
        raise ValueError(f"Labels outside the configured Pack-scoped class order: {unknown}.")

    values = [mapping[str(label)] for label in labels]
    return torch.tensor(values, dtype=torch.int64, device=device)
