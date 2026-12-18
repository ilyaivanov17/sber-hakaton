"""Classification metrics implemented entirely with PyTorch tensors."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.torch_native.contracts import CLASS_COUNT, validate_label_tensor


@dataclass(frozen=True)
class ClassificationMetrics:
    confusion_matrix: torch.Tensor
    per_class_precision: torch.Tensor
    per_class_recall: torch.Tensor
    balanced_accuracy: torch.Tensor
    precision_macro: torch.Tensor
    recall_macro: torch.Tensor


def build_confusion_matrix(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    class_count: int = CLASS_COUNT,
    require_all_true_classes: bool = False,
) -> torch.Tensor:
    """Return integer counts with rows=true labels and columns=predicted labels."""
    validate_label_tensor(y_true, class_count=class_count)
    validate_label_tensor(y_pred, class_count=class_count, expected_count=y_true.numel())
    if y_true.device != y_pred.device:
        raise ValueError("y_true and y_pred must be on the same device.")

    if require_all_true_classes:
        class_indices = torch.arange(class_count, dtype=torch.int64, device=y_true.device)
        counts = (y_true.unsqueeze(1) == class_indices.unsqueeze(0)).sum(
            dim=0,
            dtype=torch.int64,
        )
        if bool((counts == 0).any().item()):
            missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
            raise ValueError(f"y_true is missing required classes: {missing}.")

    flat_indices = y_true * class_count + y_pred
    bin_indices = torch.arange(
        class_count * class_count,
        dtype=torch.int64,
        device=flat_indices.device,
    )
    return (flat_indices.unsqueeze(1) == bin_indices.unsqueeze(0)).sum(
        dim=0,
        dtype=torch.int64,
    ).reshape(class_count, class_count)


def compute_classification_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    class_count: int = CLASS_COUNT,
    require_all_true_classes: bool = True,
) -> ClassificationMetrics:
    """Compute BA, macro precision/recall and confusion matrix.

    A class with no predicted examples receives precision zero. In the
    seven-class project evaluation all true classes are expected to be present;
    callers may explicitly disable that guard for diagnostic calculations.
    """
    matrix = build_confusion_matrix(
        y_true,
        y_pred,
        class_count=class_count,
        require_all_true_classes=require_all_true_classes,
    )
    counts = matrix.to(dtype=torch.float64)
    diagonal = torch.diagonal(counts)
    true_support = counts.sum(dim=1)
    predicted_support = counts.sum(dim=0)

    per_class_recall = torch.where(
        true_support > 0,
        diagonal / true_support.clamp_min(1.0),
        torch.zeros_like(diagonal),
    )
    per_class_precision = torch.where(
        predicted_support > 0,
        diagonal / predicted_support.clamp_min(1.0),
        torch.zeros_like(diagonal),
    )

    recall_macro = per_class_recall.mean()
    precision_macro = per_class_precision.mean()
    return ClassificationMetrics(
        confusion_matrix=matrix,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        balanced_accuracy=recall_macro,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
    )
