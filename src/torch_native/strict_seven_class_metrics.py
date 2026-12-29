"""Strict, Pack-local seven-class Balanced Accuracy contract.

Future-experiment metric adapter. Does not change legacy M40 scoring or
implement the competition-level BA1/BA2/T adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from src.torch_native.contracts import CLASS_COUNT, encode_labels, pack_class_order
from src.torch_native.metrics import build_confusion_matrix, compute_classification_metrics

MetricStatus = Literal["VALID", "INVALID"]
_ALLOWED_DIRECTIONS = frozenset({"A_to_B", "B_to_A"})


@dataclass(frozen=True)
class StrictSevenClassMetricResult:
    """Strict Pack/direction BACC with auditable class diagnostics."""

    status: MetricStatus
    pack: str
    direction: str
    class_order: tuple[str, ...]
    support_by_class: tuple[tuple[str, int], ...]
    predicted_support_by_class: tuple[tuple[str, int], ...] | None
    confusion_matrix: tuple[tuple[int, ...], ...] | None
    per_class_recall: tuple[tuple[str, float | None], ...]
    balanced_accuracy: float | None
    invalid_reasons: tuple[str, ...]


def compute_strict_seven_class_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    pack: str,
    direction: str,
    class_order: Sequence[str],
) -> StrictSevenClassMetricResult:
    """Compute Pack-local seven-class BACC or return explicit INVALID status.

    Labels must be Pack-scoped (for example Pack_2::Analyte_1). Pack,
    direction and the complete canonical class_order are mandatory. Each
    true class must have positive support. There is no observed-class
    denominator fallback; valid BACC delegates to the canonical Torch scorer.
    """

    normalized_pack = pack.strip() if isinstance(pack, str) else str(pack)
    normalized_direction = direction.strip() if isinstance(direction, str) else str(direction)
    reasons: list[str] = []

    try:
        expected_order = pack_class_order(normalized_pack)
    except (TypeError, ValueError):
        expected_order = ()
        reasons.append("pack must be a valid non-empty Pack identifier.")

    try:
        supplied_order = tuple(class_order)
    except TypeError:
        supplied_order = ()
        reasons.append("class_order must be a sequence of seven Pack-scoped labels.")

    if expected_order and supplied_order != expected_order:
        reasons.append(
            "class_order must exactly match the Pack-local canonical order "
            "(air, Analyte_1, ..., Analyte_6)."
        )
    if normalized_direction not in _ALLOWED_DIRECTIONS:
        reasons.append("direction must be explicitly set to A_to_B or B_to_A.")

    true_values = tuple(str(value) for value in y_true)
    pred_values = tuple(str(value) for value in y_pred)
    if not true_values or not pred_values:
        reasons.append("y_true and y_pred must both be non-empty.")
    if len(true_values) != len(pred_values):
        reasons.append("y_true and y_pred must have identical lengths.")

    support_counts = {
        label: sum(value == label for value in true_values)
        for label in expected_order
    }
    support = tuple((label, support_counts[label]) for label in expected_order)

    expected_set = set(expected_order)
    unknown_true = sorted(set(true_values) - expected_set)
    unknown_pred = sorted(set(pred_values) - expected_set)
    if unknown_true:
        reasons.append(f"y_true contains labels outside {normalized_pack}: {unknown_true}.")
    if unknown_pred:
        reasons.append(f"y_pred contains labels outside {normalized_pack}: {unknown_pred}.")

    missing = [label for label, count in support if count == 0]
    if missing:
        reasons.append(f"true support is zero for required classes: {missing}.")

    matrix_tuple: tuple[tuple[int, ...], ...] | None = None
    predicted_support: tuple[tuple[str, int], ...] | None = None
    recalls: tuple[tuple[str, float | None], ...] = tuple(
        (label, None) for label in expected_order
    )

    can_build_matrix = (
        bool(expected_order)
        and bool(true_values)
        and len(true_values) == len(pred_values)
        and not unknown_true
        and not unknown_pred
    )
    if can_build_matrix:
        # Never infer/sort a class order from the observed sample.
        # encode_labels rejects labels belonging to any other Pack.
        encoded_true = encode_labels(true_values, expected_order)
        encoded_pred = encode_labels(pred_values, expected_order)
        matrix = build_confusion_matrix(
            encoded_true,
            encoded_pred,
            class_count=CLASS_COUNT,
            require_all_true_classes=False,
        )
        matrix_tuple = tuple(
            tuple(int(value) for value in row)
            for row in matrix.cpu().tolist()
        )
        predicted_counts = matrix.sum(dim=0).cpu().tolist()
        predicted_support = tuple(
            (label, int(predicted_counts[index]))
            for index, label in enumerate(expected_order)
        )
        diagnostic_recalls: list[tuple[str, float | None]] = []
        for index, label in enumerate(expected_order):
            class_support = support_counts[label]
            recall = (
                float(matrix[index, index].item()) / class_support
                if class_support > 0
                else None
            )
            diagnostic_recalls.append((label, recall))
        recalls = tuple(diagnostic_recalls)

    if reasons:
        return StrictSevenClassMetricResult(
            status="INVALID",
            pack=normalized_pack,
            direction=normalized_direction,
            class_order=expected_order,
            support_by_class=support,
            predicted_support_by_class=predicted_support,
            confusion_matrix=matrix_tuple,
            per_class_recall=recalls,
            balanced_accuracy=None,
            invalid_reasons=tuple(reasons),
        )

    canonical = compute_classification_metrics(
        encode_labels(true_values, expected_order),
        encode_labels(pred_values, expected_order),
        class_count=CLASS_COUNT,
        require_all_true_classes=True,
    )
    canonical_recalls = tuple(
        (label, float(canonical.per_class_recall[index].item()))
        for index, label in enumerate(expected_order)
    )
    canonical_matrix = tuple(
        tuple(int(value) for value in row)
        for row in canonical.confusion_matrix.cpu().tolist()
    )
    canonical_predicted_support = tuple(
        (label, int(canonical.confusion_matrix.sum(dim=0)[index].item()))
        for index, label in enumerate(expected_order)
    )
    return StrictSevenClassMetricResult(
        status="VALID",
        pack=normalized_pack,
        direction=normalized_direction,
        class_order=expected_order,
        support_by_class=support,
        predicted_support_by_class=canonical_predicted_support,
        confusion_matrix=canonical_matrix,
        per_class_recall=canonical_recalls,
        balanced_accuracy=float(canonical.balanced_accuracy.item()),
        invalid_reasons=(),
    )