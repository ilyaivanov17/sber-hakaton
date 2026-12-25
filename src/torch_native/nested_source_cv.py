"""Deterministic nested, date-grouped source-only cross-validation helpers.

The outer held-out group is never passed to this module's inner-fold builder.
Inner folds keep every (Pack, measurement_date) group intact and are shared
between the M13 and M18 runners.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

NESTED_SOURCE_CV_PROTOCOL = "nested_pack_date_grouped_3fold_v1"
INNER_FOLD_COUNT = 3
FIXED_EPOCH_FALLBACK = 30


@dataclass(frozen=True)
class InnerSourceFold:
    """One deterministic grouped split expressed as positional indices."""

    fold_id: str
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    validation_groups: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class NestedSourceCVPlan:
    """Inner CV folds, or a deterministic fixed-epoch fallback reason."""

    folds: tuple[InnerSourceFold, ...]
    candidate_group_count: int
    fallback_reason: str | None

    @property
    def uses_inner_cv(self) -> bool:
        return bool(self.folds) and self.fallback_reason is None


def _as_int_labels(labels: Sequence[int]) -> list[int]:
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().tolist()  # type: ignore[assignment,union-attr]
    values = [int(value) for value in labels]
    if any(value < 0 for value in values):
        raise ValueError("labels must be non-negative class indices.")
    return values


def build_nested_source_cv_plan(
    sample_ids: Sequence[str],
    labels: Sequence[int],
    group_keys: Sequence[tuple[str, str]],
    outer_train_indices: Sequence[int],
    outer_test_indices: Sequence[int],
    *,
    class_count: int = 7,
    fold_count: int = INNER_FOLD_COUNT,
) -> NestedSourceCVPlan:
    """Build deterministic inner group folds using only outer-TRAIN samples.

    Groups are sorted by (Pack, measurement_date) and assigned round-robin to
    exactly three validation buckets. Every bucket must preserve all classes in
    both inner TRAIN and inner VALIDATION. If any bucket is invalid, the entire
    inner procedure fails closed and the caller uses its predeclared fixed
    epoch fallback; it must not repair the split by inspecting outer TEST.
    """
    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count < 2:
        raise ValueError("class_count must be an integer >= 2.")
    if isinstance(fold_count, bool) or not isinstance(fold_count, int) or fold_count < 2:
        raise ValueError("fold_count must be an integer >= 2.")
    ids = tuple(sample_ids)
    if not ids or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("sample_ids must be non-empty strings.")
    if len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be unique.")
    label_values = _as_int_labels(labels)
    if len(label_values) != len(ids) or len(group_keys) != len(ids):
        raise ValueError("sample_ids, labels and group_keys must have equal length.")
    if any(value >= class_count for value in label_values):
        raise ValueError("labels contain an index outside class_count.")

    normalized_groups: list[tuple[str, str]] = []
    for value in group_keys:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("each group key must be (Pack, measurement_date).")
        pack, measurement_date = value
        if not isinstance(pack, str) or not pack.strip():
            raise ValueError("group Pack values must be non-empty strings.")
        if not isinstance(measurement_date, str) or not measurement_date.strip():
            raise ValueError("group measurement_date values must be non-empty strings.")
        normalized_groups.append((pack.strip(), measurement_date.strip()))

    all_indices = set(range(len(ids)))
    train_indices = tuple(int(value) for value in outer_train_indices)
    test_indices = tuple(int(value) for value in outer_test_indices)
    if len(set(train_indices)) != len(train_indices) or len(set(test_indices)) != len(test_indices):
        raise ValueError("outer indices must not contain duplicates.")
    if any(value not in all_indices for value in train_indices + test_indices):
        raise ValueError("outer indices contain an out-of-range position.")
    train_set = set(train_indices)
    test_set = set(test_indices)
    if train_set & test_set:
        raise ValueError("outer TRAIN and outer TEST indices overlap.")
    if train_set | test_set != all_indices:
        raise ValueError("outer TRAIN and outer TEST must partition all source samples.")
    if not train_indices or not test_indices:
        raise ValueError("outer TRAIN and outer TEST must both be non-empty.")

    required_classes = set(range(class_count))
    outer_train_classes = {label_values[index] for index in train_indices}
    if outer_train_classes != required_classes:
        missing = sorted(required_classes - outer_train_classes)
        raise ValueError(f"outer TRAIN is missing classes required for refit: {missing}.")

    groups = sorted({normalized_groups[index] for index in train_indices})
    if len(groups) < fold_count:
        return NestedSourceCVPlan(
            folds=(),
            candidate_group_count=len(groups),
            fallback_reason=f"fewer_than_{fold_count}_outer_train_groups",
        )

    buckets: list[list[tuple[str, str]]] = [[] for _ in range(fold_count)]
    for position, group in enumerate(groups):
        buckets[position % fold_count].append(group)

    planned: list[InnerSourceFold] = []
    for bucket_index, validation_groups_list in enumerate(buckets, start=1):
        validation_group_set = set(validation_groups_list)
        validation_indices = tuple(
            index for index in train_indices
            if normalized_groups[index] in validation_group_set
        )
        inner_train_indices = tuple(
            index for index in train_indices
            if normalized_groups[index] not in validation_group_set
        )
        validation_classes = {label_values[index] for index in validation_indices}
        inner_train_classes = {label_values[index] for index in inner_train_indices}
        if validation_classes != required_classes:
            missing = sorted(required_classes - validation_classes)
            return NestedSourceCVPlan(
                folds=(),
                candidate_group_count=len(groups),
                fallback_reason=f"inner_fold_{bucket_index}_validation_missing_classes_{missing}",
            )
        if inner_train_classes != required_classes:
            missing = sorted(required_classes - inner_train_classes)
            return NestedSourceCVPlan(
                folds=(),
                candidate_group_count=len(groups),
                fallback_reason=f"inner_fold_{bucket_index}_train_missing_classes_{missing}",
            )
        if set(inner_train_indices) & set(validation_indices):
            raise RuntimeError("inner TRAIN and VALIDATION unexpectedly overlap.")
        if set(inner_train_indices) | set(validation_indices) != train_set:
            raise RuntimeError("inner split does not partition outer TRAIN.")
        if any(index in test_set for index in inner_train_indices + validation_indices):
            raise RuntimeError("outer TEST leaked into an inner split.")
        planned.append(
            InnerSourceFold(
                fold_id=f"inner_{bucket_index}",
                train_indices=inner_train_indices,
                validation_indices=validation_indices,
                validation_groups=tuple(validation_groups_list),
            )
        )

    return NestedSourceCVPlan(
        folds=tuple(planned),
        candidate_group_count=len(groups),
        fallback_reason=None,
    )


def select_refit_epoch(
    inner_best_epochs: Sequence[int],
    *,
    fallback_epochs: int = FIXED_EPOCH_FALLBACK,
) -> tuple[int, str]:
    """Return the lower median of inner best epochs or the fixed fallback."""
    if isinstance(fallback_epochs, bool) or not isinstance(fallback_epochs, int) or fallback_epochs < 1:
        raise ValueError("fallback_epochs must be a positive integer.")
    values = sorted(int(value) for value in inner_best_epochs)
    if not values:
        return fallback_epochs, "fixed_epoch_fallback"
    if any(value < 1 or value > fallback_epochs for value in values):
        raise ValueError("inner best epochs must be within [1, fallback_epochs].")
    return values[(len(values) - 1) // 2], "lower_median_inner_best_epoch"
