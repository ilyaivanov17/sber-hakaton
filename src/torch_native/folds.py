"""Leakage-aware parsing of Pack-scoped leave-one-date-out fold assignments."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.io import validate_feature_manifest_rows


FOLD_ASSIGNMENT_FIELDS = (
    "fold_id",
    "pack",
    "test_date",
    "sample_id",
    "class_label",
    "split",
)


@dataclass(frozen=True)
class FoldPlan:
    """One outer fold, deliberately exposing no labels for its TEST samples."""

    fold_id: str
    pack: str
    test_date: str
    train_sample_ids: tuple[str, ...]
    train_class_labels: tuple[str, ...]
    test_sample_ids: tuple[str, ...]


def _required_text(value: Any, field_name: str, row_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Fold assignment row {row_number}: {field_name} must be non-empty."
        )
    return value.strip()


def read_fold_assignments(
    path: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
) -> tuple[FoldPlan, ...]:
    """Read and validate date-blocked folds against the metadata-only feature manifest.

    The returned plans contain source TRAIN labels but only TEST sample IDs.
    TEST labels in the assignment CSV are intentionally not read into the plans;
    the evaluator may obtain them separately after predictions are fixed.
    No feature tensor files are opened by this function.
    """
    manifest = validate_feature_manifest_rows(feature_manifest_rows)
    manifest_by_id = {row["sample_id"]: row for row in manifest}

    assignments_path = Path(path)
    if not assignments_path.is_file():
        raise FileNotFoundError(f"Fold assignment file not found: {assignments_path}")

    with assignments_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Fold assignment file has no header: {assignments_path}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Fold assignment CSV contains duplicate column names.")
        missing = set(FOLD_ASSIGNMENT_FIELDS) - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Fold assignment CSV is missing columns: {sorted(missing)}."
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"Fold assignment file contains no rows: {assignments_path}")

    groups: dict[str, dict[str, Any]] = {}
    cohort_by_pack: dict[str, set[str]] = {}
    test_assignment_counts: dict[str, int] = {}

    for row_number, source in enumerate(rows, start=2):
        if None in source:
            raise ValueError(
                f"Fold assignment row {row_number} has more values than the header."
            )

        fold_id = _required_text(source.get("fold_id"), "fold_id", row_number)
        pack = _required_text(source.get("pack"), "pack", row_number)
        test_date = _required_text(source.get("test_date"), "test_date", row_number)
        sample_id = _required_text(source.get("sample_id"), "sample_id", row_number)
        split = _required_text(source.get("split"), "split", row_number).upper()

        try:
            parsed_date = date.fromisoformat(test_date)
        except ValueError as exc:
            raise ValueError(
                f"Fold assignment row {row_number}: invalid test_date {test_date!r}."
            ) from exc
        if parsed_date.isoformat() != test_date:
            raise ValueError(
                f"Fold assignment row {row_number}: test_date must use YYYY-MM-DD."
            )

        expected_fold_id = f"{pack}_leave_date_{test_date}"
        if fold_id != expected_fold_id:
            raise ValueError(
                f"Fold assignment row {row_number}: fold_id must be "
                f"{expected_fold_id!r}, got {fold_id!r}."
            )
        if split not in {"TRAIN", "TEST"}:
            raise ValueError(
                f"Fold assignment row {row_number}: split must be TRAIN or TEST."
            )

        metadata = manifest_by_id.get(sample_id)
        if metadata is None:
            raise ValueError(
                f"Fold assignment row {row_number}: sample_id {sample_id!r} "
                "is absent from the feature manifest."
            )
        if metadata["pack"] != pack:
            raise ValueError(
                f"Fold assignment row {row_number}: Pack mismatch for {sample_id!r}; "
                f"fold says {pack!r}, manifest says {metadata['pack']!r}."
            )

        expected_split = (
            "TEST" if metadata["measurement_date"] == test_date else "TRAIN"
        )
        if split != expected_split:
            raise ValueError(
                f"Fold assignment row {row_number}: {sample_id!r} must be "
                f"{expected_split} for test_date {test_date}, not {split}."
            )

        group = groups.setdefault(
            fold_id,
            {
                "pack": pack,
                "test_date": test_date,
                "seen_ids": set(),
                "train": [],
                "test": [],
            },
        )
        if group["pack"] != pack or group["test_date"] != test_date:
            raise ValueError(f"Fold {fold_id!r} contains inconsistent metadata.")
        if sample_id in group["seen_ids"]:
            raise ValueError(
                f"Fold {fold_id!r} contains duplicate sample_id {sample_id!r}."
            )
        group["seen_ids"].add(sample_id)
        cohort_by_pack.setdefault(pack, set()).add(sample_id)

        if split == "TRAIN":
            # TRAIN labels are needed for source-only fitting.
            class_label = _required_text(
                source.get("class_label"),
                "class_label",
                row_number,
            )
            if class_label != metadata["class_label"]:
                raise ValueError(
                    f"Fold assignment row {row_number}: TRAIN class_label mismatch "
                    f"for {sample_id!r}."
                )
            if not class_label.startswith(f"{pack}::"):
                raise ValueError(
                    f"Fold assignment row {row_number}: class_label is not Pack-scoped."
                )
            group["train"].append((sample_id, class_label))
        else:
            # Do not inspect source["class_label"] for TEST rows.
            group["test"].append(sample_id)
            test_assignment_counts[sample_id] = (
                test_assignment_counts.get(sample_id, 0) + 1
            )

    plans: list[FoldPlan] = []
    for fold_id in sorted(groups):
        group = groups[fold_id]
        pack = group["pack"]
        test_date = group["test_date"]
        expected_cohort = cohort_by_pack[pack]
        if group["seen_ids"] != expected_cohort:
            missing_ids = sorted(expected_cohort - group["seen_ids"])
            extra_ids = sorted(group["seen_ids"] - expected_cohort)
            raise ValueError(
                f"Fold {fold_id!r} does not cover the same Pack cohort; "
                f"missing={missing_ids}, extra={extra_ids}."
            )

        train_records = sorted(group["train"], key=lambda item: item[0])
        test_sample_ids = tuple(sorted(group["test"]))
        train_sample_ids = tuple(item[0] for item in train_records)
        train_class_labels = tuple(item[1] for item in train_records)

        if not train_sample_ids or not test_sample_ids:
            raise ValueError(
                f"Fold {fold_id!r} must contain non-empty TRAIN and TEST partitions."
            )
        expected_classes = set(pack_class_order(pack))
        if set(train_class_labels) != expected_classes:
            missing = sorted(expected_classes - set(train_class_labels))
            unexpected = sorted(set(train_class_labels) - expected_classes)
            raise ValueError(
                f"Fold {fold_id!r} TRAIN class coverage mismatch; "
                f"missing={missing}, unexpected={unexpected}."
            )

        plans.append(
            FoldPlan(
                fold_id=fold_id,
                pack=pack,
                test_date=test_date,
                train_sample_ids=train_sample_ids,
                train_class_labels=train_class_labels,
                test_sample_ids=test_sample_ids,
            )
        )

    for pack, sample_ids in cohort_by_pack.items():
        invalid_counts = {
            sample_id: test_assignment_counts.get(sample_id, 0)
            for sample_id in sample_ids
            if test_assignment_counts.get(sample_id, 0) != 1
        }
        if invalid_counts:
            raise ValueError(
                f"Pack {pack!r}: every assigned sample must appear in TEST exactly "
                f"once across date folds; invalid counts={invalid_counts}."
            )

    return tuple(plans)
