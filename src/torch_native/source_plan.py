"""Standard source-only TRAIN plan construction from full measurements / folds.

Source plans contain only source-side sample IDs and labels. They never inspect
the paired feature manifest, target files or target labels. Sensor availability
and per-channel eligibility are applied later by the sensor-manifest loader.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from src.torch_native.contracts import CLASS_NAMES, pack_class_order


class SourcePlanError(ValueError):
    """Raised when full measurements or fold assignments cannot form a 7-class source plan."""


@dataclass(frozen=True)
class SourceTrainPlan:
    """Validated source-only TRAIN sample IDs and labels (no target IDs/labels)."""

    pack: str
    plan_id: str
    train_sample_ids: tuple[str, ...]
    train_class_labels: tuple[str, ...]
    fold_id: str | None = None
    test_date: str | None = None
    source: str = "measurements"

    def __post_init__(self) -> None:
        pack = _require_text(self.pack, "pack")
        plan_id = _require_text(self.plan_id, "plan_id")
        source = _require_text(self.source, "source")
        sample_ids = tuple(self.train_sample_ids)
        class_labels = tuple(self.train_class_labels)
        object.__setattr__(self, "train_sample_ids", sample_ids)
        object.__setattr__(self, "train_class_labels", class_labels)
        if not sample_ids or len(sample_ids) != len(class_labels):
            raise SourcePlanError("SourceTrainPlan must contain aligned non-empty TRAIN IDs and labels.")
        if len(set(self.train_sample_ids)) != len(self.train_sample_ids):
            raise SourcePlanError("SourceTrainPlan contains duplicate train sample IDs.")
        if any(not isinstance(value, str) or not value.strip() for value in self.train_sample_ids):
            raise SourcePlanError("SourceTrainPlan sample IDs must be non-empty strings.")
        if any(not isinstance(value, str) or not value.strip() for value in self.train_class_labels):
            raise SourcePlanError("SourceTrainPlan class labels must be non-empty strings.")
        if any(not value.startswith(f"{pack}::") for value in self.train_class_labels):
            raise SourcePlanError("SourceTrainPlan labels must be scoped to the selected Pack.")
        expected_classes = set(pack_class_order(pack))
        observed_classes = set(self.train_class_labels)
        if observed_classes != expected_classes:
            missing = sorted(expected_classes - observed_classes)
            unexpected = sorted(observed_classes - expected_classes)
            raise SourcePlanError(
                f"SourceTrainPlan {plan_id!r} must cover all seven Pack classes; "
                f"missing={missing}, unexpected={unexpected}."
            )
        if self.fold_id is not None:
            fold_id = _require_text(self.fold_id, "fold_id")
            object.__setattr__(self, "fold_id", fold_id)
        if self.test_date is not None:
            _validate_iso_date(self.test_date, "test_date")
        object.__setattr__(self, "pack", pack)
        object.__setattr__(self, "plan_id", plan_id)
        object.__setattr__(self, "source", source)

    @property
    def class_order(self) -> tuple[str, ...]:
        return pack_class_order(self.pack)


@dataclass(frozen=True)
class _MeasurementRecord:
    sample_id: str
    pack: str
    class_label: str
    measurement_date: str
    eligible_for_source: bool
    is_air_control: bool
    date_excluded_from_primary_cv: bool


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SourcePlanError(f"{name} must be a non-empty string.")
    return value.strip()


def _validate_iso_date(value: Any, name: str) -> str:
    text = _require_text(value, name)
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise SourcePlanError(f"{name} must use YYYY-MM-DD.") from exc
    if parsed.isoformat() != text:
        raise SourcePlanError(f"{name} must use YYYY-MM-DD.")
    return text


def _field(row: Mapping[str, Any], name: str, context: str) -> Any:
    try:
        return row[name]
    except KeyError as exc:
        raise SourcePlanError(f"{context} is missing field {name!r}.") from exc


def _read_csv_rows(path: str | Path, kind: str) -> list[dict[str, str]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{kind} not found: {source}")
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise SourcePlanError(f"{kind} has no header: {source}")
        rows = list(reader)
    if not rows:
        raise SourcePlanError(f"{kind} contains no rows: {source}")
    return rows


def _coerce_rows(
    value: Sequence[Mapping[str, Any]] | str | Path,
    kind: str,
) -> list[Mapping[str, Any]]:
    if isinstance(value, (str, Path)):
        rows: list[Mapping[str, Any]] = _read_csv_rows(value, kind)
    else:
        rows = list(value)
    if not rows:
        raise SourcePlanError(f"{kind} must contain at least one row.")
    for index, row in enumerate(rows, start=2):
        if not isinstance(row, Mapping):
            raise TypeError(f"{kind} row {index} must be a mapping.")
    return rows


def read_measurement_manifest(
    path: str | Path,
) -> list[dict[str, str]]:
    """Read the full measurement manifest needed for source TRAIN plan labels."""
    return _read_csv_rows(path, "Measurement manifest")


def _source_eligibility(
    row: Mapping[str, Any],
    *,
    context: str,
    run_type: str,
) -> tuple[bool, bool, bool]:
    """Resolve sample eligibility and whether its entire acquisition date is excluded.

    Primary-CV supervised rows are eligible. Explicit air controls are also
    eligible for the seven-class task despite primary_cv_eligible=False, but
    only when their exclusion reason is the known control-only policy.
    A sparse-acquisition exclusion removes the whole Pack/date from primary CV,
    including otherwise eligible controls recorded on that date.
    Unknown or empty eligibility metadata fails closed.
    Minimal synthetic manifests without eligibility columns remain supported.
    """
    raw_flag = str(row.get("primary_cv_eligible", "")).strip().lower()
    reason = str(row.get("excluded_reason", "")).strip()

    if "primary_cv_eligible" in row and not raw_flag:
        raise SourcePlanError(
            f"{context}: primary_cv_eligible is present but empty; source eligibility is ambiguous."
        )
    if raw_flag not in {"", "true", "false"}:
        raise SourcePlanError(
            f"{context}: primary_cv_eligible must be true/false when supplied, got {raw_flag!r}."
        )

    if raw_flag == "true":
        if reason:
            raise SourcePlanError(
                f"{context}: primary_cv_eligible=true conflicts with excluded_reason={reason!r}."
            )
        return True, run_type == "air", False

    if raw_flag == "false":
        if run_type == "air" and reason == "control_only_not_supervised_class":
            return True, True, False
        if reason == "sparse_acquisition_date_excluded_from_primary_cv":
            return False, False, True
        raise SourcePlanError(
            f"{context}: unsupported primary-CV exclusion for source cohort: "
            f"run_type={run_type!r}, excluded_reason={reason!r}."
        )

    # Compatibility for compact/synthetic manifests that predate these fields.
    if reason == "sparse_acquisition_date_excluded_from_primary_cv":
        return False, False, True
    if reason:
        if run_type == "air" and reason == "control_only_not_supervised_class":
            return True, True, False
        raise SourcePlanError(
            f"{context}: cannot resolve source eligibility for excluded row "
            f"with run_type={run_type!r}, excluded_reason={reason!r}."
        )
    return True, run_type == "air", False


def _measurement_record(row: Mapping[str, Any], index: int) -> _MeasurementRecord:
    context = f"Measurement manifest row {index}"
    sample_id = _require_text(_field(row, "sample_id", context), f"{context} sample_id")
    pack = _require_text(_field(row, "pack", context), f"{context} pack")
    run_type = _require_text(_field(row, "run_type", context), f"{context} run_type")
    measurement_date = _validate_iso_date(
        _field(row, "measurement_date", context),
        f"{context} measurement_date",
    )
    if run_type not in CLASS_NAMES:
        raise SourcePlanError(
            f"{context} run_type {run_type!r} is outside the seven canonical classes."
        )
    expected_label = f"{pack}::{run_type}"
    raw_label = row.get("class_label") if isinstance(row, Mapping) else None
    class_label = "" if raw_label is None else str(raw_label).strip()
    if class_label and class_label != expected_label:
        raise SourcePlanError(
            f"{context} class_label {class_label!r} does not match run_type-derived "
            f"{expected_label!r}."
        )
    eligible_for_source, is_air_control, date_excluded = _source_eligibility(
        row,
        context=context,
        run_type=run_type,
    )
    return _MeasurementRecord(
        sample_id=sample_id,
        pack=pack,
        class_label=expected_label,
        measurement_date=measurement_date,
        eligible_for_source=eligible_for_source,
        is_air_control=is_air_control,
        date_excluded_from_primary_cv=date_excluded,
    )


def _measurement_index(
    measurement_manifest_rows: Sequence[Mapping[str, Any]] | str | Path,
) -> dict[str, _MeasurementRecord]:
    rows = _coerce_rows(measurement_manifest_rows, "Measurement manifest")
    index: dict[str, _MeasurementRecord] = {}
    for row_number, row in enumerate(rows, start=2):
        record = _measurement_record(row, row_number)
        if record.sample_id in index:
            raise SourcePlanError(
                f"Duplicate sample_id in measurement manifest: {record.sample_id!r}."
            )
        index[record.sample_id] = record
    return index


def _sparse_excluded_dates(
    index: Mapping[str, _MeasurementRecord],
    pack: str,
) -> set[str]:
    """Return Pack-local acquisition dates excluded from primary CV as a whole."""
    return {
        record.measurement_date
        for record in index.values()
        if record.pack == pack and record.date_excluded_from_primary_cv
    }


def _canonical_excluded_dates(excluded_dates: Sequence[str]) -> tuple[str, ...]:
    values = tuple(sorted({_validate_iso_date(value, "excluded_dates entry") for value in excluded_dates}))
    return values


def build_source_train_plan_from_measurements(
    measurement_manifest_rows: Sequence[Mapping[str, Any]] | str | Path,
    *,
    pack: str,
    excluded_dates: Sequence[str] = (),
    plan_id: str | None = None,
) -> SourceTrainPlan:
    """Build one full source TRAIN plan for a Pack from the full measurement set.

    Labels come from the validated measurement manifest (`run_type` + optional
    matching Pack-scoped `class_label`); the paired feature manifest is never
    consulted. All seven canonical classes must remain after date exclusions.
    """
    pack = _require_text(pack, "pack")
    index = _measurement_index(measurement_manifest_rows)
    excluded = set(_canonical_excluded_dates(excluded_dates))
    excluded.update(_sparse_excluded_dates(index, pack))
    selected = sorted(
        (
            record
            for record in index.values()
            if (
                record.pack == pack
                and record.eligible_for_source
                and record.measurement_date not in excluded
            )
        ),
        key=lambda record: record.sample_id,
    )
    if not selected:
        raise SourcePlanError(f"No measurement rows remain for Pack {pack!r}.")
    return SourceTrainPlan(
        pack=pack,
        plan_id=plan_id or f"{pack}_source_train_full",
        train_sample_ids=tuple(record.sample_id for record in selected),
        train_class_labels=tuple(record.class_label for record in selected),
        source="full_measurements",
    )


def build_lodo_source_train_plans(
    measurement_manifest_rows: Sequence[Mapping[str, Any]] | str | Path,
    *,
    packs: Sequence[str] | None = None,
    excluded_dates: Sequence[str] = (),
) -> tuple[SourceTrainPlan, ...]:
    """Build leave-one-acquisition-date-out source TRAIN plans from full measurements."""
    index = _measurement_index(measurement_manifest_rows)
    excluded = set(_canonical_excluded_dates(excluded_dates))
    available_packs = sorted({record.pack for record in index.values()})
    requested_packs = tuple(sorted({_require_text(value, "packs entry") for value in packs})) if packs is not None else tuple(available_packs)
    unknown_packs = sorted(set(requested_packs) - set(available_packs))
    if unknown_packs:
        raise SourcePlanError(f"Unknown Packs requested: {unknown_packs}.")

    plans: list[SourceTrainPlan] = []
    for pack in requested_packs:
        pack_excluded = excluded | _sparse_excluded_dates(index, pack)
        pack_records = [
            record
            for record in index.values()
            if record.pack == pack
            and record.eligible_for_source
            and record.measurement_date not in pack_excluded
        ]
        dates = sorted({record.measurement_date for record in pack_records})
        if len(dates) < 2:
            raise SourcePlanError(
                f"Pack {pack!r} needs at least two acquisition dates for leave-one-date-out plans."
            )
        for test_date in dates:
            train_records = sorted(
                (record for record in pack_records if record.measurement_date != test_date),
                key=lambda record: record.sample_id,
            )
            fold_id = f"{pack}_leave_date_{test_date}"
            try:
                plans.append(
                    SourceTrainPlan(
                        pack=pack,
                        plan_id=fold_id,
                        train_sample_ids=tuple(record.sample_id for record in train_records),
                        train_class_labels=tuple(record.class_label for record in train_records),
                        fold_id=fold_id,
                        test_date=test_date,
                        source="leave_one_date_out",
                    )
                )
            except SourcePlanError as exc:
                raise SourcePlanError(f"{fold_id}: {exc}") from exc
    return tuple(plans)


def build_source_train_plans_from_fold_assignments(
    measurement_manifest_rows: Sequence[Mapping[str, Any]] | str | Path,
    fold_assignment_rows: Sequence[Mapping[str, Any]] | str | Path,
    *,
    pack: str | None = None,
    include_unassigned_by_date: bool = True,
    excluded_dates: Sequence[str] = (),
) -> tuple[SourceTrainPlan, ...]:
    """Build source TRAIN plans from original FoldPlan-style assignment rows.

    Assigned TRAIN IDs/labels are taken from fold assignment rows and verified
    against the full measurement manifest. TEST rows are structurally checked
    but their class_label is deliberately never read. Rows are allowed even
    when their sample is absent from the paired feature manifest.

    By default, only eligible unassigned air-control rows omitted by historical
    six-class folds are added to TRAIN by acquisition date. Other unassigned
    primary-eligible supervised rows are treated as an incomplete/stale split
    and cause a fail-closed error. Sparse-date and unknown exclusions are never
    reintroduced. Set ``include_unassigned_by_date=False`` for strict fold-only
    semantics.
    """
    index = _measurement_index(measurement_manifest_rows)
    rows = _coerce_rows(fold_assignment_rows, "Fold assignment rows")
    if pack is not None:
        pack = _require_text(pack, "pack")
    excluded = set(_canonical_excluded_dates(excluded_dates))
    sparse_excluded_by_pack: dict[str, set[str]] = {}
    for record in index.values():
        if record.date_excluded_from_primary_cv:
            sparse_excluded_by_pack.setdefault(record.pack, set()).add(
                record.measurement_date
            )

    grouped: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(rows, start=2):
        context = f"Fold assignment row {row_number}"
        fold_id = _require_text(_field(row, "fold_id", context), f"{context} fold_id")
        row_pack = _require_text(_field(row, "pack", context), f"{context} pack")
        test_date = _validate_iso_date(_field(row, "test_date", context), f"{context} test_date")
        sample_id = _require_text(_field(row, "sample_id", context), f"{context} sample_id")
        split = _require_text(_field(row, "split", context), f"{context} split").upper()
        if split not in {"TRAIN", "TEST"}:
            raise SourcePlanError(f"{context}: split must be TRAIN or TEST.")
        expected_fold_id = f"{row_pack}_leave_date_{test_date}"
        if fold_id != expected_fold_id:
            raise SourcePlanError(
                f"{context}: fold_id must be {expected_fold_id!r}, got {fold_id!r}."
            )
        if test_date in excluded or test_date in sparse_excluded_by_pack.get(row_pack, set()):
            continue
        record = index.get(sample_id)
        if record is None:
            raise SourcePlanError(
                f"{context}: sample_id {sample_id!r} is absent from the measurement manifest."
            )
        if (
            record.measurement_date in excluded
            or record.measurement_date in sparse_excluded_by_pack.get(row_pack, set())
        ):
            continue
        if record.pack != row_pack:
            raise SourcePlanError(
                f"{context}: Pack mismatch for {sample_id!r}; fold says {row_pack!r}, "
                f"measurement manifest says {record.pack!r}."
            )
        if not record.eligible_for_source:
            # Excluded measurements must not re-enter either source plans or folds.
            continue
        expected_split = "TEST" if record.measurement_date == test_date else "TRAIN"
        if split != expected_split:
            raise SourcePlanError(
                f"{context}: {sample_id!r} must be {expected_split} for test_date "
                f"{test_date}, not {split}."
            )
        group = grouped.setdefault(
            fold_id,
            {
                "pack": row_pack,
                "test_date": test_date,
                "seen_ids": set(),
                "train_ids": [],
                "train_labels": [],
            },
        )
        if group["pack"] != row_pack or group["test_date"] != test_date:
            raise SourcePlanError(f"Fold {fold_id!r} contains inconsistent metadata.")
        if sample_id in group["seen_ids"]:
            raise SourcePlanError(f"Fold {fold_id!r} contains duplicate sample_id {sample_id!r}.")
        group["seen_ids"].add(sample_id)

        if split == "TRAIN":
            raw_label = row.get("class_label")
            class_label = "" if raw_label is None else str(raw_label).strip()
            if class_label and class_label != record.class_label:
                raise SourcePlanError(
                    f"{context}: TRAIN class_label {class_label!r} does not match "
                    f"measurement manifest label {record.class_label!r} for {sample_id!r}."
                )
            group["train_ids"].append(sample_id)
            group["train_labels"].append(record.class_label)

    plans: list[SourceTrainPlan] = []
    for fold_id in sorted(grouped):
        group = grouped[fold_id]
        if pack is not None and group["pack"] != pack:
            continue
        train_pairs = list(zip(group["train_ids"], group["train_labels"]))
        if include_unassigned_by_date:
            assigned_ids = set(group["seen_ids"])
            for record in index.values():
                if (
                    record.pack != group["pack"]
                    or record.sample_id in assigned_ids
                    or not record.eligible_for_source
                    or record.measurement_date in excluded
                    or record.measurement_date in sparse_excluded_by_pack.get(
                        group["pack"], set()
                    )
                ):
                    continue
                if record.is_air_control:
                    # Historical six-class folds omitted air controls. Add only
                    # eligible controls outside the held-out date to source TRAIN.
                    if record.measurement_date != group["test_date"]:
                        train_pairs.append((record.sample_id, record.class_label))
                    continue
                else:
                    # Every primary-eligible supervised sample must already be
                    # represented in the source fold assignments. Missing IDs
                    # indicate a stale or incomplete split; do not silently add.
                    raise SourcePlanError(
                        f"{fold_id}: primary-eligible supervised sample "
                        f"{record.sample_id!r} is absent from fold assignments."
                    )
        train_pairs = sorted(train_pairs, key=lambda item: item[0])
        try:
            plans.append(
                SourceTrainPlan(
                    pack=group["pack"],
                    plan_id=fold_id,
                    train_sample_ids=tuple(item[0] for item in train_pairs),
                    train_class_labels=tuple(item[1] for item in train_pairs),
                    fold_id=fold_id,
                    test_date=group["test_date"],
                    source="fold_assignments",
                )
            )
        except SourcePlanError as exc:
            raise SourcePlanError(f"{fold_id}: {exc}") from exc
    if not plans:
        raise SourcePlanError("No source TRAIN plans were built from fold assignments.")
    return tuple(plans)


def read_source_train_plans(
    fold_assignments_path: str | Path,
    measurement_manifest_rows: Sequence[Mapping[str, Any]] | str | Path,
    *,
    pack: str | None = None,
    include_unassigned_by_date: bool = True,
    excluded_dates: Sequence[str] = (),
) -> tuple[SourceTrainPlan, ...]:
    """Read original fold assignments and build validated source TRAIN plans."""
    return build_source_train_plans_from_fold_assignments(
        measurement_manifest_rows,
        fold_assignments_path,
        pack=pack,
        include_unassigned_by_date=include_unassigned_by_date,
        excluded_dates=excluded_dates,
    )


def build_source_train_plans(
    measurement_manifest_rows: Sequence[Mapping[str, Any]] | str | Path,
    *,
    fold_assignment_rows: Sequence[Mapping[str, Any]] | str | Path | None = None,
    pack: str | None = None,
    excluded_dates: Sequence[str] = (),
    include_unassigned_by_date: bool = True,
) -> tuple[SourceTrainPlan, ...]:
    """Standard source-plan entrypoint.

    With explicit fold assignments, build plans from their TRAIN rows plus
    unassigned full-measurement rows by date (see
    ``build_source_train_plans_from_fold_assignments``). Without fold
    assignments, derive seven-class leave-one-date-out plans from the full
    measurement set.
    """
    if fold_assignment_rows is None:
        return build_lodo_source_train_plans(
            measurement_manifest_rows,
            packs=(pack,) if pack is not None else None,
            excluded_dates=excluded_dates,
        )
    return build_source_train_plans_from_fold_assignments(
        measurement_manifest_rows,
        fold_assignment_rows,
        pack=pack,
        include_unassigned_by_date=include_unassigned_by_date,
        excluded_dates=excluded_dates,
    )


__all__ = [
    "SourcePlanError",
    "SourceTrainPlan",
    "build_lodo_source_train_plans",
    "build_source_train_plan_from_measurements",
    "build_source_train_plans",
    "build_source_train_plans_from_fold_assignments",
    "read_measurement_manifest",
    "read_source_train_plans",
]
