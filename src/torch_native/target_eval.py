"""Label-free target inference metadata and explicit post-hash scoring access.

The pre-inference readers return identifiers and technical metadata only; they
do not extract, retain or return target class fields. Target truth is exposed by
a separate function intended for post-hash scoring.
"""
from __future__ import annotations

import csv
from pathlib import Path

from src.torch_native.contracts import CLASS_NAMES


def read_measurement_metadata_without_labels(path: str | Path) -> list[dict[str, str]]:
    """Read raw-file paths and measurement metadata without extracting class_label."""
    required = ("sample_id", "pack", "measurement_date", "file_A", "file_B")
    optional = ("primary_cv_eligible", "excluded_reason")
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Measurement manifest is empty: {path}") from None
        missing = [field for field in required if field not in header]
        if missing:
            raise RuntimeError(f"Measurement manifest is missing fields: {missing}")
        selected_fields = required + tuple(field for field in optional if field in header)
        positions = {field: header.index(field) for field in selected_fields}
        rows = []
        seen = set()
        for values in reader:
            if len(values) != len(header):
                raise RuntimeError("Measurement manifest contains a malformed row.")
            row = {field: values[positions[field]] for field in selected_fields}
            sample_id = row["sample_id"]
            if not sample_id or sample_id in seen:
                raise RuntimeError(f"Measurement manifest has an empty or duplicate sample_id: {sample_id!r}")
            if any(not row[field] for field in required):
                raise RuntimeError(f"Measurement manifest has empty required metadata for {sample_id!r}")
            seen.add(sample_id)
            rows.append(row)
    if not rows:
        raise RuntimeError("Measurement manifest contains no rows.")
    return rows



def read_source_measurement_rows(
    path: str | Path,
    *,
    expected_source_ids: set[str],
) -> list[dict[str, str]]:
    """Extract run_type labels only for the already-selected source sample IDs."""
    if not expected_source_ids:
        raise ValueError("expected_source_ids must not be empty.")
    required = ("sample_id", "pack", "run_type", "measurement_date")
    optional = ("primary_cv_eligible", "excluded_reason")
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Measurement manifest is empty: {path}") from None
        missing = [field for field in required if field not in header]
        if missing:
            raise RuntimeError(f"Measurement manifest is missing fields: {missing}")
        selected_fields = required + tuple(field for field in optional if field in header)
        positions = {field: header.index(field) for field in selected_fields}
        found: dict[str, dict[str, str]] = {}
        for values in reader:
            if len(values) != len(header):
                raise RuntimeError("Measurement manifest contains a malformed row.")
            sample_id = values[positions["sample_id"]]
            if sample_id not in expected_source_ids:
                continue
            if sample_id in found:
                raise RuntimeError(f"Duplicate source measurement row for {sample_id!r}.")
            row = {field: values[positions[field]] for field in selected_fields}
            if row["run_type"] not in CLASS_NAMES:
                raise RuntimeError(
                    f"Source measurement {sample_id!r} has unknown run_type {row['run_type']!r}."
                )
            found[sample_id] = row
    missing_ids = expected_source_ids - set(found)
    if missing_ids:
        raise RuntimeError(
            f"Measurement manifest is missing {len(missing_ids)} selected source rows; "
            f"examples={sorted(missing_ids)[:5]}"
        )
    return [found[sample_id] for sample_id in sorted(found)]

def read_eval_ids_only(path: str | Path) -> list[dict[str, str]]:
    """Read evaluation identifiers/metadata without materializing class labels."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Evaluation ID file is empty: {path}") from None
        required = (
            "split", "repeat", "pack", "direction", "sample_id", "eval_cohort_id"
        )
        missing = [name for name in required if name not in header]
        if missing:
            raise RuntimeError(f"Evaluation ID file is missing required columns: {missing}")
        positions = {name: header.index(name) for name in required}
        rows = []
        seen = set()
        for values in reader:
            if len(values) != len(header):
                raise RuntimeError("Evaluation ID CSV contains a malformed row.")
            if values[positions["split"]] != "evaluation" or values[positions["repeat"]] != "0":
                continue
            row = {
                name: values[positions[name]]
                for name in required
                if name not in {"split", "repeat"}
            }
            key = (row["pack"], row["direction"], row["sample_id"])
            if row["pack"] not in {"Pack_1", "Pack_2", "Pack_3", "Pack_4"}:
                raise RuntimeError("Evaluation ID CSV contains an unknown Pack.")
            if row["direction"] not in {"A_to_B", "B_to_A"}:
                raise RuntimeError("Evaluation ID CSV contains an unknown direction.")
            if not row["eval_cohort_id"]:
                raise RuntimeError("Evaluation ID CSV contains an empty eval_cohort_id.")
            if not all(key) or key in seen:
                raise RuntimeError(f"Evaluation ID CSV contains an empty or duplicate key: {key!r}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise RuntimeError("No evaluation/repeat=0 rows found in P5 evaluation ID file.")
    return rows


def read_target_feature_rows_without_labels(
    path: str | Path,
    *,
    expected_pack: str,
    expected_sample_ids: set[str],
) -> list[dict[str, str]]:
    """Read target tensor metadata for requested IDs; never extract class_label."""
    if not expected_sample_ids:
        raise ValueError("expected_sample_ids must not be empty.")
    required = (
        "sample_id",
        "pack",
        "measurement_date",
        "feature_file_A",
        "feature_file_B",
        "preprocessing_version",
        "status",
    )
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Target feature manifest is empty: {path}") from None
        missing = [field for field in required if field not in header]
        if missing:
            raise RuntimeError(f"Target feature manifest is missing fields: {missing}")
        positions = {field: header.index(field) for field in required}
        found = {}
        for values in reader:
            if len(values) != len(header):
                raise RuntimeError("Target feature manifest contains a malformed row.")
            sample_id = values[positions["sample_id"]]
            if sample_id not in expected_sample_ids:
                continue
            if sample_id in found:
                raise RuntimeError(f"Duplicate target feature manifest sample_id: {sample_id!r}")
            row = {field: values[positions[field]] for field in required}
            if row["pack"] != expected_pack:
                raise RuntimeError(
                    f"Target feature manifest Pack mismatch for {sample_id!r}: "
                    f"{row['pack']!r} != {expected_pack!r}"
                )
            found[sample_id] = row
    missing_ids = expected_sample_ids - set(found)
    if missing_ids:
        raise RuntimeError(
            f"Target feature manifest is missing {len(missing_ids)} evaluation IDs; "
            f"examples={sorted(missing_ids)[:5]}"
        )
    return [found[sample_id] for sample_id in sorted(found)]


def read_eval_labels_posthash(
    path: str | Path,
    expected_keys: set[tuple[str, str, str]],
) -> dict[tuple[str, str, str], int]:
    """Open target truth labels only after prediction files have been fixed and hashed."""
    if not expected_keys:
        raise ValueError("expected_keys must not be empty.")
    labels: dict[tuple[str, str, str], int] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"split", "repeat", "pack", "direction", "sample_id", "class"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise RuntimeError("P5 evaluation ID file lacks the required post-hash scoring columns.")
        for row in reader:
            if row["split"] != "evaluation" or row["repeat"] != "0":
                continue
            key = (row["pack"], row["direction"], row["sample_id"])
            if key not in expected_keys:
                continue
            if key in labels:
                raise RuntimeError(f"Duplicate target-label key after prediction hashing: {key!r}")
            class_name = row["class"]
            if class_name not in CLASS_NAMES:
                raise RuntimeError(f"Unknown target class for {key!r}: {class_name!r}")
            labels[key] = CLASS_NAMES.index(class_name)
    missing = expected_keys - set(labels)
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} target labels after prediction hashing; "
            f"examples={sorted(missing)[:5]}"
        )
    return labels
