"""Standard-library metadata IO and sensor-isolated PyTorch tensor storage."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import torch

from src.torch_native.contracts import validate_feature_sample


CACHE_SCHEMA_VERSION = 1
SENSORS = ("A", "B")
MANIFEST_FIELDS = (
    "sample_id",
    "pack",
    "class_label",
    "measurement_date",
    "feature_file_A",
    "feature_file_B",
    "preprocessing_version",
    "status",
)
VALID_MANIFEST_STATUSES = {"ok", "cached"}
PAYLOAD_FIELDS = {
    "schema_version",
    "sample_id",
    "sensor",
    "preprocessing_version",
    "features",
}


def sensor_feature_relative_path(sample_id: str, sensor: str) -> str:
    """Return a deterministic, path-safe relative path for one sensor tensor."""
    sample_id = _require_non_empty_string(sample_id, "sample_id")
    _validate_sensor(sensor)
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    return PurePosixPath("cache", f"{digest}__{sensor}.pt").as_posix()


def _require_non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _validate_sensor(sensor: str) -> str:
    value = _require_non_empty_string(sensor, "sensor").upper()
    if value not in SENSORS:
        raise ValueError(f"sensor must be one of {SENSORS}, got {sensor!r}.")
    return value


def _validate_relative_cache_path(value: str, field_name: str) -> PurePosixPath:
    raw = _require_non_empty_string(value, field_name)
    if "\\" in raw:
        raise ValueError(f"{field_name} must use '/' separators, not backslashes.")
    posix_path = PurePosixPath(raw)
    windows_path = PureWindowsPath(raw)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise ValueError(f"{field_name} must be a relative path.")
    if not posix_path.parts or any(part in {"", ".", ".."} for part in posix_path.parts):
        raise ValueError(f"{field_name} contains an unsafe path component.")
    if posix_path.suffix.lower() != ".pt":
        raise ValueError(f"{field_name} must reference a .pt tensor file.")
    return posix_path


def _resolve_under_root(root: Path, relative_path: str, field_name: str) -> Path:
    relative = _validate_relative_cache_path(relative_path, field_name)
    resolved_root = root.expanduser().resolve()
    resolved_path = (resolved_root / Path(*relative.parts)).resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{field_name} resolves outside the feature cache root.") from exc
    return resolved_path


def validate_feature_manifest_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Validate metadata-only manifest rows and return canonical string records."""
    if not rows:
        raise ValueError("Feature manifest must contain at least one row.")

    validated: list[dict[str, str]] = []
    seen_sample_ids: set[str] = set()
    seen_paths: set[str] = set()

    for index, source in enumerate(rows, start=2):
        missing = set(MANIFEST_FIELDS) - set(source)
        if missing:
            raise ValueError(
                f"Feature manifest row {index} is missing fields: {sorted(missing)}."
            )

        row = {
            field: _require_non_empty_string(source[field], f"row {index} field {field}")
            for field in MANIFEST_FIELDS
        }
        sample_id = row["sample_id"]
        if not row["class_label"].startswith(f"{row['pack']}::") or not row["class_label"].split("::", 1)[1]:
            raise ValueError(
                f"class_label in manifest row {index} must be scoped to pack {row['pack']!r}."
            )
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id in feature manifest: {sample_id!r}.")
        seen_sample_ids.add(sample_id)

        try:
            parsed_date = date.fromisoformat(row["measurement_date"])
        except ValueError as exc:
            raise ValueError(
                f"Invalid measurement_date in feature manifest row {index}: "
                f"{row['measurement_date']!r}."
            ) from exc
        if parsed_date.isoformat() != row["measurement_date"]:
            raise ValueError(
                f"measurement_date must use YYYY-MM-DD format in row {index}."
            )

        status = row["status"].lower()
        if status not in VALID_MANIFEST_STATUSES:
            raise ValueError(
                f"Invalid status in feature manifest row {index}: {row['status']!r}."
            )
        row["status"] = status

        for sensor in SENSORS:
            field_name = f"feature_file_{sensor}"
            relative = _validate_relative_cache_path(row[field_name], field_name)
            canonical = relative.as_posix()
            if canonical in seen_paths:
                raise ValueError(
                    f"Feature cache path is reused by multiple sensor/sample entries: {canonical!r}."
                )
            seen_paths.add(canonical)
            row[field_name] = canonical

        validated.append(row)

    return validated


def read_feature_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read and validate a UTF-8/UTF-8-BOM feature manifest using csv.DictReader."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Feature manifest has no header: {manifest_path}")
        missing = set(MANIFEST_FIELDS) - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Feature manifest is missing columns: {sorted(missing)}."
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"Feature manifest contains no rows: {manifest_path}")
    return validate_feature_manifest_rows(rows)


def _atomic_replace_text(path: Path, text_writer: Any, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        text_writer(temporary_path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def write_feature_manifest(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    overwrite: bool = False,
) -> Path:
    """Atomically write a validated metadata-only manifest as UTF-8 with BOM."""
    manifest_path = Path(path)
    validated = validate_feature_manifest_rows(rows)

    def write_temporary(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=MANIFEST_FIELDS,
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(validated)

    _atomic_replace_text(manifest_path, write_temporary, overwrite)
    return manifest_path


def save_sensor_tensor(
    path: str | Path,
    *,
    sample_id: str,
    sensor: str,
    preprocessing_version: str,
    features: torch.Tensor,
    overwrite: bool = False,
) -> Path:
    """Atomically save exactly one CPU feature tensor for one measurement/sensor."""
    sample_id = _require_non_empty_string(sample_id, "sample_id")
    sensor = _validate_sensor(sensor)
    preprocessing_version = _require_non_empty_string(
        preprocessing_version,
        "preprocessing_version",
    )
    validate_feature_sample(features, sample_id=sample_id, sensor=sensor)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing tensor file: {destination}")

    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "sample_id": sample_id,
        "sensor": sensor,
        "preprocessing_version": preprocessing_version,
        "features": features.detach().to(device="cpu").contiguous(),
    }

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
            raise FileExistsError(
                f"Refusing to overwrite existing tensor file: {destination}"
            )
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def load_sensor_tensor(
    path: str | Path,
    *,
    expected_sample_id: str,
    expected_sensor: str,
    expected_preprocessing_version: str | None = None,
) -> torch.Tensor:
    """Load and validate one sensor tensor with safe CPU-only torch deserialization."""
    tensor_path = Path(path)
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Sensor feature tensor not found: {tensor_path}")

    expected_sample_id = _require_non_empty_string(
        expected_sample_id,
        "expected_sample_id",
    )
    expected_sensor = _validate_sensor(expected_sensor)
    if expected_preprocessing_version is not None:
        expected_preprocessing_version = _require_non_empty_string(
            expected_preprocessing_version,
            "expected_preprocessing_version",
        )

    try:
        payload = torch.load(
            tensor_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise ValueError(f"Could not safely load tensor payload from {tensor_path}: {exc}") from exc

    if not isinstance(payload, dict) or set(payload) != PAYLOAD_FIELDS:
        raise ValueError(
            f"{tensor_path}: payload keys must be exactly {sorted(PAYLOAD_FIELDS)}."
        )
    if type(payload["schema_version"]) is not int:
        raise ValueError(f"{tensor_path}: schema_version must be an integer.")
    if payload["schema_version"] != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"{tensor_path}: unsupported schema_version {payload['schema_version']}."
        )
    if payload["sample_id"] != expected_sample_id:
        raise ValueError(
            f"{tensor_path}: sample_id mismatch; expected {expected_sample_id!r}, "
            f"got {payload['sample_id']!r}."
        )
    if payload["sensor"] != expected_sensor:
        raise ValueError(
            f"{tensor_path}: sensor mismatch; expected {expected_sensor!r}, "
            f"got {payload['sensor']!r}."
        )
    if not isinstance(payload["preprocessing_version"], str) or not payload["preprocessing_version"]:
        raise ValueError(f"{tensor_path}: invalid preprocessing_version.")
    if (
        expected_preprocessing_version is not None
        and payload["preprocessing_version"] != expected_preprocessing_version
    ):
        raise ValueError(
            f"{tensor_path}: preprocessing version mismatch; expected "
            f"{expected_preprocessing_version!r}, got {payload['preprocessing_version']!r}."
        )

    features = payload["features"]
    if not isinstance(features, torch.Tensor):
        raise ValueError(f"{tensor_path}: features payload is not a torch.Tensor.")
    if features.device.type != "cpu":
        raise ValueError(f"{tensor_path}: cached features must reside on CPU.")
    validate_feature_sample(features, sample_id=expected_sample_id, sensor=expected_sensor)
    return features


def load_sensor_by_reference(
    feature_root: str | Path,
    *,
    expected_sample_id: str,
    relative_path: str,
    expected_sensor: str,
    expected_preprocessing_version: str,
) -> torch.Tensor:
    """Load one selected-sensor tensor from a minimal reference without reading labels.

    This lower-level API is used by dataset/inference integration, where TEST
    class labels and the opposite-sensor path must remain inaccessible.
    """
    sensor = _validate_sensor(expected_sensor)
    resolved_path = _resolve_under_root(
        Path(feature_root),
        relative_path,
        f"feature_file_{sensor}",
    )
    return load_sensor_tensor(
        resolved_path,
        expected_sample_id=expected_sample_id,
        expected_sensor=sensor,
        expected_preprocessing_version=expected_preprocessing_version,
    )


def load_sensor_from_manifest(
    feature_root: str | Path,
    manifest_row: Mapping[str, Any],
    sensor: str,
) -> torch.Tensor:
    """Load only the selected sensor file; the opposite sensor path is not opened or stat'ed."""
    sensor = _validate_sensor(sensor)
    validated_row = validate_feature_manifest_rows([manifest_row])[0]
    return load_sensor_by_reference(
        feature_root,
        expected_sample_id=validated_row["sample_id"],
        relative_path=validated_row[f"feature_file_{sensor}"],
        expected_sensor=sensor,
        expected_preprocessing_version=validated_row["preprocessing_version"],
    )
