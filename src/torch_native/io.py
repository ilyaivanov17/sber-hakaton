"""Standard-library metadata IO and sensor-isolated PyTorch tensor storage."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import torch

from src.torch_native.contracts import (
    NoFeatureSupportError,
    validate_feature_mask,
    validate_feature_sample,
)


CACHE_SCHEMA_VERSION = 1
FEATURE_MASK_SCHEMA_VERSION = 1
SENSORS = ("A", "B")
FEATURE_MASK_PAYLOAD_FIELDS = {
    "schema_version",
    "sample_id",
    "sensor",
    "preprocessing_version",
    "feature_mask",
}
FEATURE_MASK_MANIFEST_FIELDS = (
    "sample_id",
    "sensor",
    "feature_file",
    "feature_mask_file",
    "preprocessing_version",
)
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
SENSOR_FEATURE_MANIFEST_FIELDS = (
    "sample_id", "pack", "measurement_date", "sensor", "feature_file",
    "feature_mask_file", "preprocessing_version", "status",
)
VALID_MANIFEST_STATUSES = {"ok", "cached", "no_feature_support"}
VALID_SENSOR_FEATURE_MANIFEST_STATUSES = {"ok", "no_feature_support"}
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


def feature_mask_relative_path(sample_id: str, sensor: str) -> str:
    """Return a deterministic, path-safe relative path for one mask sidecar."""
    sample_id = _require_non_empty_string(sample_id, "sample_id")
    _validate_sensor(sensor)
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    return PurePosixPath("cache_masks", f"{digest}__{sensor}_mask.pt").as_posix()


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



def validate_sensor_feature_manifest_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Validate metadata-only one-row-per-sensor feature manifest records."""
    if not rows:
        raise ValueError("Sensor feature manifest must contain at least one row.")
    validated: list[dict[str, str]] = []
    seen_entries: set[tuple[str, str]] = set()
    seen_paths: set[str] = set()
    for index, source in enumerate(rows, start=2):
        if not isinstance(source, Mapping):
            raise TypeError(f"Sensor feature manifest row {index} must be a mapping.")
        missing = set(SENSOR_FEATURE_MANIFEST_FIELDS) - set(source)
        if missing:
            raise ValueError(f"Sensor feature manifest row {index} is missing fields: {sorted(missing)}.")
        row = {field: _require_non_empty_string(source[field], f"sensor manifest row {index} field {field}") for field in SENSOR_FEATURE_MANIFEST_FIELDS}
        row["sensor"] = _validate_sensor(row["sensor"])
        key = (row["sample_id"], row["sensor"])
        if key in seen_entries:
            raise ValueError(f"Duplicate sensor feature manifest entry: {key!r}.")
        seen_entries.add(key)
        parsed = date.fromisoformat(row["measurement_date"])
        if parsed.isoformat() != row["measurement_date"]:
            raise ValueError(f"measurement_date must use YYYY-MM-DD in sensor manifest row {index}.")
        row["status"] = row["status"].lower()
        if row["status"] not in VALID_SENSOR_FEATURE_MANIFEST_STATUSES:
            raise ValueError(f"Invalid sensor feature status in row {index}: {row['status']!r}.")
        for field in ("feature_file", "feature_mask_file"):
            canonical = _validate_relative_cache_path(row[field], field).as_posix()
            if canonical in seen_paths:
                raise ValueError(f"Sensor feature cache path is reused: {canonical!r}.")
            seen_paths.add(canonical)
            row[field] = canonical
        if row["feature_file"] == row["feature_mask_file"]:
            raise ValueError("feature_file and feature_mask_file must be distinct.")
        validated.append(row)
    return validated


def read_sensor_feature_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read and validate the per-sensor feature manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sensor feature manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Sensor feature manifest has no header: {manifest_path}")
        missing = set(SENSOR_FEATURE_MANIFEST_FIELDS) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Sensor feature manifest is missing columns: {sorted(missing)}.")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Sensor feature manifest contains no rows: {manifest_path}")
    return validate_sensor_feature_manifest_rows(rows)


def write_sensor_feature_manifest(path: str | Path, rows: Sequence[Mapping[str, Any]], overwrite: bool = False) -> Path:
    """Atomically write a validated sensor-level feature manifest."""
    manifest_path = Path(path)
    validated = validate_sensor_feature_manifest_rows(rows)
    def write_temporary(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SENSOR_FEATURE_MANIFEST_FIELDS, extrasaction="raise")
            writer.writeheader()
            writer.writerows(validated)
    _atomic_replace_text(manifest_path, write_temporary, overwrite)
    return manifest_path


def write_feature_mask_manifest(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    overwrite: bool = False,
) -> Path:
    """Atomically write the mask-sidecar manifest for cached sensors."""
    if not rows:
        raise ValueError("Feature mask manifest must contain at least one row.")
    validated: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index, source in enumerate(rows, start=2):
        missing = set(FEATURE_MASK_MANIFEST_FIELDS) - set(source)
        if missing:
            raise ValueError(
                f"Feature mask manifest row {index} is missing fields: {sorted(missing)}."
            )
        row = {
            field: _require_non_empty_string(
                source[field], f"mask row {index} field {field}"
            )
            for field in FEATURE_MASK_MANIFEST_FIELDS
        }
        sensor = _validate_sensor(row["sensor"])
        row["sensor"] = sensor
        key = (row["sample_id"], sensor)
        if key in seen:
            raise ValueError(f"Duplicate feature mask manifest entry: {key!r}.")
        seen.add(key)
        for field in ("feature_file", "feature_mask_file"):
            row[field] = _validate_relative_cache_path(row[field], field).as_posix()
        if row["feature_file"] == row["feature_mask_file"]:
            raise ValueError("feature_file and feature_mask_file must be distinct.")
        validated.append(row)

    manifest_path = Path(path)

    def write_temporary(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=FEATURE_MASK_MANIFEST_FIELDS,
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(validated)

    _atomic_replace_text(manifest_path, write_temporary, overwrite)
    return manifest_path


def _replace_with_retry(
    source: Path,
    destination: Path,
    *,
    attempts: int = 50,
    delay_seconds: float = 0.05,
) -> None:
    """Replace a file, retrying brief Windows sharing locks (e.g. indexers)."""
    for attempt in range(1, attempts + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(delay_seconds)


def _atomic_torch_save(
    destination: Path,
    payload: Mapping[str, Any],
    *,
    overwrite: bool,
    artifact_name: str,
) -> Path:
    """Atomically save a PyTorch payload with a deterministic archive root name.

    torch.save embeds the archive basename in the zip member names. Saving
    inside a temporary directory under the final basename keeps repeated
    builds byte-identical as well as tensor-identical.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing {artifact_name} file: {destination}"
        )
    temporary_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.",
            dir=destination.parent,
        )
    )
    temporary_path = temporary_directory / destination.name
    try:
        torch.save(payload, temporary_path)
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing {artifact_name} file: {destination}"
            )
        _replace_with_retry(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        try:
            temporary_directory.rmdir()
        except OSError:
            pass
    return destination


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
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "sample_id": sample_id,
        "sensor": sensor,
        "preprocessing_version": preprocessing_version,
        "features": features.detach().to(device="cpu").contiguous(),
    }
    return _atomic_torch_save(
        destination,
        payload,
        overwrite=overwrite,
        artifact_name="tensor",
    )


def save_feature_mask(
    path: str | Path,
    *,
    sample_id: str,
    sensor: str,
    preprocessing_version: str,
    feature_mask: torch.Tensor,
    overwrite: bool = False,
) -> Path:
    """Atomically save exactly one CPU [2,17,100] bool mask for one sensor."""
    sample_id = _require_non_empty_string(sample_id, "sample_id")
    sensor = _validate_sensor(sensor)
    preprocessing_version = _require_non_empty_string(
        preprocessing_version,
        "preprocessing_version",
    )
    validate_feature_mask(feature_mask, sample_id=sample_id, sensor=sensor)

    destination = Path(path)
    payload = {
        "schema_version": FEATURE_MASK_SCHEMA_VERSION,
        "sample_id": sample_id,
        "sensor": sensor,
        "preprocessing_version": preprocessing_version,
        "feature_mask": feature_mask.detach().to(device="cpu").contiguous(),
    }
    return _atomic_torch_save(
        destination,
        payload,
        overwrite=overwrite,
        artifact_name="mask",
    )


def load_feature_mask(
    path: str | Path,
    *,
    expected_sample_id: str,
    expected_sensor: str,
    expected_preprocessing_version: str | None = None,
    features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Load and validate one [2,17,100] feature mask sidecar safely on CPU."""
    mask_path = Path(path)
    if not mask_path.is_file():
        raise FileNotFoundError(f"Feature mask tensor not found: {mask_path}")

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
        payload = torch.load(mask_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Could not safely load mask payload from {mask_path}: {exc}"
        ) from exc

    if not isinstance(payload, dict) or set(payload) != FEATURE_MASK_PAYLOAD_FIELDS:
        raise ValueError(
            f"{mask_path}: payload keys must be exactly "
            f"{sorted(FEATURE_MASK_PAYLOAD_FIELDS)}."
        )
    if type(payload["schema_version"]) is not int:
        raise ValueError(f"{mask_path}: schema_version must be an integer.")
    if payload["schema_version"] != FEATURE_MASK_SCHEMA_VERSION:
        raise ValueError(
            f"{mask_path}: unsupported schema_version {payload['schema_version']}."
        )
    if payload["sample_id"] != expected_sample_id:
        raise ValueError(
            f"{mask_path}: sample_id mismatch; expected {expected_sample_id!r}, "
            f"got {payload['sample_id']!r}."
        )
    if payload["sensor"] != expected_sensor:
        raise ValueError(
            f"{mask_path}: sensor mismatch; expected {expected_sensor!r}, "
            f"got {payload['sensor']!r}."
        )
    if not isinstance(payload["preprocessing_version"], str) or not payload["preprocessing_version"]:
        raise ValueError(f"{mask_path}: invalid preprocessing_version.")
    if (
        expected_preprocessing_version is not None
        and payload["preprocessing_version"] != expected_preprocessing_version
    ):
        raise ValueError(
            f"{mask_path}: preprocessing version mismatch; expected "
            f"{expected_preprocessing_version!r}, got {payload['preprocessing_version']!r}."
        )
    feature_mask = payload["feature_mask"]
    if not isinstance(feature_mask, torch.Tensor):
        raise ValueError(f"{mask_path}: feature_mask payload is not a torch.Tensor.")
    if feature_mask.device.type != "cpu":
        raise ValueError(f"{mask_path}: cached feature_mask must reside on CPU.")
    validate_feature_mask(
        feature_mask,
        features=features,
        sample_id=expected_sample_id,
        sensor=expected_sensor,
    )
    return feature_mask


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



def load_sensor_feature_record_by_reference(
    feature_root: str | Path,
    *,
    expected_sample_id: str,
    expected_sensor: str,
    feature_relative_path: str,
    feature_mask_relative_path_value: str,
    expected_preprocessing_version: str,
    require_feature_support: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one sensor's X/M_feature pair without labels or the opposite sensor path."""
    sensor = _validate_sensor(expected_sensor)
    sample_id = _require_non_empty_string(expected_sample_id, "expected_sample_id")
    version = _require_non_empty_string(expected_preprocessing_version, "expected_preprocessing_version")
    features = load_sensor_by_reference(
        feature_root, expected_sample_id=sample_id, relative_path=feature_relative_path,
        expected_sensor=sensor, expected_preprocessing_version=version,
    )
    mask_path = _resolve_under_root(Path(feature_root), feature_mask_relative_path_value, f"feature_mask_file_{sensor}")
    feature_mask = load_feature_mask(
        mask_path, expected_sample_id=sample_id, expected_sensor=sensor,
        expected_preprocessing_version=version, features=features,
    )
    if require_feature_support:
        validate_feature_mask(
            feature_mask, features=features, sample_id=sample_id,
            sensor=sensor, require_support=True,
        )
    return features, feature_mask


def _loading_manifest_fields(
    manifest_row: Mapping[str, Any],
    sensor: str,
) -> dict[str, str]:
    """Read only sensor-loading metadata; never inspect class_label or the opposite path."""
    if not isinstance(manifest_row, Mapping):
        raise TypeError("manifest_row must be a mapping.")
    fields: dict[str, str] = {}
    for field in ("sample_id", "status", "preprocessing_version"):
        try:
            value = manifest_row[field]
        except KeyError as exc:
            raise ValueError(
                f"Manifest row for sensor loading is missing {field!r}."
            ) from exc
        fields[field] = _require_non_empty_string(value, field)
    fields["status"] = fields["status"].lower()
    if fields["status"] not in VALID_MANIFEST_STATUSES:
        raise ValueError(
            f"Invalid feature status {fields['status']!r} for {fields['sample_id']!r}."
        )
    path_field = f"feature_file_{sensor}"
    try:
        relative_path = manifest_row[path_field]
    except KeyError as exc:
        raise ValueError(
            f"Manifest row {fields['sample_id']!r} is missing {path_field!r}."
        ) from exc
    fields["feature_file"] = _require_non_empty_string(relative_path, path_field)
    return fields


def load_sensor_from_manifest(
    feature_root: str | Path,
    manifest_row: Mapping[str, Any],
    sensor: str,
) -> torch.Tensor:
    """Load only the selected sensor file; labels and the opposite sensor are untouched."""
    sensor = _validate_sensor(sensor)
    fields = _loading_manifest_fields(manifest_row, sensor)
    if fields["status"] == "no_feature_support":
        raise NoFeatureSupportError(
            f"Manifest row {fields['sample_id']!r} is marked no_feature_support."
        )
    return load_sensor_by_reference(
        feature_root,
        expected_sample_id=fields["sample_id"],
        relative_path=fields["feature_file"],
        expected_sensor=sensor,
        expected_preprocessing_version=fields["preprocessing_version"],
    )


def load_sensor_feature_record(
    feature_root: str | Path,
    manifest_row: Mapping[str, Any],
    sensor: str,
    *,
    require_feature_support: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load only one sensor's (X, M_feature) pair; labels/opposite sensor untouched.

    By default the row must not be marked no_feature_support and the loaded mask
    must contain at least one true position. Set require_feature_support=False
    only for explicit audit/inspection code.
    """
    sensor = _validate_sensor(sensor)
    fields = _loading_manifest_fields(manifest_row, sensor)
    if require_feature_support and fields["status"] == "no_feature_support":
        raise NoFeatureSupportError(
            f"Manifest row {fields['sample_id']!r} is marked no_feature_support."
        )
    features = load_sensor_by_reference(
        feature_root,
        expected_sample_id=fields["sample_id"],
        relative_path=fields["feature_file"],
        expected_sensor=sensor,
        expected_preprocessing_version=fields["preprocessing_version"],
    )
    mask_relative = feature_mask_relative_path(fields["sample_id"], sensor)
    mask_path = _resolve_under_root(
        Path(feature_root),
        mask_relative,
        f"feature_mask_file_{sensor}",
    )
    feature_mask = load_feature_mask(
        mask_path,
        expected_sample_id=fields["sample_id"],
        expected_sensor=sensor,
        expected_preprocessing_version=fields["preprocessing_version"],
        features=features,
    )
    if require_feature_support:
        validate_feature_mask(
            feature_mask,
            features=features,
            sample_id=fields["sample_id"],
            sensor=sensor,
            require_support=True,
        )
    return features, feature_mask
