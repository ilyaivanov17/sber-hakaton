"""Standard-library + PyTorch cache builder for PT-004 feature records.

The builder reads only the paired measurement manifest, processes sensor files
independently, and keeps X and the M_feature sidecar separate. The legacy
feature manifest stays compatible with the existing PyTorch loaders; the mask
manifest and cache metadata carry the sidecar/fingerprint information.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from src.torch_native.contracts import CLASS_NAMES
from src.torch_native.io import (
    CACHE_SCHEMA_VERSION,
    FEATURE_MASK_SCHEMA_VERSION,
    feature_mask_relative_path,
    save_feature_mask,
    save_sensor_tensor,
    sensor_feature_relative_path,
    write_feature_manifest,
    write_feature_mask_manifest,
    write_sensor_feature_manifest,
)
from src.torch_native.preprocessing.pipeline import (
    NO_FEATURE_SUPPORT,
    FeatureBuildResult,
    FeatureBuildStatus,
    FeaturePipelineConfig,
    FeaturePipelineConfigError,
    build_feature_sample_from_csv,
)


class FeatureCacheBuildError(ValueError):
    """Raised when the cache build inputs or output target are unsafe."""


_REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "pack",
    "run_type",
    "class_label",
    "measurement_date",
    "file_A",
    "file_B",
}


def _resolve_relative_under(root: Path, relative_path: str, name: str) -> Path:
    raw = str(relative_path).strip()
    if not raw:
        raise FeatureCacheBuildError(f"{name} must be a non-empty relative path.")
    posix = PurePosixPath(raw.replace("\\", "/"))
    if posix.is_absolute():
        raise FeatureCacheBuildError(f"{name} must be relative to data root.")
    if any(part in {"", ".", ".."} for part in posix.parts):
        raise FeatureCacheBuildError(f"{name} contains an unsafe path component.")
    root_resolved = root.expanduser().resolve()
    candidate = (root_resolved / Path(*posix.parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise FeatureCacheBuildError(f"{name} resolves outside data root.") from exc
    return candidate


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _read_measurement_manifest(
    path: Path,
    *,
    sample_ids: Sequence[str] | None,
    max_samples: int,
    eligible_only: bool,
) -> tuple[list[dict[str, str]], int]:
    if not path.is_file():
        raise FeatureCacheBuildError(f"Measurement manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise FeatureCacheBuildError("Measurement manifest has no header.")
        missing = _REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames)
        if missing:
            raise FeatureCacheBuildError(
                f"Measurement manifest is missing columns: {sorted(missing)}."
            )
        rows = list(reader)
    if not rows:
        raise FeatureCacheBuildError("Measurement manifest contains no rows.")
    if eligible_only and "primary_cv_eligible" not in set(rows[0]):
        raise FeatureCacheBuildError(
            "--eligible-only requires primary_cv_eligible in the manifest."
        )
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            raise FeatureCacheBuildError("Manifest contains an empty sample_id.")
        if sample_id in by_id:
            raise FeatureCacheBuildError(f"Duplicate sample_id in manifest: {sample_id!r}.")
        by_id[sample_id] = row

    selected: list[dict[str, str]]
    if sample_ids is not None:
        requested = [str(value).strip() for value in sample_ids]
        if any(not value for value in requested):
            raise FeatureCacheBuildError("sample_ids must contain non-empty values.")
        if len(set(requested)) != len(requested):
            raise FeatureCacheBuildError("sample_ids contains duplicate values.")
        missing_ids = [value for value in requested if value not in by_id]
        if missing_ids:
            raise FeatureCacheBuildError(
                f"sample_ids not found in manifest: {missing_ids}."
            )
        selected = [by_id[value] for value in requested]
    else:
        selected = list(rows)

    if eligible_only:
        selected = [
            row
            for row in selected
            if str(row.get("primary_cv_eligible", "")).strip().lower() == "true"
        ]
    if max_samples:
        if max_samples < 0:
            raise FeatureCacheBuildError("max_samples must be >= 0.")
        selected = selected[:max_samples]
    if not selected:
        raise FeatureCacheBuildError("No manifest rows selected for the cache build.")
    return selected, len(rows)


def _class_label(row: Mapping[str, str]) -> str:
    pack = str(row.get("pack", "")).strip()
    run_type = str(row.get("run_type", "")).strip()
    value = str(row.get("class_label", "")).strip()
    if value:
        return value
    if not pack or run_type not in CLASS_NAMES:
        raise FeatureCacheBuildError(
            f"Cannot derive class_label for sample {row.get('sample_id')!r}; "
            f"pack={pack!r}, run_type={run_type!r}."
        )
    return f"{pack}::{run_type}"


def build_feature_cache(
    *,
    data_root: str | Path,
    manifest_path: str | Path,
    out_dir: str | Path,
    config: FeaturePipelineConfig,
    sample_ids: Sequence[str] | None = None,
    max_samples: int = 0,
    eligible_only: bool = False,
    overwrite: bool = False,
    progress_every: int = 100,
) -> dict[str, Any]:
    """Build a local per-sensor feature cache from the paired measurement manifest."""
    if not isinstance(config, FeaturePipelineConfig):
        raise TypeError("config must be a FeaturePipelineConfig.")
    root = Path(data_root).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    if not root.is_dir():
        raise FeatureCacheBuildError(f"Data root not found: {root}")
    if out.exists() and not out.is_dir():
        raise FeatureCacheBuildError(f"Output path exists and is not a directory: {out}")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FeatureCacheBuildError(
            f"Output directory is not empty; refusing to overwrite: {out}. "
            "Pass --overwrite explicitly to rebuild named cache artifacts."
        )
    out.mkdir(parents=True, exist_ok=True)

    selected_rows, total_manifest_rows = _read_measurement_manifest(
        manifest,
        sample_ids=sample_ids,
        max_samples=max_samples,
        eligible_only=eligible_only,
    )

    feature_manifest_path = out / "feature_manifest.csv"
    feature_ineligible_manifest_path = out / "feature_ineligible_manifest.csv"
    feature_mask_manifest_path = out / "feature_mask_manifest.csv"
    diagnostics_path = out / "build_diagnostics.jsonl"
    metadata_path = out / "cache_metadata.json"

    feature_rows: list[dict[str, str]] = []
    ineligible_rows: list[dict[str, str]] = []
    sensor_rows: list[dict[str, str]] = []
    mask_rows: list[dict[str, str]] = []
    diagnostics: list[dict[str, Any]] = []
    status_counts: Counter = Counter()
    sensor_status_counts: Counter = Counter()
    pack_cache_counts: Counter = Counter()
    pack_eligible_counts: Counter = Counter()
    pack_ineligible_counts: Counter = Counter()
    pack_config_identities: dict[str, str] = {}
    pack_resolved_gaps: dict[str, float] = {}
    zero_shared_support_sensors = 0
    empty_feature_mask_sensors = 0
    started = time.perf_counter()

    if diagnostics_path.exists() and not overwrite:
        raise FeatureCacheBuildError(
            f"Refusing to overwrite diagnostics file: {diagnostics_path}"
        )
    diagnostics_stream = diagnostics_path.open("w", encoding="utf-8")

    try:
        for position, row in enumerate(selected_rows, start=1):
            sample_id = str(row["sample_id"]).strip()
            pack = str(row["pack"]).strip()
            measurement_date = str(row["measurement_date"]).strip()
            try:
                class_label = _class_label(row)
            except FeatureCacheBuildError as exc:
                diagnostics.append(
                    {
                        "sample_id": sample_id,
                        "pack": pack,
                        "sensor": None,
                        "status": "input_error",
                        "diagnostic_detail": str(exc),
                    }
                )
                diagnostics_stream.write(json.dumps(diagnostics[-1], ensure_ascii=False) + "\n")
                diagnostics_stream.flush()
                status_counts["pair_error"] += 1
                if progress_every and position % progress_every == 0:
                    print(f"Cache build {position}/{len(selected_rows)}", flush=True)
                continue

            try:
                pack_config = config.resolve_for_pack(pack)
            except FeaturePipelineConfigError as exc:
                diagnostics.append(
                    {
                        "sample_id": sample_id,
                        "pack": pack,
                        "sensor": None,
                        "status": "gap_config_error",
                        "diagnostic_detail": str(exc),
                    }
                )
                diagnostics_stream.write(json.dumps(diagnostics[-1], ensure_ascii=False) + "\n")
                diagnostics_stream.flush()
                status_counts["pair_error"] += 1
                if progress_every and position % progress_every == 0:
                    print(f"Cache build {position}/{len(selected_rows)}", flush=True)
                continue
            assert pack_config.max_timestamp_gap_ms is not None
            pack_config_identities[pack] = pack_config.cache_identity
            pack_resolved_gaps[pack] = float(pack_config.max_timestamp_gap_ms)

            results: dict[str, FeatureBuildResult | None] = {"A": None, "B": None}
            source_paths: dict[str, str] = {"A": "", "B": ""}
            for sensor, file_field in (("A", "file_A"), ("B", "file_B")):
                source_paths[sensor] = str(row[file_field]).strip()
                result: FeatureBuildResult | None = None
                try:
                    source_path = _resolve_relative_under(
                        root, source_paths[sensor], file_field
                    )
                    result = build_feature_sample_from_csv(source_path, pack_config)
                except Exception as exc:  # diagnostics must not abort the whole build
                    result = FeatureBuildResult(
                        source_path=source_paths[sensor],
                        status=FeatureBuildStatus.INPUT_ERROR,
                        diagnostic_detail=f"{type(exc).__name__}: {exc}",
                    )
                results[sensor] = result
                sensor_status_counts[result.status.value] += 1

            both_ready = all(
                result is not None and result.feature_ready
                for result in results.values()
            )
            pair_eligible = both_ready and all(
                result is not None and result.classification_eligible
                for result in results.values()
            )
            cached_paths: dict[str, tuple[str, str]] = {}
            # Cache each technically ready sensor independently so a problem
            # with A cannot discard usable B data (or vice versa).
            for sensor in ("A", "B"):
                result = results[sensor]
                assert result is not None
                if not result.feature_ready:
                    continue
                assert result.features is not None and result.feature_mask is not None
                feature_relative = sensor_feature_relative_path(sample_id, sensor)
                mask_relative = feature_mask_relative_path(sample_id, sensor)
                save_sensor_tensor(
                    out / feature_relative,
                    sample_id=sample_id,
                    sensor=sensor,
                    preprocessing_version=pack_config.cache_identity,
                    features=result.features,
                    overwrite=overwrite,
                )
                save_feature_mask(
                    out / mask_relative,
                    sample_id=sample_id,
                    sensor=sensor,
                    preprocessing_version=pack_config.cache_identity,
                    feature_mask=result.feature_mask,
                    overwrite=overwrite,
                )
                cached_paths[sensor] = (feature_relative, mask_relative)
                mask_rows.append(
                    {
                        "sample_id": sample_id,
                        "sensor": sensor,
                        "feature_file": feature_relative,
                        "feature_mask_file": mask_relative,
                        "preprocessing_version": pack_config.cache_identity,
                    }
                )
                sensor_rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": pack,
                        "measurement_date": measurement_date,
                        "sensor": sensor,
                        "feature_file": feature_relative,
                        "feature_mask_file": mask_relative,
                        "preprocessing_version": pack_config.cache_identity,
                        "status": "ok" if result.classification_eligible else NO_FEATURE_SUPPORT,
                    }
                )
                status_counts["sensor_feature_records"] += 1
                if result.classification_eligible:
                    status_counts["sensor_feature_records_eligible"] += 1
                else:
                    status_counts["sensor_feature_records_no_support"] += 1

            if both_ready:
                manifest_row = {
                    "sample_id": sample_id,
                    "pack": pack,
                    "class_label": class_label,
                    "measurement_date": measurement_date,
                    "feature_file_A": cached_paths["A"][0],
                    "feature_file_B": cached_paths["B"][0],
                    "preprocessing_version": pack_config.cache_identity,
                }
                if pair_eligible:
                    feature_rows.append({**manifest_row, "status": "ok"})
                    status_counts["pair_cached_eligible"] += 1
                    pack_eligible_counts[pack] += 1
                else:
                    ineligible_rows.append(
                        {**manifest_row, "status": NO_FEATURE_SUPPORT}
                    )
                    status_counts["pairs_no_feature_support"] += 1
                    pack_ineligible_counts[pack] += 1
                status_counts["pair_cached"] += 1
                pack_cache_counts[pack] += 1
            else:
                status_counts["pair_skipped"] += 1

            for sensor in ("A", "B"):
                result = results[sensor]
                assert result is not None
                support_counts = None
                if result.temperature_support_mask is not None:
                    support_counts = [
                        int(value)
                        for value in result.temperature_support_mask.sum(dim=1).tolist()
                    ]
                    if sum(support_counts) == 0:
                        zero_shared_support_sensors += 1
                feature_true_count = None
                if result.feature_mask is not None:
                    feature_true_count = int(result.feature_mask.sum().item())
                    if feature_true_count == 0:
                        empty_feature_mask_sensors += 1
                technical_status = result.status.value
                entry_status = (
                    NO_FEATURE_SUPPORT
                    if result.feature_ready and not result.classification_eligible
                    else technical_status
                )
                entry = {
                    "sample_id": sample_id,
                    "pack": pack,
                    "sensor": sensor,
                    "source_file": source_paths[sensor],
                    "status": entry_status,
                    "technical_status": technical_status,
                    "feature_ready": result.feature_ready,
                    "classification_eligible": result.classification_eligible,
                    "eligibility_status": result.eligibility_status,
                    "diagnostic_codes": list(result.diagnostic_codes),
                    "sensor_cached": sensor in cached_paths,
                    "pair_cached": both_ready,
                    "pair_classification_eligible": pair_eligible,
                    "pair_manifest": (
                        None
                        if not both_ready
                        else (
                            "feature_manifest"
                            if pair_eligible
                            else "feature_ineligible_manifest"
                        )
                    ),
                    "gap_cutoff_ms": float(pack_config.max_timestamp_gap_ms),
                    "diagnostic_detail": result.diagnostic_detail,
                    "phase_sequence": list(result.phase_sequence),
                    "cycle_sequence": list(result.cycle_sequence),
                    "missing_phases": list(result.missing_phases),
                    "shared_support_true_counts": support_counts,
                    "feature_mask_true_count": feature_true_count,
                }
                if result.feature_mask is not None:
                    entry["active_channel_indices"] = [
                        index
                        for index in range(17)
                        if bool(result.feature_mask[:, index, :].any().item())
                    ]
                if result.no_feature_support:
                    entry["warning"] = NO_FEATURE_SUPPORT
                if sensor in cached_paths:
                    entry["feature_file"], entry["feature_mask_file"] = cached_paths[sensor]
                diagnostics.append(entry)
                diagnostics_stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                diagnostics_stream.flush()

            if progress_every and (position % progress_every == 0 or position == len(selected_rows)):
                print(
                    f"Cache build {position}/{len(selected_rows)} "
                    f"(cached={status_counts['pair_cached']}, skipped={status_counts['pair_skipped']})",
                    flush=True,
                )
    finally:
        diagnostics_stream.close()

    if feature_rows:
        write_feature_manifest(feature_manifest_path, feature_rows, overwrite=overwrite)
    sensor_manifest_path = out / "sensor_feature_manifest.csv"
    if sensor_rows:
        write_sensor_feature_manifest(sensor_manifest_path, sensor_rows, overwrite=overwrite)
    if ineligible_rows:
        write_feature_manifest(
            feature_ineligible_manifest_path,
            ineligible_rows,
            overwrite=overwrite,
        )
    if mask_rows:
        write_feature_mask_manifest(
            feature_mask_manifest_path,
            mask_rows,
            overwrite=overwrite,
        )
    metadata: dict[str, Any] = {
        "cache_format": "pt004_feature_cache_v1",
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "feature_mask_schema_version": FEATURE_MASK_SCHEMA_VERSION,
        "preprocessing_version": config.cache_identity,
        "preprocessing_fingerprint": config.fingerprint,
        "pipeline_config": config.to_dict(),
        "gap_cutoff_policy": config.gap_cutoff_policy,
        "resolved_gap_cutoffs_ms": dict(sorted(pack_resolved_gaps.items())),
        "pack_preprocessing_versions": dict(sorted(pack_config_identities.items())),
        "policy_status": "PROVISIONAL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "manifest": str(manifest),
            "total_manifest_rows": total_manifest_rows,
            "selected_rows": len(selected_rows),
            "eligible_only": eligible_only,
            "max_samples": max_samples,
            "sample_ids": list(sample_ids) if sample_ids is not None else None,
        },
        "counts": {
            "pairs_cached": status_counts["pair_cached"],
            "pairs_cached_eligible": status_counts["pair_cached_eligible"],
            "sensor_feature_records": status_counts["sensor_feature_records"],
            "sensor_feature_records_eligible": status_counts["sensor_feature_records_eligible"],
            "sensor_feature_records_no_support": status_counts["sensor_feature_records_no_support"],
            "pairs_no_feature_support": status_counts["pairs_no_feature_support"],
            "pairs_skipped": status_counts["pair_skipped"],
            "pair_errors": status_counts["pair_error"],
            "sensor_status_counts": dict(sorted(sensor_status_counts.items())),
            "pack_cached_counts": dict(sorted(pack_cache_counts.items())),
            "pack_eligible_counts": dict(sorted(pack_eligible_counts.items())),
            "pack_ineligible_counts": dict(sorted(pack_ineligible_counts.items())),
            "sensor_attempts": sum(sensor_status_counts.values()),
            "sensors_with_zero_shared_temperature_support": zero_shared_support_sensors,
            "sensors_with_empty_feature_mask": empty_feature_mask_sensors,
        },
        "outputs": {
            "feature_manifest": feature_manifest_path.name if feature_rows else None,
            "sensor_feature_manifest": sensor_manifest_path.name if sensor_rows else None,
            "feature_ineligible_manifest": (
                feature_ineligible_manifest_path.name if ineligible_rows else None
            ),
            "feature_mask_manifest": (
                feature_mask_manifest_path.name if mask_rows else None
            ),
            "diagnostics": diagnostics_path.name,
            "feature_dir": "cache",
            "feature_mask_dir": "cache_masks",
        },
        "eligibility_semantics": {
            "technical_ready": "finite X and M_feature were assembled",
            "classification_eligible": "technical_ready and M_feature.any() is true",
            "main_manifest": "feature_manifest.csv contains only pairs where both sensors are classification-eligible",
            "sensor_manifest": (
                "sensor_feature_manifest.csv contains one row per technically ready sensor; "
                "eligible sensors are usable for single-sensor source-only TRAIN even when "
                "the opposite sensor is unavailable or ineligible"
            ),
            "ineligible_manifest": (
                "feature_ineligible_manifest.csv contains technically cached pairs marked "
                "no_feature_support; excluded from ordinary ML batches"
            ),
            "no_feature_support": (
                "retained in diagnostics and ineligible manifest/cache artifacts; never "
                "silently treated as an ok training sample"
            ),
        },
        "mask_semantics": {
            "shared_temperature_support_rows": [17, 35],
            "feature_mask_shape": [2, 17, 100],
            "feature_mask_order": "cooling/heating x R1..R17 x grid",
            "feature_mask_sentinel": 0.0,
            "true_conditions": (
                "grid point in shared temperature support; accepted channel support "
                "in all three phase curves; at least interpolation_min_points "
                "accepted distinct temperatures per channel/phase; target grid point "
                "inside each accepted channel support interval; finite interpolation "
                "and compensation."
            ),
        },
        "build_seconds": round(time.perf_counter() - started, 3),
    }
    _atomic_write_json(metadata_path, metadata)
    metadata["selected_rows"] = len(selected_rows)
    metadata["manifest_rows"] = total_manifest_rows
    metadata["diagnostics_path"] = str(diagnostics_path)
    metadata["feature_manifest_path"] = str(feature_manifest_path) if feature_rows else None
    metadata["sensor_feature_manifest_path"] = (
        str(sensor_manifest_path) if sensor_rows else None
    )
    metadata["feature_ineligible_manifest_path"] = (
        str(feature_ineligible_manifest_path) if ineligible_rows else None
    )
    metadata["feature_mask_manifest_path"] = (
        str(feature_mask_manifest_path) if mask_rows else None
    )
    return metadata


__all__ = ["FeatureCacheBuildError", "build_feature_cache"]
