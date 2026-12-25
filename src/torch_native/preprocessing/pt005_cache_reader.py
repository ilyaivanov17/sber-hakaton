"""Label-safe reader for the audited PT-005 Source-only cache."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from src.torch_native.contracts import (
    CLASS_COUNT,
    encode_labels,
    pack_class_order,
    validate_feature_batch,
    validate_feature_mask_batch,
    validate_feature_mask,
    validate_feature_sample,
    validate_label_tensor,
)
from src.torch_native.dataset import SourceTrainBatch
from src.torch_native.preprocessing.pt005_source_cache import (
    sha256_file,
    task_key,
    tensor_sha256,
)
from src.torch_native.source_plan import SourceTrainPlan


class PT005CacheReadError(RuntimeError):
    """Raised when an audited PT-005 cache cannot safely supply a Source batch."""


@dataclass(frozen=True)
class PT005SourceTrainLoadResult:
    """One Pack/one sensor training batch plus explicit cache exclusion diagnostics."""

    batch: SourceTrainBatch
    run_fingerprint: str
    preprocessing_version: str
    excluded_sample_ids: tuple[str, ...]
    excluded_status_counts: Mapping[str, int]


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PT005CacheReadError(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise PT005CacheReadError(f"{label} must contain a JSON object: {path}")
    return value


def _safe_entry_path(cache_dir: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise PT005CacheReadError("Feature-ready cache record has no entry_path.")
    candidate = (cache_dir / Path(relative)).resolve()
    try:
        candidate.relative_to(cache_dir.resolve())
    except ValueError as exc:
        raise PT005CacheReadError("Cache entry path escapes the cache directory.") from exc
    return candidate


def _load_records(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise PT005CacheReadError(
                        f"Invalid cache ledger JSON at line {line_number}."
                    ) from exc
                if not isinstance(record, dict):
                    raise PT005CacheReadError(
                        f"Cache ledger line {line_number} is not a JSON object."
                    )
                key = str(record.get("task_key", ""))
                if not key:
                    raise PT005CacheReadError(
                        f"Cache ledger line {line_number} has no task_key."
                    )
                latest[key] = record
    except OSError as exc:
        raise PT005CacheReadError(f"Cannot read cache ledger: {path}") from exc
    return latest


def load_pt005_source_train_batch(
    cache_dir: str | Path,
    source_plan: SourceTrainPlan,
    *,
    sensor: str,
    expected_run_fingerprint: str,
    audit_report_path: str | Path | None = None,
) -> PT005SourceTrainLoadResult:
    """Load one sensor from a successfully audited, complete PT-005 Source cache.

    Only entries for the selected Pack and sensor are opened. Seven class labels
    come solely from SourceTrainPlan; the cache ledger is used for
    identity/status/provenance checks, never as a label source.
    Rejected segmentation_not_ready IDs are recorded and skipped, exactly like
    the existing sensor-level Source loader. Any unexpected status,
    cross-Pack label, corrupt entry, stale audit or incomplete cache fails closed.
    """
    if not isinstance(source_plan, SourceTrainPlan):
        raise TypeError("source_plan must be a SourceTrainPlan.")
    if not isinstance(sensor, str) or sensor.strip().upper() not in {"A", "B"}:
        raise ValueError("sensor must be 'A' or 'B'.")
    sensor = sensor.strip().upper()
    if not isinstance(expected_run_fingerprint, str) or not expected_run_fingerprint.strip():
        raise ValueError("expected_run_fingerprint must be non-empty.")

    pack = source_plan.pack
    class_order = pack_class_order(pack)
    if source_plan.class_order != class_order:
        raise PT005CacheReadError("SourceTrainPlan class order is not canonical for its Pack.")
    if any(not label.startswith(pack + "::") for label in source_plan.train_class_labels):
        raise PT005CacheReadError("SourceTrainPlan contains a cross-Pack class label.")

    cache = Path(cache_dir).expanduser().resolve()
    run_manifest_path = cache / "run_manifest.json"
    records_path = cache / "records.jsonl"
    progress_path = cache / "progress.json"
    summary_path = cache / "final_summary.json"
    lock_path = cache / ".build.lock"
    required = (run_manifest_path, records_path, progress_path, summary_path)
    for path in required:
        if not path.is_file():
            raise PT005CacheReadError(f"Required completed-cache artifact is missing: {path}")
    if lock_path.exists():
        raise PT005CacheReadError("PT-005 cache build lock is present; refusing to read an active cache.")

    run_manifest = _read_json(run_manifest_path, "PT-005 run manifest")
    progress = _read_json(progress_path, "PT-005 progress")
    summary = _read_json(summary_path, "PT-005 final summary")
    audit_path = (
        Path(audit_report_path).expanduser().resolve()
        if audit_report_path is not None
        else Path(__file__).resolve().parents[3]
        / "reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json"
    )
    audit = _read_json(audit_path, "PT-005 integrity audit report")

    fingerprint = str(run_manifest.get("run_fingerprint", ""))
    if fingerprint != expected_run_fingerprint:
        raise PT005CacheReadError("PT-005 run fingerprint differs from the requested cache.")
    if progress.get("phase") != "complete":
        raise PT005CacheReadError("PT-005 cache progress is not marked complete.")
    if summary.get("run_fingerprint") != fingerprint:
        raise PT005CacheReadError("PT-005 final summary fingerprint mismatch.")
    if summary.get("planned_files") != summary.get("completed_records"):
        raise PT005CacheReadError("PT-005 cache does not contain one final record per planned file.")
    if summary.get("target_access") != "none" or summary.get("training_performed") is not False:
        raise PT005CacheReadError("PT-005 cache summary violates the Source-only cache contract.")
    if run_manifest.get("class_label_policy") != "Pack::local_class; no cross-Pack chemical equivalence is assumed":
        raise PT005CacheReadError("PT-005 cache does not use the required pack-scoped label policy.")
    components = run_manifest.get("fingerprint_components")
    if not isinstance(components, dict) or not components.get("pt005_config_fingerprint"):
        raise PT005CacheReadError("PT-005 run manifest has no preprocessing fingerprint.")
    preprocessing_version = str(components["pt005_config_fingerprint"])

    if (
        audit.get("success") is not True
        or audit.get("run_fingerprint") != fingerprint
        or audit.get("reference_exact_parity") is not True
        or audit.get("planned_source_files") != summary.get("planned_files")
        or audit.get("raw_file_hashes_checked") != summary.get("planned_files")
        or audit.get("tensor_entries_checked") != summary.get("feature_ready_files")
    ):
        raise PT005CacheReadError("PT-005 integrity audit is missing, stale or unsuccessful.")
    if summary.get("feature_ready_files") != audit.get("feature_ready_files"):
        raise PT005CacheReadError("PT-005 cache summary and integrity audit disagree on ready files.")

    source_ids_by_pack = run_manifest.get("source_ids_by_pack")
    if not isinstance(source_ids_by_pack, dict) or pack not in source_ids_by_pack:
        raise PT005CacheReadError(f"PT-005 run manifest has no Source ID count for {pack}.")

    records = _load_records(records_path)
    features: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    loaded_ids: list[str] = []
    loaded_labels: list[str] = []
    excluded_ids: list[str] = []
    excluded_statuses: Counter[str] = Counter()
    label_by_id = dict(zip(source_plan.train_sample_ids, source_plan.train_class_labels, strict=True))

    for sample_id in source_plan.train_sample_ids:
        label = label_by_id[sample_id]
        if not label.startswith(pack + "::"):
            raise PT005CacheReadError(f"Cross-Pack label for Source ID {sample_id!r}.")
        key = task_key(pack, sample_id, sensor)
        record = records.get(key)
        if record is None:
            raise PT005CacheReadError(
                f"PT-005 cache has no {sensor}-sensor record for Source ID {sample_id!r}."
            )
        if (
            record.get("run_fingerprint") != fingerprint
            or record.get("task_key") != key
            or record.get("pack") != pack
            or record.get("sample_id") != sample_id
            or record.get("sensor") != sensor
            or record.get("class_label") != label
        ):
            raise PT005CacheReadError(f"PT-005 cache identity mismatch for Source ID {sample_id!r}.")

        status = str(record.get("status", ""))
        if status == "segmentation_not_ready":
            if bool(record.get("feature_ready")) or bool(record.get("classification_eligible")) or record.get("entry_path"):
                raise PT005CacheReadError(
                    f"Rejected Source ID {sample_id!r} has contradictory feature metadata."
                )
            excluded_ids.append(sample_id)
            excluded_statuses[status] += 1
            continue
        if status != "feature_ready":
            raise PT005CacheReadError(
                f"Unsupported PT-005 cache status {status!r} for Source ID {sample_id!r}."
            )
        if not bool(record.get("feature_ready")) or not bool(record.get("classification_eligible")):
            raise PT005CacheReadError(
                f"Feature-ready Source ID {sample_id!r} is not classification-eligible."
            )

        entry_path = _safe_entry_path(cache, record.get("entry_path"))
        if not entry_path.is_file():
            raise PT005CacheReadError(f"PT-005 tensor entry is missing for {sample_id!r}.")
        if sha256_file(entry_path) != record.get("entry_file_sha256"):
            raise PT005CacheReadError(f"PT-005 tensor-entry SHA-256 mismatch for {sample_id!r}.")
        try:
            payload = torch.load(entry_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise PT005CacheReadError(f"Cannot load PT-005 tensor entry for {sample_id!r}.") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("run_fingerprint") != fingerprint
            or payload.get("task_key") != key
            or payload.get("raw_sha256") != record.get("raw_sha256")
            or payload.get("pack") != pack
            or payload.get("sample_id") != sample_id
            or payload.get("sensor") != sensor
            or payload.get("class_label") != label
        ):
            raise PT005CacheReadError(f"PT-005 tensor-entry metadata mismatch for {sample_id!r}.")

        feature = payload.get("features")
        feature_mask = payload.get("feature_mask")
        validate_feature_sample(feature, sample_id=sample_id, sensor=sensor)
        validate_feature_mask(
            feature_mask, features=feature, sample_id=sample_id,
            sensor=sensor, require_support=True,
        )
        observed_tensor_digest = tensor_sha256(feature) + ":" + tensor_sha256(feature_mask)
        if observed_tensor_digest != record.get("tensor_sha256"):
            raise PT005CacheReadError(f"PT-005 tensor digest mismatch for {sample_id!r}.")
        if list(feature.shape) != record.get("feature_shape") or list(feature_mask.shape) != record.get("feature_mask_shape"):
            raise PT005CacheReadError(f"PT-005 tensor shape metadata mismatch for {sample_id!r}.")

        features.append(feature)
        masks.append(feature_mask)
        loaded_ids.append(sample_id)
        loaded_labels.append(label)

    if not features:
        raise PT005CacheReadError(f"No feature-ready {sensor}-sensor Source rows remain for {pack}.")
    feature_batch = torch.stack(features, dim=0).contiguous()
    mask_batch = torch.stack(masks, dim=0).contiguous()
    label_tensor = encode_labels(loaded_labels, class_order)
    validate_feature_batch(feature_batch, sample_ids=loaded_ids, sensor=sensor)
    validate_feature_mask_batch(
        mask_batch, features=feature_batch, sample_ids=loaded_ids,
        sensor=sensor, require_support=True,
    )
    validate_label_tensor(
        label_tensor, class_count=CLASS_COUNT,
        expected_count=len(loaded_ids), require_all_classes=True,
    )

    batch = SourceTrainBatch(
        sample_ids=tuple(loaded_ids),
        class_labels=tuple(loaded_labels),
        features=feature_batch,
        feature_masks=mask_batch,
        labels=label_tensor,
    )
    return PT005SourceTrainLoadResult(
        batch=batch,
        run_fingerprint=fingerprint,
        preprocessing_version=preprocessing_version,
        excluded_sample_ids=tuple(excluded_ids),
        excluded_status_counts=dict(sorted(excluded_statuses.items())),
    )


__all__ = [
    "PT005CacheReadError",
    "PT005SourceTrainLoadResult",
    "load_pt005_source_train_batch",
]
