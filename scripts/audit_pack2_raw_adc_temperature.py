from __future__ import annotations

import csv
import faulthandler
import gzip
import hashlib
import json
import math
import os
import pickle
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.torch_native.io import read_feature_manifest
from src.torch_native.source_plan import read_measurement_manifest
from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups
from src.torch_native.preprocessing.spec import DEFAULT_PREPROCESSING_SPEC


STATUSES = (
    "valid",
    "missing",
    "invalid",
    "below_adc_min",
    "above_adc_max",
)
CHANNELS = tuple(f"R{i}" for i in range(1, 18))
FOCUS_CHANNELS = ("R1", "R2")
EXPECTED_PAIRS = 415
EXPECTED_RAW_FILES = EXPECTED_PAIRS * 2
CHECKPOINT_SCHEMA = "pack2_raw_adc_temperature_audit_pair_v1"
CHECKPOINT_MANIFEST_SCHEMA = "pack2_raw_adc_temperature_audit_checkpoint_manifest_v1"
CHECKPOINT_FILE_PATTERN = "{pair_index:06d}.pkl.gz"
DEFAULT_STAGE_TRACEBACK_SECONDS = 30.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_float(value):
    if value is None:
        return None
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def quantiles(values):
    values = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not values:
        return {"n": 0}

    def percentile(q):
        position = (len(values) - 1) * q
        left = int(math.floor(position))
        right = int(math.ceil(position))
        if left == right:
            return values[left]
        weight = position - left
        return values[left] * (1.0 - weight) + values[right] * weight

    return {
        "n": len(values),
        "min": values[0],
        "max": values[-1],
        "mean": statistics.fmean(values),
        "p10": percentile(0.10),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
    }


def bucket():
    return {
        "status": Counter(),
        "all_values": [],
        "valid_values": [],
        "above_values": [],
        "below_values": [],
    }


def add_group_value(target, status, value):
    target["status"][status] += 1
    if value is not None:
        target["all_values"].append(float(value))
        if status == "valid":
            target["valid_values"].append(float(value))
        elif status == "above_adc_max":
            target["above_values"].append(float(value))
        elif status == "below_adc_min":
            target["below_values"].append(float(value))


def bucket_to_dict(item):
    total = sum(item["status"].values())
    result = {
        "numeric_groups": total,
        "status_counts": {
            status: int(item["status"].get(status, 0))
            for status in STATUSES
        },
        "above_adc_max_rate": (
            item["status"].get("above_adc_max", 0) / total if total else None
        ),
        "below_adc_min_rate": (
            item["status"].get("below_adc_min", 0) / total if total else None
        ),
        "valid_resistance_ohm": quantiles(item["valid_values"]),
        "all_observed_resistance_ohm": quantiles(item["all_values"]),
        "above_adc_max_resistance_ohm": quantiles(item["above_values"]),
        "below_adc_min_resistance_ohm": quantiles(item["below_values"]),
    }
    return result


def resolve_raw_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Empty raw source path in measurement manifest.")
    normalized = relative.strip().replace("\\", "/")
    candidate = (root / Path(normalized)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Raw source path escapes data root: {relative}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Raw CSV not found: {candidate}")
    return candidate


def selected_temperature_values(groups):
    output = []
    by_timestamp = {}
    for group in groups:
        values = group.numeric.temperature_values
        if values:
            mean_value = statistics.fmean(float(x) for x in values)
            output.append(mean_value)
            by_timestamp[float(group.numeric.timestamp_ms)] = mean_value
    return output, by_timestamp


def compare_tmean_to_chip_pair(raw):
    columns = set(raw.columns)
    required = {"T_mean", "Chip_T0_C", "Chip_T1_C"}
    if not required.issubset(columns):
        return {
            "available": False,
            "n": 0,
            "mean_signed_tmean_minus_chip_mean_c": None,
            "mean_absolute_difference_c": None,
            "difference_c": {"n": 0},
        }

    seen = set()
    differences = []
    for row in raw.rows:
        timestamp = safe_float(row.get("Timestamp"))
        if timestamp is None or timestamp in seen:
            continue
        seen.add(timestamp)

        tmean = safe_float(row.get("T_mean"))
        t0 = safe_float(row.get("Chip_T0_C"))
        t1 = safe_float(row.get("Chip_T1_C"))
        if tmean is None or t0 is None or t1 is None:
            continue
        differences.append(tmean - (t0 + t1) / 2.0)

    stats = quantiles(differences)
    return {
        "available": True,
        "n": len(differences),
        "mean_signed_tmean_minus_chip_mean_c": (
            statistics.fmean(differences) if differences else None
        ),
        "mean_absolute_difference_c": (
            statistics.fmean(abs(x) for x in differences) if differences else None
        ),
        "difference_c": stats,
    }


def write_csv(path: Path, rows):
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV report: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)


def git_value(args):
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout.strip()
    except Exception:
        return None


def fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def checkpoint_path(checkpoints_dir: Path, pair_index: int) -> Path:
    return checkpoints_dir / CHECKPOINT_FILE_PATTERN.format(pair_index=pair_index)


def bucket_to_payload(item) -> dict:
    return {
        "status": {str(key): int(value) for key, value in item["status"].items()},
        "all_values": [float(value) for value in item["all_values"]],
        "valid_values": [float(value) for value in item["valid_values"]],
        "above_values": [float(value) for value in item["above_values"]],
        "below_values": [float(value) for value in item["below_values"]],
    }


def bucket_from_payload(payload) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("bucket payload must be a dict")
    required = ("status", "all_values", "valid_values", "above_values", "below_values")
    if any(key not in payload for key in required):
        raise ValueError("bucket payload is missing required keys")
    item = bucket()
    item["status"] = Counter(
        {str(key): int(value) for key, value in payload["status"].items()}
    )
    for key in ("all_values", "valid_values", "above_values", "below_values"):
        values = payload[key]
        if not isinstance(values, list):
            raise ValueError(f"bucket field {key} must be a list")
        item[key] = [float(value) for value in values]
    return item


def merge_bucket(target, source) -> None:
    target["status"].update(source["status"])
    for key in ("all_values", "valid_values", "above_values", "below_values"):
        target[key].extend(source[key])


def new_audit_aggregates() -> dict:
    return {
        "adc_global": defaultdict(bucket),
        "phase_global": defaultdict(bucket),
        "temperature_values_global": defaultdict(list),
        "temperature_file_means": defaultdict(list),
        "temperature_source_counts": defaultdict(Counter),
        "alternative_temperature_diffs": defaultdict(list),
        "pair_temperature_diffs": [],
        "pair_temperature_abs_diffs": [],
        "file_rows": [],
        "channel_rows": [],
        "pair_rows": [],
    }


def validate_pair_payload(
    payload,
    *,
    expected_index: int | None = None,
    expected_sample_id: str | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dict")
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(
            f"unexpected checkpoint schema {payload.get('schema')!r}; expected {CHECKPOINT_SCHEMA!r}"
        )
    if expected_fingerprint is not None and payload.get("fingerprint") != expected_fingerprint:
        raise ValueError("checkpoint input fingerprint does not match the expected run fingerprint")
    if expected_index is not None and payload.get("pair_index") != expected_index:
        raise ValueError(
            f"checkpoint pair_index {payload.get('pair_index')!r} != expected {expected_index}"
        )
    if expected_sample_id is not None and payload.get("sample_id") != expected_sample_id:
        raise ValueError(
            f"checkpoint sample_id {payload.get('sample_id')!r} != expected {expected_sample_id!r}"
        )
    if not isinstance(payload.get("pair_index"), int) or payload["pair_index"] < 1:
        raise ValueError("checkpoint pair_index must be a positive integer")
    if not isinstance(payload.get("sample_id"), str) or not payload["sample_id"]:
        raise ValueError("checkpoint sample_id must be a non-empty string")
    for key, expected_length in (
        ("file_rows", EXPECTED_RAW_FILES // EXPECTED_PAIRS),
        ("channel_rows", 2 * len(CHANNELS)),
        ("pair_rows", 1),
        ("adc_global", 2 * len(CHANNELS)),
    ):
        value = payload.get(key)
        if not isinstance(value, list) or len(value) != expected_length:
            raise ValueError(f"checkpoint field {key} must have length {expected_length}")
    if not isinstance(payload.get("phase_global"), list):
        raise ValueError("checkpoint field phase_global must be a list")
    for record in payload["phase_global"]:
        if not isinstance(record, dict) or any(
            key not in record for key in ("sensor", "class_label", "phase", "channel", "bucket")
        ):
            raise ValueError("checkpoint phase_global record is malformed")
        bucket_from_payload(record["bucket"])
    sensor_channels = set()
    for record in payload["adc_global"]:
        if not isinstance(record, dict) or any(
            key not in record for key in ("sensor", "channel", "bucket")
        ):
            raise ValueError("checkpoint adc_global record is malformed")
        if record["sensor"] not in ("A", "B") or record["channel"] not in CHANNELS:
            raise ValueError("checkpoint adc_global key is invalid")
        if (record["sensor"], record["channel"]) in sensor_channels:
            raise ValueError("checkpoint adc_global contains duplicate keys")
        sensor_channels.add((record["sensor"], record["channel"]))
        bucket_from_payload(record["bucket"])
    if len(sensor_channels) != 2 * len(CHANNELS):
        raise ValueError("checkpoint adc_global does not cover all sensor/channel combinations")
    for key in ("temperature_values", "temperature_file_means", "temperature_source_counts", "alternative_temperature_diffs"):
        value = payload.get(key)
        if not isinstance(value, dict) or set(value) != {"A", "B"}:
            raise ValueError(f"checkpoint field {key} must be a dict with sensors A and B")
    for sensor in ("A", "B"):
        if not isinstance(payload["temperature_values"][sensor], list):
            raise ValueError("temperature_values must be lists")
        if not isinstance(payload["temperature_source_counts"][sensor], dict):
            raise ValueError("temperature_source_counts must be dicts")
    for key in ("matched_timestamp_temperature_diffs", "matched_timestamp_temperature_abs_diffs"):
        if not isinstance(payload.get(key), list):
            raise ValueError(f"checkpoint field {key} must be a list")


def merge_pair_payload(aggregates: dict, payload: dict) -> None:
    validate_pair_payload(payload)
    for record in payload["adc_global"]:
        merge_bucket(
            aggregates["adc_global"][(record["sensor"], record["channel"])],
            bucket_from_payload(record["bucket"]),
        )
    for record in payload["phase_global"]:
        merge_bucket(
            aggregates["phase_global"][
                (
                    record["sensor"],
                    record["class_label"],
                    record["phase"],
                    record["channel"],
                )
            ],
            bucket_from_payload(record["bucket"]),
        )
    for sensor in ("A", "B"):
        aggregates["temperature_values_global"][sensor].extend(
            payload["temperature_values"][sensor]
        )
        aggregates["temperature_file_means"][sensor].append(
            payload["temperature_file_means"][sensor]
        )
        aggregates["temperature_source_counts"][sensor].update(
            payload["temperature_source_counts"][sensor]
        )
        aggregates["alternative_temperature_diffs"][sensor].extend(
            payload["alternative_temperature_diffs"][sensor]
        )
    aggregates["pair_temperature_diffs"].extend(
        payload["matched_timestamp_temperature_diffs"]
    )
    aggregates["pair_temperature_abs_diffs"].extend(
        payload["matched_timestamp_temperature_abs_diffs"]
    )
    aggregates["file_rows"].extend(payload["file_rows"])
    aggregates["channel_rows"].extend(payload["channel_rows"])
    aggregates["pair_rows"].extend(payload["pair_rows"])


def save_pair_checkpoint(path: Path, payload: dict) -> None:
    validate_pair_payload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as raw_stream:
            with gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as gzip_stream:
                pickle.dump(payload, gzip_stream, protocol=pickle.HIGHEST_PROTOCOL)
            raw_stream.flush()
            os.fsync(raw_stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_pair_checkpoint(
    path: Path,
    *,
    expected_index: int | None = None,
    expected_sample_id: str | None = None,
    expected_fingerprint: str | None = None,
) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Checkpoint does not exist: {path}")
    try:
        with gzip.open(path, "rb") as stream:
            payload = pickle.load(stream)
    except Exception as exc:
        raise RuntimeError(f"Corrupt checkpoint {path}: {type(exc).__name__}: {exc}") from exc
    try:
        validate_pair_payload(
            payload,
            expected_index=expected_index,
            expected_sample_id=expected_sample_id,
            expected_fingerprint=expected_fingerprint,
        )
    except Exception as exc:
        raise RuntimeError(f"Corrupt checkpoint {path}: {exc}") from exc
    return payload


def validate_checkpoint_manifest(
    partial_dir: Path,
    *,
    expected_fingerprint: str,
    expected_order: list[str],
    expected_pairs: int,
) -> dict:
    manifest_path = partial_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Partial checkpoint directory exists without checkpoint_manifest.json: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Corrupt checkpoint manifest {manifest_path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != CHECKPOINT_MANIFEST_SCHEMA:
        raise RuntimeError(
            f"Invalid checkpoint manifest schema in {manifest_path}: {manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__!r}"
        )
    if manifest.get("fingerprint") != expected_fingerprint:
        raise RuntimeError(
            "Checkpoint fingerprint mismatch: input manifests/configs/raw file identity changed "
            f"({manifest_path}); expected {expected_fingerprint}, got {manifest.get('fingerprint')}. "
            "Refusing to reuse checkpoints and refusing to delete them."
        )
    if manifest.get("expected_pairs") != expected_pairs:
        raise RuntimeError(
            f"Checkpoint manifest expected_pairs={manifest.get('expected_pairs')!r} != {expected_pairs}; {manifest_path}"
        )
    if manifest.get("sample_order") != expected_order:
        raise RuntimeError(
            f"Checkpoint manifest sample_id order does not match expected sorted cohort; {manifest_path}"
        )
    if not isinstance(manifest.get("raw_files"), list) or len(manifest["raw_files"]) != expected_pairs * 2:
        raise RuntimeError(f"Checkpoint manifest raw_files inventory is invalid; {manifest_path}")
    return manifest


def scan_existing_checkpoint_indices(
    checkpoints_dir: Path,
    expected_pairs: list[dict],
    fingerprint: str,
) -> list[int]:
    if not checkpoints_dir.is_dir():
        raise RuntimeError(f"Checkpoint directory is missing: {checkpoints_dir}")
    expected_by_index = {pair["pair_index"]: pair for pair in expected_pairs}
    found: dict[int, Path] = {}
    for entry in sorted(checkpoints_dir.iterdir()):
        if not entry.is_file():
            continue
        name = entry.name
        if ".tmp" in name:
            # An interrupted atomic write is never a completed checkpoint.
            continue
        match = re.fullmatch(r"(\d{6})\.pkl\.gz", name)
        if match is None:
            raise RuntimeError(f"Unexpected file in checkpoint directory: {entry}")
        pair_index = int(match.group(1))
        pair = expected_by_index.get(pair_index)
        if pair is None:
            raise RuntimeError(f"Checkpoint index {pair_index} is outside expected 1..{len(expected_pairs)}: {entry}")
        expected_path = checkpoint_path(checkpoints_dir, pair_index)
        if entry != expected_path:
            raise RuntimeError(f"Checkpoint path mismatch: {entry} != {expected_path}")
        load_pair_checkpoint(
            entry,
            expected_index=pair_index,
            expected_sample_id=pair["sample_id"],
            expected_fingerprint=fingerprint,
        )
        found[pair_index] = entry
    for pair in expected_pairs:
        pair_index = pair["pair_index"]
        expected_path = checkpoint_path(checkpoints_dir, pair_index)
        if pair_index in found:
            continue
        if expected_path.exists():
            raise RuntimeError(f"Checkpoint path exists but was not discovered: {expected_path}")
    return sorted(found)


def stage_stall_guard(timeout_sec: float):
    @contextmanager
    def guard():
        if timeout_sec and timeout_sec > 0:
            faulthandler.dump_traceback_later(timeout_sec, repeat=False)
        try:
            yield
        finally:
            if timeout_sec and timeout_sec > 0:
                faulthandler.cancel_dump_traceback_later()
    return guard()


class ProgressLogger:
    def __init__(self, path: Path):
        self.path = path
        self._stream = path.open("a", encoding="utf-8")

    def close(self) -> None:
        self._stream.close()

    def _emit(self, stage: str, message: str, **fields) -> None:
        event = {
            "timestamp_utc": utc_now(),
            "sample_id": fields.get("sample_id"),
            "sensor": fields.get("sensor"),
            "stage": stage,
            "elapsed_sec": round(float(fields.get("elapsed_sec", 0.0)), 6),
        }
        for key, value in fields.items():
            if key not in event:
                event[key] = value
        self._stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()
        os.fsync(self._stream.fileno())
        print(message, flush=True)

    def event(self, stage: str, message: str, **fields) -> None:
        self._emit(stage, message, **fields)

    def pair_start(self, pair_index: int, total_pairs: int, sample_id: str) -> None:
        self._emit(
            "pair_start",
            f"PAIR {pair_index}/{total_pairs} START sample_id={sample_id}",
            sample_id=sample_id,
            sensor=None,
            elapsed_sec=0.0,
            pair_index=pair_index,
            total_pairs=total_pairs,
        )

    def pair_skip(self, pair_index: int, total_pairs: int, sample_id: str, checkpoint: Path) -> None:
        self._emit(
            "checkpoint_loaded",
            f"PAIR {pair_index}/{total_pairs} SKIP sample_id={sample_id} checkpoint={checkpoint}",
            sample_id=sample_id,
            sensor=None,
            elapsed_sec=0.0,
            pair_index=pair_index,
            total_pairs=total_pairs,
            checkpoint=str(checkpoint),
        )

    def stage_start(
        self,
        sensor: str,
        stage: str,
        pair_index: int,
        total_pairs: int,
        sample_id: str,
        *,
        path: Path | None = None,
        size_mb: float | None = None,
    ) -> None:
        if stage == "READ":
            message = f"{sensor} READ START path={path} size_mb={size_mb:.3f}"
        else:
            message = f"{sensor} {stage} START"
        self._emit(
            f"{stage.lower()}_start",
            message,
            sample_id=sample_id,
            sensor=sensor,
            elapsed_sec=0.0,
            pair_index=pair_index,
            total_pairs=total_pairs,
            **({"path": str(path), "size_mb": round(float(size_mb), 6)} if stage == "READ" else {}),
        )

    def stage_done(
        self,
        sensor: str,
        stage: str,
        elapsed_sec: float,
        pair_index: int,
        total_pairs: int,
        sample_id: str,
        **fields,
    ) -> None:
        if stage == "READ":
            message = f"{sensor} READ DONE elapsed_sec={elapsed_sec:.3f} rows={fields.get('rows')}"
        elif stage == "NORMALIZE":
            message = f"{sensor} NORMALIZE DONE elapsed_sec={elapsed_sec:.3f} groups={fields.get('groups')}"
        else:
            message = f"{sensor} {stage} DONE elapsed_sec={elapsed_sec:.3f}"
        self._emit(
            f"{stage.lower()}_done",
            message,
            sample_id=sample_id,
            sensor=sensor,
            elapsed_sec=elapsed_sec,
            pair_index=pair_index,
            total_pairs=total_pairs,
            **fields,
        )

    def checkpoint_saved(
        self,
        pair_index: int,
        total_pairs: int,
        sample_id: str,
        elapsed_sec: float,
        checkpoint: Path,
    ) -> None:
        self._emit(
            "checkpoint_saved",
            f"PAIR {pair_index}/{total_pairs} CHECKPOINT SAVED elapsed_sec={elapsed_sec:.3f}",
            sample_id=sample_id,
            sensor=None,
            elapsed_sec=elapsed_sec,
            pair_index=pair_index,
            total_pairs=total_pairs,
            checkpoint=str(checkpoint),
        )


def audit_pair(
    pair: dict,
    *,
    total_pairs: int,
    progress: ProgressLogger,
    fingerprint: str,
    stage_traceback_seconds: float,
) -> dict:
    pair_index = int(pair["pair_index"])
    sample_id = str(pair["sample_id"])
    class_label = str(pair["class_label"])

    adc_pair = defaultdict(bucket)
    phase_pair = defaultdict(bucket)
    temperature_values_pair = {"A": [], "B": []}
    temperature_file_means = {}
    temperature_source_counts = defaultdict(Counter)
    alternative_temperature_diffs = defaultdict(list)
    local_file_rows = []
    local_channel_rows = []
    local_pair_rows = []
    pair_sensor_data = {}
    pair_temperature_diffs = []
    pair_temperature_abs_diffs = []

    for sensor in ("A", "B"):
        file_meta = pair["files"][sensor]
        relative_path = file_meta["relative_path"]
        raw_path = Path(file_meta["resolved_path"])
        current_stat = raw_path.stat()
        if (
            current_stat.st_size != int(file_meta["size_bytes"])
            or current_stat.st_mtime_ns != int(file_meta["mtime_ns"])
        ):
            raise RuntimeError(
                f"Raw file identity changed since checkpoint fingerprint was computed: {raw_path}"
            )
        size_bytes = int(file_meta["size_bytes"])
        size_mb = size_bytes / (1024.0 * 1024.0)

        progress.stage_start(
            sensor, "READ", pair_index, total_pairs, sample_id,
            path=raw_path, size_mb=size_mb,
        )
        read_started = time.perf_counter()
        with stage_stall_guard(stage_traceback_seconds):
            raw = read_raw_measurement_csv(raw_path)
        read_elapsed = time.perf_counter() - read_started
        progress.stage_done(
            sensor, "READ", read_elapsed, pair_index, total_pairs, sample_id,
            rows=len(raw.rows), path=str(raw_path), size_mb=round(size_mb, 6),
        )

        progress.stage_start(sensor, "NORMALIZE", pair_index, total_pairs, sample_id)
        normalize_started = time.perf_counter()
        with stage_stall_guard(stage_traceback_seconds):
            grouped = normalize_timestamp_groups(raw)
        normalize_elapsed = time.perf_counter() - normalize_started
        summary = grouped.summary
        if not grouped.groups:
            raise RuntimeError(f"No numeric Timestamp groups in {raw_path}")
        progress.stage_done(
            sensor, "NORMALIZE", normalize_elapsed, pair_index, total_pairs, sample_id,
            groups=len(grouped.groups),
        )

        progress.stage_start(sensor, "AUDIT", pair_index, total_pairs, sample_id)
        audit_started = time.perf_counter()

        temp_values, temp_by_timestamp = selected_temperature_values(grouped.groups)
        if not temp_values:
            raise RuntimeError(f"No selected temperature values in {raw_path}")

        alternative_temp = compare_tmean_to_chip_pair(raw)
        if alternative_temp["available"] and alternative_temp["n"]:
            alternative_temperature_diffs[sensor].extend(
                [
                    x for x in (
                        alternative_temp["difference_c"].get("min"),
                        alternative_temp["difference_c"].get("p10"),
                        alternative_temp["difference_c"].get("p50"),
                        alternative_temp["difference_c"].get("p90"),
                        alternative_temp["difference_c"].get("max"),
                    )
                    if x is not None
                ]
            )

        temperature_source = summary.temperature_source
        temperature_source_counts[sensor][temperature_source] += 1
        temperature_values_pair[sensor].extend(temp_values)
        temperature_file_means[sensor] = statistics.fmean(temp_values)

        local_channel_buckets = {channel: bucket() for channel in CHANNELS}
        phase_counts = Counter(
            group.annotation.phase
            if group.annotation.phase is not None
            else "unlabeled_or_ambiguous"
            for group in grouped.groups
        )

        for group in grouped.groups:
            phase = (
                group.annotation.phase
                if group.annotation.phase is not None
                else "unlabeled_or_ambiguous"
            )
            for channel_index, channel in enumerate(CHANNELS):
                status = group.numeric.resistance_status[channel_index].value
                value = group.numeric.resistance_ohm[channel_index]
                add_group_value(local_channel_buckets[channel], status, value)
                if channel in FOCUS_CHANNELS:
                    add_group_value(
                        phase_pair[(sensor, class_label, phase, channel)],
                        status,
                        value,
                    )

        for channel in CHANNELS:
            adc_pair[(sensor, channel)] = local_channel_buckets[channel]

        file_entry = {
            "sample_id": sample_id,
            "pack": "Pack_2",
            "class_label": class_label,
            "sensor": sensor,
            "source_file": relative_path,
            "raw_file_size_bytes": current_stat.st_size,
            "input_rows": summary.input_rows,
            "valid_timestamp_rows": summary.valid_timestamp_rows,
            "duplicate_timestamp_rows": summary.duplicate_timestamp_rows,
            "unique_timestamp_groups": summary.unique_timestamp_groups,
            "numeric_groups": summary.numeric_groups,
            "rejected_rows": summary.rejected_rows,
            "labeled_groups": summary.labeled_groups,
            "unlabeled_groups": summary.unlabeled_groups,
            "ambiguous_groups": summary.ambiguous_groups,
            "temperature_source": temperature_source,
            "temperature_available_columns": "|".join(
                c for c in (
                    "T_mean",
                    "Chip_T0_C",
                    "Chip_T1_C",
                    "Chip_T(R1)",
                    "Chip_T(R2)",
                )
                if c in raw.columns
            ),
            "temperature_mean_c": statistics.fmean(temp_values),
            "temperature_min_c": min(temp_values),
            "temperature_max_c": max(temp_values),
            "temperature_tmean_chip_comparison_n": alternative_temp["n"],
            "temperature_tmean_minus_chip_mean_abs_c": (
                alternative_temp["mean_absolute_difference_c"]
            ),
        }
        for phase in ("purge", "analyte", "air", "unlabeled_or_ambiguous"):
            file_entry[f"phase_count_{phase}"] = int(phase_counts.get(phase, 0))
        for channel in CHANNELS:
            item = local_channel_buckets[channel]
            file_entry[f"{channel}_numeric_groups"] = sum(item["status"].values())
            for status in STATUSES:
                file_entry[f"{channel}_{status}_count"] = int(item["status"].get(status, 0))
            file_entry[f"{channel}_valid_median_ohm"] = quantiles(item["valid_values"]).get("p50")
            file_entry[f"{channel}_all_observed_median_ohm"] = quantiles(item["all_values"]).get("p50")
            channel_entry = {
                "sample_id": sample_id,
                "class_label": class_label,
                "sensor": sensor,
                "channel": channel,
                **bucket_to_dict(item),
            }
            local_channel_rows.append(channel_entry)
        local_file_rows.append(file_entry)

        pair_sensor_data[sensor] = {
            "source_file": relative_path,
            "temperature_source": temperature_source,
            "temperature_values": temp_values,
            "temperature_by_timestamp": temp_by_timestamp,
            "temperature_mean_c": statistics.fmean(temp_values),
            "channel_buckets": local_channel_buckets,
            "numeric_groups": summary.numeric_groups,
        }
        audit_elapsed = time.perf_counter() - audit_started
        progress.stage_done(
            sensor, "AUDIT", audit_elapsed, pair_index, total_pairs, sample_id,
            channels=len(CHANNELS), channel_rows=len(local_channel_rows),
        )

    data_a = pair_sensor_data["A"]
    data_b = pair_sensor_data["B"]
    matched_timestamps = sorted(
        set(data_a["temperature_by_timestamp"])
        & set(data_b["temperature_by_timestamp"])
    )
    temp_delta = [
        data_a["temperature_by_timestamp"][timestamp]
        - data_b["temperature_by_timestamp"][timestamp]
        for timestamp in matched_timestamps
    ]
    pair_temperature_diffs.extend(temp_delta)
    pair_temperature_abs_diffs.extend(abs(x) for x in temp_delta)

    pair_entry = {
        "sample_id": sample_id,
        "class_label": class_label,
        "file_A": data_a["source_file"],
        "file_B": data_b["source_file"],
        "temperature_source_A": data_a["temperature_source"],
        "temperature_source_B": data_b["temperature_source"],
        "temperature_mean_A_c": data_a["temperature_mean_c"],
        "temperature_mean_B_c": data_b["temperature_mean_c"],
        "temperature_mean_A_minus_B_c": (
            data_a["temperature_mean_c"] - data_b["temperature_mean_c"]
        ),
        "matched_timestamp_count": len(matched_timestamps),
        "matched_timestamp_temperature_delta_A_minus_B_c": (
            statistics.fmean(temp_delta) if temp_delta else None
        ),
        "matched_timestamp_temperature_abs_delta_mean_c": (
            statistics.fmean(abs(x) for x in temp_delta) if temp_delta else None
        ),
        "matched_timestamp_temperature_abs_delta_p90_c": (
            quantiles([abs(x) for x in temp_delta]).get("p90")
            if temp_delta else None
        ),
    }
    for channel in FOCUS_CHANNELS:
        item_a = data_a["channel_buckets"][channel]
        item_b = data_b["channel_buckets"][channel]
        for sensor, item in (("A", item_a), ("B", item_b)):
            pair_entry[f"{channel}_{sensor}_valid_count"] = int(item["status"].get("valid", 0))
            pair_entry[f"{channel}_{sensor}_above_adc_max_count"] = int(item["status"].get("above_adc_max", 0))
            pair_entry[f"{channel}_{sensor}_below_adc_min_count"] = int(item["status"].get("below_adc_min", 0))
            pair_entry[f"{channel}_{sensor}_valid_median_ohm"] = quantiles(item["valid_values"]).get("p50")
            pair_entry[f"{channel}_{sensor}_above_adc_max_median_ohm"] = quantiles(item["above_values"]).get("p50")
    local_pair_rows.append(pair_entry)

    adc_records = [
        {
            "sensor": sensor,
            "channel": channel,
            "bucket": bucket_to_payload(adc_pair[(sensor, channel)]),
        }
        for sensor in ("A", "B")
        for channel in CHANNELS
    ]
    phase_records = [
        {
            "sensor": sensor,
            "class_label": class_label_of_key,
            "phase": phase,
            "channel": channel,
            "bucket": bucket_to_payload(phase_pair[(sensor, class_label_of_key, phase, channel)]),
        }
        for (sensor, class_label_of_key, phase, channel) in sorted(phase_pair)
    ]
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "fingerprint": fingerprint,
        "pair_index": pair_index,
        "sample_id": sample_id,
        "class_label": class_label,
        "file_rows": local_file_rows,
        "channel_rows": local_channel_rows,
        "pair_rows": local_pair_rows,
        "adc_global": adc_records,
        "phase_global": phase_records,
        "temperature_values": {
            sensor: list(temperature_values_pair[sensor]) for sensor in ("A", "B")
        },
        "temperature_file_means": {
            sensor: temperature_file_means[sensor] for sensor in ("A", "B")
        },
        "temperature_source_counts": {
            sensor: dict(temperature_source_counts[sensor]) for sensor in ("A", "B")
        },
        "alternative_temperature_diffs": {
            sensor: list(alternative_temperature_diffs[sensor]) for sensor in ("A", "B")
        },
        "matched_timestamp_temperature_diffs": list(pair_temperature_diffs),
        "matched_timestamp_temperature_abs_diffs": list(pair_temperature_abs_diffs),
    }
    validate_pair_payload(
        payload,
        expected_index=pair_index,
        expected_sample_id=sample_id,
        expected_fingerprint=fingerprint,
    )
    return payload


def main():
    run_started = time.perf_counter()
    if len(sys.argv) != 6:
        raise RuntimeError(
            "Usage: script CACHE_DIR MEASUREMENT_MANIFEST DATA_ROOT OUT_DIR REPORT_MD"
        )

    cache_dir = Path(sys.argv[1]).resolve()
    manifest_path = Path(sys.argv[2]).resolve()
    data_root = Path(sys.argv[3]).resolve()
    out_dir = Path(sys.argv[4]).resolve()
    report_md = Path(sys.argv[5]).resolve()

    if out_dir.exists() or report_md.exists():
        raise FileExistsError("Output directory or Markdown report already exists.")

    cache_metadata = json.loads(
        (cache_dir / "cache_metadata.json").read_text(encoding="utf-8")
    )
    preprocessing_version = cache_metadata["pack_preprocessing_versions"]["Pack_2"]

    adc_min = float(DEFAULT_PREPROCESSING_SPEC.adc_min_ohm)
    adc_max = float(DEFAULT_PREPROCESSING_SPEC.adc_max_ohm)
    if adc_min != 1.0 or adc_max != 10_400_000.0:
        raise RuntimeError(
            f"Unexpected normalization ADC limits: min={adc_min}, max={adc_max}"
        )

    # The feature manifest defines the exact 415 paired records evaluated in Stage 2A.
    feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
    eligible = [
        row for row in feature_rows
        if row["pack"] == "Pack_2" and row["status"] in {"ok", "cached"}
    ]
    if len(eligible) != EXPECTED_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} eligible Pack_2 cache rows; got {len(eligible)}"
        )

    eligible_by_id = {}
    for row in eligible:
        sample_id = row["sample_id"]
        if sample_id in eligible_by_id:
            raise RuntimeError(f"Duplicate cache sample ID: {sample_id}")
        eligible_by_id[sample_id] = row

    manifest_rows = read_measurement_manifest(manifest_path)
    manifest_by_id = {}
    for row in manifest_rows:
        if row.get("pack") != "Pack_2":
            continue
        sample_id = row.get("sample_id", "")
        if sample_id in manifest_by_id:
            raise RuntimeError(f"Duplicate measurement manifest ID: {sample_id}")
        manifest_by_id[sample_id] = row

    missing_manifest_ids = sorted(set(eligible_by_id) - set(manifest_by_id))
    if missing_manifest_ids:
        raise RuntimeError(
            f"{len(missing_manifest_ids)} eligible IDs are missing from measurement manifest."
        )

    expected_pairs = []
    raw_files = []
    for sample_id in sorted(eligible_by_id):
        feature_row = eligible_by_id[sample_id]
        manifest_row = manifest_by_id[sample_id]
        class_label = feature_row["class_label"]
        if manifest_row.get("class_label") != class_label:
            raise RuntimeError(
                f"Class label mismatch between manifests for {sample_id}"
            )
        files = {}
        for sensor in ("A", "B"):
            relative_path = manifest_row[f"file_{sensor}"]
            raw_path = resolve_raw_path(data_root, relative_path)
            file_stat = raw_path.stat()
            files[sensor] = {
                "relative_path": relative_path,
                "resolved_path": str(raw_path),
                "size_bytes": int(file_stat.st_size),
                "mtime_ns": int(file_stat.st_mtime_ns),
            }
            raw_files.append({
                "sample_id": sample_id,
                "sensor": sensor,
                "relative_path": relative_path,
                "resolved_path": str(raw_path),
                "size_bytes": int(file_stat.st_size),
                "mtime_ns": int(file_stat.st_mtime_ns),
            })
        expected_pairs.append({
            "pair_index": len(expected_pairs) + 1,
            "sample_id": sample_id,
            "class_label": class_label,
            "file_A": manifest_row["file_A"],
            "file_B": manifest_row["file_B"],
            "files": files,
        })
    if len(expected_pairs) != EXPECTED_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} expected pair identities; got {len(expected_pairs)}"
        )
    if len(raw_files) != EXPECTED_RAW_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_RAW_FILES} expected raw files; got {len(raw_files)}"
        )

    feature_manifest_path = cache_dir / "feature_manifest.csv"
    cache_metadata_path = cache_dir / "cache_metadata.json"
    fingerprint_payload = {
        "fingerprint_version": 1,
        "pack": "Pack_2",
        "measurement_manifest_sha256": sha256_file(manifest_path),
        "feature_manifest_sha256": sha256_file(feature_manifest_path),
        "cache_metadata_sha256": sha256_file(cache_metadata_path),
        "measurement_manifest": str(manifest_path),
        "feature_manifest": str(feature_manifest_path),
        "cache_metadata": str(cache_metadata_path),
        "cache_dir": str(cache_dir),
        "data_root": str(data_root),
        "adc_min_ohm": adc_min,
        "adc_max_ohm": adc_max,
        "expected_pairs": EXPECTED_PAIRS,
        "sample_ids": [pair["sample_id"] for pair in expected_pairs],
        "pairs": expected_pairs,
        "raw_files": raw_files,
    }
    fingerprint = sha256_bytes(
        json.dumps(
            fingerprint_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )

    try:
        stage_traceback_seconds = float(
            os.environ.get(
                "PACK2_AUDIT_STAGE_TRACEBACK_SEC",
                str(DEFAULT_STAGE_TRACEBACK_SECONDS),
            )
        )
    except ValueError as exc:
        raise RuntimeError("PACK2_AUDIT_STAGE_TRACEBACK_SEC must be a number.") from exc
    if stage_traceback_seconds < 0:
        raise RuntimeError("PACK2_AUDIT_STAGE_TRACEBACK_SEC must be non-negative.")

    partial_dir = Path(str(out_dir) + ".partial")
    checkpoints_dir = partial_dir / "checkpoints"
    progress_path = partial_dir / "audit_progress.jsonl"
    checkpoint_manifest_path = partial_dir / "checkpoint_manifest.json"
    expected_order = [pair["sample_id"] for pair in expected_pairs]
    resumed_from_checkpoints = partial_dir.exists()
    if resumed_from_checkpoints and not partial_dir.is_dir():
        raise RuntimeError(f"Partial checkpoint path exists but is not a directory: {partial_dir}")
    if resumed_from_checkpoints:
        checkpoint_manifest = validate_checkpoint_manifest(
            partial_dir,
            expected_fingerprint=fingerprint,
            expected_order=expected_order,
            expected_pairs=EXPECTED_PAIRS,
        )
    else:
        partial_dir.mkdir(parents=True, exist_ok=False)
        checkpoints_dir.mkdir()
        checkpoint_manifest = {
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "created_at_utc": utc_now(),
            "fingerprint_version": 1,
            "fingerprint": fingerprint,
            "fingerprint_payload": fingerprint_payload,
            "expected_pairs": EXPECTED_PAIRS,
            "raw_file_count": len(raw_files),
            "sample_order": expected_order,
            "raw_files": raw_files,
            "checkpoint_schema": CHECKPOINT_SCHEMA,
            "checkpoint_file_pattern": CHECKPOINT_FILE_PATTERN,
            "adc_min_ohm": adc_min,
            "adc_max_ohm": adc_max,
            "cache_dir": str(cache_dir),
            "data_root": str(data_root),
        }
        atomic_write_json(checkpoint_manifest_path, checkpoint_manifest)

    faulthandler.enable()
    progress = ProgressLogger(progress_path)
    existing_indices = scan_existing_checkpoint_indices(
        checkpoints_dir, expected_pairs, fingerprint
    )
    existing_set = set(existing_indices)
    if resumed_from_checkpoints:
        progress.event(
            "resume",
            f"AUDIT RESUME existing_checkpoints={len(existing_indices)}/{EXPECTED_PAIRS} "
            f"partial_dir={partial_dir}",
            elapsed_sec=0.0,
            existing_checkpoints=len(existing_indices),
            total_pairs=EXPECTED_PAIRS,
            partial_dir=str(partial_dir),
            fingerprint=fingerprint,
        )
    else:
        progress.event(
            "run_start",
            f"AUDIT START pairs={EXPECTED_PAIRS} raw_files={EXPECTED_RAW_FILES} "
            f"partial_dir={partial_dir}",
            elapsed_sec=0.0,
            total_pairs=EXPECTED_PAIRS,
            raw_files=EXPECTED_RAW_FILES,
            partial_dir=str(partial_dir),
            fingerprint=fingerprint,
        )

    aggregates = new_audit_aggregates()
    checkpoint_count = 0
    for pair in expected_pairs:
        pair_index = int(pair["pair_index"])
        sample_id = str(pair["sample_id"])
        checkpoint_file = checkpoint_path(checkpoints_dir, pair_index)
        if pair_index in existing_set:
            payload = load_pair_checkpoint(
                checkpoint_file,
                expected_index=pair_index,
                expected_sample_id=sample_id,
                expected_fingerprint=fingerprint,
            )
            progress.pair_skip(pair_index, EXPECTED_PAIRS, sample_id, checkpoint_file)
            merge_pair_payload(aggregates, payload)
            checkpoint_count += 1
            continue

        progress.pair_start(pair_index, EXPECTED_PAIRS, sample_id)
        pair_started = time.perf_counter()
        payload = audit_pair(
            pair,
            total_pairs=EXPECTED_PAIRS,
            progress=progress,
            fingerprint=fingerprint,
            stage_traceback_seconds=stage_traceback_seconds,
        )
        save_pair_checkpoint(checkpoint_file, payload)
        pair_elapsed = time.perf_counter() - pair_started
        progress.checkpoint_saved(
            pair_index, EXPECTED_PAIRS, sample_id, pair_elapsed, checkpoint_file
        )
        merge_pair_payload(aggregates, payload)
        checkpoint_count += 1

    checkpoint_files = sorted(checkpoints_dir.glob("*.pkl.gz"))
    if checkpoint_count != EXPECTED_PAIRS or len(checkpoint_files) != EXPECTED_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} completed checkpoints; got count={checkpoint_count}, "
            f"files={len(checkpoint_files)}"
        )

    adc_global = aggregates["adc_global"]
    phase_global = aggregates["phase_global"]
    temperature_values_global = aggregates["temperature_values_global"]
    temperature_file_means = aggregates["temperature_file_means"]
    temperature_source_counts = aggregates["temperature_source_counts"]
    alternative_temperature_diffs = aggregates["alternative_temperature_diffs"]
    pair_temperature_diffs = aggregates["pair_temperature_diffs"]
    pair_temperature_abs_diffs = aggregates["pair_temperature_abs_diffs"]
    file_rows = aggregates["file_rows"]
    channel_rows = aggregates["channel_rows"]
    pair_rows = aggregates["pair_rows"]

    if len(file_rows) != EXPECTED_PAIRS * 2:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS * 2} raw files, got {len(file_rows)}"
        )
    if len(channel_rows) != EXPECTED_PAIRS * 2 * len(CHANNELS):
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS * 2 * len(CHANNELS)} channel rows, got {len(channel_rows)}"
        )
    if len(pair_rows) != EXPECTED_PAIRS:
        raise RuntimeError(f"Expected {EXPECTED_PAIRS} pair rows, got {len(pair_rows)}")

    # Aggregate R1/R2 status counts by sensor, class and internal phase.
    phase_rows = []
    phase_aggregate = {}
    for key in sorted(phase_global):
        sensor, class_label, phase, channel = key
        item = phase_global[key]
        record = {
            "sensor": sensor,
            "class_label": class_label,
            "phase": phase,
            "channel": channel,
            **bucket_to_dict(item),
        }
        phase_rows.append(record)
        phase_aggregate["|".join(key)] = bucket_to_dict(item)

    sensor_channel_summary = {}
    for sensor in ("A", "B"):
        sensor_channel_summary[sensor] = {}
        for channel in CHANNELS:
            item = adc_global[(sensor, channel)]
            sensor_channel_summary[sensor][channel] = bucket_to_dict(item)

    temperature_summary = {}
    for sensor in ("A", "B"):
        temperature_summary[sensor] = {
            "temperature_source_file_counts": dict(
                temperature_source_counts[sensor]
            ),
            "temperature_values_by_numeric_timestamp_c": quantiles(
                temperature_values_global[sensor]
            ),
            "per_file_mean_temperature_c": quantiles(
                temperature_file_means[sensor]
            ),
        }

    timestamp_delta_stats = {
        "matched_timestamp_count": len(pair_temperature_diffs),
        "signed_A_minus_B_c": quantiles(pair_temperature_diffs),
        "absolute_A_minus_B_c": quantiles(pair_temperature_abs_diffs),
        "pairs_with_matched_timestamps": sum(
            1 for row in pair_rows if row["matched_timestamp_count"] > 0
        ),
    }

    metadata_elapsed = time.perf_counter() - run_started
    metadata = {
        "schema": "pack2_raw_adc_temperature_audit_v1",
        "created_at_utc": checkpoint_manifest["created_at_utc"],
        "reference_code_commit": git_value(["rev-parse", "HEAD"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "pack": "Pack_2",
        "adc_policy": "clip",
        "adc_min_ohm": adc_min,
        "adc_max_ohm": adc_max,
        "cache_preprocessing_version": preprocessing_version,
        "expected_pairs": EXPECTED_PAIRS,
        "pairs_audited": len(pair_rows),
        "raw_files_audited": len(file_rows),
        "measurement_manifest_sha256": sha256_file(manifest_path),
        "feature_manifest_sha256": sha256_file(cache_dir / "feature_manifest.csv"),
        "data_root": str(data_root),
        "temperature_source_comparison": temperature_summary,
        "matched_pair_temperature_comparison": timestamp_delta_stats,
        "adc_status_by_sensor_and_channel": sensor_channel_summary,
        "adc_status_by_sensor_class_phase_channel_R1_R2": phase_aggregate,
        "notes": [
            "This is a read-only raw-data audit; no cache, config or production code is changed.",
            "Raw values are inspected before ADC clipping.",
            "ADC status classification uses the same 1.0 and 10400000.0 ohm bounds as the controlled experiment.",
            "Timestamp duplicate handling and numeric group construction use normalize_timestamp_groups from the repository.",
            "Temperature source is the actual source selected by the current normalization implementation.",
            "T_mean versus Chip_T0_C/Chip_T1_C is compared only where all three values are present.",
            "Class labels are used only to group descriptive raw-data statistics, not for training or fitting.",
            f"Per-pair checkpoints and progress log are retained under {partial_dir}.",
        ],
        "finalized_at_utc": utc_now(),
        "checkpoint_manifest": str(checkpoint_manifest_path),
        "checkpoint_directory": str(partial_dir),
        "checkpoint_directory_retained": True,
        "checkpoint_count": checkpoint_count,
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "checkpoint_manifest_schema": CHECKPOINT_MANIFEST_SCHEMA,
        "audit_progress_log": str(progress_path),
        "resumed_from_checkpoints": resumed_from_checkpoints,
        "stage_traceback_seconds": stage_traceback_seconds,
        "fingerprint": fingerprint,
        "total_elapsed_sec": round(metadata_elapsed, 6),
    }

    # Write final artifacts into a staging directory, then atomically publish the
    # complete directory and Markdown report. An interrupted finalization must not
    # leave an incomplete out_dir that could be mistaken for a PASS result.
    staging_dir = out_dir.with_name(f"{out_dir.name}.staging.{os.getpid()}")
    report_tmp = report_md.with_name(f".{report_md.name}.tmp.{os.getpid()}")
    if staging_dir.exists():
        raise FileExistsError(f"Staging output directory already exists: {staging_dir}")
    if report_tmp.exists():
        raise FileExistsError(f"Temporary report file already exists: {report_tmp}")
    staging_dir.mkdir(parents=True, exist_ok=False)
    report_md.parent.mkdir(parents=True, exist_ok=True)

    write_csv(staging_dir / "raw_file_summary.csv", file_rows)
    write_csv(staging_dir / "raw_channel_summary.csv", channel_rows)
    write_csv(staging_dir / "raw_pair_summary.csv", pair_rows)
    write_csv(staging_dir / "raw_phase_channel_summary.csv", phase_rows)

    (staging_dir / "audit_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Pack_2 raw ADC and temperature audit",
        "",
        f"- Created: {metadata['created_at_utc']}",
        f"- Git branch / HEAD: {metadata['git_branch']} / {metadata['reference_code_commit']}",
        f"- ADC policy: `{metadata['adc_policy']}`",
        f"- ADC bounds: `{adc_min}`–`{adc_max}` ohm",
        f"- Eligible pairs: **{len(pair_rows)}**",
        f"- Raw CSV files processed: **{len(file_rows)}**",
        f"- Cache preprocessing version: `{preprocessing_version}`",
        "",
        "## Temperature source",
        "",
        "| Sensor | Temperature source counts | Numeric temperature values | Per-file mean temperature |",
        "|---|---|---:|---:|",
    ]

    for sensor in ("A", "B"):
        item = temperature_summary[sensor]
        lines.append(
            f"| {sensor} | `{json.dumps(item['temperature_source_file_counts'], ensure_ascii=False)}` "
            f"| {item['temperature_values_by_numeric_timestamp_c']['n']} "
            f"| {fmt(item['per_file_mean_temperature_c'].get('p50'))} °C median |"
        )

    lines.extend([
        "",
        "### A/B temperature comparison at matched timestamps",
        "",
        f"- Matched timestamp values: {timestamp_delta_stats['matched_timestamp_count']}",
        f"- Pairs with at least one matched timestamp: {timestamp_delta_stats['pairs_with_matched_timestamps']}",
        f"- Signed mean A−B: {fmt(timestamp_delta_stats['signed_A_minus_B_c'].get('mean'))} °C",
        f"- Absolute mean A−B: {fmt(timestamp_delta_stats['absolute_A_minus_B_c'].get('mean'))} °C",
        f"- Absolute p90 A−B: {fmt(timestamp_delta_stats['absolute_A_minus_B_c'].get('p90'))} °C",
        "",
        "## ADC status summary for all files",
        "",
        "| Sensor | Channel | Numeric groups | Valid | Missing | Invalid | Below min | Above max | Above max rate | Valid R median (ohm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for sensor in ("A", "B"):
        for channel in FOCUS_CHANNELS:
            item = sensor_channel_summary[sensor][channel]
            counts = item["status_counts"]
            lines.append(
                f"| {sensor} | {channel} | {item['numeric_groups']} "
                f"| {counts['valid']} | {counts['missing']} | {counts['invalid']} "
                f"| {counts['below_adc_min']} | {counts['above_adc_max']} "
                f"| {fmt(item['above_adc_max_rate'] * 100 if item['above_adc_max_rate'] is not None else None, 3)}% "
                f"| {fmt(item['valid_resistance_ohm'].get('p50'), 2)} |"
            )

    lines.extend([
        "",
        "## Other channels",
        "",
        "All 17 channels are included in `raw_channel_summary.csv` and `audit_summary.json`. "
        "The detailed file-level report includes status counts and medians per channel.",
        "",
        "## R1/R2 by class and phase",
        "",
        "The full breakdown is in `raw_phase_channel_summary.csv`. Each row represents "
        "one sensor × class × phase × channel combination.",
        "",
        "## Reproducibility and interpretation",
        "",
        "- `raw_file_summary.csv`: one row per raw file.",
        "- `raw_channel_summary.csv`: one row per raw file and channel.",
        "- `raw_pair_summary.csv`: one row per synchronized A/B pair.",
        "- `raw_phase_channel_summary.csv`: R1/R2 by class and internal phase.",
        "- `audit_summary.json`: aggregate evidence and run metadata.",
        "",
        "This report is descriptive. It does not establish the physical cause of domain shift, "
        "change ADC policy, refit a model, use target data for training, or alter production caches.",
        "",
    ])

    report_tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(staging_dir, out_dir)
    os.replace(report_tmp, report_md)

    total_elapsed_sec = time.perf_counter() - run_started
    progress.event(
        "complete",
        f"AUDIT COMPLETE status=PASS pairs_audited={len(pair_rows)} "
        f"raw_files_audited={len(file_rows)} checkpoints={checkpoint_count} "
        f"elapsed_sec={total_elapsed_sec:.3f}",
        sample_id=None,
        sensor=None,
        elapsed_sec=total_elapsed_sec,
        checkpoint_count=checkpoint_count,
        total_pairs=EXPECTED_PAIRS,
        pairs_audited=len(pair_rows),
        raw_files_audited=len(file_rows),
        partial_dir=str(partial_dir),
        output_dir=str(out_dir),
        markdown_report=str(report_md),
    )
    progress.close()

    console = {
        "status": "PASS",
        "pairs_audited": len(pair_rows),
        "raw_files_audited": len(file_rows),
        "temperature_source_counts": {
            sensor: dict(temperature_source_counts[sensor])
            for sensor in ("A", "B")
        },
        "matched_timestamp_count": len(pair_temperature_diffs),
        "temperature_abs_delta_mean_c": timestamp_delta_stats["absolute_A_minus_B_c"].get("mean"),
        "R1_R2_adc_status": {
            sensor: {
                channel: sensor_channel_summary[sensor][channel]
                for channel in FOCUS_CHANNELS
            }
            for sensor in ("A", "B")
        },
        "checkpoint_count": checkpoint_count,
        "checkpoint_directory": str(partial_dir),
        "checkpoint_manifest": str(checkpoint_manifest_path),
        "audit_progress_log": str(progress_path),
        "output_dir": str(out_dir),
        "markdown_report": str(report_md),
        "total_elapsed_sec": round(total_elapsed_sec, 6),
    }
    print(json.dumps(console, ensure_ascii=False, indent=2))
    print(f"status: PASS", flush=True)
    print(f"pairs_audited: {len(pair_rows)}", flush=True)
    print(f"raw_files_audited: {len(file_rows)}", flush=True)
    print(f"checkpoint_count: {checkpoint_count}", flush=True)
    print(f"checkpoint_directory: {partial_dir}", flush=True)
    print(f"audit_progress_log: {progress_path}", flush=True)
    print(f"output_dir: {out_dir}", flush=True)
    print(f"markdown_report: {report_md}", flush=True)
    print(f"total_elapsed_sec: {total_elapsed_sec:.3f}", flush=True)


if __name__ == "__main__":
    main()