"""Resumable, local-only PT-005 cache for the M13 SourceTrainPlan cohort.

This module never reads Target class labels or Target raw files. It deliberately
does not reuse or mutate the legacy PT-004 cache builder.
"""
from __future__ import annotations

import csv
import errno
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import socket
import tempfile
import time
from collections import Counter
from typing import Any, Iterable, Iterator, Mapping, Sequence

import torch

from src.torch_native.contracts import validate_feature_mask, validate_feature_sample
from src.torch_native.preprocessing.paired_vcycle import (
    build_feature_sample_from_csv_pt005,
    load_paired_vcycle_config,
)
from src.torch_native.source_plan import build_source_train_plan_from_measurements
from src.torch_native.target_eval import (
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
)


CACHE_SCHEMA_VERSION = 1
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
DEFAULT_MANIFEST = Path("reports/competition_transfer_7class/measurement_manifest.csv")
DEFAULT_PROTOCOL = Path("configs/competition_transfer_protocol.json")
DEFAULT_CONFIG = Path("configs/pt005_paired_vcycle_pipeline.json")
_CODE_FINGERPRINT_PATHS = (
    "src/torch_native/preprocessing/pt005_source_cache.py",
    "src/torch_native/preprocessing/paired_vcycle.py",
    "src/torch_native/preprocessing/pipeline.py",
    "src/torch_native/preprocessing/normalization.py",
    "src/torch_native/preprocessing/csv_reader.py",
    "src/torch_native/preprocessing/segmentation.py",
    "src/torch_native/preprocessing/filtering.py",
    "src/torch_native/preprocessing/interpolation.py",
    "src/torch_native/preprocessing/features.py",
    "src/torch_native/preprocessing/spec.py",
    "src/torch_native/contracts.py",
    "src/torch_native/source_plan.py",
    "src/torch_native/target_eval.py",
)

_WORKER_CONFIG: Any = None
_WORKER_CONFIG_PATH: str | None = None


class PT005SourceCacheError(RuntimeError):
    """Raised when a Source cache cannot be built or safely resumed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash tensor dtype, shape and exact contiguous CPU bytes without NumPy."""
    value = tensor.detach().cpu().contiguous()
    raw = bytes(value.view(torch.uint8).reshape(-1).tolist())
    header = f"{value.dtype}|{tuple(value.shape)}|".encode("ascii")
    return hashlib.sha256(header + raw).hexdigest()


def resolve_relative_under(root: str | Path, relative_path: str, field_name: str) -> Path:
    raw = str(relative_path).strip()
    if not raw:
        raise PT005SourceCacheError(f"{field_name} must be a non-empty relative path.")
    normalized = raw.replace("\\", "/")
    posix = PurePosixPath(normalized)
    windows = PureWindowsPath(raw)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise PT005SourceCacheError(f"{field_name} must be relative to the Source data root.")
    if any(part in {"", ".", ".."} for part in posix.parts):
        raise PT005SourceCacheError(f"{field_name} contains an unsafe path component.")
    resolved_root = Path(root).expanduser().resolve()
    candidate = (resolved_root / Path(*posix.parts)).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise PT005SourceCacheError(f"{field_name} resolves outside the Source data root.") from exc
    return candidate


def discover_data_root(desktop: str | Path | None = None) -> Path:
    """Find the unique Desktop directory that contains all four Pack folders."""
    base = Path(desktop).expanduser() if desktop is not None else Path.home() / "Desktop"
    if not base.is_dir():
        raise PT005SourceCacheError(f"Desktop directory not found: {base}")
    candidates = [
        item.resolve()
        for item in base.iterdir()
        if item.is_dir() and all((item / pack).is_dir() for pack in PACKS)
    ]
    if len(candidates) != 1:
        raise PT005SourceCacheError(
            f"Expected exactly one dataset root under {base}; found {len(candidates)}. "
            "Pass --data-root explicitly."
        )
    return candidates[0]


def task_key(pack: str, sample_id: str, sensor: str) -> str:
    return canonical_sha256({"pack": pack, "sample_id": sample_id, "sensor": sensor})


def build_source_file_tasks(
    *,
    repo_root: str | Path,
    data_root: str | Path,
    manifest_path: str | Path | None = None,
    protocol_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Construct exactly the M13 primary SourceTrainPlan cohort, pack-scoped."""
    root = Path(repo_root).expanduser().resolve()
    data = Path(data_root).expanduser().resolve()
    manifest = Path(manifest_path or (root / DEFAULT_MANIFEST)).expanduser().resolve()
    protocol_file = Path(protocol_path or (root / DEFAULT_PROTOCOL)).expanduser().resolve()
    if not data.is_dir():
        raise PT005SourceCacheError(f"Source data root not found: {data}")
    if not manifest.is_file() or not protocol_file.is_file():
        raise PT005SourceCacheError("Source measurement manifest or competition protocol is missing.")

    metadata_rows = read_measurement_metadata_without_labels(manifest)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    excluded_by_pack = protocol.get("exclude_dates_from_primary_cv", {})
    tasks: list[dict[str, str]] = []

    for pack in PACKS:
        primary_rows = [
            row for row in metadata_rows
            if row.get("pack") == pack
            and str(row.get("primary_cv_eligible", "")).strip().lower() == "true"
        ]
        if not primary_rows:
            raise PT005SourceCacheError(f"No primary-CV Source rows found for {pack}.")
        expected_ids = {row["sample_id"] for row in primary_rows}

        # This reader extracts run_type only for the already-selected Source IDs.
        source_label_rows = read_source_measurement_rows(
            manifest, expected_source_ids=expected_ids
        )
        labels_by_id = {row["sample_id"]: row for row in source_label_rows}
        if set(labels_by_id) != expected_ids:
            raise PT005SourceCacheError(f"Source label alignment failed for {pack}.")

        metadata_by_id = {row["sample_id"]: row for row in primary_rows}
        plan_rows = [
            {**row, **labels_by_id[row["sample_id"]]}
            for row in primary_rows
        ]
        excluded_dates = tuple(
            str(value) for value in excluded_by_pack.get(pack, ())
        )
        plan = build_source_train_plan_from_measurements(
            plan_rows, pack=pack, excluded_dates=excluded_dates
        )
        for sample_id, class_label in zip(
            plan.train_sample_ids, plan.train_class_labels, strict=True
        ):
            row = metadata_by_id.get(sample_id)
            if row is None:
                raise PT005SourceCacheError(
                    f"SourceTrainPlan sample {sample_id!r} is absent from {pack} metadata."
                )
            if not class_label.startswith(pack + "::"):
                raise PT005SourceCacheError(
                    f"Unscoped class label in {pack} Source plan: {class_label!r}."
                )
            for sensor, column in (("A", "file_A"), ("B", "file_B")):
                relative = str(row.get(column, "")).strip()
                # Validate path traversal now, before a long cache build starts.
                source_path = resolve_relative_under(data, relative, column)
                tasks.append({
                    "task_key": task_key(pack, sample_id, sensor),
                    "pack": pack,
                    "sample_id": sample_id,
                    "class_label": class_label,
                    "sensor": sensor,
                    "relative_path": relative.replace("\\", "/"),
                    "source_path": str(source_path),
                })

    tasks.sort(key=lambda item: (PACKS.index(item["pack"]), item["sample_id"], item["sensor"]))
    keys = [item["task_key"] for item in tasks]
    if len(keys) != len(set(keys)):
        raise PT005SourceCacheError("Duplicate Source file task keys were generated.")
    return tasks


def select_balanced_benchmark_tasks(
    tasks: Sequence[Mapping[str, str]], *, files_per_class_per_pack: int = 1
) -> list[dict[str, str]]:
    """Select deterministic Source examples for every Pack/local class/sensor."""
    if files_per_class_per_pack < 1:
        raise ValueError("files_per_class_per_pack must be >= 1.")
    selected_ids: set[tuple[str, str]] = set()
    for pack in PACKS:
        classes: dict[str, list[str]] = {}
        for task in tasks:
            if task["pack"] == pack:
                classes.setdefault(task["class_label"], [])
                if task["sample_id"] not in classes[task["class_label"]]:
                    classes[task["class_label"]].append(task["sample_id"])
        if len(classes) != 7:
            raise PT005SourceCacheError(
                f"Benchmark Source cohort for {pack} has {len(classes)} classes, expected 7."
            )
        for class_label in sorted(classes):
            for sample_id in sorted(classes[class_label])[:files_per_class_per_pack]:
                selected_ids.add((pack, sample_id))
    selected = [
        dict(task) for task in tasks
        if (task["pack"], task["sample_id"]) in selected_ids
    ]
    expected = len(selected_ids) * 2
    if len(selected) != expected:
        raise PT005SourceCacheError(
            f"Balanced benchmark selection produced {len(selected)} files, expected {expected}."
        )
    return selected


def _initialise_worker(config_path: str) -> None:
    global _WORKER_CONFIG, _WORKER_CONFIG_PATH
    torch.set_num_threads(1)
    _WORKER_CONFIG_PATH = config_path
    _WORKER_CONFIG = load_paired_vcycle_config(config_path)


def _build_one_source_file(task: Mapping[str, str]) -> dict[str, Any]:
    """Spawn-safe worker: return tensors; parent process alone writes cache files."""
    try:
        if _WORKER_CONFIG is None:
            raise PT005SourceCacheError("PT-005 worker was not initialized.")
        result = build_feature_sample_from_csv_pt005(
            task["source_path"], _WORKER_CONFIG, pack=task["pack"], encoding="utf-8-sig"
        )
        status = result.status.value if hasattr(result.status, "value") else str(result.status)
        output: dict[str, Any] = {
            "task_key": task["task_key"],
            "status": status,
            "feature_ready": bool(result.feature_ready),
            "classification_eligible": bool(result.classification_eligible),
            "no_feature_support": bool(result.no_feature_support),
            "phase_sequence": list(result.phase_sequence),
            "cycle_sequence": list(result.cycle_sequence),
            "diagnostic_detail": str(result.diagnostic_detail or "")[:1000],
            "features": None,
            "feature_mask": None,
        }
        if result.feature_ready:
            if result.features is None or result.feature_mask is None:
                raise PT005SourceCacheError("Feature-ready result has no feature tensor or mask.")
            features = result.features.detach().cpu().contiguous()
            feature_mask = result.feature_mask.detach().cpu().contiguous()
            validate_feature_sample(features, sample_id=task["sample_id"], sensor=task["sensor"])
            validate_feature_mask(
                feature_mask, features=features,
                sample_id=task["sample_id"], sensor=task["sensor"],
            )
            output["features"] = features
            output["feature_mask"] = feature_mask
        return output
    except Exception as exc:
        return {
            "task_key": task["task_key"],
            "status": "audit_exception",
            "feature_ready": False,
            "classification_eligible": False,
            "no_feature_support": False,
            "phase_sequence": [],
            "cycle_sequence": [],
            "diagnostic_detail": f"{type(exc).__name__}: {exc}"[:1000],
            "features": None,
            "feature_mask": None,
        }


def _execute_tasks(
    tasks: Sequence[Mapping[str, str]], *, config_path: str | Path, workers: int
) -> Iterator[dict[str, Any]]:
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8.")
    config = str(Path(config_path).expanduser().resolve())
    if workers == 1:
        _initialise_worker(config)
        for task in tasks:
            yield _build_one_source_file(task)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_initialise_worker,
        initargs=(config,),
    ) as executor:
        yield from executor.map(_build_one_source_file, tasks, chunksize=1)


def benchmark_worker_counts(
    tasks: Sequence[Mapping[str, str]],
    *,
    config_path: str | Path,
    worker_counts: Sequence[int] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Benchmark 1/2/4/8 CPU processes and prove exact feature/mask parity."""
    requested = tuple(dict.fromkeys(int(value) for value in worker_counts))
    if not requested or any(value < 1 or value > 8 for value in requested):
        raise ValueError("worker_counts must contain values between 1 and 8.")
    if 1 not in requested:
        requested = (1,) + requested
    baseline: dict[str, dict[str, Any]] | None = None
    results: list[dict[str, Any]] = []

    for workers in requested:
        started = time.perf_counter()
        built: dict[str, dict[str, Any]] = {}
        status_counts: Counter[str] = Counter()
        for output in _execute_tasks(tasks, config_path=config_path, workers=workers):
            task_id = str(output["task_key"])
            status_counts[str(output["status"])] += 1
            built[task_id] = output
        elapsed = time.perf_counter() - started
        if len(built) != len(tasks):
            raise PT005SourceCacheError("Benchmark returned a missing or duplicate task result.")

        if baseline is None:
            baseline = built
            parity = True
        else:
            parity = set(baseline) == set(built)
            if parity:
                for key, expected in baseline.items():
                    observed = built[key]
                    metadata_fields = (
                        "status",
                        "feature_ready",
                        "classification_eligible",
                        "no_feature_support",
                        "phase_sequence",
                        "cycle_sequence",
                        "diagnostic_detail",
                    )
                    if any(expected[field] != observed[field] for field in metadata_fields):
                        parity = False
                        break
                    if expected["feature_ready"] and (
                        not torch.equal(expected["features"], observed["features"])
                        or not torch.equal(expected["feature_mask"], observed["feature_mask"])
                    ):
                        parity = False
                        break
            if not parity:
                raise PT005SourceCacheError(
                    f"Worker={workers} output differs from serial reference; parallel mode is not safe."
                )

        results.append({
            "workers": workers,
            "files": len(tasks),
            "elapsed_s": round(elapsed, 3),
            "files_per_second": round(len(tasks) / elapsed, 4) if elapsed else None,
            "status_counts": dict(sorted(status_counts.items())),
            "exact_parity_with_serial": parity,
        })

    serial_time = next(row["elapsed_s"] for row in results if row["workers"] == 1)
    for row in results:
        row["speedup_vs_serial"] = (
            round(serial_time / row["elapsed_s"], 3)
            if row["elapsed_s"] and serial_time else None
        )

    return {
        "schema_version": 1,
        "created_utc": utc_now(),
        "scope": "SourceTrainPlan only; balanced by Pack and pack-scoped class; both sensors; no Target",
        "config_path": str(Path(config_path).resolve()),
        "files_per_class_per_pack": (
            len(tasks) // (len(PACKS) * 7 * 2) if len(tasks) else 0
        ),
        "files_benchmarked": len(tasks),
        "worker_results": results,
        "decision_rule": (
            "Choose the fastest worker count only when exact statuses, feature tensors "
            "and masks match the serial reference."
        ),
    }


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _append_jsonl(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with target.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl_with_tail_repair(path: str | Path) -> list[dict[str, Any]]:
    """Read the append-only manifest; discard only a malformed partial final line."""
    target = Path(path)
    if not target.exists():
        return []
    raw = target.read_bytes()
    if not raw:
        return []
    chunks = raw.splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    valid_bytes = 0
    repaired = False
    for index, chunk in enumerate(chunks):
        is_last = index == len(chunks) - 1
        try:
            value = json.loads(chunk.decode("utf-8").strip())
            if not isinstance(value, dict):
                raise ValueError("JSONL record must be an object.")
            records.append(value)
            valid_bytes += len(chunk)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            if not is_last:
                raise PT005SourceCacheError(
                    f"Corrupt non-final cache manifest line {index + 1}: {target}"
                )
            repaired = True
            break
    if repaired:
        with target.open("r+b") as stream:
            stream.truncate(valid_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    elif raw and not raw.endswith((b"\n", b"\r")):
        with target.open("ab") as stream:
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    return records


def _save_tensor_entry(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(dict(payload), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def _load_and_validate_entry(
    path: Path, *, task: Mapping[str, str], raw_sha: str, run_fingerprint: str,
    expected_tensor_sha: str,
) -> bool:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("run_fingerprint") != run_fingerprint
            or payload.get("task_key") != task["task_key"]
            or payload.get("raw_sha256") != raw_sha
            or payload.get("pack") != task["pack"]
            or payload.get("sample_id") != task["sample_id"]
            or payload.get("sensor") != task["sensor"]
            or payload.get("class_label") != task["class_label"]
        ):
            return False
        features = payload["features"]
        feature_mask = payload["feature_mask"]
        validate_feature_sample(features, sample_id=task["sample_id"], sensor=task["sensor"])
        validate_feature_mask(
            feature_mask, features=features,
            sample_id=task["sample_id"], sensor=task["sensor"],
        )
        return tensor_sha256(features) + ":" + tensor_sha256(feature_mask) == expected_tensor_sha
    except Exception:
        return False


def _record_is_reusable(
    record: Mapping[str, Any] | None,
    *,
    task: Mapping[str, str],
    raw_sha: str,
    run_fingerprint: str,
    output_dir: Path,
) -> bool:
    if not record:
        return False
    if (
        record.get("task_key") != task["task_key"]
        or record.get("run_fingerprint") != run_fingerprint
        or record.get("raw_sha256") != raw_sha
        or record.get("status") == "audit_exception"
    ):
        return False
    if record.get("status") != "feature_ready":
        return True
    relative = record.get("entry_path")
    expected_file_sha = record.get("entry_file_sha256")
    expected_tensor_sha = record.get("tensor_sha256")
    if not relative or not expected_file_sha or not expected_tensor_sha:
        return False
    try:
        entry_path = output_dir / Path(str(relative))
        entry_path.resolve().relative_to(output_dir.resolve())
        if not entry_path.is_file() or sha256_file(entry_path) != expected_file_sha:
            return False
        return _load_and_validate_entry(
            entry_path,
            task=task,
            raw_sha=raw_sha,
            run_fingerprint=run_fingerprint,
            expected_tensor_sha=str(expected_tensor_sha),
        )
    except Exception:
        return False


def _run_fingerprint(
    *,
    repo_root: Path,
    manifest_path: Path,
    protocol_path: Path,
    config_path: Path,
    config_fingerprint: str,
    tasks: Sequence[Mapping[str, str]],
) -> tuple[str, dict[str, Any]]:
    code_hashes: dict[str, str] = {}
    for relative in _CODE_FINGERPRINT_PATHS:
        code_path = repo_root / relative
        if not code_path.is_file():
            raise PT005SourceCacheError(f"Required code file missing for fingerprint: {relative}")
        code_hashes[relative] = sha256_file(code_path)
    source_ids: dict[tuple[str, str], str] = {}
    for task in tasks:
        source_ids[(task["pack"], task["sample_id"])] = task["class_label"]
    cohort_digest = canonical_sha256([
        {"pack": pack, "sample_id": sample_id, "class_label": label}
        for (pack, sample_id), label in sorted(source_ids.items())
    ])
    components = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "pt005_config_fingerprint": config_fingerprint,
        "pt005_config_sha256": sha256_file(config_path),
        "measurement_manifest_sha256": sha256_file(manifest_path),
        "competition_protocol_sha256": sha256_file(protocol_path),
        "source_cohort_sha256": cohort_digest,
        "source_file_task_count": len(tasks),
        "code_sha256": code_hashes,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }
    return canonical_sha256(components), components


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        # Windows may report ERROR_INVALID_PARAMETER / ERROR_NOT_FOUND for a dead PID.
        if getattr(exc, "errno", None) == errno.ESRCH:
            return False
        if getattr(exc, "winerror", None) in {87, 1168}:
            return False
        return True


def _acquire_build_lock(lock_path: Path) -> None:
    lock_payload = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_utc": utc_now(),
    }
    try:
        descriptor = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            existing_pid = int(existing["pid"])
            existing_host = str(existing["hostname"])
        except Exception as exc:
            raise PT005SourceCacheError(
                f"Cannot validate existing cache lock ({lock_path}); inspect it manually."
            ) from exc
        if existing_host != socket.gethostname():
            raise PT005SourceCacheError(
                f"Cache lock belongs to host {existing_host!r}; refusing to remove it."
            )
        if _pid_is_alive(existing_pid):
            raise PT005SourceCacheError(
                f"Cache build is already active with PID {existing_pid} ({lock_path})."
            )
        # The recorded local process no longer exists: recover from an interrupted run.
        lock_path.unlink(missing_ok=True)
        try:
            descriptor = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise PT005SourceCacheError(
                f"Another process acquired the cache lock while resuming ({lock_path})."
            ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(lock_payload, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())


def build_resumable_source_cache(
    *,
    repo_root: str | Path,
    data_root: str | Path,
    tasks: Sequence[Mapping[str, str]],
    config_path: str | Path,
    manifest_path: str | Path,
    protocol_path: str | Path,
    output_root: str | Path,
    workers: int = 1,
    progress_every: int = 25,
) -> dict[str, Any]:
    """Build/continue a fingerprinted Source cache; each sensor file is atomic."""
    if not tasks:
        raise PT005SourceCacheError("No Source tasks were supplied.")
    if progress_every < 1:
        raise ValueError("progress_every must be >= 1.")
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8.")

    repo = Path(repo_root).expanduser().resolve()
    data = Path(data_root).expanduser().resolve()
    if not data.is_dir():
        raise PT005SourceCacheError(f"Source data root not found: {data}")
    seen_task_keys: set[str] = set()
    for task in tasks:
        pack = str(task.get("pack", ""))
        sample_id = str(task.get("sample_id", ""))
        sensor = str(task.get("sensor", ""))
        label = str(task.get("class_label", ""))
        if pack not in PACKS or sensor not in SENSORS or not sample_id or not label.startswith(pack + "::"):
            raise PT005SourceCacheError(f"Invalid or unscoped Source cache task: {dict(task)!r}")
        expected_key = task_key(pack, sample_id, sensor)
        if task.get("task_key") != expected_key or expected_key in seen_task_keys:
            raise PT005SourceCacheError(f"Invalid or duplicate Source cache task key: {expected_key}")
        seen_task_keys.add(expected_key)
        try:
            Path(task["source_path"]).expanduser().resolve().relative_to(data)
        except (KeyError, ValueError) as exc:
            raise PT005SourceCacheError("A Source task points outside the selected data root.") from exc
    config_file = Path(config_path).expanduser().resolve()
    manifest_file = Path(manifest_path).expanduser().resolve()
    protocol_file = Path(protocol_path).expanduser().resolve()
    if not config_file.is_file() or not manifest_file.is_file() or not protocol_file.is_file():
        raise PT005SourceCacheError("Config, measurement manifest or competition protocol is missing.")
    pt005_config = load_paired_vcycle_config(config_file)
    fingerprint, fingerprint_components = _run_fingerprint(
        repo_root=repo,
        manifest_path=manifest_file,
        protocol_path=protocol_file,
        config_path=config_file,
        config_fingerprint=pt005_config.fingerprint,
        tasks=tasks,
    )

    output_base = Path(output_root).expanduser().resolve()
    output_dir = output_base / fingerprint[:16]
    entries_dir = output_dir / "entries"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest_path = output_dir / "run_manifest.json"
    records_path = output_dir / "records.jsonl"
    progress_path = output_dir / "progress.json"
    summary_path = output_dir / "final_summary.json"

    run_manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "run_fingerprint": fingerprint,
        "fingerprint_components": fingerprint_components,
        "created_utc": utc_now(),
        "scope": "M13 SourceTrainPlan only; pack-scoped class labels; A/B sensor files; no Target",
        "source_file_tasks": len(tasks),
        "source_ids_by_pack": {
            pack: len({task["sample_id"] for task in tasks if task["pack"] == pack})
            for pack in PACKS
        },
        "class_label_policy": "Pack::local_class; no cross-Pack chemical equivalence is assumed",
        "preprocessing": "PT-005 paired V-cycle v2; independent per-phase native cadence; no resampling",
        "entry_contract": {"features": [36, 100], "feature_mask": [2, 17, 100]},
    }
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != fingerprint:
            raise PT005SourceCacheError("Existing cache run manifest fingerprint does not match.")
    elif any(output_dir.iterdir()):
        raise PT005SourceCacheError(
            f"Output directory contains files but has no matching run manifest: {output_dir}"
        )
    else:
        _atomic_write_json(run_manifest_path, run_manifest)

    lock_path = output_dir / ".build.lock"
    _acquire_build_lock(lock_path)

    started = time.perf_counter()
    try:
        reused_records = read_jsonl_with_tail_repair(records_path)
    except Exception:
        lock_path.unlink(missing_ok=True)
        raise
    latest: dict[str, dict[str, Any]] = {
        str(record.get("task_key")): record for record in reused_records
        if record.get("task_key")
    }
    skipped = 0
    preflight_errors = 0
    pending: list[dict[str, str]] = []
    task_by_key = {str(task["task_key"]): task for task in tasks}
    status_counts: Counter[str] = Counter()

    try:
        for index, task in enumerate(tasks, start=1):
            source_path = Path(task["source_path"])
            if not source_path.is_file():
                record = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "run_fingerprint": fingerprint,
                    "task_key": task["task_key"],
                    "pack": task["pack"],
                    "sample_id": task["sample_id"],
                    "sensor": task["sensor"],
                    "class_label": task["class_label"],
                    "raw_sha256": None,
                    "status": "input_error",
                    "feature_ready": False,
                    "diagnostic_detail": "Source raw CSV does not exist.",
                    "completed_utc": utc_now(),
                }
                _append_jsonl(records_path, record)
                latest[task["task_key"]] = record
                status_counts["input_error"] += 1
                preflight_errors += 1
                if index % progress_every == 0:
                    _atomic_write_json(progress_path, {
                        "run_fingerprint": fingerprint,
                        "planned_files": len(tasks),
                        "files_scanned": index,
                        "reused_files": skipped,
                        "preflight_error_files": preflight_errors,
                        "pending_to_build": len(pending),
                        "phase": "preflight_and_hashing",
                        "elapsed_s": round(time.perf_counter() - started, 3),
                        "updated_utc": utc_now(),
                    })
                continue

            raw_sha = sha256_file(source_path)
            previous = latest.get(task["task_key"])
            if _record_is_reusable(
                previous, task=task, raw_sha=raw_sha,
                run_fingerprint=fingerprint, output_dir=output_dir,
            ):
                skipped += 1
                status_counts[str(previous["status"])] += 1
                continue

            pending_task = {**dict(task), "raw_sha256": raw_sha}
            pending.append(pending_task)
            task_by_key[task["task_key"]] = pending_task

            if progress_every and index % progress_every == 0:
                _atomic_write_json(progress_path, {
                    "run_fingerprint": fingerprint,
                    "planned_files": len(tasks),
                    "files_scanned": index,
                    "reused_files": skipped,
                    "preflight_error_files": preflight_errors,
                    "pending_to_build": len(pending),
                    "phase": "preflight_and_hashing",
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "updated_utc": utc_now(),
                })

        _atomic_write_json(progress_path, {
            "run_fingerprint": fingerprint,
            "planned_files": len(tasks),
            "files_scanned": len(tasks),
            "reused_files": skipped,
            "preflight_error_files": preflight_errors,
            "pending_to_build": len(pending),
            "phase": "feature_build",
            "elapsed_s": round(time.perf_counter() - started, 3),
            "updated_utc": utc_now(),
        })

        entries_dir.mkdir(parents=True, exist_ok=True)
        completed_new = 0
        for output in _execute_tasks(pending, config_path=config_file, workers=workers):
            task_id = str(output["task_key"])
            task = task_by_key[task_id]
            record: dict[str, Any] = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "run_fingerprint": fingerprint,
                "task_key": task_id,
                "pack": task["pack"],
                "sample_id": task["sample_id"],
                "sensor": task["sensor"],
                "class_label": task["class_label"],
                "relative_path": task["relative_path"],
                "raw_sha256": task["raw_sha256"],
                "status": output["status"],
                "feature_ready": bool(output["feature_ready"]),
                "classification_eligible": bool(output["classification_eligible"]),
                "no_feature_support": bool(output["no_feature_support"]),
                "phase_sequence": output["phase_sequence"],
                "cycle_sequence": output["cycle_sequence"],
                "diagnostic_detail": output["diagnostic_detail"],
                "completed_utc": utc_now(),
            }

            if output["status"] == "feature_ready":
                features = output["features"]
                feature_mask = output["feature_mask"]
                if features is None or feature_mask is None:
                    record["status"] = "audit_exception"
                    record["feature_ready"] = False
                    record["diagnostic_detail"] = "Worker returned feature_ready without tensors."
                else:
                    validate_feature_sample(features, sample_id=task["sample_id"], sensor=task["sensor"])
                    validate_feature_mask(
                        feature_mask, features=features,
                        sample_id=task["sample_id"], sensor=task["sensor"],
                    )
                    tensor_digest = tensor_sha256(features) + ":" + tensor_sha256(feature_mask)
                    entry_path = entries_dir / f"{task_id}.pt"
                    entry_payload = {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "run_fingerprint": fingerprint,
                        "task_key": task_id,
                        "raw_sha256": task["raw_sha256"],
                        "pack": task["pack"],
                        "sample_id": task["sample_id"],
                        "sensor": task["sensor"],
                        "class_label": task["class_label"],
                        "features": features,
                        "feature_mask": feature_mask,
                        "phase_sequence": output["phase_sequence"],
                        "cycle_sequence": output["cycle_sequence"],
                    }
                    entry_sha = _save_tensor_entry(entry_path, entry_payload)
                    record.update({
                        "entry_path": str(entry_path.relative_to(output_dir)).replace("\\", "/"),
                        "entry_file_sha256": entry_sha,
                        "tensor_sha256": tensor_digest,
                        "feature_shape": list(features.shape),
                        "feature_mask_shape": list(feature_mask.shape),
                        "classification_eligible": bool(output["classification_eligible"]),
                    })

            _append_jsonl(records_path, record)
            latest[task_id] = record
            completed_new += 1
            status_counts[str(record["status"])] += 1

            completed_total = preflight_errors + skipped + completed_new
            if completed_total % progress_every == 0 or completed_total == len(tasks):
                _atomic_write_json(progress_path, {
                    "run_fingerprint": fingerprint,
                    "planned_files": len(tasks),
                    "completed_files": completed_total,
                    "reused_files": skipped,
                    "preflight_error_files": preflight_errors,
                    "newly_built_files": completed_new,
                    "remaining_files": len(tasks) - completed_total,
                    "status_counts": dict(sorted(status_counts.items())),
                    "workers": workers,
                    "phase": "feature_build",
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "updated_utc": utc_now(),
                })
                print(
                    f"PT-005 Source cache: {completed_total}/{len(tasks)} "
                    f"(reused={skipped}, built={completed_new}, workers={workers})",
                    flush=True,
                )

        final_status_counts = Counter(
            str(latest[task["task_key"]]["status"])
            for task in tasks if task["task_key"] in latest
        )
        ready_records = [
            latest[task["task_key"]] for task in tasks
            if task["task_key"] in latest and latest[task["task_key"]].get("status") == "feature_ready"
        ]
        summary = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "run_fingerprint": fingerprint,
            "output_dir": str(output_dir),
            "planned_files": len(tasks),
            "completed_records": sum(task["task_key"] in latest for task in tasks),
            "feature_ready_files": len(ready_records),
            "classification_eligible_files": sum(
                bool(record.get("classification_eligible")) for record in ready_records
            ),
            "no_feature_support_files": sum(
                bool(record.get("no_feature_support")) for record in ready_records
            ),
            "status_counts": dict(sorted(final_status_counts.items())),
            "resumed_reused_files": skipped,
            "preflight_error_files": preflight_errors,
            "newly_built_files": completed_new,
            "workers": workers,
            "elapsed_s_this_invocation": round(time.perf_counter() - started, 3),
            "created_utc": utc_now(),
            "target_access": "none",
            "training_performed": False,
        }
        _atomic_write_json(summary_path, summary)
        _atomic_write_json(progress_path, {
            **summary,
            "phase": "complete",
            "updated_utc": utc_now(),
        })
        return summary
    finally:
        lock_path.unlink(missing_ok=True)


__all__ = [
    "PT005SourceCacheError",
    "build_source_file_tasks",
    "select_balanced_benchmark_tasks",
    "benchmark_worker_counts",
    "build_resumable_source_cache",
    "canonical_sha256",
    "discover_data_root",
    "read_jsonl_with_tail_repair",
    "resolve_relative_under",
    "task_key",
    "tensor_sha256",
]
