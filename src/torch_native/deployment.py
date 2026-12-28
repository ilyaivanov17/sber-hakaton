"""Hash-verified offline release loading and inference for baseline checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from src.torch_native.checkpoint import load_training_checkpoint
from src.torch_native.checkpoint_inference import (
    CheckpointPrediction,
    ProbabilityPrediction,
    predict_probabilities_with_fewshot_head,
    predict_probabilities_with_loaded_checkpoint,
    predict_with_loaded_checkpoint,
)

RELEASE_MANIFEST_SCHEMA = 1
RELEASE_MANIFEST_TYPE = "mox_offline_inference_release"
_MANIFEST_KEYS = {"schema_version", "manifest_type", "task_identity", "runtime", "artifacts"}
_ARTIFACT_KEYS = {"path", "sha256", "size_bytes"}


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for a regular file."""
    source = Path(path)
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Artifact must be an existing regular non-symlink file: {source}")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_release_manifest(
    manifest_path: str | Path,
    *,
    task_identity: Mapping[str, Any],
    artifacts: Mapping[str, str | Path],
    overwrite: bool = False,
) -> Path:
    """Write an atomic JSON manifest for named release artifacts.

    Artifact paths are stored relative to the manifest directory when possible.
    The manifest does not copy, package or publish artifact contents.
    """
    destination = Path(manifest_path)
    if not isinstance(task_identity, Mapping) or not task_identity:
        raise ValueError("task_identity must be a non-empty mapping.")
    required_identity = {"pack", "class_order", "sensor", "preprocessing_version"}
    if set(task_identity) != required_identity:
        raise ValueError(f"task_identity keys must be exactly {sorted(required_identity)}.")
    if not isinstance(artifacts, Mapping) or not artifacts:
        raise ValueError("artifacts must be a non-empty mapping.")
    resolved_manifest_dir = destination.parent.resolve()
    entries: dict[str, dict[str, Any]] = {}
    for name, raw_path in artifacts.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Artifact names must be non-empty strings.")
        source = Path(raw_path)
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Artifact {name!r} must be an existing regular non-symlink file.")
        resolved = source.resolve()
        try:
            stored_path = os.path.relpath(resolved, resolved_manifest_dir)
            if stored_path == os.pardir or stored_path.startswith(os.pardir + os.sep):
                stored_path = str(resolved)
        except ValueError:
            stored_path = str(resolved)
        entries[name] = {
            "path": stored_path,
            "sha256": sha256_file(resolved),
            "size_bytes": resolved.stat().st_size,
        }
    payload = {
        "schema_version": RELEASE_MANIFEST_SCHEMA,
        "manifest_type": RELEASE_MANIFEST_TYPE,
        "task_identity": dict(task_identity),
        "runtime": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "platform": platform.platform(),
        },
        "artifacts": entries,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite release manifest: {destination}")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite release manifest: {destination}")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def verify_release_manifest(
    manifest_path: str | Path,
    *,
    expected_task_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify exact manifest schema, task identity, artifact size and SHA-256."""
    source = Path(manifest_path)
    if not source.is_file():
        raise FileNotFoundError(f"Release manifest not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Release manifest is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != _MANIFEST_KEYS:
        raise ValueError(f"Release manifest keys must be exactly {sorted(_MANIFEST_KEYS)}.")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != RELEASE_MANIFEST_SCHEMA:
        raise ValueError("Unsupported release manifest schema_version.")
    if payload["manifest_type"] != RELEASE_MANIFEST_TYPE:
        raise ValueError("Unsupported release manifest type.")
    if payload["task_identity"] != dict(expected_task_identity):
        raise ValueError("Release manifest task identity mismatch.")
    artifacts = payload["artifacts"]
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Release manifest artifacts must be a non-empty object.")
    root = source.parent.resolve()
    verified: dict[str, dict[str, Any]] = {}
    for name, entry in artifacts.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Release artifact names must be non-empty strings.")
        if not isinstance(entry, dict) or set(entry) != _ARTIFACT_KEYS:
            raise ValueError(f"Release artifact {name!r} has invalid fields.")
        relative = entry["path"]
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"Release artifact {name!r} has an invalid path.")
        unresolved_path = Path(relative) if Path(relative).is_absolute() else root / relative
        if unresolved_path.is_symlink() or not unresolved_path.is_file():
            raise ValueError(f"Release artifact {name!r} is missing or not a regular file.")
        artifact_path = unresolved_path.resolve()
        try:
            artifact_path.relative_to(root)
        except ValueError:
            # Absolute paths outside the release directory are allowed only when
            # explicitly recorded; they remain protected by the content hash.
            if not Path(relative).is_absolute():
                raise ValueError(f"Release artifact {name!r} escapes the release directory.")
        expected_size = entry["size_bytes"]
        expected_hash = entry["sha256"]
        if type(expected_size) is not int or expected_size < 0:
            raise ValueError(f"Release artifact {name!r} has invalid size_bytes.")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise ValueError(f"Release artifact {name!r} has invalid SHA-256.")
        actual_size = artifact_path.stat().st_size
        actual_hash = sha256_file(artifact_path)
        if actual_size != expected_size or actual_hash != expected_hash:
            raise ValueError(f"Release artifact {name!r} failed size/SHA-256 verification.")
        verified[name] = {
            "path": artifact_path,
            "sha256": actual_hash,
            "size_bytes": actual_size,
        }
    runtime = payload["runtime"]
    if (
        not isinstance(runtime, dict)
        or set(runtime) != {"python", "pytorch", "platform"}
        or any(not isinstance(runtime[key], str) or not runtime[key] for key in runtime)
    ):
        raise ValueError("Release manifest runtime fingerprint is invalid.")
    return {
        "task_identity": dict(payload["task_identity"]),
        "runtime": dict(runtime),
        "artifacts": verified,
    }


@dataclass
class OfflinePredictor:
    """Loaded, identity-checked baseline predictor backed by a verified release."""

    training_result: Any
    release: Mapping[str, Any]

    def predict(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        *,
        sample_ids: Sequence[str] | None = None,
    ) -> CheckpointPrediction:
        return predict_with_loaded_checkpoint(
            self.training_result,
            features,
            feature_mask,
            sample_ids=sample_ids,
        )


    def predict_probabilities(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        *,
        sample_ids: Sequence[str],
        inference_sensor: str,
    ) -> ProbabilityPrediction:
        """Return source-checkpoint probabilities with an explicit sample roster."""
        return predict_probabilities_with_loaded_checkpoint(
            self.training_result,
            features,
            feature_mask,
            sample_ids=sample_ids,
            inference_sensor=inference_sensor,
        )

    def predict_with_fewshot_head(
        self,
        head: torch.nn.Linear,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        *,
        sample_ids: Sequence[str],
        inference_sensor: str,
    ) -> ProbabilityPrediction:
        """Apply an already fitted sparse few-shot head; does not fit at inference."""
        return predict_probabilities_with_fewshot_head(
            self.training_result,
            head,
            features,
            feature_mask,
            sample_ids=sample_ids,
            inference_sensor=inference_sensor,
        )


def load_offline_predictor(
    manifest_path: str | Path,
    *,
    checkpoint_name: str,
    expected_pack: str,
    expected_class_order: Sequence[str],
    expected_sensor: str,
    expected_preprocessing_version: str,
    device: torch.device | str = "cpu",
) -> OfflinePredictor:
    """Verify release hashes/task identity, then safely load its checkpoint."""
    identity = {
        "pack": expected_pack,
        "class_order": list(expected_class_order),
        "sensor": expected_sensor,
        "preprocessing_version": expected_preprocessing_version,
    }
    release = verify_release_manifest(
        manifest_path,
        expected_task_identity=identity,
    )
    if checkpoint_name not in release["artifacts"]:
        raise ValueError(f"Checkpoint artifact {checkpoint_name!r} is not in the release manifest.")
    checkpoint_path = release["artifacts"][checkpoint_name]["path"]
    result = load_training_checkpoint(
        checkpoint_path,
        expected_pack=expected_pack,
        expected_class_order=expected_class_order,
        expected_sensor=expected_sensor,
        expected_preprocessing_version=expected_preprocessing_version,
        device=device,
    )
    return OfflinePredictor(training_result=result, release=release)


def benchmark_offline_predictor(
    predictor: OfflinePredictor,
    features: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
    *,
    sample_ids: Sequence[str] | None = None,
    warmup_runs: int = 2,
    measured_runs: int = 10,
) -> dict[str, float | int | None]:
    """Measure batch latency; reports CUDA peak allocated memory when available."""
    if not isinstance(predictor, OfflinePredictor):
        raise TypeError("predictor must be an OfflinePredictor.")
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError("warmup_runs must be a non-negative integer.")
    if isinstance(measured_runs, bool) or not isinstance(measured_runs, int) or measured_runs <= 0:
        raise ValueError("measured_runs must be a positive integer.")
    model = predictor.training_result.model
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup_runs):
        predictor.predict(features, feature_mask, sample_ids=sample_ids)
    timings: list[float] = []
    for _ in range(measured_runs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        predictor.predict(features, feature_mask, sample_ids=sample_ids)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(timings)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None
    )
    return {
        "batch_size": int(features.shape[0]),
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "latency_median_ms": float(statistics.median(timings)),
        "latency_p95_ms": float(ordered[p95_index]),
        "latency_min_ms": float(min(timings)),
        "latency_max_ms": float(max(timings)),
        "cuda_peak_allocated_bytes": peak_memory,
    }


__all__ = [
    "OfflinePredictor",
    "benchmark_offline_predictor",
    "build_release_manifest",
    "load_offline_predictor",
    "sha256_file",
    "verify_release_manifest",
]
