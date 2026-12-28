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
from dataclasses import asdict, dataclass

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from src.torch_native.checkpoint import load_training_checkpoint, read_training_checkpoint_metadata
from src.torch_native.m6_fewshot import M6Config
from src.torch_native.model import (
    CNN_MODEL_ARCHITECTURE,
    MASK_AWARE_MODEL_ARCHITECTURE,
    MODEL_ARCHITECTURE,
)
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
    checkpoint_name: str = "checkpoint"

    def load_fewshot_head(
        self,
        artifact_name: str,
        *,
        inference_sensor: str,
    ) -> "FewShotHeadArtifact":
        """Load a manifest-listed few-shot head bound to this exact checkpoint."""
        if artifact_name not in self.release["artifacts"]:
            raise ValueError(f"Few-shot head artifact {artifact_name!r} is not in the release manifest.")
        if self.checkpoint_name not in self.release["artifacts"]:
            raise ValueError("Base checkpoint artifact is missing from the loaded release.")
        checkpoint_artifact = self.release["artifacts"][self.checkpoint_name]
        head_artifact = self.release["artifacts"][artifact_name]
        if sha256_file(checkpoint_artifact["path"]) != checkpoint_artifact["sha256"]:
            raise ValueError("Base checkpoint changed after release verification.")
        if sha256_file(head_artifact["path"]) != head_artifact["sha256"]:
            raise ValueError("Few-shot head artifact changed after release verification.")
        return load_fewshot_head_artifact(
            head_artifact["path"],
            base_checkpoint_path=checkpoint_artifact["path"],
            expected_pack=self.training_result.pack,
            expected_class_order=self.training_result.class_order,
            expected_source_sensor=self.training_result.sensor,
            expected_inference_sensor=inference_sensor,
            expected_preprocessing_version=self.training_result.preprocessing_version,
        )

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
        head: torch.nn.Linear | FewShotHeadArtifact,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        *,
        sample_ids: Sequence[str],
        inference_sensor: str,
    ) -> ProbabilityPrediction:
        """Apply an in-memory head or a release-loaded, checkpoint-bound artifact."""
        if isinstance(head, FewShotHeadArtifact):
            expected_identity = {
                "pack": self.training_result.pack,
                "class_order": list(self.training_result.class_order),
                "source_sensor": self.training_result.sensor,
                "preprocessing_version": self.training_result.preprocessing_version,
            }
            if head.metadata["task_identity"] != expected_identity:
                raise ValueError("Few-shot head task identity differs from the loaded predictor.")
            if head.metadata["inference_sensor"] != inference_sensor:
                raise ValueError("Few-shot head inference sensor differs from the requested sensor.")
            checkpoint_artifact = self.release["artifacts"][self.checkpoint_name]
            if head.metadata["base_checkpoint_sha256"] != checkpoint_artifact["sha256"]:
                raise ValueError("Few-shot head is not bound to the loaded base checkpoint.")
            head_module = head.head
        else:
            head_module = head
        return predict_probabilities_with_fewshot_head(
            self.training_result,
            head_module,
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
    return OfflinePredictor(training_result=result, release=release, checkpoint_name=checkpoint_name)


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


FEWSHOT_HEAD_SCHEMA = 1
FEWSHOT_HEAD_TYPE = "mox_sparse_fewshot_linear_head"
_FEWSHOT_PAYLOAD_KEYS = {"schema_version", "artifact_type", "metadata", "head_state"}
_FEWSHOT_METADATA_KEYS = {
    "base_checkpoint_sha256",
    "task_identity",
    "inference_sensor",
    "model_architecture",
    "head_in_features",
    "head_out_features",
    "calibration_roster_sha256",
    "calibration_sample_count",
    "calibration_class_counts",
    "m6_config",
    "fit_provenance",
}
_HEAD_FEATURE_WIDTHS = {
    MODEL_ARCHITECTURE: 64,
    MASK_AWARE_MODEL_ARCHITECTURE: 64,
    CNN_MODEL_ARCHITECTURE: 32,
}


@dataclass(frozen=True)
class FewShotHeadArtifact:
    """Loaded sparse few-shot head plus non-identifying calibration provenance."""

    head: torch.nn.Linear
    metadata: Mapping[str, Any]


def _canonical_roster_sha256(sample_ids: Sequence[str]) -> str:
    canonical = sorted(sample_ids)
    encoded = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_target_partition(
    all_target_ids: Sequence[str],
    calibration_sample_ids: Sequence[str],
    evaluation_sample_ids: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    all_ids = tuple(all_target_ids)
    cal_ids = tuple(calibration_sample_ids)
    eval_ids = tuple(evaluation_sample_ids)
    for name, values in (
        ("all_target_ids", all_ids),
        ("calibration_sample_ids", cal_ids),
        ("evaluation_sample_ids", eval_ids),
    ):
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"{name} must contain non-empty strings.")
        if len(set(values)) != len(values):
            raise ValueError(f"{name} must contain unique IDs.")
    if not all_ids or not cal_ids or not eval_ids:
        raise ValueError("Target, calibration and evaluation rosters must be non-empty.")
    if set(cal_ids) & set(eval_ids):
        raise ValueError("Calibration/evaluation ID overlap.")
    if not set(cal_ids).issubset(set(all_ids)):
        raise ValueError("Calibration IDs are not a subset of all_target_ids.")
    if set(eval_ids) != set(all_ids) - set(cal_ids):
        raise ValueError("Evaluation IDs must be the exact complement of calibration IDs.")
    return cal_ids, eval_ids



def build_fewshot_fit_provenance(
    head: torch.nn.Linear,
    *,
    base_checkpoint_path: str | Path,
    calibration_sample_ids: Sequence[str],
    calibration_labels: torch.Tensor,
    config: M6Config,
    seed: int,
    trainer_code_sha256: str,
) -> dict[str, Any]:
    """Fingerprint a completed sparse-head fit and its declared inputs.

    This is a caller-attested fit record, not a cryptographic proof that a
    particular training process produced the weights.
    """
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("head must be a torch.nn.Linear instance.")
    if not isinstance(config, M6Config):
        raise TypeError("config must be an M6Config instance.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if (
        not isinstance(trainer_code_sha256, str)
        or len(trainer_code_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in trainer_code_sha256)
    ):
        raise ValueError("trainer_code_sha256 must be a lowercase SHA-256 digest.")
    ids = tuple(calibration_sample_ids)
    if not ids or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("calibration_sample_ids must be non-empty strings.")
    if len(set(ids)) != len(ids):
        raise ValueError("calibration_sample_ids must be unique.")
    if (
        not isinstance(calibration_labels, torch.Tensor)
        or calibration_labels.ndim != 1
        or calibration_labels.numel() != len(ids)
    ):
        raise ValueError("calibration_labels must match calibration_sample_ids.")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if calibration_labels.dtype not in integer_dtypes:
        raise TypeError("calibration_labels must use an integer dtype.")
    if bool(((calibration_labels < 0) | (calibration_labels >= 7)).any().item()):
        raise ValueError("calibration_labels contain an invalid class index.")
    if not bool(torch.isfinite(head.weight).all().item()) or (
        head.bias is not None and not bool(torch.isfinite(head.bias).all().item())
    ):
        raise ValueError("head contains non-finite parameters.")
    head_bytes = bytes(head.weight.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())
    if head.bias is not None:
        head_bytes += bytes(head.bias.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())
    label_payload = json.dumps(
        [int(value) for value in calibration_labels.detach().cpu().tolist()],
        separators=(",", ":"),
    ).encode("utf-8")
    config_payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": 1,
        "status": "caller_attested_fit_record",
        "fit_method": "sparse_fewshot_linear_head",
        "seed": seed,
        "base_checkpoint_sha256": sha256_file(base_checkpoint_path),
        "calibration_roster_sha256": _canonical_roster_sha256(ids),
        "calibration_label_vector_sha256": hashlib.sha256(label_payload).hexdigest(),
        "head_state_sha256": hashlib.sha256(head_bytes).hexdigest(),
        "m6_config_sha256": hashlib.sha256(config_payload).hexdigest(),
        "trainer_code_sha256": trainer_code_sha256,
    }


def _validate_fewshot_fit_provenance(
    provenance: Mapping[str, Any],
    *,
    head: torch.nn.Linear,
    base_checkpoint_path: str | Path,
    calibration_sample_ids: Sequence[str],
    calibration_labels: torch.Tensor,
    config: M6Config,
) -> dict[str, Any]:
    required = {
        "schema_version", "status", "fit_method", "seed",
        "base_checkpoint_sha256", "calibration_roster_sha256",
        "calibration_label_vector_sha256", "head_state_sha256",
        "m6_config_sha256", "trainer_code_sha256",
    }
    if not isinstance(provenance, Mapping) or set(provenance) != required:
        raise ValueError("Few-shot fit provenance has an invalid schema.")
    if (
        type(provenance["schema_version"]) is not int
        or provenance["schema_version"] != 1
        or provenance["status"] != "caller_attested_fit_record"
        or provenance["fit_method"] != "sparse_fewshot_linear_head"
    ):
        raise ValueError("Few-shot fit provenance type/status is invalid.")
    if type(provenance["seed"]) is not int or provenance["seed"] < 0:
        raise ValueError("Few-shot fit provenance seed is invalid.")
    expected = build_fewshot_fit_provenance(
        head,
        base_checkpoint_path=base_checkpoint_path,
        calibration_sample_ids=calibration_sample_ids,
        calibration_labels=calibration_labels,
        config=config,
        seed=provenance["seed"],
        trainer_code_sha256=provenance["trainer_code_sha256"],
    )
    if dict(provenance) != expected:
        raise ValueError("Few-shot fit provenance does not match checkpoint, roster, labels, config or head weights.")
    return dict(provenance)

def save_fewshot_head_artifact(
    path: str | Path,
    head: torch.nn.Linear,
    *,
    base_checkpoint_path: str | Path,
    inference_sensor: str,
    all_target_ids: Sequence[str],
    calibration_sample_ids: Sequence[str],
    evaluation_sample_ids: Sequence[str],
    calibration_labels: torch.Tensor,
    config: M6Config,
    fit_provenance: Mapping[str, Any],
    overwrite: bool = False,
) -> Path:
    """Persist a fitted sparse M6 head bound to a specific base checkpoint.

    Raw sample IDs, target labels, embeddings and evaluation records are not
    serialized. Only a calibration-roster SHA-256, sample count and seven
    aggregate class counts are retained as provenance.
    """
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("head must be a torch.nn.Linear instance.")
    if inference_sensor not in {"A", "B"}:
        raise ValueError("inference_sensor must be 'A' or 'B'.")
    if not isinstance(config, M6Config):
        raise TypeError("config must be an M6Config instance.")
    cal_ids, _ = _validate_target_partition(
        all_target_ids, calibration_sample_ids, evaluation_sample_ids
    )
    if not isinstance(calibration_labels, torch.Tensor) or calibration_labels.ndim != 1:
        raise TypeError("calibration_labels must be a one-dimensional torch.Tensor.")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if calibration_labels.dtype not in integer_dtypes:
        raise TypeError("calibration_labels must use an integer dtype.")
    if calibration_labels.numel() != len(cal_ids):
        raise ValueError("calibration_labels length must match calibration_sample_ids.")
    if bool(((calibration_labels < 0) | (calibration_labels >= 7)).any().item()):
        raise ValueError("calibration_labels contain an invalid class index.")

    base_path = Path(base_checkpoint_path)
    base_metadata = read_training_checkpoint_metadata(base_path)
    architecture = base_metadata["model_architecture"]
    expected_width = _HEAD_FEATURE_WIDTHS.get(architecture)
    if expected_width is None:
        raise ValueError("Base checkpoint architecture is unsupported for sparse few-shot heads.")
    if head.in_features != expected_width or head.out_features != 7:
        raise ValueError("Few-shot head dimensions do not match the base checkpoint architecture.")
    if head.weight.dtype != torch.float32 or (
        head.bias is not None and head.bias.dtype != torch.float32
    ):
        raise ValueError("Few-shot head weights must use float32.")
    if not bool(torch.isfinite(head.weight).all().item()) or (
        head.bias is not None and not bool(torch.isfinite(head.bias).all().item())
    ):
        raise ValueError("Few-shot head contains non-finite parameters.")

    labels = [int(value) for value in calibration_labels.detach().cpu().tolist()]
    verified_fit_provenance = _validate_fewshot_fit_provenance(
        fit_provenance,
        head=head,
        base_checkpoint_path=base_path,
        calibration_sample_ids=cal_ids,
        calibration_labels=calibration_labels,
        config=config,
    )
    class_counts = [sum(label == class_index for label in labels) for class_index in range(7)]
    task_identity = {
        "pack": base_metadata["pack"],
        "class_order": list(base_metadata["class_order"]),
        "source_sensor": base_metadata["sensor"],
        "preprocessing_version": base_metadata["preprocessing_version"],
    }
    metadata = {
        "base_checkpoint_sha256": sha256_file(base_path),
        "task_identity": task_identity,
        "inference_sensor": inference_sensor,
        "model_architecture": architecture,
        "head_in_features": int(head.in_features),
        "head_out_features": int(head.out_features),
        "calibration_roster_sha256": _canonical_roster_sha256(cal_ids),
        "calibration_sample_count": len(cal_ids),
        "calibration_class_counts": class_counts,
        "m6_config": asdict(config),
        "fit_provenance": verified_fit_provenance,
    }
    payload = {
        "schema_version": FEWSHOT_HEAD_SCHEMA,
        "artifact_type": FEWSHOT_HEAD_TYPE,
        "metadata": metadata,
        "head_state": {
            "weight": head.weight.detach().to(device="cpu").contiguous().clone(),
            "bias": (
                None
                if head.bias is None
                else head.bias.detach().to(device="cpu").contiguous().clone()
            ),
        },
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite few-shot head artifact: {destination}")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite few-shot head artifact: {destination}")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def load_fewshot_head_artifact(
    path: str | Path,
    *,
    base_checkpoint_path: str | Path,
    expected_pack: str,
    expected_class_order: Sequence[str],
    expected_source_sensor: str,
    expected_inference_sensor: str,
    expected_preprocessing_version: str,
    device: torch.device | str = "cpu",
) -> FewShotHeadArtifact:
    """Safely load a sparse head and verify its base checkpoint/task binding."""
    if expected_inference_sensor not in {"A", "B"}:
        raise ValueError("expected_inference_sensor must be 'A' or 'B'.")
    source = Path(path)
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"Few-shot head artifact is missing or not a regular file: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not safely load few-shot head artifact: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != _FEWSHOT_PAYLOAD_KEYS:
        raise ValueError("Few-shot head payload has an invalid schema.")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != FEWSHOT_HEAD_SCHEMA:
        raise ValueError("Unsupported few-shot head schema version.")
    if payload["artifact_type"] != FEWSHOT_HEAD_TYPE:
        raise ValueError("Unsupported few-shot head artifact type.")
    metadata = payload["metadata"]
    if not isinstance(metadata, dict) or set(metadata) != _FEWSHOT_METADATA_KEYS:
        raise ValueError("Few-shot head metadata has an invalid schema.")

    base_path = Path(base_checkpoint_path)
    expected_identity = {
        "pack": expected_pack,
        "class_order": list(expected_class_order),
        "source_sensor": expected_source_sensor,
        "preprocessing_version": expected_preprocessing_version,
    }
    if metadata["task_identity"] != expected_identity:
        raise ValueError("Few-shot head task identity mismatch.")
    if metadata["base_checkpoint_sha256"] != sha256_file(base_path):
        raise ValueError("Few-shot head is bound to a different base checkpoint SHA-256.")
    base_metadata = read_training_checkpoint_metadata(base_path)
    if metadata["inference_sensor"] != expected_inference_sensor:
        raise ValueError("Few-shot head inference sensor mismatch.")
    if (
        base_metadata["pack"] != expected_pack
        or base_metadata["class_order"] != list(expected_class_order)
        or base_metadata["sensor"] != expected_source_sensor
        or base_metadata["preprocessing_version"] != expected_preprocessing_version
    ):
        raise ValueError("Base checkpoint identity does not match the requested few-shot task.")

    architecture = metadata["model_architecture"]
    expected_width = _HEAD_FEATURE_WIDTHS.get(architecture)
    if architecture != base_metadata["model_architecture"] or expected_width is None:
        raise ValueError("Few-shot head architecture does not match the base checkpoint.")
    if (
        type(metadata["head_in_features"]) is not int
        or metadata["head_in_features"] != expected_width
        or type(metadata["head_out_features"]) is not int
        or metadata["head_out_features"] != 7
    ):
        raise ValueError("Few-shot head dimensions are invalid.")
    roster_sha = metadata["calibration_roster_sha256"]
    if (
        not isinstance(roster_sha, str)
        or len(roster_sha) != 64
        or any(character not in "0123456789abcdef" for character in roster_sha)
    ):
        raise ValueError("Few-shot calibration roster SHA-256 is invalid.")
    sample_count = metadata["calibration_sample_count"]
    counts = metadata["calibration_class_counts"]
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("Few-shot calibration sample count is invalid.")
    if (
        not isinstance(counts, list)
        or len(counts) != 7
        or any(type(value) is not int or value < 0 for value in counts)
        or sum(counts) != sample_count
    ):
        raise ValueError("Few-shot calibration class counts are invalid.")
    provenance = metadata["fit_provenance"]
    provenance_keys = {
        "schema_version", "status", "fit_method", "seed",
        "base_checkpoint_sha256", "calibration_roster_sha256",
        "calibration_label_vector_sha256", "head_state_sha256",
        "m6_config_sha256", "trainer_code_sha256",
    }
    if not isinstance(provenance, dict) or set(provenance) != provenance_keys:
        raise ValueError("Few-shot fit provenance is invalid.")
    if (
        type(provenance["schema_version"]) is not int
        or provenance["schema_version"] != 1
        or provenance["status"] != "caller_attested_fit_record"
        or provenance["fit_method"] != "sparse_fewshot_linear_head"
        or type(provenance["seed"]) is not int
        or provenance["seed"] < 0
    ):
        raise ValueError("Few-shot fit provenance status or seed is invalid.")
    for key in (
        "base_checkpoint_sha256", "calibration_roster_sha256",
        "calibration_label_vector_sha256", "head_state_sha256",
        "m6_config_sha256", "trainer_code_sha256",
    ):
        value = provenance[key]
        if (
            not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"Few-shot fit provenance {key} is invalid.")
    if (
        provenance["base_checkpoint_sha256"] != metadata["base_checkpoint_sha256"]
        or provenance["calibration_roster_sha256"] != metadata["calibration_roster_sha256"]
    ):
        raise ValueError("Few-shot fit provenance is not bound to artifact checkpoint/roster.")
    config = metadata["m6_config"]
    if not isinstance(config, dict) or set(config) != set(asdict(M6Config())):
        raise ValueError("Few-shot M6Config metadata is invalid.")
    try:
        M6Config(**config)
    except (TypeError, ValueError) as exc:
        raise ValueError("Few-shot M6Config values are invalid.") from exc

    state = payload["head_state"]
    if not isinstance(state, dict) or set(state) != {"weight", "bias"}:
        raise ValueError("Few-shot head state has an invalid schema.")
    weight, bias = state["weight"], state["bias"]
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.float32
        or tuple(weight.shape) != (7, expected_width)
        or not bool(torch.isfinite(weight).all().item())
    ):
        raise ValueError("Few-shot head weight tensor is invalid.")
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.dtype != torch.float32
        or tuple(bias.shape) != (7,)
        or not bool(torch.isfinite(bias).all().item())
    ):
        raise ValueError("Few-shot head bias tensor is invalid.")

    head_bytes = bytes(weight.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())
    if bias is not None:
        head_bytes += bytes(bias.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())
    if hashlib.sha256(head_bytes).hexdigest() != provenance["head_state_sha256"]:
        raise ValueError("Few-shot fit provenance head-state SHA-256 mismatch.")
    config_payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(config_payload).hexdigest() != provenance["m6_config_sha256"]:
        raise ValueError("Few-shot fit provenance M6Config SHA-256 mismatch.")
    head = torch.nn.Linear(expected_width, 7, bias=bias is not None)
    head.load_state_dict({"weight": weight, **({"bias": bias} if bias is not None else {})})
    head.to(device=device)
    head.eval()
    return FewShotHeadArtifact(head=head, metadata=dict(metadata))


__all__ = [
    "FewShotHeadArtifact",
    "OfflinePredictor",
    "benchmark_offline_predictor",
    "load_fewshot_head_artifact",
    "save_fewshot_head_artifact",
    "build_release_manifest",
    "load_offline_predictor",
    "sha256_file",
    "verify_release_manifest",
]
