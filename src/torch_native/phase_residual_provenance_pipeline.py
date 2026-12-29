"""W0083 — protected provenance-bound Phase-Residual dataset/trainer/inference.

The legacy research APIs in ``phase_residual_training``/``inference`` remain
available and unchanged. This module is the protected path: every training
sample, checkpoint and inference input must be a verified
``Q40ProvenanceBoundPhaseResidualSample`` produced by the Q40-aware builder.
Naked tensors and legacy PT-005/W0079 results are rejected.

No real data, Target labels, target fitting or production checkpoint is
created here. Synthetic/validation-only tests are the only authorized use in
W0083/W0087.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.phase_residual import validate_phase_residual_batch
from src.torch_native.phase_residual_checkpoint import (
    load_phase_residual_checkpoint,
    read_phase_residual_checkpoint_metadata,
    save_phase_residual_checkpoint,
)
from src.torch_native.phase_residual_provenance import (
    PhaseResidualProvenance,
    Q40ProvenanceBoundPhaseResidualSample,
    verify_phase_residual_provenance,
)
from src.torch_native.phase_residual_training import (
    PhaseResidualTrainingResult,
    train_phase_residual_model,
)
from src.torch_native.q40_attestation import Q40_STATUS_ANNOTATION_CONSISTENT
from src.torch_native.q40_grid_mapping import (
    GRID_MAPPING_POLICY_VERSION,
    compute_q40_grid_mapping_digest,
    verify_q40_grid_mapping,
)
from src.torch_native.q40_phase_residual_builder import Q40_AWARE_BUILDER_CONTRACT_VERSION
from src.torch_native.source_plan import SourceTrainPlan
from src.torch_native.phase_residual_inference import PhaseResidualPrediction, predict_phase_residual_file
from src.torch_native.training import TrainingConfig

PROTECTED_SCHEMA_VERSION = 1
PROTECTED_CONTRACT_VERSION = "phase_residual_provenance_pipeline_w0083_v1"
SIDECAR_SUFFIX = ".provenance.json"


def _sha256_json(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


class ProvenanceBoundaryError(ValueError):
    """Fail-closed error with stable reason code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class VerifiedPhaseResidualDataset:
    samples: tuple[Q40ProvenanceBoundPhaseResidualSample, ...]
    labels: tuple[int, ...]
    pack: str
    sensor: str
    preprocessing_version: str
    class_order: tuple[str, ...]
    provenance_digests: tuple[str, ...]
    dataset_provenance_digest: str
    source_plan_id: str | None = None

    @property
    def train_features(self) -> torch.Tensor:
        return torch.stack([sample.build_result.residual_features for sample in self.samples], dim=0)

    @property
    def train_masks(self) -> torch.Tensor:
        return torch.stack([sample.build_result.residual_masks for sample in self.samples], dim=0)

    @property
    def train_labels(self) -> torch.Tensor:
        return torch.tensor(self.labels, dtype=torch.long)


@dataclass(frozen=True)
class ProvenancedPhaseResidualModel:
    training_result: PhaseResidualTrainingResult
    checkpoint_path: Path
    checkpoint_sha256: str
    manifest: dict[str, object]
    dataset_provenance_digest: str


def _verify_sample(sample: Q40ProvenanceBoundPhaseResidualSample) -> None:
    if not isinstance(sample, Q40ProvenanceBoundPhaseResidualSample):
        raise ProvenanceBoundaryError("NAKED_TENSOR_OR_WRONG_SAMPLE_TYPE")
    if sample.q40_status != Q40_STATUS_ANNOTATION_CONSISTENT:
        raise ProvenanceBoundaryError("Q40_UNVERIFIED")
    if sample.target_feature_eligible:
        raise ProvenanceBoundaryError("TARGET_FEATURE_ELIGIBILITY_NOT_AUTHORIZED")
    provenance = sample.provenance
    if not isinstance(provenance, PhaseResidualProvenance):
        raise ProvenanceBoundaryError("MISSING_PROVENANCE")
    if provenance.builder_contract_version != Q40_AWARE_BUILDER_CONTRACT_VERSION:
        raise ProvenanceBoundaryError("LEGACY_OR_UNPROVENANCED_BUILDER")
    if provenance.mask_mapping_policy_version != GRID_MAPPING_POLICY_VERSION:
        raise ProvenanceBoundaryError("GRID_MAPPING_POLICY_MISMATCH")
    mappings = sample.grid_mappings
    if not isinstance(mappings, tuple) or len(mappings) != 6:
        raise ProvenanceBoundaryError("MISSING_GRID_MAPPINGS")
    mapping_digests = []
    for mapping in mappings:
        try:
            verify_q40_grid_mapping(mapping)
        except Exception as exc:
            raise ProvenanceBoundaryError("GRID_MAPPING_INVALID", str(exc)) from exc
        mapping_digests.append(compute_q40_grid_mapping_digest(mapping))
    if _sha256_json(mapping_digests) != provenance.mapped_grid_masks_sha256:
        raise ProvenanceBoundaryError("GRID_MAPPING_PROVENANCE_MISMATCH")
    verification = verify_phase_residual_provenance(
        provenance,
        attestation=sample.attestation,
        build_result=sample.build_result,
    )
    if not verification.provenance_bound:
        raise ProvenanceBoundaryError("PROVENANCE_VERIFICATION_FAILED", ",".join(verification.reason_codes))


def build_verified_phase_residual_dataset(
    samples: Sequence[Q40ProvenanceBoundPhaseResidualSample],
    labels: Sequence[int],
    *,
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
    source_train_plan: SourceTrainPlan | None = None,
) -> VerifiedPhaseResidualDataset:
    """Validate typed provenance-bound samples and labels; reject naked tensors.

    If ``source_train_plan`` is supplied, every sample identity must be an
    exact TRAIN ID from the Pack-local plan and its label must equal the
    Pack-scoped plan label; duplicate/missing IDs are rejected.
    """
    if isinstance(samples, (torch.Tensor, str, bytes)) or not isinstance(samples, Sequence):
        raise ProvenanceBoundaryError("NAKED_TENSOR_OR_WRONG_SAMPLE_TYPE")
    if isinstance(labels, torch.Tensor):
        # Explicitly refuse the legacy naked tensor label shortcut in the protected path.
        raise ProvenanceBoundaryError("NAKED_TENSOR_LABELS")
    sample_tuple = tuple(samples)
    label_tuple = tuple(int(value) for value in labels)
    if not sample_tuple or len(sample_tuple) != len(label_tuple):
        raise ProvenanceBoundaryError("DATASET_EMPTY_OR_LABEL_COUNT_MISMATCH")
    canonical = tuple(str(value) for value in class_order)
    if canonical != pack_class_order(pack):
        raise ProvenanceBoundaryError("PACK_CLASS_ORDER_MISMATCH")
    if any(not 0 <= value < CLASS_COUNT for value in label_tuple):
        raise ProvenanceBoundaryError("LABEL_OUT_OF_RANGE")
    if set(label_tuple) != set(range(CLASS_COUNT)):
        raise ProvenanceBoundaryError("MISSING_SOURCE_CLASS")
    digests: list[str] = []
    for sample, label in zip(sample_tuple, label_tuple):
        _verify_sample(sample)
        if sample.identity.pack != pack:
            raise ProvenanceBoundaryError("PACK_MISMATCH")
        if sample.identity.sensor != sensor:
            raise ProvenanceBoundaryError("SENSOR_MISMATCH")
        if sample.provenance.identity != sample.identity:
            raise ProvenanceBoundaryError("PROVENANCE_IDENTITY_MISMATCH")
        digests.append(sample.provenance.provenance_digest)
    if source_train_plan is not None:
        if not isinstance(source_train_plan, SourceTrainPlan):
            raise ProvenanceBoundaryError("SOURCE_PLAN_INVALID")
        if source_train_plan.pack != pack or source_train_plan.class_order != canonical:
            raise ProvenanceBoundaryError("SOURCE_PLAN_IDENTITY_MISMATCH")
        plan_labels = {
            sample_id: source_train_plan.class_order.index(class_label)
            for sample_id, class_label in zip(source_train_plan.train_sample_ids, source_train_plan.train_class_labels)
        }
        observed_ids = [sample.identity.measurement_id for sample in sample_tuple]
        if len(set(observed_ids)) != len(observed_ids):
            raise ProvenanceBoundaryError("DUPLICATE_SOURCE_SAMPLE_ID")
        if set(observed_ids) != set(plan_labels):
            raise ProvenanceBoundaryError("SOURCE_PLAN_SAMPLE_SET_MISMATCH")
        for sample_id, label in zip(observed_ids, label_tuple):
            if plan_labels[sample_id] != label:
                raise ProvenanceBoundaryError("SOURCE_PLAN_LABEL_MISMATCH")
    dataset_digest = _sha256_json({
        "contract": PROTECTED_CONTRACT_VERSION,
        "pack": pack,
        "sensor": sensor,
        "class_order": list(canonical),
        "preprocessing_version": preprocessing_version,
        "sample_provenance_digests": digests,
        "labels": list(label_tuple),
    })
    dataset = VerifiedPhaseResidualDataset(
        samples=sample_tuple,
        labels=label_tuple,
        pack=pack,
        sensor=sensor,
        preprocessing_version=preprocessing_version,
        class_order=canonical,
        provenance_digests=tuple(digests),
        dataset_provenance_digest=dataset_digest,
        source_plan_id=None if source_train_plan is None else source_train_plan.plan_id,
    )
    validate_phase_residual_batch(dataset.train_features, dataset.train_masks)
    return dataset


def _dataset_digest(dataset: VerifiedPhaseResidualDataset) -> str:
    return _sha256_json({
        "contract": PROTECTED_CONTRACT_VERSION,
        "pack": dataset.pack,
        "sensor": dataset.sensor,
        "class_order": list(dataset.class_order),
        "preprocessing_version": dataset.preprocessing_version,
        "sample_provenance_digests": list(dataset.provenance_digests),
        "labels": list(dataset.labels),
    })


def _validate_dataset(dataset: VerifiedPhaseResidualDataset) -> None:
    if not isinstance(dataset, VerifiedPhaseResidualDataset):
        raise ProvenanceBoundaryError("NAKED_TENSOR_OR_UNVERIFIED_DATASET")
    if not dataset.samples or len(dataset.samples) != len(dataset.labels) or len(dataset.samples) != len(dataset.provenance_digests):
        raise ProvenanceBoundaryError("DATASET_COUNT_MISMATCH")
    if tuple(dataset.class_order) != pack_class_order(dataset.pack):
        raise ProvenanceBoundaryError("PACK_CLASS_ORDER_MISMATCH")
    if set(dataset.labels) != set(range(CLASS_COUNT)):
        raise ProvenanceBoundaryError("MISSING_SOURCE_CLASS")
    for sample, label, digest in zip(dataset.samples, dataset.labels, dataset.provenance_digests):
        _verify_sample(sample)
        if sample.identity.pack != dataset.pack or sample.identity.sensor != dataset.sensor:
            raise ProvenanceBoundaryError("DATASET_IDENTITY_MISMATCH")
        if sample.provenance.provenance_digest != digest:
            raise ProvenanceBoundaryError("DATASET_SAMPLE_DIGEST_MISMATCH")
        if not isinstance(label, int) or isinstance(label, bool) or not 0 <= label < CLASS_COUNT:
            raise ProvenanceBoundaryError("LABEL_OUT_OF_RANGE")
    if _dataset_digest(dataset) != dataset.dataset_provenance_digest:
        raise ProvenanceBoundaryError("DATASET_PROVENANCE_DIGEST_MISMATCH")


def train_provenanced_phase_residual_model(
    dataset: VerifiedPhaseResidualDataset,
    *,
    config: TrainingConfig = TrainingConfig(),
    validation_dataset: VerifiedPhaseResidualDataset | None = None,
) -> PhaseResidualTrainingResult:
    """Protected trainer: accepts only VerifiedPhaseResidualDataset objects."""
    _validate_dataset(dataset)
    if validation_dataset is not None:
        if not isinstance(validation_dataset, VerifiedPhaseResidualDataset):
            raise ProvenanceBoundaryError("NAKED_TENSOR_OR_UNVERIFIED_DATASET")
        _validate_dataset(validation_dataset)
        if (
            validation_dataset.pack != dataset.pack
            or validation_dataset.sensor != dataset.sensor
            or validation_dataset.class_order != dataset.class_order
            or validation_dataset.preprocessing_version != dataset.preprocessing_version
        ):
            raise ProvenanceBoundaryError("VALIDATION_CONTRACT_MISMATCH")
    validation = None
    if validation_dataset is not None:
        validation = {
            "x": validation_dataset.train_features,
            "mask": validation_dataset.train_masks,
            "labels": validation_dataset.train_labels,
        }
    return train_phase_residual_model(
        dataset.train_features,
        dataset.train_masks,
        dataset.train_labels,
        pack=dataset.pack,
        class_order=dataset.class_order,
        sensor=dataset.sensor,
        preprocessing_version=dataset.preprocessing_version,
        config=config,
        source_validation_features=None if validation is None else validation["x"],
        source_validation_mask=None if validation is None else validation["mask"],
        source_validation_labels=None if validation is None else validation["labels"],
    )


def save_provenanced_checkpoint(
    path: str | Path,
    training_result: PhaseResidualTrainingResult,
    dataset: VerifiedPhaseResidualDataset,
    *,
    overwrite: bool = False,
) -> ProvenancedPhaseResidualModel:
    """Save existing checkpoint plus a hash-bound provenance sidecar."""
    _validate_dataset(dataset)
    if training_result.pack != dataset.pack or training_result.sensor != dataset.sensor or training_result.class_order != dataset.class_order:
        raise ProvenanceBoundaryError("CHECKPOINT_DATASET_CONTRACT_MISMATCH")
    checkpoint = save_phase_residual_checkpoint(path, training_result, overwrite=overwrite)
    checkpoint_bytes = checkpoint.read_bytes()
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    manifest = {
        "schema_version": PROTECTED_SCHEMA_VERSION,
        "contract_version": PROTECTED_CONTRACT_VERSION,
        "checkpoint_sha256": checkpoint_sha,
        "dataset_provenance_digest": dataset.dataset_provenance_digest,
        "sample_provenance_digests": list(dataset.provenance_digests),
        "pack": dataset.pack,
        "sensor": dataset.sensor,
        "preprocessing_version": dataset.preprocessing_version,
        "class_order": list(dataset.class_order),
        "target_feature_eligible": False,
        "q40_status": Q40_STATUS_ANNOTATION_CONSISTENT,
        "feature_contract": GRID_MAPPING_POLICY_VERSION,
    }
    sidecar = checkpoint.with_name(checkpoint.name + SIDECAR_SUFFIX)
    temp_fd, temp_name = tempfile.mkstemp(prefix=f".{sidecar.name}.", suffix=".tmp", dir=sidecar.parent)
    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temp_name, sidecar)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return ProvenancedPhaseResidualModel(
        training_result=training_result,
        checkpoint_path=checkpoint,
        checkpoint_sha256=checkpoint_sha,
        manifest=manifest,
        dataset_provenance_digest=dataset.dataset_provenance_digest,
    )


def load_provenanced_checkpoint(
    path: str | Path,
    *,
    expected_dataset_provenance_digest: str,
    expected_pack: str,
    expected_class_order: Sequence[str],
    expected_sensor: str,
    expected_preprocessing_version: str,
    device: torch.device | str = "cpu",
) -> ProvenancedPhaseResidualModel:
    """Load checkpoint only when its provenance sidecar and dataset digest match."""
    checkpoint = Path(path)
    sidecar = checkpoint.with_name(checkpoint.name + SIDECAR_SUFFIX)
    if not sidecar.is_file():
        raise ProvenanceBoundaryError("CHECKPOINT_PROVENANCE_SIDECAR_MISSING")
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ProvenanceBoundaryError("CHECKPOINT_PROVENANCE_INVALID")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if manifest.get("schema_version") != PROTECTED_SCHEMA_VERSION or manifest.get("contract_version") != PROTECTED_CONTRACT_VERSION:
        raise ProvenanceBoundaryError("CHECKPOINT_PROVENANCE_SCHEMA_MISMATCH")
    if manifest.get("checkpoint_sha256") != checkpoint_sha:
        raise ProvenanceBoundaryError("CHECKPOINT_HASH_MISMATCH")
    if manifest.get("dataset_provenance_digest") != expected_dataset_provenance_digest:
        raise ProvenanceBoundaryError("CHECKPOINT_DATASET_PROVENANCE_MISMATCH")
    if (
        manifest.get("pack") != expected_pack
        or manifest.get("sensor") != expected_sensor
        or tuple(manifest.get("class_order", ())) != tuple(expected_class_order)
        or manifest.get("preprocessing_version") != expected_preprocessing_version
    ):
        raise ProvenanceBoundaryError("CHECKPOINT_IDENTITY_MISMATCH")
    if manifest.get("target_feature_eligible") is not False:
        raise ProvenanceBoundaryError("CHECKPOINT_TARGET_ELIGIBILITY_INVALID")
    if manifest.get("q40_status") != Q40_STATUS_ANNOTATION_CONSISTENT:
        raise ProvenanceBoundaryError("Q40_UNVERIFIED")
    try:
        metadata = read_phase_residual_checkpoint_metadata(checkpoint)
    except (OSError, ValueError):
        raise ProvenanceBoundaryError("CHECKPOINT_METADATA_INVALID")
    if (
        metadata["pack"] != expected_pack
        or metadata["sensor"] != expected_sensor
        or tuple(metadata["class_order"]) != tuple(expected_class_order)
        or metadata["preprocessing_version"] != expected_preprocessing_version
    ):
        raise ProvenanceBoundaryError("CHECKPOINT_IDENTITY_MISMATCH")
    result = load_phase_residual_checkpoint(
        checkpoint,
        expected_pack=expected_pack,
        expected_class_order=expected_class_order,
        expected_sensor=expected_sensor,
        expected_preprocessing_version=expected_preprocessing_version,
        device=device,
    )
    return ProvenancedPhaseResidualModel(
        training_result=result,
        checkpoint_path=checkpoint,
        checkpoint_sha256=checkpoint_sha,
        manifest=manifest,
        dataset_provenance_digest=expected_dataset_provenance_digest,
    )


def predict_provenanced_phase_residual_sample(
    model: ProvenancedPhaseResidualModel,
    sample: Q40ProvenanceBoundPhaseResidualSample,
    *,
    target_sensor: str,
    preprocessing_version: str,
) -> PhaseResidualPrediction:
    """Inference boundary: only verified provenance-bound samples are accepted."""
    if not isinstance(model, ProvenancedPhaseResidualModel):
        raise ProvenanceBoundaryError("UNVERIFIED_MODEL")
    _verify_sample(sample)
    if sample.identity.pack != model.training_result.pack or sample.identity.sensor != model.training_result.sensor:
        raise ProvenanceBoundaryError("INFERENCE_IDENTITY_MISMATCH")
    if sample.provenance.builder_contract_version != Q40_AWARE_BUILDER_CONTRACT_VERSION:
        raise ProvenanceBoundaryError("LEGACY_OR_UNPROVENANCED_BUILDER")
    return predict_phase_residual_file(
        model.training_result,
        sample.build_result.phase_curves,
        sample.build_result.phase_masks,
        sample_id=sample.identity.measurement_id,
        target_sensor=target_sensor,
        preprocessing_version=preprocessing_version,
    )


__all__ = [
    "PROTECTED_CONTRACT_VERSION",
    "PROTECTED_SCHEMA_VERSION",
    "ProvenanceBoundaryError",
    "ProvenancedPhaseResidualModel",
    "VerifiedPhaseResidualDataset",
    "build_verified_phase_residual_dataset",
    "load_provenanced_checkpoint",
    "predict_provenanced_phase_residual_sample",
    "save_provenanced_checkpoint",
    "train_provenanced_phase_residual_model",
]
