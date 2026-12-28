"""Paired zero-shot cross-sensor training and evaluation.

A paired sample ID intentionally appears in source TRAIN and target TEST roles:
the two records are different sensor files from the same synchronized physical
measurement. Pair IDs are used only for alignment/evaluation, never as model
inputs. Target features are loaded only after source-only fitting.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import torch

from src.torch_native.contracts import (
    CLASS_COUNT,
    NoFeatureSupportError,
    encode_labels,
    pack_class_order,
    validate_feature_batch,
    validate_feature_mask_batch,
    validate_label_tensor,
)
from src.torch_native.dataset import (
    SourceTrainBatch,
    TargetTestBatch,
    _index_manifest_rows,
    _required_text,
    _validate_sensor,
    load_sensor_source_train_batch,
)
from src.torch_native.folds import FoldPlan
from src.torch_native.io import load_sensor_feature_record, validate_feature_manifest_rows
from src.torch_native.metrics import ClassificationMetrics, compute_classification_metrics
from src.torch_native.model import predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.source_plan import SourceTrainPlan
from src.torch_native.training import TrainingConfig, TrainingResult, train_source_model


@dataclass(frozen=True)
class PairedTransferPlan:
    """Metadata-only plan for paired zero-shot transfer in one Pack/direction.

    sample_ids identify synchronized A/B measurement pairs. The same IDs are
    used for source TRAIN sensor files and target TEST sensor files. Only the
    source-side labels are stored; there is no target-label field.
    """

    pack: str
    source_sensor: str
    target_sensor: str
    sample_ids: tuple[str, ...]
    source_class_labels: tuple[str, ...]
    preprocessing_version: str
    excluded_dates: tuple[str, ...] = ()
    target_dates: tuple[str, ...] = ()

    @property
    def plan_id(self) -> str:
        base = f"{self.pack}_paired_zero_shot_{self.source_sensor}_to_{self.target_sensor}"
        if self.target_dates:
            return base + "_target_" + "_".join(self.target_dates)
        return base

    @property
    def class_order(self) -> tuple[str, ...]:
        return pack_class_order(self.pack)


@dataclass(frozen=True)
class PairedTransferInferenceResult:
    """Target predictions only; target truth is deliberately not included."""

    plan_id: str
    pack: str
    source_sensor: str
    target_sensor: str
    sample_ids: tuple[str, ...]
    predicted_class_indices: torch.Tensor
    training_result: TrainingResult
    probabilities: torch.Tensor | None = None
    source_sample_ids: tuple[str, ...] = ()
    source_plan_id: str | None = None


def _validate_direction(source_sensor: str, target_sensor: str) -> tuple[str, str]:
    source = _validate_sensor(source_sensor)
    target = _validate_sensor(target_sensor)
    if source == target:
        raise ValueError("Paired transfer requires different source and target sensors.")
    return source, target


def build_paired_transfer_plan(
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    *,
    pack: str,
    source_sensor: str,
    target_sensor: str,
    expected_preprocessing_version: str,
    excluded_dates: Sequence[str] = (),
    target_dates: Sequence[str] = (),
) -> PairedTransferPlan:
    """Build a reproducible pair-ID plan without opening feature tensors.

    Only rows with both sensor references are accepted by the current paired
    manifest schema. Date exclusions and optional target-date restrictions are
    explicit and Pack-local. The exact seven canonical Pack-scoped classes must
    all be represented. This plan always comes from feature_manifest.csv; it
    never includes unpaired sensor-level records.
    """
    if not isinstance(pack, str) or not pack.strip():
        raise ValueError("pack must be a non-empty string.")
    pack = pack.strip()
    source, target = _validate_direction(source_sensor, target_sensor)
    if not isinstance(expected_preprocessing_version, str) or not expected_preprocessing_version.strip():
        raise ValueError("expected_preprocessing_version must be non-empty.")
    preprocessing_version = expected_preprocessing_version.strip()

    def _canonical_dates(values: Sequence[str], name: str) -> tuple[str, ...]:
        canonical: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} entries must be non-empty ISO dates.")
            try:
                parsed = date.fromisoformat(value.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid {name} entry {value!r}.") from exc
            if parsed.isoformat() != value.strip():
                raise ValueError(f"{name} entry {value!r} must use YYYY-MM-DD.")
            canonical.append(parsed.isoformat())
        return tuple(sorted(set(canonical)))

    excluded = _canonical_dates(excluded_dates, "excluded_dates")
    target_date_values = _canonical_dates(target_dates, "target_dates")
    target_date_set = set(target_date_values)

    validated = validate_feature_manifest_rows(feature_manifest_rows)
    if target_date_values:
        overlapping_excluded = sorted(set(target_date_values) & set(excluded))
        if overlapping_excluded:
            raise ValueError(
                f"target_dates overlap excluded_dates: {overlapping_excluded}."
            )
        available_dates = {
            row["measurement_date"] for row in validated if row["pack"] == pack
        }
        missing_target_dates = sorted(set(target_date_values) - available_dates)
        if missing_target_dates:
            raise ValueError(
                f"target_dates are absent from the paired feature manifest for {pack}: "
                f"{missing_target_dates}."
            )
    selected: list[dict[str, str]] = []
    for row in validated:
        if row["pack"] != pack:
            continue
        if row["measurement_date"] in excluded:
            continue
        if target_date_set and row["measurement_date"] not in target_date_set:
            continue
        if row["status"] == "no_feature_support":
            continue
        if row["preprocessing_version"] != preprocessing_version:
            raise ValueError(
                f"Preprocessing version mismatch for {row['sample_id']!r}: "
                f"expected {preprocessing_version!r}, got {row['preprocessing_version']!r}."
            )
        selected.append(row)

    if not selected:
        raise ValueError(f"No paired feature manifest rows remain for {pack!r}.")

    expected_order = pack_class_order(pack)
    expected_set = set(expected_order)
    unexpected = sorted({row["class_label"] for row in selected} - expected_set)
    observed = {row["class_label"] for row in selected}
    missing = sorted(expected_set - observed)
    if unexpected or missing:
        raise ValueError(
            f"{pack}: paired class coverage mismatch; missing={missing}, unexpected={unexpected}."
        )

    selected.sort(key=lambda row: row["sample_id"])
    sample_ids = tuple(row["sample_id"] for row in selected)
    labels = tuple(row["class_label"] for row in selected)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Paired transfer plan contains duplicate sample IDs.")
    return PairedTransferPlan(
        pack=pack,
        source_sensor=source,
        target_sensor=target,
        sample_ids=sample_ids,
        source_class_labels=labels,
        preprocessing_version=preprocessing_version,
        excluded_dates=excluded,
        target_dates=target_date_values,
    )


def _load_plan_sensor_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
    sensor: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one sensor's files and masks for plan IDs without manifest labels."""
    indexed = _index_manifest_rows(feature_manifest_rows)
    tensors: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    sensor = _validate_sensor(sensor)
    path_field = f"feature_file_{sensor}"

    for sample_id in plan.sample_ids:
        row = indexed.get(sample_id)
        if row is None:
            raise ValueError(f"Paired sample {sample_id!r} is absent from feature manifest.")
        row_pack = _required_text(row, "pack", sample_id)
        if row_pack != plan.pack:
            raise ValueError(f"Pack mismatch for paired sample {sample_id!r}.")
        measurement_date = _required_text(row, "measurement_date", sample_id)
        try:
            parsed_date = date.fromisoformat(measurement_date)
        except ValueError as exc:
            raise ValueError(f"Invalid measurement date for paired sample {sample_id!r}.") from exc
        if parsed_date.isoformat() != measurement_date:
            raise ValueError(f"Measurement date for {sample_id!r} must use YYYY-MM-DD.")
        if measurement_date in plan.excluded_dates:
            raise ValueError(f"Excluded date found in paired plan sample {sample_id!r}.")
        if plan.target_dates and measurement_date not in plan.target_dates:
            raise ValueError(
                f"Paired sample {sample_id!r} is outside declared target_dates "
                f"{plan.target_dates!r}."
            )
        status = _required_text(row, "status", sample_id).lower()
        if status == "no_feature_support":
            raise NoFeatureSupportError(
                f"Paired sample {sample_id!r} is marked no_feature_support and is "
                "not eligible for ML batches."
            )
        if status not in {"ok", "cached"}:
            raise ValueError(f"Invalid feature status {status!r} for {sample_id!r}.")
        row_version = _required_text(row, "preprocessing_version", sample_id)
        if row_version != plan.preprocessing_version:
            raise ValueError(f"Preprocessing version mismatch for {sample_id!r}.")
        _required_text(row, path_field, sample_id)
        features_item, mask_item = load_sensor_feature_record(
            feature_root,
            row,
            sensor,
        )
        tensors.append(features_item)
        masks.append(mask_item)

    batch = torch.stack(tensors, dim=0)
    batch_masks = torch.stack(masks, dim=0)
    validate_feature_batch(batch, sample_ids=plan.sample_ids, sensor=sensor)
    validate_feature_mask_batch(
        batch_masks,
        features=batch,
        sample_ids=plan.sample_ids,
        sensor=sensor,
        require_support=True,
    )
    return batch, batch_masks


def load_paired_source_train_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
) -> SourceTrainBatch:
    """Load only the source sensor's files and source-side labels."""
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    features, feature_masks = _load_plan_sensor_batch(
        feature_root, feature_manifest_rows, plan, plan.source_sensor
    )
    labels = encode_labels(plan.source_class_labels, plan.class_order)
    validate_label_tensor(
        labels,
        class_count=CLASS_COUNT,
        expected_count=len(plan.sample_ids),
        require_all_classes=True,
    )
    return SourceTrainBatch(
        sample_ids=plan.sample_ids,
        class_labels=plan.source_class_labels,
        features=features,
        feature_masks=feature_masks,
        labels=labels,
    )


def load_paired_target_test_batch(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
) -> TargetTestBatch:
    """Load only target sensor tensors for the same pair IDs; no labels are returned."""
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    features, feature_masks = _load_plan_sensor_batch(
        feature_root, feature_manifest_rows, plan, plan.target_sensor
    )
    return TargetTestBatch(
        sample_ids=plan.sample_ids,
        features=features,
        feature_masks=feature_masks,
    )


def run_paired_transfer_inference(
    feature_root: str | Path,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
    *,
    config: TrainingConfig = TrainingConfig(),
    device: torch.device | str | None = None,
    sensor_feature_manifest_rows: Sequence[Mapping[str, Any]] | None = None,
    source_train_plan: SourceTrainPlan | FoldPlan | None = None,
    model_factory: Callable[[], torch.nn.Module] | None = None,
) -> PairedTransferInferenceResult:
    """Fit on source sensor only, then predict synchronized target sensor files.

    By default the source TRAIN rows and target TEST rows come from the paired
    feature manifest and share pair IDs (primary paired protocol). When
    ``sensor_feature_manifest_rows`` and ``source_train_plan`` are both supplied,
    source TRAIN is loaded from the independent sensor manifest using the source
    plan (which may include unpaired source records), while target TEST continues
    to come strictly from the paired feature manifest and paired target plan.
    Target tensors are always opened only after source fitting finishes. The API
    accepts no target labels, target TRAIN tensors or opposite-sensor paired
    features as model inputs.
    """
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    if (sensor_feature_manifest_rows is None) != (source_train_plan is None):
        raise ValueError(
            "sensor_feature_manifest_rows and source_train_plan must be supplied together."
        )
    if source_train_plan is not None:
        if not isinstance(source_train_plan, (SourceTrainPlan, FoldPlan)):
            raise TypeError("source_train_plan must be a SourceTrainPlan or FoldPlan.")
        if source_train_plan.pack != plan.pack:
            raise ValueError(
                f"Source plan Pack {source_train_plan.pack!r} does not match "
                f"target plan Pack {plan.pack!r}."
            )
        if source_train_plan.test_date is not None:
            expected_target_dates = (source_train_plan.test_date,)
            if plan.target_dates != expected_target_dates:
                raise ValueError(
                    "Fold-based source-only inference requires target_dates to "
                    f"match source test_date exactly: expected {expected_target_dates!r}, "
                    f"got {plan.target_dates!r}."
                )
        source_batch = load_sensor_source_train_batch(
            feature_root,
            sensor_feature_manifest_rows,
            source_plan=source_train_plan,
            sensor=plan.source_sensor,
            class_order=plan.class_order,
            expected_preprocessing_version=plan.preprocessing_version,
        )
        source_label_by_id = dict(
            zip(source_train_plan.train_sample_ids, source_train_plan.train_class_labels)
        )
        for sample_id, target_truth_label in zip(plan.sample_ids, plan.source_class_labels):
            source_label = source_label_by_id.get(sample_id)
            if source_label is not None and source_label != target_truth_label:
                raise ValueError(
                    f"Source plan and target evaluation plan disagree on label for "
                    f"{sample_id!r}: {source_label!r} vs {target_truth_label!r}."
                )
        source_plan_id = (
            source_train_plan.plan_id
            if isinstance(source_train_plan, SourceTrainPlan)
            else source_train_plan.fold_id
        )
    else:
        source_batch = load_paired_source_train_batch(
            feature_root, feature_manifest_rows, plan
        )
        source_plan_id = plan.plan_id
    training_result = train_source_model(
        source_batch.features,
        source_batch.labels,
        pack=plan.pack,
        class_order=plan.class_order,
        sensor=plan.source_sensor,
        preprocessing_version=plan.preprocessing_version,
        config=config,
        feature_mask=source_batch.feature_masks,
        device=device,
        model_factory=model_factory,
    )

    target_batch = load_paired_target_test_batch(
        feature_root, feature_manifest_rows, plan
    )
    model_device = next(training_result.model.parameters()).device
    target_features = target_batch.features.to(device=model_device)
    target_masks = target_batch.feature_masks.to(device=model_device)
    normalized_target = apply_normalizer(
        target_features,
        training_result.normalizer,
        feature_mask=target_masks,
    )
    was_training = training_result.model.training
    training_result.model.eval()
    try:
        with torch.no_grad():
            logits = training_result.model(
                normalized_target,
                feature_mask=target_masks,
            )
            probabilities = torch.softmax(logits, dim=1)
    finally:
        training_result.model.train(was_training)
    expected_probability_shape = (len(plan.sample_ids), CLASS_COUNT)
    if tuple(probabilities.shape) != expected_probability_shape:
        raise ValueError(
            "Paired transfer probability shape mismatch: "
            f"expected {expected_probability_shape}, got {tuple(probabilities.shape)}."
        )
    if not bool(torch.isfinite(probabilities).all().item()):
        raise FloatingPointError("Paired transfer produced non-finite class probabilities.")
    probabilities = probabilities.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(len(plan.sample_ids), dtype=torch.float32),
        atol=1e-5,
        rtol=1e-5,
    )):
        raise FloatingPointError("Paired transfer probabilities do not sum to one.")
    predictions = probabilities.argmax(dim=1)
    validate_label_tensor(
        predictions,
        class_count=CLASS_COUNT,
        expected_count=len(plan.sample_ids),
    )

    return PairedTransferInferenceResult(
        plan_id=plan.plan_id,
        pack=plan.pack,
        source_sensor=plan.source_sensor,
        target_sensor=plan.target_sensor,
        sample_ids=target_batch.sample_ids,
        predicted_class_indices=predictions,
        training_result=training_result,
        probabilities=probabilities,
        source_sample_ids=source_batch.sample_ids,
        source_plan_id=source_plan_id,
    )


def run_source_only_paired_transfer_inference(
    feature_root: str | Path,
    sensor_feature_manifest_rows: Sequence[Mapping[str, Any]],
    source_train_plan: SourceTrainPlan | FoldPlan,
    feature_manifest_rows: Sequence[Mapping[str, Any]],
    plan: PairedTransferPlan,
    *,
    config: TrainingConfig = TrainingConfig(),
    device: torch.device | str | None = None,
    model_factory: Callable[[], torch.nn.Module] | None = None,
) -> PairedTransferInferenceResult:
    """Explicit source-only variant: sensor/full-measurement source TRAIN + paired target TEST.

    This is the real source-only training/evaluation workflow entrypoint. Source
    TRAIN is loaded only from sensor_feature_manifest.csv via the supplied source
    plan (including eligible unpaired source records and skipping missing or
    no_feature_support records). Target TEST is loaded only from the paired
    feature manifest and synchronized target plan after fit. Evaluation is done
    with evaluate_paired_transfer_result/paired target truth after predictions
    are fixed.
    """
    if not isinstance(source_train_plan, (SourceTrainPlan, FoldPlan)):
        raise TypeError("source_train_plan must be a SourceTrainPlan or FoldPlan.")
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    return run_paired_transfer_inference(
        feature_root,
        feature_manifest_rows,
        plan,
        config=config,
        device=device,
        sensor_feature_manifest_rows=sensor_feature_manifest_rows,
        source_train_plan=source_train_plan,
        model_factory=model_factory,
    )


def evaluate_source_only_paired_transfer_result(
    plan: PairedTransferPlan,
    result: PairedTransferInferenceResult,
) -> ClassificationMetrics:
    """Evaluate a source-only result against its strict paired target plan."""
    return evaluate_paired_transfer_result(plan, result)


def evaluate_paired_transfer_result(
    plan: PairedTransferPlan,
    result: PairedTransferInferenceResult,
) -> ClassificationMetrics:
    """Score paired target predictions after inference using source-pair truth.

    Each source label is the known analyte/air identity of the synchronized
    target measurement. This evaluator-only function is called after all target
    predictions are fixed; labels are never supplied to training or inference.
    """
    if not isinstance(plan, PairedTransferPlan):
        raise TypeError("plan must be a PairedTransferPlan.")
    if not isinstance(result, PairedTransferInferenceResult):
        raise TypeError("result must be a PairedTransferInferenceResult.")
    if (
        result.plan_id != plan.plan_id
        or result.pack != plan.pack
        or result.source_sensor != plan.source_sensor
        or result.target_sensor != plan.target_sensor
        or result.sample_ids != plan.sample_ids
    ):
        raise ValueError("Paired inference result identity does not match the evaluation plan.")
    y_true = encode_labels(plan.source_class_labels, plan.class_order)
    y_pred = result.predicted_class_indices
    if y_true.device != y_pred.device:
        y_true = y_true.to(y_pred.device)
    return compute_classification_metrics(
        y_true,
        y_pred,
        class_count=CLASS_COUNT,
        require_all_true_classes=True,
    )
