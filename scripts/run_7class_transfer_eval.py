#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible 7-class source-domain CV and strict zero-shot transfer evaluation.

Modes:
  source-cv : date-blocked source-only CV from fold_assignments.csv (source sensor only)
  transfer  : paired target evaluation for A->B and B->A in every Pack
              (primary paired source TRAIN and explicitly marked source-only variant)
  both      : source-cv followed by transfer

No target data are used for fitting. Target features are opened only inside the
paired-transfer runner after source fit; target labels are used only for scoring.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.checkpoint import save_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_COUNT, CLASS_NAMES, pack_class_order  # noqa: E402
from src.torch_native.dataset import SourceTrainBatch, load_sensor_source_train_batch  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import MaskedCNN1D, predict_classes  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.paired_transfer import (  # noqa: E402
    build_paired_transfer_plan,
    evaluate_paired_transfer_result,
    run_paired_transfer_inference,
    run_source_only_paired_transfer_inference,
)
from src.torch_native.source_plan import (  # noqa: E402
    SourceTrainPlan,
    build_source_train_plan_from_measurements,
    read_measurement_manifest,
    read_source_train_plans,
)
from src.torch_native.io import read_feature_manifest, read_sensor_feature_manifest  # noqa: E402
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402


PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
VARIANT_PRIMARY = "primary_paired"
VARIANT_SOURCE_ONLY = "source_only"
MODEL_SPECS = {
    "mlp": "mask_aware_mlp_7000_128_64_7_gelu",
    "cnn": "cnn1d_70_32_16_7_gelu",
}
MODEL_NAME = MODEL_SPECS["mlp"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-root",
        required=True,
        help=(
            "Cache root or template. Supports a full cache, a parent with Pack_* "
            "subdirectories, or a template containing '{pack}'."
        ),
    )
    parser.add_argument("--manifest", default="reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--fold-assignments", default="reports/competition_transfer_7class/fold_assignments.csv")
    parser.add_argument("--protocol", default="configs/competition_transfer_protocol.json")
    parser.add_argument("--out", required=True, help="New output directory for metrics, predictions and report.")
    parser.add_argument("--mode", choices=("both", "source-cv", "transfer"), default="both")
    parser.add_argument(
        "--save-checkpoints",
        default=None,
        help=(
            "Optional new/empty local directory for transfer-model inference "
            "checkpoints + checkpoint_manifest.json (never committed; .pt ignored)."
        ),
    )
    parser.add_argument("--variants", choices=("all", "primary", "source-only"), default="all")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_SPECS), default=list(MODEL_SPECS))
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    return parser.parse_args()


def _resolve_cache_dir(cache_root: str, pack: str) -> Path:
    raw = cache_root
    if "{pack}" in raw:
        candidate = Path(raw.format(pack=pack))
        if (candidate / "feature_manifest.csv").is_file():
            return candidate
        raise FileNotFoundError(f"Cache directory not found for {pack}: {candidate}")
    root = Path(raw)
    if (root / "feature_manifest.csv").is_file():
        return root
    for candidate in (root / pack, root / f"pt004_7class_{pack}_20261220"):
        if (candidate / "feature_manifest.csv").is_file():
            return candidate
    raise FileNotFoundError(f"Could not resolve cache for {pack} under {root}")


def _resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_fold_rows(path: str) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _is_primary(row: dict[str, str]) -> bool:
    return str(row.get("primary_cv_eligible", "")).strip().lower() == "true"


def _class_order(pack: str) -> tuple[str, ...]:
    return pack_class_order(pack)


def _class_index_map(pack: str) -> dict[str, int]:
    return {label: index for index, label in enumerate(_class_order(pack))}


def _metrics_record(metrics, pack: str, prefix: dict[str, Any]) -> dict[str, Any]:
    class_order = _class_order(pack)
    record = dict(prefix)
    record["balanced_accuracy"] = round(float(metrics.balanced_accuracy.item()), 6)
    record["precision_macro"] = round(float(metrics.precision_macro.item()), 6)
    record["recall_macro"] = round(float(metrics.recall_macro.item()), 6)
    record["per_class_recall"] = {
        label: round(float(value), 6)
        for label, value in zip(class_order, metrics.per_class_recall.tolist())
    }
    record["per_class_precision"] = {
        label: round(float(value), 6)
        for label, value in zip(class_order, metrics.per_class_precision.tolist())
    }
    record["confusion_matrix"] = metrics.confusion_matrix.tolist()
    return record


def _history_rows(training_result) -> list[dict[str, Any]]:
    return [
        {
            "epoch": entry.epoch,
            "train_loss": entry.train_loss,
            "validation_balanced_accuracy": entry.validation_balanced_accuracy,
        }
        for entry in training_result.history
    ]


def _run_metadata(
    training_result,
    config: TrainingConfig,
    pack: str,
    preprocessing_version: str,
    model_name: str,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "architecture": training_result.model.architecture,
        "preprocessing_version": preprocessing_version,
        "pack": pack,
        "seed": config.seed,
        "epochs_run": len(training_result.history),
        "best_epoch": training_result.best_epoch,
        "best_validation_balanced_accuracy": training_result.best_validation_balanced_accuracy,
        "training_config": asdict(config),
        "training_history": _history_rows(training_result),
    }


def _write_job_config(path: Path, args: argparse.Namespace, protocol: dict[str, Any], device: torch.device) -> None:
    import numpy

    path.write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "args": vars(args),
                "device": str(device),
                "threads": torch.get_num_threads(),
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "numpy": numpy.__version__,
                "packs": list(args.packs),
                "directions": list(DIRECTIONS),
                "variants": [VARIANT_PRIMARY, VARIANT_SOURCE_ONLY],
                "models": {key: MODEL_SPECS[key] for key in args.models},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _model_factory(model_key: str, config: TrainingConfig):
    if model_key == "cnn":
        return lambda: MaskedCNN1D(dropout=config.dropout)
    return None


def _transfer_row(
    result,
    target_plan,
    metrics,
    *,
    pack: str,
    variant: str,
    model_name: str,
    config: TrainingConfig,
    preprocessing_version: str,
    pipeline_fingerprint: str,
) -> dict[str, Any]:
    direction = f"{target_plan.source_sensor}_to_{target_plan.target_sensor}"
    prefix = {
        "pack": pack,
        "direction": direction,
        "source_sensor": target_plan.source_sensor,
        "target_sensor": target_plan.target_sensor,
        "variant": variant,
        "model": model_name,
        "source_plan_id": result.source_plan_id,
        "target_plan_id": target_plan.plan_id,
        "n_source_plan": None,
        "n_source_loaded": len(result.source_sample_ids),
        "n_target": len(target_plan.sample_ids),
        "pipeline_fingerprint": pipeline_fingerprint,
        "training": _run_metadata(
            result.training_result, config, pack, preprocessing_version, model_name
        ),
    }
    return _metrics_record(metrics, pack, prefix)


def _validate_checkpoint_output_dir(path: str | Path) -> Path:
    """Require a checkpoint output directory to be new or empty."""
    checkpoint_dir = Path(path)
    if checkpoint_dir.exists():
        if not checkpoint_dir.is_dir():
            raise FileExistsError(
                f"Checkpoint output path exists and is not a directory: {checkpoint_dir}"
            )
        if any(checkpoint_dir.iterdir()):
            raise FileExistsError(
                f"Checkpoint output directory must be new or empty: {checkpoint_dir}"
            )
    return checkpoint_dir


def _run_transfer(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    measurement_rows: list[dict[str, str]],
    device: torch.device,
    out: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    variants = (
        [VARIANT_PRIMARY, VARIANT_SOURCE_ONLY]
        if args.variants == "all"
        else ([VARIANT_PRIMARY] if args.variants == "primary" else [VARIANT_SOURCE_ONLY])
    )
    excluded_by_pack = protocol.get("exclude_dates_from_primary_cv", {})
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    run_notes: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    checkpoint_dir: Path | None = None
    if args.save_checkpoints:
        checkpoint_dir = _validate_checkpoint_output_dir(args.save_checkpoints)
        if not checkpoint_dir.exists():
            checkpoint_dir.mkdir(parents=True, exist_ok=False)
    pack_index = {pack: index for index, pack in enumerate(PACKS)}

    for pack in args.packs:
        prefix = "".join(ch for ch in pack if ch.isdigit())
        pack_id = int(prefix) if prefix else pack_index[pack]
        cache_dir = _resolve_cache_dir(args.cache_root, pack)
        metadata = json.loads((cache_dir / "cache_metadata.json").read_text(encoding="utf-8"))
        version = metadata["pack_preprocessing_versions"][pack]
        fingerprint = metadata.get("preprocessing_fingerprint")
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        sensor_rows = read_sensor_feature_manifest(cache_dir / "sensor_feature_manifest.csv")
        excluded_dates = tuple(str(value) for value in excluded_by_pack.get(pack, []))
        primary_measurements = [
            row
            for row in measurement_rows
            if row.get("pack") == pack and _is_primary(row)
        ]
        source_plan = build_source_train_plan_from_measurements(
            primary_measurements,
            pack=pack,
            excluded_dates=excluded_dates,
        )

        for direction_index, (source_sensor, target_sensor) in enumerate(DIRECTIONS):
            target_plan = build_paired_transfer_plan(
                feature_rows,
                pack=pack,
                source_sensor=source_sensor,
                target_sensor=target_sensor,
                expected_preprocessing_version=version,
            )
            direction = f"{source_sensor}_to_{target_sensor}"
            for model_key in args.models:
                model_name = MODEL_SPECS[model_key]
                model_factory = _model_factory(model_key, TrainingConfig())
                for variant in variants:
                    seed = args.seed + pack_id * 100 + direction_index * 10
                    config = TrainingConfig(
                        max_epochs=args.max_epochs,
                        batch_size=args.batch_size,
                        learning_rate=args.learning_rate,
                        weight_decay=args.weight_decay,
                        dropout=args.dropout,
                        seed=seed,
                    )
                    if model_key == "cnn":
                        model_factory = _model_factory(model_key, config)
                    started = time.perf_counter()
                    if variant == VARIANT_PRIMARY:
                        result = run_paired_transfer_inference(
                            cache_dir,
                            feature_rows,
                            target_plan,
                            config=config,
                            device=device,
                            model_factory=model_factory,
                        )
                        n_source_plan = len(target_plan.sample_ids)
                    else:
                        result = run_source_only_paired_transfer_inference(
                            cache_dir,
                            sensor_rows,
                            source_plan,
                            feature_rows,
                            target_plan,
                            config=config,
                            device=device,
                            model_factory=model_factory,
                        )
                        n_source_plan = len(source_plan.train_sample_ids)
                    metrics = evaluate_paired_transfer_result(target_plan, result)
                    if result.sample_ids != target_plan.sample_ids:
                        raise ValueError(f"{pack} {direction} {variant} {model_key}: target ID order mismatch.")
                    if int(metrics.confusion_matrix.sum().item()) != len(target_plan.sample_ids):
                        raise ValueError(f"{pack} {direction} {variant} {model_key}: confusion count mismatch.")
                    row = _transfer_row(
                        result,
                        target_plan,
                        metrics,
                        pack=pack,
                        variant=variant,
                        model_name=model_name,
                        config=config,
                        preprocessing_version=version,
                        pipeline_fingerprint=fingerprint,
                    )
                    row["n_source_plan"] = n_source_plan
                    row["run_id"] = f"{pack}_{direction}_{variant}_{model_name}"
                    row["elapsed_seconds"] = round(time.perf_counter() - started, 3)
                    if checkpoint_dir is not None:
                        checkpoint_path = checkpoint_dir / f"{row['run_id']}.pt"
                        save_training_checkpoint(checkpoint_path, result.training_result)
                        checkpoint_rows.append(
                            {
                                "run_id": row["run_id"],
                                "checkpoint_file": checkpoint_path.name,
                                "pack": pack,
                                "direction": direction,
                                "source_sensor": source_sensor,
                                "target_sensor": target_sensor,
                                "variant": variant,
                                "model": model_name,
                                "model_architecture": result.training_result.model.architecture,
                                "preprocessing_version": version,
                                "pipeline_fingerprint": fingerprint,
                                "seed": seed,
                                "checkpoint_sha256": None,
                            }
                        )
                    metric_rows.append(row)
                    class_order = _class_order(pack)
                    for row_index, (sample_id, true_label, predicted_index) in enumerate(zip(
                        target_plan.sample_ids,
                        target_plan.source_class_labels,
                        result.predicted_class_indices.tolist(),
                    )):
                        prediction_rows.append(
                            {
                                "run_id": row["run_id"],
                                "pack": pack,
                                "direction": direction,
                                "variant": variant,
                                "model": model_name,
                                "sample_id": sample_id,
                                "true_class": true_label,
                                "predicted_class": class_order[predicted_index],
                                **{
                                    f"probability_{class_name}": float(result.probabilities[row_index, class_index])
                                    for class_index, class_name in enumerate(class_order)
                                },
                            }
                        )
                    run_notes.append(
                        {
                            "run_id": row["run_id"],
                            "status": "ok",
                            "elapsed_seconds": row["elapsed_seconds"],
                            "source_plan_id": result.source_plan_id,
                            "n_source_loaded": len(result.source_sample_ids),
                            "n_target": len(target_plan.sample_ids),
                        }
                    )
                    print(
                        f"[transfer] {row['run_id']} BA={row['balanced_accuracy']:.4f} "
                        f"n_source={row['n_source_loaded']}/{row['n_source_plan']} n_target={row['n_target']} "
                        f"elapsed={row['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
    if checkpoint_dir is not None:
        import hashlib

        for entry in checkpoint_rows:
            checkpoint_path = checkpoint_dir / entry["checkpoint_file"]
            entry["checkpoint_sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        (checkpoint_dir / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "p6_checkpoint_manifest_v1",
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "checkpoints": checkpoint_rows,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return metric_rows, prediction_rows, run_notes


def _source_cv_test_plan(
    pack: str,
    fold_id: str,
    test_date: str,
    fold_rows: list[dict[str, str]],
    label_by_id: dict[str, str],
) -> SourceTrainPlan:
    test_ids = sorted(
        row["sample_id"]
        for row in fold_rows
        if row.get("fold_id") == fold_id and row.get("split", "").upper() == "TEST"
    )
    if not test_ids:
        raise ValueError(f"{fold_id}: no TEST rows in fold assignments.")
    labels = tuple(label_by_id[sample_id] for sample_id in test_ids)
    return SourceTrainPlan(
        pack=pack,
        plan_id=f"{fold_id}_test",
        train_sample_ids=tuple(test_ids),
        train_class_labels=labels,
        fold_id=fold_id,
        test_date=None,
        source="fold_test",
    )


def _run_source_cv(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    measurement_rows: list[dict[str, str]],
    fold_rows: list[dict[str, str]],
    device: torch.device,
    out: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    excluded_by_pack = protocol.get("exclude_dates_from_primary_cv", {})
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    run_notes: list[dict[str, Any]] = []
    label_by_id = {row["sample_id"]: row["class_label"] for row in measurement_rows}
    date_by_id = {row["sample_id"]: row["measurement_date"] for row in measurement_rows}

    for pack in args.packs:
        cache_dir = _resolve_cache_dir(args.cache_root, pack)
        metadata = json.loads((cache_dir / "cache_metadata.json").read_text(encoding="utf-8"))
        version = metadata["pack_preprocessing_versions"][pack]
        fingerprint = metadata.get("preprocessing_fingerprint")
        sensor_rows = read_sensor_feature_manifest(cache_dir / "sensor_feature_manifest.csv")
        excluded_dates = tuple(str(value) for value in excluded_by_pack.get(pack, []))
        fold_plans = read_source_train_plans(
            args.fold_assignments,
            measurement_rows,
            pack=pack,
            excluded_dates=excluded_dates,
        )
        for fold_plan in fold_plans:
            test_plan = _source_cv_test_plan(
                pack,
                fold_plan.fold_id,
                fold_plan.test_date,
                fold_rows,
                label_by_id,
            )
            if set(test_plan.train_sample_ids) & set(fold_plan.train_sample_ids):
                raise ValueError(f"{fold_plan.fold_id}: source CV train/test IDs overlap.")
            if any(date_by_id[sample_id] != fold_plan.test_date for sample_id in test_plan.train_sample_ids):
                raise ValueError(f"{fold_plan.fold_id}: source CV test IDs outside test_date.")
            for model_key, sensor in [
                (key, sensor)
                for key in args.models
                for sensor in ("A", "B")
            ]:
                model_name = MODEL_SPECS[model_key]
                seed = args.seed + 5000 + int("".join(ch for ch in pack if ch.isdigit())) * 100 + (0 if sensor == "A" else 1)
                config = TrainingConfig(
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay,
                    dropout=args.dropout,
                    seed=seed,
                )
                model_factory = _model_factory(model_key, config)
                run_id = f"{pack}_{fold_plan.fold_id}_source_{sensor}_{model_name}"
                started = time.perf_counter()
                try:
                    train_batch = load_sensor_source_train_batch(
                        cache_dir,
                        sensor_rows,
                        source_plan=fold_plan,
                        sensor=sensor,
                        class_order=_class_order(pack),
                        expected_preprocessing_version=version,
                    )
                    test_batch = load_sensor_source_train_batch(
                        cache_dir,
                        sensor_rows,
                        source_plan=test_plan,
                        sensor=sensor,
                        class_order=_class_order(pack),
                        expected_preprocessing_version=version,
                    )
                    training_result = train_source_model(
                        train_batch.features,
                        train_batch.labels,
                        pack=pack,
                        class_order=_class_order(pack),
                        sensor=sensor,
                        preprocessing_version=version,
                        config=config,
                        feature_mask=train_batch.feature_masks,
                        device=device,
                        model_factory=model_factory,
                    )
                    test_features = test_batch.features.to(
                        next(training_result.model.parameters()).device
                    )
                    test_masks = test_batch.feature_masks.to(test_features.device)
                    normalized_test = apply_normalizer(
                        test_features,
                        training_result.normalizer,
                        feature_mask=test_masks,
                    )
                    predictions = predict_classes(
                        training_result.model,
                        normalized_test,
                        feature_mask=test_masks,
                    ).detach().to(device="cpu")
                    true_indices = torch.tensor(
                        [_class_index_map(pack)[label] for label in test_batch.class_labels],
                        dtype=torch.long,
                    )
                    metrics = compute_classification_metrics(
                        true_indices,
                        predictions,
                        class_count=CLASS_COUNT,
                        require_all_true_classes=True,
                    )
                    elapsed = round(time.perf_counter() - started, 3)
                    row = _metrics_record(
                        metrics,
                        pack,
                        {
                            "run_id": run_id,
                            "pack": pack,
                            "sensor": sensor,
                            "fold_id": fold_plan.fold_id,
                            "test_date": fold_plan.test_date,
                            "model": model_name,
                            "n_train_plan": len(fold_plan.train_sample_ids),
                            "n_train_loaded": len(train_batch.sample_ids),
                            "n_test_plan": len(test_plan.train_sample_ids),
                            "n_test_loaded": len(test_batch.sample_ids),
                            "pipeline_fingerprint": fingerprint,
                            "training": _run_metadata(training_result, config, pack, version, model_name),
                        },
                    )
                    row["elapsed_seconds"] = elapsed
                    metric_rows.append(row)
                    for sample_id, true_label, predicted_index in zip(
                        test_batch.sample_ids,
                        test_batch.class_labels,
                        predictions.tolist(),
                    ):
                        prediction_rows.append(
                            {
                                "run_id": run_id,
                                "pack": pack,
                                "sensor": sensor,
                                "fold_id": fold_plan.fold_id,
                                "test_date": fold_plan.test_date,
                                "model": model_name,
                                "sample_id": sample_id,
                                "true_class": true_label,
                                "predicted_class": _class_order(pack)[predicted_index],
                            }
                        )
                    run_notes.append(
                        {
                            "run_id": run_id,
                            "status": "ok",
                            "elapsed_seconds": elapsed,
                            "n_train_loaded": len(train_batch.sample_ids),
                            "n_test_loaded": len(test_batch.sample_ids),
                        }
                    )
                    print(
                        f"[source-cv] {run_id} BA={row['balanced_accuracy']:.4f} "
                        f"n_train={row['n_train_loaded']}/{row['n_train_plan']} "
                        f"n_test={row['n_test_loaded']}/{row['n_test_plan']} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                except Exception as exc:  # keep fold coverage visible; never hide errors
                    run_notes.append(
                        {
                            "run_id": run_id,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    print(f"[source-cv] {run_id} ERROR {type(exc).__name__}: {exc}", flush=True)
                    raise
    return metric_rows, prediction_rows, run_notes


def _write_cohort_counts(out: Path, cache_root: str, packs: list[str]) -> None:
    result: dict[str, Any] = {}
    for pack in packs:
        cache_dir = _resolve_cache_dir(cache_root, pack)
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        sensor_rows = read_sensor_feature_manifest(cache_dir / "sensor_feature_manifest.csv")
        class_counts = {label: 0 for label in pack_class_order(pack)}
        for row in feature_rows:
            class_counts[row["class_label"]] = class_counts.get(row["class_label"], 0) + 1
        sensor_ok = [row for row in sensor_rows if row["status"] == "ok"]
        result[pack] = {
            "target_pairs": len(feature_rows),
            "target_class_counts": class_counts,
            "sensor_records": len(sensor_rows),
            "sensor_ok": len(sensor_ok),
            "sensor_ok_A": sum(row["sensor"] == "A" for row in sensor_ok),
            "sensor_ok_B": sum(row["sensor"] == "B" for row in sensor_ok),
            "sensor_no_support": sum(row["status"] == "no_feature_support" for row in sensor_rows),
        }
    (out / "cohort_counts.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(mean, 6), round(sd, 6)


def _aggregate(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        grouped.setdefault(key, []).append(float(row["balanced_accuracy"]))
    out: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        record = dict(zip(key_fields, key))
        mean, sd = _mean_sd(values)
        record["n_runs"] = len(values)
        record["mean_balanced_accuracy"] = mean
        record["sd_balanced_accuracy"] = sd
        out.append(record)
    return out


def _write_report(
    path: Path,
    args: argparse.Namespace,
    transfer_rows: list[dict[str, Any]],
    source_cv_rows: list[dict[str, Any]],
    run_notes: list[dict[str, Any]],
) -> None:
    lines: list[str] = []
    lines.append("# 7-class competition transfer evaluation")
    lines.append("")
    lines.append(f"- Created: {datetime.now(timezone.utc).isoformat()}")
    resolved_device = (
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    lines.append(f"- Device: {resolved_device}; torch threads: {torch.get_num_threads()}")
    lines.append(
        f"- Training: max_epochs={args.max_epochs}, batch_size={args.batch_size}, "
        f"lr={args.learning_rate}, weight_decay={args.weight_decay}, dropout={args.dropout}, "
        f"base_seed={args.seed}"
    )
    lines.append(
        "- Models: mask-aware MLP 7000->128->64->7 GELU and compact mask-aware 1D CNN "
        "70->32->16->7 with mean+max pooling; dropout and class-weighted cross-entropy."
    )
    lines.append(
        "- Protocol: source-only fit; target features opened only after fit; target labels only for scoring; "
        "primary paired and explicitly marked source-only variants are reported separately."
    )
    lines.append("- Pack aggregation is not combined; each Pack and direction is reported separately.")
    lines.append("")
    if transfer_rows:
        lines.append("## Strict zero-shot transfer (paired target TEST)")
        lines.append("")
        lines.append(
            "| Pack | Direction | Variant | Model | n_source | n_target | Balanced Accuracy | Macro Precision | Macro Recall |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for row in transfer_rows:
            lines.append(
                f"| {row['pack']} | {row['direction']} | {row['variant']} | {row['model']} | "
                f"{row['n_source_loaded']}/{row['n_source_plan']} | {row['n_target']} | "
                f"{row['balanced_accuracy']:.4f} | {row['precision_macro']:.4f} | {row['recall_macro']:.4f} |"
            )
        lines.append("")
        lines.append("### Per-class recall")
        lines.append("")
        header = "| Pack | Direction | Variant | Model | " + " | ".join(CLASS_NAMES) + " |"
        lines.append(header)
        lines.append("|---|---|---|---|" + "---:|" * len(CLASS_NAMES))
        for row in transfer_rows:
            pack_prefix = f"{row['pack']}::"
            recalls = " | ".join(
                f"{row['per_class_recall'].get(pack_prefix + label, 0.0):.3f}"
                for label in CLASS_NAMES
            )
            lines.append(
                f"| {row['pack']} | {row['direction']} | {row['variant']} | {row['model']} | {recalls} |"
            )
        lines.append("")
        lines.append("### Confusion matrices")
        lines.append("")
        for row in transfer_rows:
            lines.append(f"**{row['run_id']}**")
            lines.append("")
            lines.append("```text")
            lines.append("true\\pred " + " ".join(CLASS_NAMES))
            for label, values in zip(CLASS_NAMES, row["confusion_matrix"]):
                lines.append(f"{label:<12} " + " ".join(str(value) for value in values))
            lines.append("```")
            lines.append("")
    if source_cv_rows:
        lines.append("## Source-domain date-blocked CV (source sensor only)")
        lines.append("")
        lines.append("| Pack | Sensor | Model | Fold | Test date | n_train | n_test | Balanced Accuracy |")
        lines.append("|---|---|---|---|---|---:|---:|---:|")
        for row in source_cv_rows:
            lines.append(
                f"| {row['pack']} | {row['sensor']} | {row['model']} | {row['fold_id']} | {row['test_date']} | "
                f"{row['n_train_loaded']}/{row['n_train_plan']} | "
                f"{row['n_test_loaded']}/{row['n_test_plan']} | {row['balanced_accuracy']:.4f} |"
            )
        lines.append("")
        aggregates = _aggregate(source_cv_rows, ("pack", "sensor", "model"))
        lines.append("| Pack | Sensor | Model | Folds | Mean BA | SD BA |")
        lines.append("|---|---|---|---:|---:|---:|")
        for row in aggregates:
            lines.append(
                f"| {row['pack']} | {row['sensor']} | {row['model']} | {row['n_runs']} | "
                f"{row['mean_balanced_accuracy']:.4f} | {row['sd_balanced_accuracy']:.4f} |"
            )
        lines.append("")
    lines.append("## Run notes and limitations")
    lines.append("")
    lines.append("- Source-domain CV evaluates source sensor only; it is not competitive transfer TEST.")
    lines.append("- Fold TEST dates are never used for fitting; no target sensor features are used in source-domain CV.")
    lines.append("- Target predictions are scored against the paired source labels after inference is fixed.")
    lines.append("- Source-only variant includes eligible unpaired source records; primary_paired uses only paired source-side rows.")
    lines.append("- Preprocessing remains provisional; no organizer parity claim; official aggregation rule remains pending.")
    lines.append("")
    errors = [note for note in run_notes if note.get("status") != "ok"]
    lines.append(f"- Runs recorded: {len(run_notes)}; errors: {len(errors)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = _parse_args()
    out = Path(args.out)
    if args.save_checkpoints and args.mode in ("both", "transfer"):
        try:
            checkpoint_dir = _validate_checkpoint_output_dir(args.save_checkpoints)
            out_resolved = out.resolve()
            checkpoint_resolved = checkpoint_dir.resolve()
            if (
                checkpoint_resolved == out_resolved
                or checkpoint_resolved in out_resolved.parents
                or out_resolved in checkpoint_resolved.parents
            ):
                raise ValueError(
                    "Checkpoint output directory must be separate from the run --out directory."
                )
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    if out.exists() and any(out.iterdir()):
        print(f"ERROR: output directory already exists and is non-empty: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, args.threads))
    device = _resolve_device(args.device)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    measurement_rows = read_measurement_manifest(args.manifest)
    fold_rows = _load_fold_rows(args.fold_assignments)
    _write_job_config(out / "run_config.json", args, protocol, device)

    transfer_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []

    if args.mode in ("both", "source-cv"):
        source_rows, source_predictions, source_notes = _run_source_cv(
            args, protocol, measurement_rows, fold_rows, device, out
        )
        notes.extend(source_notes)
        _write_csv(
            out / "source_cv_predictions.csv",
            source_predictions,
            ["run_id", "pack", "sensor", "fold_id", "test_date", "model", "sample_id", "true_class", "predicted_class"],
        )
        _write_csv(
            out / "source_cv_metrics.csv",
            source_rows,
            [
                "run_id", "pack", "sensor", "fold_id", "test_date", "model",
                "n_train_plan", "n_train_loaded", "n_test_plan", "n_test_loaded",
                "balanced_accuracy", "precision_macro", "recall_macro",
                "per_class_recall", "per_class_precision", "confusion_matrix",
                "pipeline_fingerprint", "elapsed_seconds", "training",
            ],
        )
        (out / "source_cv_metrics.json").write_text(
            json.dumps(source_rows, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.mode in ("both", "transfer"):
        transfer_rows, transfer_predictions, transfer_notes = _run_transfer(
            args, protocol, measurement_rows, device, out
        )
        notes.extend(transfer_notes)
        _write_csv(
            out / "transfer_predictions.csv",
            transfer_predictions,
            [
                "run_id", "pack", "direction", "variant", "model", "sample_id",
                "true_class", "predicted_class",
                *[f"probability_{name}" for name in CLASS_NAMES],
            ],
        )
        _write_csv(
            out / "transfer_metrics.csv",
            transfer_rows,
            [
                "run_id", "pack", "direction", "source_sensor", "target_sensor", "variant", "model",
                "n_source_plan", "n_source_loaded", "n_target",
                "balanced_accuracy", "precision_macro", "recall_macro",
                "per_class_recall", "per_class_precision", "confusion_matrix",
                "source_plan_id", "target_plan_id", "pipeline_fingerprint",
                "elapsed_seconds", "training",
            ],
        )
        (out / "transfer_metrics.json").write_text(
            json.dumps(transfer_rows, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if source_rows:
        _write_csv(
            out / "source_cv_summary.csv",
            _aggregate(source_rows, ("pack", "sensor", "model")),
            ["pack", "sensor", "model", "n_runs", "mean_balanced_accuracy", "sd_balanced_accuracy"],
        )
    if transfer_rows:
        _write_csv(
            out / "transfer_summary.csv",
            _aggregate(transfer_rows, ("pack", "direction", "variant", "model")),
            ["pack", "direction", "variant", "model", "n_runs", "mean_balanced_accuracy", "sd_balanced_accuracy"],
        )
    _write_cohort_counts(out, args.cache_root, list(args.packs))
    _write_job_config(out / "run_config.json", args, protocol, device)
    _write_report(out / "report.md", args, transfer_rows, source_rows, notes)
    (out / "run_notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"output={out} transfer_runs={len(transfer_rows)} source_cv_runs={len(source_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
