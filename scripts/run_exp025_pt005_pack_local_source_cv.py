#!/usr/bin/env python
"""Run preregistered EXP-025 PT-005 pack-local paired Source CV with per-fit resume."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import predict_classes  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.preprocessing.pt005_source_cache import (  # noqa: E402
    PACKS,
    build_source_file_tasks,
    canonical_sha256,
    discover_data_root,
    sha256_file,
)
from src.torch_native.preprocessing.pt005_cache_reader import (  # noqa: E402
    load_pt005_source_train_batch,
)
from src.torch_native.source_plan import SourceTrainPlan  # noqa: E402
from src.torch_native.target_eval import read_measurement_metadata_without_labels  # noqa: E402
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402


DISPUTED_IDS = {"Pack_3__Analyte_4__20261019_184001"}
SEEDS = (42, 43, 44)
TRAIN_SENSORS = ("A", "B")
EVAL_SENSORS = ("A", "B")
EXPECTED_FITS = 72
CODE_PATHS = (
    "scripts/run_exp025_pt005_pack_local_source_cv.py",
    "src/torch_native/training.py",
    "src/torch_native/model.py",
    "src/torch_native/normalization.py",
    "src/torch_native/metrics.py",
    "src/torch_native/contracts.py",
    "src/torch_native/dataset.py",
    "src/torch_native/source_plan.py",
    "src/torch_native/preprocessing/pt005_cache_reader.py",
    "src/torch_native/preprocessing/pt005_source_cache.py",
)


class EXP025Error(RuntimeError):
    """Raised when EXP-025 cannot safely resume or continue."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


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
        if getattr(exc, "errno", None) == 3:
            return False
        if getattr(exc, "winerror", None) in {87, 1168}:
            return False
        return True


def acquire_lock(path: Path) -> None:
    payload = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_utc": utc_now(),
    }
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            old_pid = int(old["pid"])
            old_host = str(old["hostname"])
        except Exception as exc:
            raise EXP025Error(f"Cannot validate existing run lock: {path}") from exc
        if old_host != socket.gethostname():
            raise EXP025Error(f"Existing run lock belongs to another host: {old_host}")
        if _pid_is_alive(old_pid):
            raise EXP025Error(f"EXP-025 is already running with PID {old_pid}.")
        path.unlink(missing_ok=True)
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise EXP025Error("Another process acquired the EXP-025 lock.") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())


def load_batch_catalog(
    *,
    cache_dir: Path,
    fingerprint: str,
    tasks: list[dict[str, str]],
    audit_report_path: Path,
) -> tuple[dict[tuple[str, str], Any], dict[str, dict[str, str]]]:
    plans: dict[str, SourceTrainPlan] = {}
    labels_by_pack: dict[str, dict[str, str]] = {}
    for pack in PACKS:
        labels: dict[str, str] = {}
        for task in tasks:
            if task["pack"] == pack and task["sensor"] == "A":
                if task["sample_id"] in DISPUTED_IDS:
                    continue
                labels[task["sample_id"]] = task["class_label"]
        if not labels:
            raise EXP025Error(f"No Source IDs exist in the EXP-025 cohort for {pack}.")
        ids = tuple(sorted(labels))
        plan = SourceTrainPlan(
            pack=pack,
            plan_id=f"EXP025_{pack}_frozen_source_plan",
            train_sample_ids=ids,
            train_class_labels=tuple(labels[sample_id] for sample_id in ids),
            source="exp025_source_manifest",
        )
        plans[pack] = plan
        labels_by_pack[pack] = labels

    batches: dict[tuple[str, str], Any] = {}
    for pack in PACKS:
        for sensor in ("A", "B"):
            loaded = load_pt005_source_train_batch(
                cache_dir,
                plans[pack],
                sensor=sensor,
                expected_run_fingerprint=fingerprint,
                audit_report_path=audit_report_path,
            )
            batches[(pack, sensor)] = loaded.batch
    return batches, labels_by_pack


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, Any]:
    metric = compute_classification_metrics(
        y_true.to(dtype=torch.int64, device="cpu"),
        y_pred.to(dtype=torch.int64, device="cpu"),
        require_all_true_classes=True,
    )
    return {
        "balanced_accuracy": float(metric.balanced_accuracy.item()),
        "accuracy": float(
            torch.diagonal(metric.confusion_matrix).sum().item()
            / metric.confusion_matrix.sum().item()
        ),
        "precision_macro": float(metric.precision_macro.item()),
        "recall_macro": float(metric.recall_macro.item()),
        "per_class_recall": [float(value) for value in metric.per_class_recall.tolist()],
        "per_class_precision": [float(value) for value in metric.per_class_precision.tolist()],
        "confusion_matrix": metric.confusion_matrix.tolist(),
        "class_support": metric.confusion_matrix.sum(dim=1).tolist(),
    }


def fit_one(
    *,
    fold: dict[str, Any],
    pack: str,
    train_sensor: str,
    seed: int,
    batches: dict[tuple[str, str], Any],
    labels_by_pack: dict[str, dict[str, str]],
    preprocessing_version: str,
    run_fingerprint: str,
    torch_threads: int,
) -> dict[str, Any]:
    torch.set_num_threads(torch_threads)
    started = time.perf_counter()
    train_batch = batches[(pack, train_sensor)]
    train_index_by_id = {
        sample_id: index for index, sample_id in enumerate(train_batch.sample_ids)
    }
    train_ids = list(fold["outer_train_ids_by_sensor"][train_sensor])
    missing_train = [sample_id for sample_id in train_ids if sample_id not in train_index_by_id]
    if missing_train:
        raise EXP025Error(
            f"{fold['fold_id']}/{train_sensor}: train cache batch is missing IDs {missing_train[:5]}."
        )
    train_indices = torch.tensor(
        [train_index_by_id[sample_id] for sample_id in train_ids],
        dtype=torch.int64,
    )
    train_x = train_batch.features.index_select(0, train_indices).contiguous()
    train_mask = train_batch.feature_masks.index_select(0, train_indices).contiguous()
    train_y = train_batch.labels.index_select(0, train_indices).contiguous()
    if set(train_y.tolist()) != set(range(7)):
        raise EXP025Error(f"{fold['fold_id']}/{train_sensor}: training labels are incomplete.")

    config = TrainingConfig(
        max_epochs=30,
        batch_size=128,
        learning_rate=0.001,
        weight_decay=0.0001,
        dropout=0.20,
        patience=6,
        min_delta=0.0,
        seed=seed,
    )
    training_result = train_source_model(
        train_x,
        train_y,
        pack=pack,
        class_order=pack_class_order(pack),
        sensor=train_sensor,
        preprocessing_version=preprocessing_version,
        config=config,
        feature_mask=train_mask,
        device="cpu",
    )
    if len(training_result.history) != 30 or training_result.best_epoch != 30:
        raise EXP025Error(
            f"{fold['fold_id']}/{train_sensor}/seed{seed}: training did not run exactly 30 epochs."
        )

    test_ids = list(fold["outer_test_paired_ready_ids"])
    target_predictions: dict[str, Any] = {}
    expected_labels = [labels_by_pack[pack][sample_id] for sample_id in test_ids]

    for eval_sensor in EVAL_SENSORS:
        eval_batch = batches[(pack, eval_sensor)]
        eval_index_by_id = {
            sample_id: index for index, sample_id in enumerate(eval_batch.sample_ids)
        }
        missing_test = [sample_id for sample_id in test_ids if sample_id not in eval_index_by_id]
        if missing_test:
            raise EXP025Error(
                f"{fold['fold_id']}/{eval_sensor}: paired TEST IDs are missing: {missing_test[:5]}."
            )
        test_indices = torch.tensor(
            [eval_index_by_id[sample_id] for sample_id in test_ids],
            dtype=torch.int64,
        )
        test_x_raw = eval_batch.features.index_select(0, test_indices).contiguous()
        test_mask = eval_batch.feature_masks.index_select(0, test_indices).contiguous()
        test_y = eval_batch.labels.index_select(0, test_indices).contiguous()
        labels_from_source_plan = [labels_by_pack[pack][sample_id] for sample_id in test_ids]
        if tuple(labels_from_source_plan) != tuple(
            eval_batch.class_labels[index] for index in test_indices.tolist()
        ):
            raise EXP025Error("Evaluation labels differ from the SourceTrainPlan labels.")
        test_x = apply_normalizer(
            test_x_raw,
            training_result.normalizer,
            feature_mask=test_mask,
        )
        predictions = predict_classes(
            training_result.model,
            test_x,
            feature_mask=test_mask,
        ).to(dtype=torch.int64, device="cpu")
        metrics = metric_payload(test_y, predictions)
        target_predictions[eval_sensor] = {
            "sample_ids": test_ids,
            "true_labels": test_y.tolist(),
            "predicted_labels": predictions.tolist(),
            "metrics": metrics,
        }

    history = [
        {
            "epoch": int(item.epoch),
            "train_loss": float(item.train_loss),
            "validation_balanced_accuracy": (
                None
                if item.validation_balanced_accuracy is None
                else float(item.validation_balanced_accuracy)
            ),
        }
        for item in training_result.history
    ]

    return {
        "schema_version": 1,
        "run_fingerprint": run_fingerprint,
        "fit_id": f"{fold['fold_id']}__train_{train_sensor}__seed_{seed}",
        "pack": pack,
        "fold_id": fold["fold_id"],
        "test_date": fold["test_date"],
        "train_sensor": train_sensor,
        "seed": seed,
        "preprocessing_version": preprocessing_version,
        "architecture": getattr(training_result.model, "architecture", "mask_aware_mlp"),
        "training_config": {
            "max_epochs": config.max_epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "dropout": config.dropout,
            "seed": config.seed,
            "early_stopping": False,
            "validation_used": False,
        },
        "train_sample_count": len(train_ids),
        "train_sample_ids_sha256": canonical_sha256(train_ids),
        "train_class_counts": dict(sorted(Counter(train_batch.class_labels[i] for i in train_indices.tolist()).items())),
        "test_sample_count": len(test_ids),
        "test_sample_ids_sha256": canonical_sha256(test_ids),
        "train_loss_final": history[-1]["train_loss"],
        "epochs_completed": len(history),
        "best_epoch": training_result.best_epoch,
        "training_history": history,
        "predictions_by_eval_sensor": target_predictions,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "completed_utc": utc_now(),
        "target_access": "none",
    }


def load_reusable_fit(path: Path, *, run_fingerprint: str, fit_id: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("run_fingerprint") != run_fingerprint or result.get("fit_id") != fit_id:
            return None
        if result.get("epochs_completed") != 30 or result.get("target_access") != "none":
            return None
        predictions = result.get("predictions_by_eval_sensor")
        if not isinstance(predictions, dict) or set(predictions) != {"A", "B"}:
            return None
        counts = {
            len(predictions[sensor].get("sample_ids", []))
            for sensor in ("A", "B")
        }
        if len(counts) != 1 or next(iter(counts), 0) < 7:
            return None
        for sensor in ("A", "B"):
            row = predictions[sensor]
            if not (
                len(row.get("sample_ids", []))
                == len(row.get("true_labels", []))
                == len(row.get("predicted_labels", []))
            ):
                return None
            if len(set(row["sample_ids"])) != len(row["sample_ids"]):
                return None
            if set(row["true_labels"]) != set(range(7)):
                return None
        return result
    except Exception:
        return None


def aggregate_results(
    fit_results: list[dict[str, Any]],
    preflight: dict[str, Any],
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str, int], dict[str, list[Any]]] = defaultdict(
        lambda: {"sample_ids": [], "y_true": [], "y_pred": [], "folds": []}
    )
    fold_metrics: list[dict[str, Any]] = []
    for fit in fit_results:
        for eval_sensor, prediction in fit["predictions_by_eval_sensor"].items():
            key = (
                fit["pack"],
                fit["train_sensor"],
                eval_sensor,
                int(fit["seed"]),
            )
            group = grouped[key]
            group["sample_ids"].extend(prediction["sample_ids"])
            group["y_true"].extend(prediction["true_labels"])
            group["y_pred"].extend(prediction["predicted_labels"])
            group["folds"].append(fit["fold_id"])
            fold_metrics.append({
                "pack": fit["pack"],
                "fold_id": fit["fold_id"],
                "test_date": fit["test_date"],
                "train_sensor": fit["train_sensor"],
                "eval_sensor": eval_sensor,
                "mode": "same_sensor" if fit["train_sensor"] == eval_sensor else "cross_sensor",
                "seed": fit["seed"],
                "sample_count": len(prediction["sample_ids"]),
                **prediction["metrics"],
            })

    aggregate_rows: list[dict[str, Any]] = []
    for (pack, train_sensor, eval_sensor, seed), values in sorted(grouped.items()):
        sample_ids = values["sample_ids"]
        if len(sample_ids) != len(set(sample_ids)):
            raise EXP025Error(
                f"OOF duplication detected for {pack}/{train_sensor}->{eval_sensor}/seed{seed}."
            )
        expected_ids = {
            sample_id
            for fold in preflight["folds"]
            if fold["pack"] == pack
            for sample_id in fold["outer_test_paired_ready_ids"]
        }
        if set(sample_ids) != expected_ids:
            missing = sorted(expected_ids - set(sample_ids))
            extra = sorted(set(sample_ids) - expected_ids)
            raise EXP025Error(
                f"OOF coverage mismatch for {pack}/{train_sensor}->{eval_sensor}/seed{seed}: "
                f"missing={missing[:5]}, extra={extra[:5]}."
            )
        y_true = torch.tensor(values["y_true"], dtype=torch.int64)
        y_pred = torch.tensor(values["y_pred"], dtype=torch.int64)
        metrics = metric_payload(y_true, y_pred)
        aggregate_rows.append({
            "pack": pack,
            "train_sensor": train_sensor,
            "eval_sensor": eval_sensor,
            "mode": "same_sensor" if train_sensor == eval_sensor else "cross_sensor",
            "seed": seed,
            "outer_folds": len(values["folds"]),
            "oof_sample_count": len(sample_ids),
            **metrics,
        })

    cross_values = [
        row["balanced_accuracy"]
        for row in aggregate_rows
        if row["mode"] == "cross_sensor"
    ]
    same_values = [
        row["balanced_accuracy"]
        for row in aggregate_rows
        if row["mode"] == "same_sensor"
    ]
    cross_by_pack: dict[str, float] = {}
    for pack in PACKS:
        values = [
            row["balanced_accuracy"]
            for row in aggregate_rows
            if row["pack"] == pack and row["mode"] == "cross_sensor"
        ]
        cross_by_pack[pack] = sum(values) / len(values) if values else float("nan")

    return {
        "schema_version": 1,
        "experiment": "EXP-025",
        "run_status": "complete",
        "preflight_success": True,
        "target_access": "none",
        "training_scope": "Source only; one Pack and one training sensor per fit",
        "planned_fits": EXPECTED_FITS,
        "completed_fits": len(fit_results),
        "oof_prediction_sets": len(fold_metrics),
        "aggregate_oof_rows": aggregate_rows,
        "fold_metric_rows": fold_metrics,
        "equal_weight_cross_sensor_bacc_mean": (
            sum(cross_values) / len(cross_values) if cross_values else None
        ),
        "equal_weight_same_sensor_bacc_mean": (
            sum(same_values) / len(same_values) if same_values else None
        ),
        "equal_weight_cross_sensor_bacc_by_pack": cross_by_pack,
        "interpretation_guard": (
            "These are pack-local, date-held-out Source-domain metrics; they are not Target BACC "
            "and do not establish Q40 physical-cycle compliance."
        ),
        "completed_utc": utc_now(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, default=ROOT / "reports/exp025_pt005_pack_local_source_cv_20261225/preflight.json")
    parser.add_argument("--preregistration", type=Path, default=ROOT / "docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md")
    parser.add_argument("--integrity-audit", type=Path, default=ROOT / "reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=ROOT / "reports/exp025_pt005_pack_local_source_cv_20261225/summary.json")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--max-fits", type=int, default=0, help="Bounded engineering run; 0 means all 72 preregistered fits.")
    args = parser.parse_args()

    try:
        if not 1 <= args.torch_threads <= 8:
            raise ValueError("--torch-threads must be from 1 to 8.")
        if args.max_fits < 0:
            raise ValueError("--max-fits cannot be negative.")

        cache_dir = args.cache_dir.expanduser().resolve()
        preflight_path = args.preflight.expanduser().resolve()
        preregistration_path = args.preregistration.expanduser().resolve()
        audit_path = args.integrity_audit.expanduser().resolve()
        summary_path = args.summary.expanduser().resolve()
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        preregistration_sha = sha256_file(preregistration_path)
        preflight_sha = sha256_file(preflight_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        cache_manifest = json.loads((cache_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cache_fingerprint = str(cache_manifest.get("run_fingerprint", ""))

        if preflight.get("success") is not True:
            raise EXP025Error("A successful preflight is required before training.")
        if preflight.get("training_performed") is not False or preflight.get("target_access") != "none":
            raise EXP025Error("Preflight provenance violates the Source-only/no-training contract.")
        if preflight.get("preregistration_sha256") != preregistration_sha:
            raise EXP025Error("Preregistration SHA-256 differs from the frozen preflight.")
        if preflight.get("run_fingerprint") != cache_fingerprint:
            raise EXP025Error("Preflight and PT-005 cache fingerprints differ.")
        if audit.get("success") is not True or audit.get("run_fingerprint") != cache_fingerprint:
            raise EXP025Error("A successful matching PT-005 integrity audit is required.")
        if len(preflight.get("folds", [])) != 12:
            raise EXP025Error("EXP-025 requires exactly 12 preflighted outer date folds.")

        data_root = discover_data_root()
        tasks = build_source_file_tasks(
            repo_root=ROOT,
            data_root=data_root,
            manifest_path=ROOT / "reports/competition_transfer_7class/measurement_manifest.csv",
            protocol_path=ROOT / "configs/competition_transfer_protocol.json",
        )
        batches, labels_by_pack = load_batch_catalog(
            cache_dir=cache_dir,
            fingerprint=cache_fingerprint,
            tasks=tasks,
            audit_report_path=audit_path,
        )

        code_hashes = {
            relative: sha256_file(ROOT / relative)
            for relative in CODE_PATHS
        }
        config_payload = {
            "architecture": "mlp_7000_128_64_7_gelu_mask_aware",
            "max_epochs": 30,
            "batch_size": 128,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "dropout": 0.20,
            "seeds": list(SEEDS),
            "train_sensors": list(TRAIN_SENSORS),
            "eval_sensors": list(EVAL_SENSORS),
            "torch_threads": args.torch_threads,
            "device": "cpu",
        }
        run_components = {
            "experiment": "EXP-025",
            "pt005_cache_fingerprint": cache_fingerprint,
            "preregistration_sha256": preregistration_sha,
            "preflight_sha256": preflight_sha,
            "integrity_audit_sha256": sha256_file(audit_path),
            "training_config": config_payload,
            "code_sha256": code_hashes,
            "python_version": sys.version,
            "torch_version": torch.__version__,
        }
        run_fingerprint = canonical_sha256(run_components)
        if args.output_root is not None:
            output_root = args.output_root.expanduser().resolve()
        else:
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                output_root = Path(local_app_data) / "mox_exp025_pt005_source_cv"
            else:
                output_root = Path.home() / "AppData" / "Local" / "mox_exp025_pt005_source_cv"
        output_dir = output_root / run_fingerprint[:16]
        fits_dir = output_dir / "fits"
        fits_dir.mkdir(parents=True, exist_ok=True)
        run_manifest_path = output_dir / "run_manifest.json"
        if run_manifest_path.exists():
            old = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            if old.get("run_fingerprint") != run_fingerprint:
                raise EXP025Error("Existing output folder belongs to a different EXP-025 run.")
        else:
            atomic_write_json(run_manifest_path, {
                "schema_version": 1,
                "run_fingerprint": run_fingerprint,
                "run_components": run_components,
                "preflight_path": str(preflight_path),
                "preflight_fold_definition_sha256": preflight["fold_definition_sha256"],
                "planned_fits": EXPECTED_FITS,
                "scope": "Source only; pack isolated; date held out; paired cross-sensor OOF",
                "target_access": "none",
                "created_utc": utc_now(),
            })

        lock_path = output_dir / ".run.lock"
        acquire_lock(lock_path)
        try:
            fit_specs = [
                (fold, pack, train_sensor, seed)
                for pack in PACKS
                for fold in preflight["folds"]
                if fold["pack"] == pack
                for train_sensor in TRAIN_SENSORS
                for seed in SEEDS
            ]
            if len(fit_specs) != EXPECTED_FITS:
                raise EXP025Error(f"Expected {EXPECTED_FITS} fit specs, got {len(fit_specs)}.")

            completed: list[dict[str, Any]] = []
            rebuilt_or_reused: list[dict[str, str]] = []
            started_all = time.perf_counter()
            newly_run = 0

            for index, (fold, pack, train_sensor, seed) in enumerate(fit_specs, start=1):
                fit_id = f"{fold['fold_id']}__train_{train_sensor}__seed_{seed}"
                fit_path = fits_dir / f"{fit_id}.json"
                existing = load_reusable_fit(
                    fit_path,
                    run_fingerprint=run_fingerprint,
                    fit_id=fit_id,
                )
                if existing is not None:
                    result = existing
                    state = "reused"
                else:
                    result = fit_one(
                        fold=fold,
                        pack=pack,
                        train_sensor=train_sensor,
                        seed=seed,
                        batches=batches,
                        labels_by_pack=labels_by_pack,
                        preprocessing_version=str(preflight["pt005_config_fingerprint"]),
                        run_fingerprint=run_fingerprint,
                        torch_threads=args.torch_threads,
                    )
                    atomic_write_json(fit_path, result)
                    state = "built"
                    newly_run += 1

                completed.append(result)
                rebuilt_or_reused.append({"fit_id": fit_id, "status": state})
                atomic_write_json(output_dir / "progress.json", {
                    "run_fingerprint": run_fingerprint,
                    "planned_fits": EXPECTED_FITS,
                    "completed_fits": len(completed),
                    "newly_run_this_invocation": newly_run,
                    "reused_this_invocation": sum(
                        1 for row in rebuilt_or_reused if row["status"] == "reused"
                    ),
                    "remaining_fits": EXPECTED_FITS - len(completed),
                    "last_fit_id": fit_id,
                    "last_fit_status": state,
                    "last_fit_elapsed_s": result.get("elapsed_s"),
                    "elapsed_s_this_invocation": round(time.perf_counter() - started_all, 3),
                    "phase": "training" if len(completed) < EXPECTED_FITS else "aggregation",
                    "updated_utc": utc_now(),
                })
                print(
                    f"EXP-025 {len(completed)}/{EXPECTED_FITS}: {fit_id} "
                    f"({state}; {result.get('elapsed_s')}s)",
                    flush=True,
                )
                if args.max_fits and newly_run >= args.max_fits:
                    break

            if len(completed) < EXPECTED_FITS:
                print(json.dumps({
                    "run_fingerprint": run_fingerprint,
                    "output_dir": str(output_dir),
                    "completed_fits": len(completed),
                    "planned_fits": EXPECTED_FITS,
                    "newly_run_this_invocation": newly_run,
                    "status": "partial_resumable",
                    "next_command": (
                        f"python scripts/run_exp025_pt005_pack_local_source_cv.py "
                        f"--cache-dir {cache_dir} --torch-threads {args.torch_threads}"
                    ),
                }, ensure_ascii=False, indent=2), flush=True)
                return 0

            completed.sort(key=lambda row: row["fit_id"])
            summary = aggregate_results(completed, preflight)
            summary.update({
                "run_fingerprint": run_fingerprint,
                "run_components": run_components,
                "cache_dir": str(cache_dir),
                "local_output_dir": str(output_dir),
                "newly_run_this_invocation": newly_run,
                "reused_this_invocation": sum(
                    1 for row in rebuilt_or_reused if row["status"] == "reused"
                ),
                "preflight_report": str(preflight_path),
                "preregistration": str(preregistration_path),
                "preregistration_sha256": preregistration_sha,
                "preflight_sha256": preflight_sha,
                "fold_definition_sha256": preflight["fold_definition_sha256"],
                "target_access": "none",
                "training_performed": True,
            })
            atomic_write_json(output_dir / "final_summary.json", summary)
            atomic_write_json(output_dir / "progress.json", {
                **summary,
                "phase": "complete",
                "updated_utc": utc_now(),
            })
            atomic_write_json(summary_path, summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
            print(f"summary_report: {summary_path}", flush=True)
            return 0
        finally:
            lock_path.unlink(missing_ok=True)
    except Exception as exc:
        print(f"EXP-025 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
