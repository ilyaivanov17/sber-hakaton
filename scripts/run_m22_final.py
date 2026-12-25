#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M22 final source-only refit and strict zero-shot target evaluation, gated by nested Source CV and independent audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import CLASS_NAMES
from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURE_SCHEMA_VERSION,
    HUMIDITY_FEATURES,
    humidity_usable,
    humidity_values_from_row,
    validate_humidity_feature_schema,
)
from src.torch_native.m22_pack_class_balanced_loss import (
    M22_ALPHA,
    M22_ARCHITECTURE,
    M22_CHECKPOINT_SCHEMA,
    M22_OBJECTIVE,
    M22Model,
    M22Result,
    predict_m22,
    train_m22,
    validate_m22_checkpoint_metadata,
)
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.normalization import NormalizerState
from src.torch_native.nested_source_cv import (
    FIXED_EPOCH_FALLBACK,
    NESTED_SOURCE_CV_PROTOCOL,
    select_refit_epoch,
)

OUT_DEFAULT = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225"
M13_DEFAULT = ROOT / "artifacts/m13_nested_source_cv_20261224"
M18_DEFAULT = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
DIRECTIONS = ("A_to_B", "B_to_A")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SEEDS = (42, 43, 44)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def append_progress(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location(
        "m13_m22_final", ROOT / "scripts/run_m13_multipack_source_training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def humv(row):
    return humidity_values_from_row(row)


def usable(row):
    return bool(
        humidity_usable(
            bool(int(float(row.get("humidity_available", 0) or 0))),
            float(row.get("h_reliability", 0) or 0),
        )
    )


def fallback_prediction(candidate_prediction, m13_prediction, humidity_is_usable):
    return candidate_prediction if humidity_is_usable else m13_prediction


def read_humidity_subset(path: Path, wanted_keys):
    wanted = set(wanted_keys)
    found = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["sample_id"], row["sensor"])
            if key in wanted:
                if key in found:
                    raise RuntimeError(f"Duplicate M18 humidity row: {key}")
                found[key] = row
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(
            f"M22 humidity CSV missing {len(missing)} rows; examples={sorted(missing)[:5]}"
        )
    return found


def classification_metrics(y_true, y_pred):
    metrics = compute_classification_metrics(y_true, y_pred)
    precision = metrics.per_class_precision.double()
    recall = metrics.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = metrics.confusion_matrix.sum(dim=1).double()
    confusion = metrics.confusion_matrix.tolist()
    total = sum(sum(row) for row in confusion)
    return {
        "balanced_accuracy": round(float(metrics.balanced_accuracy.item()), 6),
        "accuracy": round(
            sum(confusion[index][index] for index in range(7)) / total, 6
        ) if total else 0.0,
        "macro_f1": round(float(f1.mean().item()), 6),
        "per_class_recall": [round(float(value), 6) for value in recall.tolist()],
        "per_class_f1": [round(float(value), 6) for value in f1.tolist()],
        "per_class_support": [int(value) for value in support.tolist()],
        "confusion_matrix": [[int(value) for value in row] for row in confusion],
    }


def aggregate(rows):
    if not rows:
        raise RuntimeError("Cannot aggregate an empty metric matrix.")
    recalls = [json.loads(row["per_class_recall"]) if isinstance(row["per_class_recall"], str)
               else row["per_class_recall"] for row in rows]
    f1s = [json.loads(row["per_class_f1"]) if isinstance(row["per_class_f1"], str)
           else row["per_class_f1"] for row in rows]
    confusion = [[0] * 7 for _ in range(7)]
    for row in rows:
        matrix = json.loads(row["confusion_matrix"]) if isinstance(row["confusion_matrix"], str) else row["confusion_matrix"]
        for i in range(7):
            for j in range(7):
                confusion[i][j] += int(matrix[i][j])
    bacc = [float(row["balanced_accuracy"]) for row in rows]
    return {
        "n_runs": len(rows),
        "mean_bacc": round(sum(bacc) / len(bacc), 6),
        "std_bacc": round((sum((value - sum(bacc) / len(bacc)) ** 2 for value in bacc) / len(bacc)) ** 0.5, 6),
        "mean_accuracy": round(sum(float(row["accuracy"]) for row in rows) / len(rows), 6),
        "mean_macro_f1": round(sum(float(row["macro_f1"]) for row in rows) / len(rows), 6),
        "mean_per_class_recall": [round(sum(column) / len(rows), 6) for column in zip(*recalls)],
        "mean_per_class_f1": [round(sum(column) / len(rows), 6) for column in zip(*f1s)],
        "confusion_matrix_sum": confusion,
        "support_sum": [sum(confusion[i]) for i in range(7)],
    }


def score_predictions(rows, target_labels, cohorts, model_name):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["pack"], row["direction"], int(row["seed"]))][row["sample_id"]] = row["predicted_class"]
    scored = []
    for (pack, direction, seed), prediction_map in sorted(grouped.items()):
        ids = cohorts[(pack, direction)]["eval_ids"]
        if set(prediction_map) != set(ids):
            raise RuntimeError(f"Target prediction IDs mismatch for {model_name} {pack} {direction} seed {seed}")
        y_true = torch.tensor(
            [target_labels[(pack, direction, sample_id)] for sample_id in ids],
            dtype=torch.long,
        )
        y_pred = torch.tensor(
            [CLASS_NAMES.index(prediction_map[sample_id]) for sample_id in ids],
            dtype=torch.long,
        )
        scored.append({
            "model": model_name,
            "pack": pack,
            "direction": direction,
            "target_sensor": direction.split("_")[2],
            "mode": "M0",
            "checkpoint_seed": seed,
            "n": len(ids),
            **classification_metrics(y_true, y_pred),
        })
    return scored


def group_means(rows, key_fn):
    result = {}
    for key in sorted({key_fn(row) for row in rows}):
        selected = [row for row in rows if key_fn(row) == key]
        result[str(key)] = round(
            sum(float(row["balanced_accuracy"]) for row in selected) / len(selected), 6
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT_DEFAULT))
    parser.add_argument("--m13-out", default=str(M13_DEFAULT))
    parser.add_argument("--m18-out", default=str(M18_DEFAULT))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true", help="Validate inputs without training or target-feature inference.")
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    m13_out = Path(args.m13_out).resolve()
    m18_out = Path(args.m18_out).resolve()
    config_path = ROOT / "configs/m22_pack_class_balanced_loss.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    progress = out / "m22_final_progress.jsonl"
    source_gate_path = out / "source_gate/source_gate.json"
    h_gate_path = out / "source_gate/h_signal_gate.json"
    audit_path = out / "source_cv/INDEPENDENT_AUDIT.json"
    source_gate = json.loads(source_gate_path.read_text(encoding="utf-8"))
    h_gate = json.loads(h_gate_path.read_text(encoding="utf-8"))
    integrity_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # Hard stop before loading target data unless both independently produced
    # source gates and the post-run integrity audit are complete and passing.
    if (
        source_gate.get("pass") is not True
        or source_gate.get("target_inference_authorized") is not True
        or source_gate.get("target_used") is not False
        or h_gate.get("pass") is not True
        or h_gate.get("target_used") is not False
        or integrity_audit.get("status") != "PASS"
    ):
        decision = {
            "stage": "M22_FINAL",
            "status": "NO_GO_SOURCE_GATE",
            "reason": "M22 source gate, all-source H gate, or independent integrity audit failed.",
            "source_gate_pass": source_gate.get("pass"),
            "h_signal_gate_pass": h_gate.get("pass"),
            "integrity_audit_status": integrity_audit.get("status"),
            "target_models_trained": 0,
            "target_inference_performed": False,
            "target_labels_loaded": False,
            "research_go": False,
            "production_go": False,
        }
        write_json(out / "go_no_go_decision.json", decision)
        write_json(out / "audit_summary.json", decision)
        print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
        return 0

    # Validate experiment inputs, M13 post-hash baseline and M18 target comparator.
    m13_prediction_path = m13_out / "predictions/m13_predictions_fixed.csv"
    m13_label_audit_path = m13_out / "predictions/m13_target_label_access_audit.json"
    if not m13_prediction_path.is_file() or not m13_label_audit_path.is_file():
        raise RuntimeError("M22 Final requires the fixed M13 predictions and label-access audit.")
    m13_label_audit = json.loads(m13_label_audit_path.read_text(encoding="utf-8"))
    if (
        m13_label_audit.get("target_labels_loaded_after_prediction_hash") is not True
        or m13_label_audit.get("prediction_sha256") != sha256(m13_prediction_path)
    ):
        raise RuntimeError("M13 target prediction hash / post-hash label audit mismatch.")

    m13_nested_plan_path = m13_out / "source_cv/nested_cv_plan.json"
    m13_nested_plan = json.loads(m13_nested_plan_path.read_text(encoding="utf-8"))
    if (
        m13_nested_plan.get("protocol_version") != NESTED_SOURCE_CV_PROTOCOL
        or m13_nested_plan.get("run_mode") != "full"
        or int(m13_nested_plan.get("expected_metric_rows", 0)) != 72
    ):
        raise RuntimeError("M22 Final requires a full, corrected M13 nested Source CV plan.")

    m22_source_metrics = read_csv(out / "source_cv/m22_source_cv_metrics.csv")
    if len(m22_source_metrics) != 72 or any(
        row.get("nested_cv_protocol") != NESTED_SOURCE_CV_PROTOCOL
        or str(row.get("outer_test_used_for_selection", "")).casefold() != "false"
        for row in m22_source_metrics
    ):
        raise RuntimeError("M22 Final requires 72 valid source-only M22 outer folds.")

    m18_metrics_path = m18_out / "metrics/m18_target_run_metrics.csv"
    m18_audit_path = m18_out / "audit_summary.json"
    if not m18_metrics_path.is_file() or not m18_audit_path.is_file():
        raise RuntimeError("M22 target comparison requires the completed M18 target reference.")
    m18_audit = json.loads(m18_audit_path.read_text(encoding="utf-8"))
    if m18_audit.get("status") != "COMPLETE" or m18_audit.get("research_go") is not True:
        raise RuntimeError("M22 target comparison refuses an unvalidated M18 reference.")
    m18_target_metrics = [
        row for row in read_csv(m18_metrics_path)
        if row.get("mode") == "M0"
    ]
    expected_metric_keys = {
        (pack, direction, seed)
        for pack in PACKS for direction in DIRECTIONS for seed in SEEDS
    }
    def metric_keys(rows):
        return {
            (row["pack"], row["direction"], int(row.get("checkpoint_seed", row.get("seed", 0))))
            for row in rows
        }
    if len(m18_target_metrics) != 24 or metric_keys(m18_target_metrics) != expected_metric_keys:
        raise RuntimeError("M18 target baseline must have exactly the same 24 Pack/direction/seed contexts.")

    humidity_csv = m18_out / "humidity/humidity_features.csv"
    humidity_schema = m18_out / "humidity/humidity_feature_definitions.json"
    declared_humidity_hash = config["feature_contract"]["humidity_features_csv_sha256"]
    humidity_hash = sha256(humidity_csv)
    if humidity_hash != declared_humidity_hash:
        raise RuntimeError("M22 Final humidity CSV differs from the predeclared M18 source input.")
    validate_humidity_feature_schema(json.loads(humidity_schema.read_text(encoding="utf-8")))

    if args.preflight_only:
        m13 = m13_module()
        batches, exclusions, protocol = m13.load_pooled_source()
        source_counts = {
            sensor: sum(
                len(batches[(pack, sensor)]["batch"].sample_ids)
                for pack in PACKS if (pack, sensor) in batches
            )
            for sensor in ("A", "B")
        }
        eval_ids = m13.read_eval_ids_only(P5_EVAL)
        if len(eval_ids) != 5154:
            raise RuntimeError(f"M22 Final preflight expected 5154 label-free evaluation IDs, got {len(eval_ids)}.")
        report = {
            "stage": "M22_FINAL_PREFLIGHT",
            "status": "PASS",
            "source_gate_pass": True,
            "integrity_audit_status": integrity_audit.get("status"),
            "source_metrics_rows": len(m22_source_metrics),
            "M18_target_baseline_rows": len(m18_target_metrics),
            "source_samples": source_counts,
            "humidity_features_sha256": humidity_hash,
            "humidity_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
            "evaluation_ids_only": len(eval_ids),
            "target_labels_loaded": False,
            "target_features_opened": False,
            "training_started": False,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0

    # Derive final epochs only from nested inner-validation-selected outer refit
    # epochs. No outer-test metric and no target metric enters this selection.
    min_h_gate_folds = int(source_gate["minimum_h_gate_pass_folds_per_direction"])
    if any(int(source_gate["h_gate_pass_fold_counts"].get(direction, 0)) < min_h_gate_folds
           for direction in DIRECTIONS):
        raise RuntimeError("M22 outer TRAIN H-signal gate coverage is below protocol minimum.")
    final_epochs = {}
    final_epoch_meta = {}
    for direction in DIRECTIONS:
        for seed in SEEDS:
            eligible = [
                row for row in m22_source_metrics
                if row["direction"] == direction
                and int(row["seed"]) == seed
                and str(row.get("outer_train_h_signal_gate_pass", "")).casefold() == "true"
                and row.get("refit_epochs") not in ("", None)
            ]
            folds = sorted({row["fold_id"] for row in eligible})
            if len(folds) < min_h_gate_folds:
                raise RuntimeError(
                    f"Insufficient source epoch evidence for {direction} seed {seed}: {len(folds)} folds."
                )
            epochs = [int(row["refit_epochs"]) for row in eligible]
            selected, method = select_refit_epoch(epochs, fallback_epochs=FIXED_EPOCH_FALLBACK)
            final_epochs[(direction, seed)] = selected
            final_epoch_meta[(direction, seed)] = {
                "selected_epochs": selected,
                "selection_method": method,
                "outer_fold_refit_epochs": epochs,
                "outer_folds_used": folds,
                "selection_source": "source nested inner validation only",
            }
    write_json(out / "source_cv/m22_final_refit_epochs.json", {
        f"{direction}|seed{seed}": meta
        for (direction, seed), meta in sorted(final_epoch_meta.items())
    })

    # Fit six final M22 models using source sensors only.
    m13 = m13_module()
    batches, exclusions, source_protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([
            batches[(pack, sensor)] for pack in PACKS if (pack, sensor) in batches
        ])
    wanted_source_keys = {
        (sample_id, direction.split("_")[0])
        for direction, data in pooled.items()
        for sample_id in data["sample_ids"]
    }
    source_humidity = read_humidity_subset(humidity_csv, wanted_source_keys)

    for folder in ("checkpoints", "train_logs", "predictions", "metrics", "evaluation", "environment"):
        (out / folder).mkdir(parents=True, exist_ok=True)

    models = {}
    checkpoint_rows = []
    histories = {}
    for direction in DIRECTIONS:
        data = pooled[direction]
        sensor = direction.split("_")[0]
        humidity_rows = [
            humv(source_humidity[(sample_id, sensor)])
            for sample_id in data["sample_ids"]
        ]
        for seed in SEEDS:
            t0 = time.perf_counter()
            selected_epochs = final_epochs[(direction, seed)]
            epoch_meta = final_epoch_meta[(direction, seed)]
            checkpoint_path = out / f"checkpoints/M22_{direction}_seed{seed}.pt"
            existing_manifest_path = out / "checkpoints/m22_target_checkpoints.csv"
            existing_manifest = read_csv(existing_manifest_path) if existing_manifest_path.is_file() else []
            existing_rows = [
                row for row in existing_manifest
                if row.get("direction") == direction and int(row.get("seed", -1)) == seed
            ]
            if checkpoint_path.is_file() and len(existing_rows) == 1:
                saved_row = existing_rows[0]
                observed_hash = sha256(checkpoint_path)
                if observed_hash != saved_row.get("checkpoint_sha256"):
                    raise RuntimeError(f"Existing M22 checkpoint hash mismatch: {checkpoint_path}")
                saved_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                validate_m22_checkpoint_metadata(saved_checkpoint)
                training_config = saved_checkpoint.get("training_config", {})
                if (
                    saved_checkpoint.get("direction") != direction
                    or int(saved_checkpoint.get("seed", -1)) != seed
                    or int(saved_checkpoint.get("source_n", -1)) != int(data["labels"].numel())
                    or int(training_config.get("max_epochs", -1)) != selected_epochs
                    or int(training_config.get("seed", -1)) != seed
                    or training_config.get("epoch_selection_method") != epoch_meta["selection_method"]
                    or training_config.get("outer_folds_used") != epoch_meta["outer_folds_used"]
                    or training_config.get("outer_fold_refit_epochs") != epoch_meta["outer_fold_refit_epochs"]
                    or float(training_config.get("pack_balance_alpha", -1)) != M22_ALPHA
                    or training_config.get("training_objective") != M22_OBJECTIVE
                ):
                    raise RuntimeError(f"Existing M22 checkpoint does not match frozen final-refit contract: {checkpoint_path}")
                saved_model = M22Model(dropout=0.2)
                saved_model.load_state_dict(saved_checkpoint["model_state"])
                saved_model.eval()
                ns = saved_checkpoint["normalizer_state"]
                saved_result = M22Result(
                    model=saved_model,
                    normalizer=NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"]),
                    hum_means=saved_checkpoint["humidity_means"].tolist(),
                    hum_scales=saved_checkpoint["humidity_scales"].tolist(),
                    history=saved_checkpoint["history"],
                    best_epoch=int(saved_checkpoint["best_epoch"]),
                    best_validation_balanced_accuracy=saved_checkpoint["best_validation_balanced_accuracy"],
                    best_validation_predictions=saved_checkpoint.get("best_validation_predictions"),
                    best_validation_gate_values=saved_checkpoint.get("best_validation_gate_values"),
                    best_validation_metrics=saved_checkpoint.get("best_validation_metrics"),
                    train_weight_diagnostics=saved_checkpoint["train_weight_diagnostics"],
                )
                models[(direction, seed)] = saved_result
                histories[(direction, seed)] = saved_result.history
                checkpoint_rows.append({**saved_row, "checkpoint_sha256": observed_hash})
                print(f"reused verified final checkpoint {direction} seed{seed}; no retraining", flush=True)
                continue
            source_pack_ids = [
                data["group_keys"][index][0]
                for index in range(len(data["sample_ids"]))
            ]
            result = train_m22(
                data["features"], data["labels"], data["masks"], humidity_rows,
                source_pack_ids, alpha=M22_ALPHA,
                seed=seed, max_epochs=selected_epochs, batch_size=128,
                lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None,
            )
            checkpoint = {
                "schema": M22_CHECKPOINT_SCHEMA,
                "humidity_feature_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
                "architecture": M22_ARCHITECTURE,
                "training_objective": M22_OBJECTIVE,
                "pack_balance_alpha": M22_ALPHA,
                "direction": direction,
                "source_sensor": sensor,
                "target_sensor": direction.split("_")[2],
                "seed": seed,
                "humidity_features": HUMIDITY_FEATURES,
                "train_weight_diagnostics": result.train_weight_diagnostics,
                "best_validation_predictions": result.best_validation_predictions,
                "best_validation_gate_values": result.best_validation_gate_values,
                "best_validation_metrics": result.best_validation_metrics,
                "model_state": {
                    key: value.detach().cpu().clone()
                    for key, value in result.model.state_dict().items()
                },
                "normalizer_state": {
                    "means": result.normalizer.means.cpu(),
                    "scales": result.normalizer.scales.cpu(),
                    "valid_counts": result.normalizer.valid_counts.cpu(),
                },
                "humidity_means": torch.tensor(result.hum_means, dtype=torch.float32),
                "humidity_scales": torch.tensor(result.hum_scales, dtype=torch.float32),
                "training_config": {
                    "max_epochs": selected_epochs,
                    "batch_size": 128,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0001,
                    "dropout": 0.2,
                    "patience": 6,
                    "seed": seed,
                    "training_objective": M22_OBJECTIVE,
                    "pack_balance_alpha": M22_ALPHA,
                    "epoch_selection_method": epoch_meta["selection_method"],
                    "outer_folds_used": epoch_meta["outer_folds_used"],
                    "outer_fold_refit_epochs": epoch_meta["outer_fold_refit_epochs"],
                },
                "history": result.history,
                "best_epoch": result.best_epoch,
                "best_validation_balanced_accuracy": result.best_validation_balanced_accuracy,
                "source_n": int(data["labels"].numel()),
                "preprocessing_version": "pooled:pt004_provisional_pipeline_v1:6c55bad8b1480dee|Pack_4:394fc1d76feeed76",
            }
            checkpoint_path = out / f"checkpoints/M22_{direction}_seed{seed}.pt"
            torch.save(checkpoint, checkpoint_path)
            validate_m22_checkpoint_metadata(checkpoint)
            models[(direction, seed)] = result
            histories[(direction, seed)] = result.history
            checkpoint_rows.append({
                "direction": direction,
                "source_sensor": sensor,
                "target_sensor": direction.split("_")[2],
                "seed": seed,
                "n_source": int(data["labels"].numel()),
                "epochs_run": len(result.history),
                "selected_final_refit_epochs": selected_epochs,
                "final_epoch_selection_method": epoch_meta["selection_method"],
                "final_train_loss": result.history[-1]["train_loss"],
                "final_train_mean_gate": result.history[-1]["train_mean_gate"],
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": sha256(checkpoint_path),
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            })
            print(
                f"final model {direction} seed{seed} completed in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    write_csv(out / "checkpoints/m22_target_checkpoints.csv", checkpoint_rows)
    write_json(out / "checkpoints/m22_target_checkpoints.json", {"entries": checkpoint_rows})
    write_json(out / "train_logs/m22_target_training_history.json", {
        f"{direction}_seed{seed}": history
        for (direction, seed), history in histories.items()
    })
    append_progress(progress, {"stage": "final_training", "timestamp": now(), "models": 6, "status": "completed"})
    checkpoint_hash_audit = [
        {"checkpoint_path": row["checkpoint_path"],
         "expected_sha256": row["checkpoint_sha256"],
         "observed_sha256": sha256(Path(row["checkpoint_path"])),
         "match": sha256(Path(row["checkpoint_path"])) == row["checkpoint_sha256"]}
        for row in checkpoint_rows
    ]
    if len(checkpoint_hash_audit) != 6 or not all(row["match"] for row in checkpoint_hash_audit):
        raise RuntimeError("M22 checkpoint SHA-256 verification failed before target feature access.")
    write_json(out / "checkpoints/m22_checkpoint_hash_audit.json", {
        "all_six_checkpoints_verified_before_target_features": True,
        "target_features_opened": False,
        "target_labels_loaded": False,
        "entries": checkpoint_hash_audit,
    })

    # Obtain evaluation IDs and target features only after all source-only fits.
    eval_rows = m13.read_eval_ids_only(P5_EVAL)
    if len(eval_rows) != 5154:
        raise RuntimeError(f"Expected 5154 evaluation IDs, got {len(eval_rows)}.")
    expected_target_keys = {
        (row["pack"], row["direction"], row["sample_id"])
        for row in eval_rows
    }
    cohorts = m13.target_cohorts()  # explicitly label-free; no target class values returned
    cohort_keys = {
        (pack, direction, sample_id)
        for (pack, direction), cohort in cohorts.items()
        for sample_id in cohort["eval_ids"]
    }
    if cohort_keys != expected_target_keys:
        raise RuntimeError("M22 target feature cohort IDs do not match the label-free P5 evaluation IDs.")

    wanted_target_keys = {
        (sample_id, direction.split("_")[2])
        for (_pack, direction), cohort in cohorts.items()
        for sample_id in cohort["eval_ids"]
    }
    target_humidity = read_humidity_subset(humidity_csv, wanted_target_keys)

    # Fixed M13 M0 predictions are loaded as the pre-existing fallback only.
    m13_predictions = [
        row for row in read_csv(m13_prediction_path)
        if row.get("mode") == "M0"
    ]
    m13_map = {
        (row["pack"], row["direction"], int(row["checkpoint_seed"]), row["sample_id"]):
        row["predicted_class"]
        for row in m13_predictions
    }
    expected_prediction_keys = {
        (pack, direction, seed, sample_id)
        for (pack, direction), cohort in cohorts.items()
        for seed in SEEDS
        for sample_id in cohort["eval_ids"]
    }
    if len(m13_map) != len(m13_predictions) or set(m13_map) != expected_prediction_keys:
        raise RuntimeError("M13 fixed predictions do not exactly cover M22 final evaluation keys.")

    m22_rows = []
    fallback_rows = []
    gate_rows = []
    for direction in DIRECTIONS:
        target_sensor = direction.split("_")[2]
        for pack in PACKS:
            cohort = cohorts[(pack, direction)]
            sample_ids = cohort["eval_ids"]
            humidity_rows = [
                target_humidity[(sample_id, target_sensor)]
                for sample_id in sample_ids
            ]
            humidity_vectors = [humv(row) for row in humidity_rows]
            use_humidity = [usable(row) for row in humidity_rows]
            for seed in SEEDS:
                result = models[(direction, seed)]
                predictions, gate_values = predict_m22(
                    result,
                    cohort["features"],
                    cohort["masks"],
                    humidity_vectors,
                    return_gate=True,
                )
                for sample_id, predicted, gate_value, is_usable in zip(
                    sample_ids, predictions, gate_values, use_humidity
                ):
                    row = {
                        "pack": pack,
                        "direction": direction,
                        "target_sensor": target_sensor,
                        "seed": seed,
                        "sample_id": sample_id,
                        "predicted_class": CLASS_NAMES[predicted],
                    }
                    m22_rows.append(row)
                    m13_prediction = m13_map[(pack, direction, seed, sample_id)]
                    final_prediction = fallback_prediction(CLASS_NAMES[predicted], m13_prediction, is_usable)
                    fallback_rows.append({
                        **row,
                        "predicted_class": final_prediction,
                        "fallback": "M22" if is_usable else "M13",
                    })
                    gate_rows.append({
                        "pack": pack,
                        "direction": direction,
                        "seed": seed,
                        "sample_id": sample_id,
                        "humidity_usable": int(is_usable),
                        "sample_gate": round(float(gate_value), 6),
                    })

    # Save all prediction files, hash them, and prove exact coverage before labels.
    m13_rows = [{
        "pack": row["pack"],
        "direction": row["direction"],
        "target_sensor": row["target_sensor"],
        "seed": int(row["checkpoint_seed"]),
        "sample_id": row["sample_id"],
        "predicted_class": row["predicted_class"],
    } for row in m13_predictions]

    def save_predictions(name, rows):
        path = out / f"predictions/{name}_predictions_fixed.csv"
        write_csv(path, rows)
        label_like_columns = [
            column for column in (list(rows[0]) if rows else [])
            if any(token in column.lower() for token in ("true", "label", "target_class", "y_true"))
        ]
        digest = sha256(path)
        write_json(out / f"predictions/{name}_prediction_hash.json", {
            "path": str(path),
            "sha256": digest,
            "rows": len(rows),
            "columns": list(rows[0]) if rows else [],
            "target_label_like_columns": label_like_columns,
            "target_labels_present": bool(label_like_columns),
        })
        return path, digest

    m13_path, m13_hash = save_predictions("m13_baseline", m13_rows)
    m22_path, m22_hash = save_predictions("m22", m22_rows)
    fallback_path, fallback_hash = save_predictions("m22_fallback", fallback_rows)
    write_csv(out / "evaluation/m22_sample_gate_values.csv", gate_rows)

    def prediction_keys(rows):
        return {
            (row["pack"], row["direction"], int(row["seed"]), row["sample_id"])
            for row in rows
        }

    coverage = {}
    for name, rows in (
        ("M13", m13_rows),
        ("M22", m22_rows),
        ("M22_fallback", fallback_rows),
    ):
        keys = prediction_keys(rows)
        report = {
            "expected_rows": len(expected_prediction_keys),
            "actual_rows": len(rows),
            "unique_rows": len(keys),
            "missing_rows": len(expected_prediction_keys - keys),
            "extra_rows": len(keys - expected_prediction_keys),
            "duplicate_rows": len(rows) - len(keys),
        }
        coverage[name] = report
        if (
            report["actual_rows"] != 15462
            or report["missing_rows"]
            or report["extra_rows"]
            or report["duplicate_rows"]
        ):
            raise RuntimeError(f"{name} prediction coverage failed before target-label access: {report}")
    if any(
        json.loads((out / f"predictions/{name}_prediction_hash.json").read_text(encoding="utf-8"))["target_labels_present"]
        for name in ("m13_baseline", "m22", "m22_fallback")
    ):
        raise RuntimeError("Target label columns found in a fixed prediction artifact.")

    # Verify M22's actual fallback rule using no-label synthetic missingness
    # variants. This does not read or score target labels.
    fallback_checks = {}
    for variant in ("all_missing", "all_zero", "coverage_025", "coverage_075"):
        mismatches = 0
        total = 0
        for direction in DIRECTIONS:
            target_sensor = direction.split("_")[2]
            for pack in PACKS:
                cohort = cohorts[(pack, direction)]
                ids = cohort["eval_ids"]
                base_h_rows = [
                    target_humidity[(sample_id, target_sensor)]
                    for sample_id in ids
                ]
                if variant == "all_missing":
                    vectors = [[None] * len(HUMIDITY_FEATURES) for _ in ids]
                    usable_flags = [False] * len(ids)
                elif variant == "all_zero":
                    vectors = [[0.0] * len(HUMIDITY_FEATURES) for _ in ids]
                    usable_flags = [False] * len(ids)
                else:
                    vectors = []
                    usable_flags = []
                    coverage_value = 0.25 if variant == "coverage_025" else 0.75
                    for row in base_h_rows:
                        vector = humv(row)
                        vector[8] = vector[9] = vector[10] = vector[11] = coverage_value
                        vector[12] = coverage_value
                        vector[13] = 1.0
                        vectors.append(vector)
                        usable_flags.append(coverage_value >= 0.5)
                for seed in SEEDS:
                    candidate, _ = predict_m22(
                        models[(direction, seed)],
                        cohort["features"],
                        cohort["masks"],
                        vectors,
                        return_gate=True,
                    )
                    for sample_id, candidate_idx, usable_flag in zip(ids, candidate, usable_flags):
                        m13_prediction = m13_map[(pack, direction, seed, sample_id)]
                        actual = fallback_prediction(CLASS_NAMES[candidate_idx], m13_prediction, usable_flag)
                        expected_usable = variant == "coverage_075"
                        expected = CLASS_NAMES[candidate_idx] if expected_usable else m13_prediction
                        mismatches += int(actual != expected or usable_flag != expected_usable)
                        total += 1
        fallback_checks[variant] = {
            "rows": total,
            "mismatches": mismatches,
            "pass": mismatches == 0 and total == 15462,
        }
    fallback_all_ok = all(row["pass"] for row in fallback_checks.values())
    if not fallback_all_ok:
        raise RuntimeError("M22 missing-humidity / M13 fallback contract failed.")

    append_progress(progress, {
        "stage": "predictions_fixed",
        "timestamp": now(),
        "status": "completed",
        "hashes": {"M13": m13_hash, "M22": m22_hash, "M22_fallback": fallback_hash},
        "target_labels_loaded": False,
    })

    # Only now open P5 evaluation class values, after all fixed prediction
    # artifacts have been written, hashed and coverage-validated.
    target_labels = m13.read_eval_labels_posthash(P5_EVAL, expected_target_keys)
    if len(target_labels) != len(expected_target_keys):
        raise RuntimeError("Target label row count mismatch after prediction hashing.")
    write_json(out / "evaluation/target_label_access_audit.json", {
        "target_labels_loaded_after_all_prediction_hashes": True,
        "prediction_hashes": {"M13": m13_hash, "M22": m22_hash, "M22_fallback": fallback_hash},
        "expected_target_label_rows": len(expected_target_keys),
        "loaded_target_label_rows": len(target_labels),
        "prediction_coverage_validated_before_label_access": coverage,
        "target_labels_in_prediction_files": False,
    })

    m13_metrics = [
        row for row in read_csv(m13_out / "metrics/m13_target_run_metrics.csv")
        if row.get("mode") == "M0"
    ]
    m22_metrics = score_predictions(m22_rows, target_labels, cohorts, "M22_residual_humidity_gate")
    fallback_metrics = score_predictions(fallback_rows, target_labels, cohorts, "M22_with_M13_fallback")
    write_csv(out / "metrics/m13_baseline_m0_run_metrics.csv", m13_metrics)
    write_csv(out / "metrics/m18_baseline_m0_run_metrics.csv", m18_target_metrics)
    write_csv(out / "metrics/m22_target_run_metrics.csv", m22_metrics)
    write_csv(out / "metrics/m22_fallback_run_metrics.csv", fallback_metrics)

    m13_agg = aggregate(m13_metrics)
    m18_agg = aggregate(m18_target_metrics)
    m22_agg = aggregate(m22_metrics)
    fallback_agg = aggregate(fallback_metrics)

    contexts_m18 = group_means(m18_target_metrics, lambda row: f"{row['pack']}|{row['direction']}")
    contexts_m22 = group_means(m22_metrics, lambda row: f"{row['pack']}|{row['direction']}")
    seeds_m18 = group_means(m18_target_metrics, lambda row: int(row["checkpoint_seed"]))
    seeds_m22 = group_means(m22_metrics, lambda row: int(row["checkpoint_seed"]))
    dirs_m18 = group_means(m18_target_metrics, lambda row: row["direction"])
    dirs_m22 = group_means(m22_metrics, lambda row: row["direction"])
    packs_m18 = group_means(m18_target_metrics, lambda row: row["pack"])
    packs_m22 = group_means(m22_metrics, lambda row: row["pack"])

    context_deltas = {key: round(contexts_m22[key] - contexts_m18[key], 6) for key in contexts_m18}
    seed_deltas = {key: round(seeds_m22[key] - seeds_m18[key], 6) for key in seeds_m18}
    direction_deltas = {key: round(dirs_m22[key] - dirs_m18[key], 6) for key in dirs_m18}
    pack_deltas = {key: round(packs_m22[key] - packs_m18[key], 6) for key in packs_m18}
    class_recall_drops = [
        round(m18_agg["mean_per_class_recall"][i] - m22_agg["mean_per_class_recall"][i], 6)
        for i in range(7)
    ]
    max_class_recall_drop = max(class_recall_drops)
    gain_vs_m18 = round(m22_agg["mean_bacc"] - m18_agg["mean_bacc"], 6)
    criteria_cfg = config["target_stage"]["target_research_go"]
    criteria = {
        "mean_target_bacc_gain_vs_M18": gain_vs_m18 >= float(criteria_cfg["mean_target_bacc_gain_vs_M18_min"]),
        "positive_pack_direction_contexts": sum(value > 0 for value in context_deltas.values()) >= int(criteria_cfg["positive_pack_direction_contexts_min"]),
        "positive_packs": sum(value > 0 for value in pack_deltas.values()) >= int(criteria_cfg["positive_packs_min"]),
        "positive_both_directions": all(value > 0 for value in direction_deltas.values()),
        "positive_seeds": sum(value > 0 for value in seed_deltas.values()) >= int(criteria_cfg["positive_seeds_min"]),
        "macro_f1_not_below_M18": m22_agg["mean_macro_f1"] >= m18_agg["mean_macro_f1"],
        "no_mean_class_recall_drop_gt_0_05": max_class_recall_drop <= 0.05,
        "full_prediction_key_coverage": all(
            row["missing_rows"] == 0 and row["extra_rows"] == 0 and row["duplicate_rows"] == 0
            for row in coverage.values()
        ),
        "fallback_integrity_all_missing_variants": fallback_all_ok,
    }
    research_go = all(criteria.values())

    # Reload checkpoint and require exact deterministic inference reproduction.
    reload_direction, reload_seed = "A_to_B", 42
    checkpoint_path = out / f"checkpoints/M22_{reload_direction}_seed{reload_seed}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    validate_m22_checkpoint_metadata(checkpoint)
    reloaded_model = M22Model(dropout=0.2)
    reloaded_model.load_state_dict(checkpoint["model_state"])
    reloaded_model.eval()
    normalizer_state = checkpoint["normalizer_state"]
    normalizer = NormalizerState(
        means=normalizer_state["means"],
        scales=normalizer_state["scales"],
        valid_counts=normalizer_state["valid_counts"],
    )
    reloaded = M22Result(
        model=reloaded_model,
        normalizer=normalizer,
        hum_means=checkpoint["humidity_means"].tolist(),
        hum_scales=checkpoint["humidity_scales"].tolist(),
        history=checkpoint["history"],
        best_epoch=int(checkpoint["best_epoch"]),
        best_validation_balanced_accuracy=checkpoint["best_validation_balanced_accuracy"],
        best_validation_predictions=checkpoint.get("best_validation_predictions"),
        best_validation_gate_values=checkpoint.get("best_validation_gate_values"),
        best_validation_metrics=checkpoint.get("best_validation_metrics"),
        train_weight_diagnostics=checkpoint["train_weight_diagnostics"],
    )
    reload_diffs = 0
    original_lookup = {
        (row["pack"], row["sample_id"]): row["predicted_class"]
        for row in m22_rows
        if row["direction"] == reload_direction and int(row["seed"]) == reload_seed
    }
    for pack in PACKS:
        cohort = cohorts[(pack, reload_direction)]
        humidity_rows = [
            humv(target_humidity[(sample_id, "B")])
            for sample_id in cohort["eval_ids"]
        ]
        preds = predict_m22(
            reloaded, cohort["features"], cohort["masks"], humidity_rows
        )
        for sample_id, pred in zip(cohort["eval_ids"], preds):
            reload_diffs += int(CLASS_NAMES[pred] != original_lookup[(pack, sample_id)])

    checkpoint_hash_checks = [
        {
            "path": row["checkpoint_path"],
            "match": sha256(Path(row["checkpoint_path"])) == row["checkpoint_sha256"],
        }
        for row in checkpoint_rows
    ]
    final_checks = {
        "source_gate_pass": source_gate.get("pass") is True,
        "independent_source_integrity_audit_pass": integrity_audit.get("status") == "PASS",
        "six_final_models": len(checkpoint_rows) == 6,
        "target_eval_ids_exact": len(eval_rows) == 5154,
        "prediction_rows_exact": len(m22_rows) == len(fallback_rows) == 15462,
        "prediction_coverage_validated_before_label_access": True,
        "target_labels_loaded_after_prediction_hashes": True,
        "target_labels_absent_from_predictions": True,
        "all_checkpoint_hashes_match": all(row["match"] for row in checkpoint_hash_checks),
        "reloaded_inference_exact": reload_diffs == 0,
        "fallback_missingness_variants_pass": fallback_all_ok,
        "source_only_fit": True,
        "target_statistics_used": False,
        "target_adaptation_used": False,
        "production_M0_changed": False,
    }
    input_hashes = {
        "m13_source_metrics_sha256": sha256(m13_out / "source_cv/m13_source_cv_metrics.csv"),
        "m13_target_predictions_sha256": sha256(m13_prediction_path),
        "m18_target_metrics_sha256": sha256(m18_metrics_path),
        "m22_source_metrics_sha256": sha256(out / "source_cv/m22_source_cv_metrics.csv"),
        "m22_source_predictions_sha256": sha256(out / "source_cv/m22_source_cv_predictions.csv"),
        "m22_source_gate_sha256": sha256(source_gate_path),
        "m22_postrun_audit_sha256": sha256(audit_path),
        "m22_config_sha256": sha256(config_path),
        "humidity_feature_csv_sha256": humidity_hash,
        "humidity_feature_schema_sha256": sha256(humidity_schema),
        "p5_eval_ids_sha256": sha256(P5_EVAL),
        "prediction_hashes": {"M13": m13_hash, "M22": m22_hash, "M22_fallback": fallback_hash},
        "checkpoint_hashes": {row["checkpoint_path"]: row["checkpoint_sha256"] for row in checkpoint_rows},
    }
    write_json(out / "inputs_hashes.json", input_hashes)
    write_json(out / "evaluation/robustness_checks.json", {
        **final_checks,
        "checkpoint_hashes": checkpoint_hash_checks,
        "reloaded_differing_predictions": reload_diffs,
        "fallback_tests": fallback_checks,
    })
    write_json(out / "evaluation/leakage_checks.json", {
        "source_only_fit": True,
        "target_features_opened_after_source_fit": True,
        "target_labels_loaded_after_prediction_hash": True,
        "target_labels_in_prediction_files": False,
        "target_statistics_used": False,
        "target_adaptation": False,
        "few_shot_calibration": False,
        "other_target_files_used": False,
        "M13_fallback_only_for_unavailable_or_unreliable_H": True,
    })
    write_json(out / "environment/environment.json", {
        "created_at_utc": now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.cuda.is_available(),
    })

    decision = {
        "schema": "m22_target_go_no_go_v1",
        "created_at_utc": now(),
        "stage": "M22 target research; strict zero-shot; production unchanged",
        "predeclared_before_target_results": True,
        "M13_target_bacc": m13_agg["mean_bacc"],
        "M18_target_bacc": m18_agg["mean_bacc"],
        "M22_target_bacc": m22_agg["mean_bacc"],
        "M22_gain_vs_M18": gain_vs_m18,
        "M22_macro_f1": m22_agg["mean_macro_f1"],
        "M18_macro_f1": m18_agg["mean_macro_f1"],
        "class_recall_drops_vs_M18": class_recall_drops,
        "max_class_recall_drop_vs_M18": max_class_recall_drop,
        "contexts_delta_vs_M18": context_deltas,
        "packs_delta_vs_M18": pack_deltas,
        "directions_delta_vs_M18": direction_deltas,
        "seeds_delta_vs_M18": seed_deltas,
        "criteria": criteria,
        "research_verdict": "GO" if research_go else "NO-GO",
        "target_0_80_met": m22_agg["mean_bacc"] >= 0.80,
        "gap_to_0_80": round(0.80 - m22_agg["mean_bacc"], 6),
        "target_0_90_met": m22_agg["mean_bacc"] >= 0.90,
        "gap_to_0_90": round(0.90 - m22_agg["mean_bacc"], 6),
        "production_go": False,
        "M2_used": False,
        "source_gate": source_gate,
        "h_signal_gate": h_gate,
        "integrity_audit": integrity_audit,
    }
    write_json(out / "go_no_go_decision.json", decision)

    audit_summary = {
        "stage": "M22",
        "status": "COMPLETE",
        "created_at_utc": now(),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "source_gate_pass": source_gate.get("pass"),
        "M13_target": m13_agg,
        "M18_target": m18_agg,
        "M22_target": m22_agg,
        "M22_fallback_target": fallback_agg,
        "gain_vs_M18": gain_vs_m18,
        "research_verdict": decision["research_verdict"],
        "research_go": research_go,
        "production_go": False,
        "contexts_delta_vs_M18": context_deltas,
        "packs_delta_vs_M18": pack_deltas,
        "directions_delta_vs_M18": direction_deltas,
        "seeds_delta_vs_M18": seed_deltas,
        "class_recall_drops_vs_M18": class_recall_drops,
        "max_class_recall_drop_vs_M18": max_class_recall_drop,
        "fallback_tests": fallback_checks,
        "checks": final_checks,
        "prediction_hashes": {"M13": m13_hash, "M22": m22_hash, "M22_fallback": fallback_hash},
        "input_hashes": input_hashes,
    }
    write_json(out / "audit_summary.json", audit_summary)
    write_json(out / "experiment_manifest.json", {
        "schema": "m22_experiment_manifest_v1",
        "created_at_utc": now(),
        "stage": "M22 strict zero-shot research; production unchanged",
        "architecture": M22_ARCHITECTURE,
        "source_gate": source_gate,
        "target_decision": decision,
        "checks": final_checks,
        "artifacts": {
            "source_cv": "source_cv/",
            "checkpoints": "checkpoints/",
            "predictions": "predictions/",
            "metrics": "metrics/",
            "decision": "go_no_go_decision.json",
            "audit": "audit_summary.json",
        },
    })
    append_progress(progress, {
        "stage": "final_completed",
        "timestamp": now(),
        "M18_target_bacc": m18_agg["mean_bacc"],
        "M22_target_bacc": m22_agg["mean_bacc"],
        "gain_vs_M18": gain_vs_m18,
        "research_verdict": decision["research_verdict"],
    })
    print(json.dumps({
        "status": "COMPLETE",
        "M13_target_BACC": m13_agg["mean_bacc"],
        "M18_target_BACC": m18_agg["mean_bacc"],
        "M22_target_BACC": m22_agg["mean_bacc"],
        "M22_gain_vs_M18": gain_vs_m18,
        "M22_target_macro_F1": m22_agg["mean_macro_f1"],
        "M18_target_macro_F1": m18_agg["mean_macro_f1"],
        "class_recall_drops_vs_M18": class_recall_drops,
        "contexts_delta_vs_M18": context_deltas,
        "research_verdict": decision["research_verdict"],
        "production_go": False,
        "criteria": criteria,
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
