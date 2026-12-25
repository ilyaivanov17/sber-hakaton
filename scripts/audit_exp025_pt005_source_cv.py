#!/usr/bin/env python
"""Independent integrity and OOF audit for completed EXP-025 fit checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.preprocessing.pt005_source_cache import (  # noqa: E402
    canonical_sha256,
    sha256_file,
)
from src.torch_native.preprocessing.pt005_cache_reader import (  # noqa: E402
    PT005CacheReadError,
)
from src.torch_native.source_plan import SourceTrainPlan  # noqa: E402
from src.torch_native.preprocessing.pt005_source_cache import build_source_file_tasks  # noqa: E402
from src.torch_native.preprocessing.pt005_source_cache import discover_data_root  # noqa: E402
from src.torch_native.target_eval import read_measurement_metadata_without_labels  # noqa: E402


def confusion_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Invalid prediction vector lengths.")
    matrix = [[0 for _ in range(7)] for _ in range(7)]
    support = [0 for _ in range(7)]
    correct = 0
    for truth, prediction in zip(y_true, y_pred, strict=True):
        if not (0 <= truth < 7 and 0 <= prediction < 7):
            raise ValueError("Class index outside 0..6.")
        matrix[truth][prediction] += 1
        support[truth] += 1
        correct += int(truth == prediction)
    if any(value == 0 for value in support):
        raise ValueError("An OOF aggregate is missing one or more classes.")
    recalls = [matrix[i][i] / support[i] for i in range(7)]
    predicted_support = [sum(matrix[row][col] for row in range(7)) for col in range(7)]
    precisions = [
        matrix[i][i] / predicted_support[i] if predicted_support[i] else 0.0
        for i in range(7)
    ]
    return {
        "balanced_accuracy": sum(recalls) / 7,
        "accuracy": correct / len(y_true),
        "precision_macro": sum(precisions) / 7,
        "recall_macro": sum(recalls) / 7,
        "per_class_recall": recalls,
        "per_class_precision": precisions,
        "confusion_matrix": matrix,
        "class_support": support,
    }


def close(a: Any, b: Any, tolerance: float = 1e-10) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=tolerance)
    except (TypeError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, default=ROOT / "reports/exp025_pt005_pack_local_source_cv_20261225/preflight.json")
    parser.add_argument("--summary", type=Path, default=ROOT / "reports/exp025_pt005_pack_local_source_cv_20261225/summary.json")
    parser.add_argument("--fit-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "reports/exp025_pt005_pack_local_source_cv_20261225/integrity_audit.json")
    args = parser.parse_args()
    started = time.perf_counter()
    errors: list[str] = []

    try:
        preflight_path = args.preflight.expanduser().resolve()
        summary_path = args.summary.expanduser().resolve()
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run_fingerprint = str(summary.get("run_fingerprint", ""))
        output_dir = Path(summary["local_output_dir"]).expanduser().resolve()
        fit_dir = args.fit_dir.expanduser().resolve() if args.fit_dir else output_dir / "fits"
        manifest_path = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
        protocol_path = ROOT / "configs/competition_transfer_protocol.json"
        tasks = build_source_file_tasks(
            repo_root=ROOT,
            data_root=discover_data_root(),
            manifest_path=manifest_path,
            protocol_path=protocol_path,
        )

        labels_by_pack: dict[str, dict[str, str]] = {pack: {} for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4")}
        for task in tasks:
            if task["sensor"] == "A" and task["sample_id"] != "Pack_3__Analyte_4__20261019_184001":
                labels_by_pack[task["pack"]][task["sample_id"]] = task["class_label"]
        dates_by_pack: dict[str, dict[str, str]] = {pack: {} for pack in labels_by_pack}
        metadata_rows = read_measurement_metadata_without_labels(manifest_path)
        for row in metadata_rows:
            sample_id = str(row.get("sample_id", "")).strip()
            pack = str(row.get("pack", "")).strip()
            if pack in dates_by_pack and sample_id in labels_by_pack[pack]:
                dates_by_pack[pack][sample_id] = str(row.get("measurement_date", "")).strip()

        expected_fit_specs: dict[str, tuple[dict[str, Any], str, int]] = {}
        for fold in preflight["folds"]:
            for train_sensor in ("A", "B"):
                for seed in (42, 43, 44):
                    fit_id = f"{fold['fold_id']}__train_{train_sensor}__seed_{seed}"
                    expected_fit_specs[fit_id] = (fold, train_sensor, seed)

        actual_paths = sorted(fit_dir.glob("*.json"))
        actual_ids = {path.stem for path in actual_paths}
        missing = sorted(set(expected_fit_specs) - actual_ids)
        extra = sorted(actual_ids - set(expected_fit_specs))
        if missing:
            errors.append(f"missing_fit_files={len(missing)}")
        if extra:
            errors.append(f"extra_fit_files={len(extra)}")

        run_manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if run_manifest.get("run_fingerprint") != run_fingerprint:
            errors.append("run_manifest_fingerprint_mismatch")
        if run_manifest.get("run_components", {}).get("preflight_sha256") != sha256_file(preflight_path):
            errors.append("preflight_sha256_mismatch")
        if run_manifest.get("run_components", {}).get("preregistration_sha256") != preflight.get("preregistration_sha256"):
            errors.append("preregistration_sha256_mismatch")
        if summary.get("preflight_sha256") != sha256_file(preflight_path):
            errors.append("summary_preflight_sha256_mismatch")
        if summary.get("fold_definition_sha256") != preflight.get("fold_definition_sha256"):
            errors.append("fold_definition_sha256_mismatch")
        if summary.get("training_performed") is not True or summary.get("target_access") != "none":
            errors.append("summary_provenance_contract_mismatch")

        output_fit_rows: list[dict[str, Any]] = []
        groups: dict[tuple[str, str, str, int], dict[str, list[Any]]] = defaultdict(
            lambda: {"sample_ids": [], "y_true": [], "y_pred": [], "folds": []}
        )
        expected_fold_metrics: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        fit_ids_loaded: set[str] = set()
        for path in actual_paths:
            fit_id = path.stem
            if fit_id not in expected_fit_specs:
                continue
            fold, train_sensor, seed = expected_fit_specs[fit_id]
            fit = json.loads(path.read_text(encoding="utf-8"))
            fit_ids_loaded.add(fit_id)
            if fit.get("fit_id") != fit_id or fit.get("run_fingerprint") != run_fingerprint:
                errors.append(f"{fit_id}:identity_or_fingerprint_mismatch")
            if (
                fit.get("pack") != fold["pack"]
                or fit.get("fold_id") != fold["fold_id"]
                or fit.get("test_date") != fold["test_date"]
                or fit.get("train_sensor") != train_sensor
                or fit.get("seed") != seed
            ):
                errors.append(f"{fit_id}:fold_sensor_seed_mismatch")
            if fit.get("epochs_completed") != 30 or fit.get("best_epoch") != 30:
                errors.append(f"{fit_id}:epoch_contract_mismatch")
            training_config = fit.get("training_config", {})
            if training_config.get("early_stopping") is not False or training_config.get("validation_used") is not False:
                errors.append(f"{fit_id}:validation_contract_mismatch")
            if fit.get("target_access") != "none":
                errors.append(f"{fit_id}:target_access_flag_mismatch")

            expected_train_ids = fold["outer_train_ids_by_sensor"][train_sensor]
            if fit.get("train_sample_count") != len(expected_train_ids):
                errors.append(f"{fit_id}:train_sample_count_mismatch")
            if fit.get("train_sample_ids_sha256") != canonical_sha256(expected_train_ids):
                errors.append(f"{fit_id}:train_sample_ids_hash_mismatch")
            if set(expected_train_ids) & set(fold["outer_test_paired_ready_ids"]):
                errors.append(f"{fit_id}:preflight_train_test_overlap")

            pred_by_sensor = fit.get("predictions_by_eval_sensor", {})
            if set(pred_by_sensor) != {"A", "B"}:
                errors.append(f"{fit_id}:missing_eval_sensor_prediction")
                continue
            paired_test_ids = list(fold["outer_test_paired_ready_ids"])
            if fit.get("test_sample_count") != len(paired_test_ids):
                errors.append(f"{fit_id}:test_sample_count_mismatch")
            if fit.get("test_sample_ids_sha256") != canonical_sha256(paired_test_ids):
                errors.append(f"{fit_id}:test_sample_ids_hash_mismatch")

            true_labels_by_sensor: dict[str, list[int]] = {}
            for eval_sensor in ("A", "B"):
                prediction = pred_by_sensor[eval_sensor]
                sample_ids = list(prediction.get("sample_ids", []))
                y_true = [int(value) for value in prediction.get("true_labels", [])]
                y_pred = [int(value) for value in prediction.get("predicted_labels", [])]
                if sample_ids != paired_test_ids:
                    errors.append(f"{fit_id}/{eval_sensor}:test_id_order_or_coverage_mismatch")
                if len(sample_ids) != len(set(sample_ids)):
                    errors.append(f"{fit_id}/{eval_sensor}:duplicate_test_ids")
                if not (len(sample_ids) == len(y_true) == len(y_pred)):
                    errors.append(f"{fit_id}/{eval_sensor}:prediction_length_mismatch")
                    continue
                true_labels_by_sensor[eval_sensor] = y_true

                expected_classes = pack_class_order(fold["pack"])
                expected_y = [expected_classes.index(labels_by_pack[fold["pack"]][sample_id]) for sample_id in sample_ids]
                if y_true != expected_y:
                    errors.append(f"{fit_id}/{eval_sensor}:true_label_sourceplan_mismatch")
                if set(y_true) != set(range(7)):
                    errors.append(f"{fit_id}/{eval_sensor}:missing_true_class")
                if any(not 0 <= value < 7 for value in y_pred):
                    errors.append(f"{fit_id}/{eval_sensor}:invalid_prediction_class")

                recomputed = confusion_metrics(y_true, y_pred)
                saved_metrics = prediction.get("metrics", {})
                for field in ("balanced_accuracy", "accuracy", "precision_macro", "recall_macro"):
                    if not close(saved_metrics.get(field), recomputed[field]):
                        errors.append(f"{fit_id}/{eval_sensor}:metric_mismatch:{field}")
                group_key = (fold["pack"], train_sensor, eval_sensor, seed)
                group = groups[group_key]
                group["sample_ids"].extend(sample_ids)
                group["y_true"].extend(y_true)
                group["y_pred"].extend(y_pred)
                group["folds"].append(fold["fold_id"])
                expected_fold_metrics[group_key] = {
                    "fold_id": fold["fold_id"],
                    "test_date": fold["test_date"],
                    "sample_count": len(sample_ids),
                    "metrics": recomputed,
                }
            if true_labels_by_sensor.get("A") != true_labels_by_sensor.get("B"):
                errors.append(f"{fit_id}:A_B_truth_vectors_differ")
            output_fit_rows.append({
                "fit_id": fit_id,
                "pack": fold["pack"],
                "train_sensor": train_sensor,
                "seed": seed,
                "train_n": len(expected_train_ids),
                "test_n": len(paired_test_ids),
                "elapsed_s": fit.get("elapsed_s"),
            })

        if len(fit_ids_loaded) != 72 or len(output_fit_rows) != 72:
            errors.append(f"loaded_fit_count={len(fit_ids_loaded)}")
        if summary.get("completed_fits") != 72 or summary.get("oof_prediction_sets") != 144:
            errors.append("summary_fit_or_prediction_set_count_mismatch")

        recomputed_aggregate = []
        cross_values = []
        same_values = []
        cross_by_pack: dict[str, list[float]] = defaultdict(list)
        aggregate_index = {
            (row["pack"], row["train_sensor"], row["eval_sensor"], int(row["seed"])): row
            for row in summary.get("aggregate_oof_rows", [])
        }
        for key, values in sorted(groups.items()):
            pack, train_sensor, eval_sensor, seed = key
            sample_ids = values["sample_ids"]
            if len(sample_ids) != len(set(sample_ids)):
                errors.append(f"{key}:duplicate_oof_ids")
            expected_ids = {
                sample_id
                for fold in preflight["folds"]
                if fold["pack"] == pack
                for sample_id in fold["outer_test_paired_ready_ids"]
            }
            if set(sample_ids) != expected_ids:
                errors.append(f"{key}:incomplete_oof_coverage")
            if len(sample_ids) != len(expected_ids):
                errors.append(f"{key}:oof_count_mismatch")
            metrics = confusion_metrics(values["y_true"], values["y_pred"])
            saved = aggregate_index.get(key)
            if saved is None:
                errors.append(f"{key}:missing_aggregate_summary_row")
            else:
                if saved.get("oof_sample_count") != len(sample_ids):
                    errors.append(f"{key}:summary_oof_count_mismatch")
                for field in ("balanced_accuracy", "accuracy", "precision_macro", "recall_macro"):
                    if not close(saved.get(field), metrics[field]):
                        errors.append(f"{key}:summary_metric_mismatch:{field}")
            mode = "same_sensor" if train_sensor == eval_sensor else "cross_sensor"
            if mode == "cross_sensor":
                cross_values.append(metrics["balanced_accuracy"])
                cross_by_pack[pack].append(metrics["balanced_accuracy"])
            else:
                same_values.append(metrics["balanced_accuracy"])
            recomputed_aggregate.append({
                "pack": pack,
                "train_sensor": train_sensor,
                "eval_sensor": eval_sensor,
                "mode": mode,
                "seed": seed,
                "n": len(sample_ids),
                "balanced_accuracy": metrics["balanced_accuracy"],
            })

        cross_mean = sum(cross_values) / len(cross_values)
        same_mean = sum(same_values) / len(same_values)
        if not close(summary.get("equal_weight_cross_sensor_bacc_mean"), cross_mean):
            errors.append("equal_weight_cross_sensor_mean_mismatch")
        if not close(summary.get("equal_weight_same_sensor_bacc_mean"), same_mean):
            errors.append("equal_weight_same_sensor_mean_mismatch")
        cross_pack_means = {
            pack: sum(values) / len(values) for pack, values in sorted(cross_by_pack.items())
        }
        for pack, value in cross_pack_means.items():
            if not close(summary.get("equal_weight_cross_sensor_bacc_by_pack", {}).get(pack), value):
                errors.append(f"{pack}:cross_sensor_pack_mean_mismatch")

        report = {
            "schema_version": 1,
            "experiment": "EXP-025",
            "success": len(errors) == 0,
            "run_fingerprint": run_fingerprint,
            "planned_fit_files": 72,
            "fit_files_found": len(actual_paths),
            "fit_files_loaded_and_validated": len(fit_ids_loaded),
            "missing_fit_files": missing,
            "extra_fit_files": extra,
            "oof_prediction_sets_expected": 144,
            "aggregate_rows_recomputed": len(recomputed_aggregate),
            "all_oof_ids_unique_and_complete": len(errors) == 0,
            "independently_recomputed_cross_sensor_bacc": cross_mean,
            "independently_recomputed_same_sensor_bacc": same_mean,
            "independently_recomputed_cross_sensor_bacc_by_pack": cross_pack_means,
            "error_count": len(errors),
            "error_examples": errors[:100],
            "fit_elapsed_seconds_sum": round(sum(float(row["elapsed_s"] or 0) for row in output_fit_rows), 3),
            "wall_audit_elapsed_s": round(time.perf_counter() - started, 3),
            "target_access": "none",
            "training_performed_during_audit": False,
        }
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"integrity_audit_report: {report_path}", flush=True)
        return 0 if report["success"] else 1

    except Exception as exc:
        print(f"EXP-025 AUDIT ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
