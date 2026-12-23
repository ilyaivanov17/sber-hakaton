#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M9.2 controlled UDA pilot: M0 / M2 / Deep CORAL / DANN.

Pilot scope only: Pack_2 and Pack_4, A->B and B->A, seed 42.
Calibration is label-free (timestamp-hash) and evaluation is its complement.
No evaluation features or labels enter adaptation. No production/M0-M8 change.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_p7_adaptation_modes import (  # noqa: E402
    CACHE_ROOT,
    CHECKPOINT_DIRS,
    _load_context_batches,
)
from src.torch_native.checkpoint import load_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.m9_uda import (  # noqa: E402
    MLPFeatureClassifier,
    UDAConfig,
    calibration_metadata,
    m2_align_eval,
    predict_uda,
    select_label_free_calibration,
    train_coral,
    train_dann,
    validate_uda_split,
)
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402

MODEL_NAME = "mask_aware_mlp_7000_128_64_7_gelu"
VARIANT = "primary_paired"


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def metrics_from_predictions(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict:
    result = compute_classification_metrics(
        y_true.detach().cpu().long(), y_pred.detach().cpu().long(), class_count=7
    )
    return {
        "balanced_accuracy": float(result.balanced_accuracy),
        "per_class_recall": [float(v) for v in result.per_class_recall.tolist()],
        "confusion_matrix": result.confusion_matrix.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--packs", nargs="+", default=["Pack_2", "Pack_4"])
    parser.add_argument("--directions", nargs="+", default=["A_to_B", "B_to_A"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-size", type=int, default=70)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--config", default="configs/m9_uda.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M9.2 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))

    config_data = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    training = config_data["training"]
    config = UDAConfig(
        calibration_size=args.calibration_size,
        epochs=args.epochs,
        source_batch_size=int(training["source_batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        coral_weight=float(training["coral_weight"]),
        dann_domain_weight=float(training["dann_domain_weight"]),
        dann_warmup_epochs=int(training["dann_warmup_epochs"]),
        discriminator_hidden=int(training["discriminator_hidden"]),
        seed=args.seed,
    )

    manifest = {
        r["sample_id"]: r for r in read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    }
    checkpoint_manifest = json.loads(
        (CHECKPOINT_DIRS[args.seed] / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    checkpoint_entries = {
        (entry["pack"], entry["direction"], entry["model"], entry["variant"]): entry
        for entry in checkpoint_manifest["checkpoints"]
        if entry["model"] == MODEL_NAME and entry["variant"] == VARIANT
    }

    split_rows, split_summary, split_ids_rows = [], [], []
    results_rows, prediction_rows, history_rows = [], [], []
    checks = []

    for pack in args.packs:
        cache_root = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        sample_ids_all = [row["sample_id"] for row in feature_rows]
        timestamp_keys = [
            f"{manifest[s]['measurement_date']}|{manifest[s]['measurement_time']}" for s in sample_ids_all
        ]
        calibration_ids, evaluation_ids = select_label_free_calibration(
            sample_ids_all, timestamp_keys, calibration_size=args.calibration_size
        )
        validate_uda_split(calibration_ids, evaluation_ids)
        label_by_id = {s: manifest[s]["class_label"].split("::", 1)[1] for s in sample_ids_all}
        cal_class_counts = Counter(label_by_id[s] for s in calibration_ids)
        eval_class_counts = Counter(label_by_id[s] for s in evaluation_ids)
        date_by_id = {s: manifest[s]["measurement_date"] for s in sample_ids_all}
        split_summary.append({
            "pack": pack,
            "n_pairs": len(sample_ids_all),
            "n_calibration": len(calibration_ids),
            "n_evaluation": len(evaluation_ids),
            "calibration_unique_dates": ";".join(sorted({date_by_id[s] for s in calibration_ids})),
            "evaluation_unique_dates": ";".join(sorted({date_by_id[s] for s in evaluation_ids})),
            "common_dates": ";".join(sorted({date_by_id[s] for s in calibration_ids} & {date_by_id[s] for s in evaluation_ids})),
            "sample_id_overlap": len(set(calibration_ids) & set(evaluation_ids)),
            "calibration_class_composition_posthoc": json.dumps(dict(sorted(cal_class_counts.items()))),
            "evaluation_class_composition": json.dumps(dict(sorted(eval_class_counts.items()))),
            "selection": "timestamp sha256; no labels/features; composition reported only post-hoc",
        })
        for sample_id in calibration_ids:
            split_ids_rows.append({"pack": pack, "split": "calibration", "sample_id": sample_id,
                                   "measurement_date": date_by_id[sample_id], "true_class": label_by_id[sample_id]})
        for sample_id in evaluation_ids:
            split_ids_rows.append({"pack": pack, "split": "evaluation", "sample_id": sample_id,
                                   "measurement_date": date_by_id[sample_id], "true_class": label_by_id[sample_id]})
        print(f"[M9.2] selected label-free split {pack}: cal={len(calibration_ids)} eval={len(evaluation_ids)}", flush=True)

        for direction in args.directions:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            key = (pack, direction, MODEL_NAME, VARIANT)
            entry = checkpoint_entries.get(key)
            if entry is None:
                raise ValueError(f"Missing primary checkpoint entry for {key}.")
            checkpoint_path = CHECKPOINT_DIRS[args.seed] / entry["checkpoint_file"]
            result = load_training_checkpoint(
                checkpoint_path,
                expected_pack=pack,
                expected_class_order=tuple(f"{pack}::{name}" for name in CLASS_NAMES),
                expected_sensor=source_sensor,
                expected_preprocessing_version=entry["preprocessing_version"],
                device="cpu",
            )
            context = _load_context_batches(
                cache_root, feature_rows, pack, source_sensor, target_sensor
            )
            plan = context["plan"]
            source_batch = context["source"]
            target_batch = context["target"]
            plan_ids = list(plan.sample_ids)
            if plan_ids != sample_ids_all:
                raise AssertionError("Plan sample order differs from feature manifest.")
            index_by_id = {sample_id: index for index, sample_id in enumerate(plan_ids)}
            cal_indices = [index_by_id[s] for s in calibration_ids]
            eval_indices = [index_by_id[s] for s in evaluation_ids]
            if set(cal_indices) & set(eval_indices):
                raise AssertionError("Calibration/evaluation index overlap.")
            source_labels = source_batch.labels.detach().cpu().long()
            source_features = source_batch.features.detach().cpu().float()
            source_masks = source_batch.feature_masks.detach().cpu().bool()
            target_features = target_batch.features.detach().cpu().float()
            target_masks = target_batch.feature_masks.detach().cpu().bool()
            cal_t = torch.tensor(cal_indices, dtype=torch.long)
            eval_t = torch.tensor(eval_indices, dtype=torch.long)
            target_cal_features = target_features.index_select(0, cal_t)
            target_cal_masks = target_masks.index_select(0, cal_t)
            target_eval_features = target_features.index_select(0, eval_t)
            target_eval_masks = target_masks.index_select(0, eval_t)
            normalizer = result.normalizer
            source_norm = apply_normalizer(source_features, normalizer, feature_mask=source_masks)
            target_cal_norm = apply_normalizer(target_cal_features, normalizer, feature_mask=target_cal_masks)
            target_eval_norm = apply_normalizer(target_eval_features, normalizer, feature_mask=target_eval_masks)
            model = result.model
            model.eval()

            # M0 strict zero-shot reference.
            m0_pred = predict_uda(model, target_eval_norm, target_eval_masks).long()

            # M2 baseline: calibration-only target-batch statistics.
            m2_aligned = m2_align_eval(
                target_cal_features, target_cal_masks, target_eval_features, target_eval_masks, normalizer
            )
            m2_pred = predict_uda(model, m2_aligned, target_eval_masks).long()

            # Deep CORAL: fine-tune from the same source checkpoint.
            coral_model = copy.deepcopy(model)
            coral_wrapper, coral_history = train_coral(
                coral_model,
                normalized_source_features=source_norm,
                source_masks=source_masks,
                source_labels=source_labels,
                normalized_target_calibration_features=target_cal_norm,
                target_calibration_masks=target_cal_masks,
                config=config,
                seed=args.seed,
            )
            coral_pred = predict_uda(coral_wrapper, target_eval_norm, target_eval_masks).long()
            coral_source_ba = metrics_from_predictions(
                source_labels, predict_uda(coral_wrapper, source_norm, source_masks).long()
            )["balanced_accuracy"]

            # DANN: fine-tune from the same source checkpoint.
            dann_model = copy.deepcopy(model)
            dann_wrapper, dann_history, discriminator = train_dann(
                dann_model,
                normalized_source_features=source_norm,
                source_masks=source_masks,
                source_labels=source_labels,
                normalized_target_calibration_features=target_cal_norm,
                target_calibration_masks=target_cal_masks,
                config=config,
                seed=args.seed,
            )
            dann_pred = predict_uda(dann_wrapper, target_eval_norm, target_eval_masks).long()
            dann_source_ba = metrics_from_predictions(
                source_labels, predict_uda(dann_wrapper, source_norm, source_masks).long()
            )["balanced_accuracy"]
            domain_acc = float(dann_history[-1]["domain_discriminator_accuracy"])

            # Evaluation labels are read only now, after all adaptation fitting,
            # and are used exclusively for scoring.
            eval_class_labels = [label_by_id[s] for s in evaluation_ids]
            y_eval = torch.tensor([CLASS_NAMES.index(label) for label in eval_class_labels], dtype=torch.long)

            for method, predictions, source_ba, history in (
                ("M0", m0_pred, "", []),
                ("M2", m2_pred, "", []),
                ("Deep_CORAL", coral_pred, coral_source_ba, coral_history),
                ("DANN", dann_pred, dann_source_ba, dann_history),
            ):
                result_metrics = metrics_from_predictions(y_eval, predictions)
                results_rows.append({
                    "pack": pack, "direction": direction, "seed": args.seed, "method": method,
                    "n_source_train": int(len(source_features)),
                    "n_calibration": len(calibration_ids), "n_evaluation": len(evaluation_ids),
                    "balanced_accuracy": round(result_metrics["balanced_accuracy"], 6),
                    "source_balanced_accuracy": round(source_ba, 6) if source_ba != "" else "",
                    "domain_discriminator_accuracy": round(domain_acc, 6) if method == "DANN" else "",
                    "per_class_recall": json.dumps([round(float(v), 6) for v in result_metrics["per_class_recall"]]),
                    "confusion_matrix": json.dumps(result_metrics["confusion_matrix"]),
                })
                for sample_id, true_label, pred_index in zip(evaluation_ids, eval_class_labels, predictions.tolist()):
                    prediction_rows.append({
                        "pack": pack, "direction": direction, "seed": args.seed, "method": method,
                        "sample_id": sample_id, "true_class": true_label,
                        "predicted_class": CLASS_NAMES[int(pred_index)],
                    })
                if history:
                    for row in history:
                        history_rows.append({
                            "pack": pack, "direction": direction, "seed": args.seed,
                            **row,
                        })
            checks.append({
                "pack": pack, "direction": direction, "seed": args.seed,
                "n_source_train": int(len(source_features)),
                "n_calibration": len(calibration_ids), "n_evaluation": len(evaluation_ids),
                "calibration_eval_sample_overlap": len(set(calibration_ids) & set(evaluation_ids)),
                "calibration_eval_counterpart_overlap": len(set(calibration_ids) & set(evaluation_ids)),
                "source_train_eval_counterpart_overlap": len(set(evaluation_ids) & set(plan_ids)),
                "calibration_labels_passed_to_training": False,
                "evaluation_features_passed_to_adaptation": False,
                "evaluation_labels_used_for_training": False,
                "evaluation_labels_used_for_selection": False,
                "preprocessing_fingerprint": entry.get("pipeline_fingerprint", ""),
                "checkpoint_seed": args.seed,
                "backbone": MODEL_NAME,
            })
            print(f"[M9.2] {pack} {direction}: M0={results_rows[-4]['balanced_accuracy']} "
                  f"M2={results_rows[-3]['balanced_accuracy']} "
                  f"CORAL={results_rows[-2]['balanced_accuracy']} DANN={results_rows[-1]['balanced_accuracy']}", flush=True)

    write_csv(out / "m9_uda_split_summary.csv", split_summary)
    write_csv(out / "m9_uda_calibration_eval_ids.csv", split_ids_rows)
    write_csv(out / "m9_uda_results.csv", results_rows)
    write_csv(out / "m9_uda_predictions.csv", prediction_rows)
    write_csv(out / "m9_uda_training_history.csv", history_rows)
    metadata = {
        "schema": "m9_uda_v1",
        "protocol": "M9.2 controlled unsupervised domain adaptation pilot",
        "scope": {"packs": args.packs, "directions": args.directions, "seed": args.seed},
        "calibration": {
            "size": args.calibration_size,
            "selection": "SHA-256 of measurement_date|measurement_time; label-free; evaluation is exact complement",
            "m6_m7_pool_used": False,
            "selection_uses_labels": False,
            "selection_uses_features": False,
            "evaluation_features_used_for_stats_or_adaptation": False,
        },
        "source_train": "all paired source-sensor rows of the Pack (paired Q3 protocol; source labels only)",
        "target_eval": "complement of label-free calibration",
        "backbone": MODEL_NAME,
        "checkpoint_dir": "seed42 primary_paired checkpoints; training config in configs/m9_uda.json",
        "config": config.__dict__,
        "methods": ["M0", "M2", "Deep_CORAL", "DANN"],
        "note": "Old P7 M2 used full evaluation-cohort features; it is retained only as research reference and is NOT the M2 baseline in this table.",
        "production_changed": False,
        "commit": "none",
    }
    (out / "m9_uda_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "m9_uda_checks.json").write_text(json.dumps({
        "checks": checks,
        "all_disjoint": all(c["calibration_eval_sample_overlap"] == 0 for c in checks),
        "all_calibration_counts": sorted(set(c["n_calibration"] for c in checks)),
        "all_eval_counts": sorted(set(c["n_evaluation"] for c in checks)),
        "evaluation_features_in_adaptation": False,
        "evaluation_labels_in_training": False,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "results": len(results_rows), "checks": len(checks)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
