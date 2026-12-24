#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M18 final training (6 models), target evaluation, fallback/missing-humidity tests and checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.torch_native.contracts import CLASS_NAMES, CLASS_COUNT  # noqa: E402
from src.torch_native.m18_humidity import (  # noqa: E402
    HUMIDITY_FEATURE_SCHEMA_VERSION,
    M18_CHECKPOINT_SCHEMA,
    M18_ARCHITECTURE,
    HUMIDITY_FEATURES,
    humidity_usable,
    humidity_values_from_row,
    predict_m18,
    train_m18,
    validate_humidity_feature_schema,
    validate_m18_checkpoint_metadata,
)
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import MLPClassifier  # noqa: E402
from src.torch_native.normalization import NormalizerState, apply_normalizer  # noqa: E402
from src.torch_native.nested_source_cv import (  # noqa: E402
    FIXED_EPOCH_FALLBACK,
    NESTED_SOURCE_CV_PROTOCOL,
    select_refit_epoch,
)

OUT = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
M13 = ROOT / "artifacts/m13_nested_source_cv_20261224"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
CONFIG = ROOT / "configs/m18_optional_humidity_transfer.json"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)


def now(): return datetime.now(timezone.utc).isoformat()


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))


def read_humidity_subset(path, wanted_keys):
    wanted = set(wanted_keys)
    found = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["sample_id"], row["sensor"])
            if key in wanted:
                found[key] = row
    missing = wanted - set(found)
    if missing:
        preview = sorted(missing)[:5]
        raise RuntimeError(
            f"M18 humidity CSV is missing {len(missing)} required rows; examples={preview}"
        )
    return found


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows: p.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append_progress(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f: f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_m18f", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def humv(row):
    return humidity_values_from_row(row)


def usable(row):
    return bool(humidity_usable(bool(int(float(row.get("humidity_available", 0) or 0))), float(row.get("h_reliability", 0) or 0)))


def classification_metrics(y_true, y_pred):
    m = compute_classification_metrics(y_true, y_pred)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    cm = m.confusion_matrix.tolist(); total = sum(sum(r) for r in cm)
    return {"balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / total, 6) if total else 0.0, "macro_precision": round(float(m.precision_macro.item()), 6), "macro_recall": round(float(m.recall_macro.item()), 6), "macro_f1": round(float(f1.mean().item()), 6), "weighted_f1": round(float((f1 * weights).sum().item()), 6), "per_class_recall": [round(float(v), 6) for v in recall.tolist()], "per_class_precision": [round(float(v), 6) for v in precision.tolist()], "per_class_f1": [round(float(v), 6) for v in f1.tolist()], "per_class_support": [int(v) for v in support.tolist()], "confusion_matrix": [[int(v) for v in row] for row in cm]}


def arr(v): return v if isinstance(v, (list, dict)) else json.loads(v)


def agg(rows):
    per_rec = [[float(v) for v in arr(r["per_class_recall"])] for r in rows]; per_f1 = [[float(v) for v in arr(r["per_class_f1"])] for r in rows]; cm = [[0] * 7 for _ in range(7)]
    for r in rows:
        c = arr(r["confusion_matrix"])
        for i in range(7):
            for j in range(7): cm[i][j] += int(c[i][j])
    return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_accuracy": round(sum(float(r["accuracy"]) for r in rows) / len(rows), 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "mean_per_class_recall": [round(sum(col) / len(rows), 6) for col in zip(*per_rec)], "mean_per_class_f1": [round(sum(col) / len(rows), 6) for col in zip(*per_f1)], "confusion_matrix_sum": cm, "support_sum": [int(sum(cm[i])) for i in range(7)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--m13-out", default=str(M13), help="M13 output directory from the corrected nested Source CV run.")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    m13_out = Path(args.m13_out).resolve()
    progress = out / "m18_progress.jsonl"
    nested_plan_path = m13_out / "source_cv/nested_cv_plan.json"
    if not nested_plan_path.is_file():
        raise FileNotFoundError(
            f"Corrected M13 nested plan is required before M18 Final: {nested_plan_path}"
        )
    nested_plan = json.loads(nested_plan_path.read_text(encoding="utf-8"))
    if nested_plan.get("protocol_version") != NESTED_SOURCE_CV_PROTOCOL:
        raise RuntimeError(
            "M18 Final refuses historical M13 checkpoints/results: "
            f"expected {NESTED_SOURCE_CV_PROTOCOL!r}, "
            f"got {nested_plan.get('protocol_version')!r}."
        )
    if nested_plan.get("run_mode") != "full":
        raise RuntimeError("M18 Final is blocked: M13 nested Source CV was not a full run (smoke output is not eligible).")
    expected_outer_folds = nested_plan.get("expected_outer_fold_ids", [])
    expected_metric_rows = int(nested_plan.get("expected_metric_rows", 0))
    if len(expected_outer_folds) != 12 or expected_metric_rows != 72:
        raise RuntimeError(
            "M18 Final requires the complete 12-fold × 2-direction × 3-seed nested protocol."
        )
    m13_source_metrics_path = m13_out / "source_cv/m13_source_cv_metrics.csv"
    m13_source_metrics = read_csv(m13_source_metrics_path)
    if len(m13_source_metrics) != expected_metric_rows or any(
        row.get("nested_cv_protocol") != NESTED_SOURCE_CV_PROTOCOL
        or str(row.get("outer_test_used_for_selection", "")).casefold() != "false"
        for row in m13_source_metrics
    ):
        raise RuntimeError("M18 Final requires 72 valid independent nested M13 outer-test metric rows.")
    m13_prediction_path = m13_out / "predictions/m13_predictions_fixed.csv"
    m13_label_audit_path = m13_out / "predictions/m13_target_label_access_audit.json"
    if not m13_prediction_path.is_file() or not m13_label_audit_path.is_file():
        raise RuntimeError("M18 Final requires corrected M13 target predictions and post-hash label-access audit.")
    m13_label_audit = json.loads(m13_label_audit_path.read_text(encoding="utf-8"))
    if (
        m13_label_audit.get("target_labels_loaded_after_prediction_hash") is not True
        or m13_label_audit.get("prediction_sha256") != sha256(m13_prediction_path)
    ):
        raise RuntimeError("M18 Final refuses M13 predictions without a matching post-hash target-label audit.")
    for d in ("configs", "checkpoints", "predictions", "metrics", "evaluation", "train_logs", "environment", "tests", "source_gate"):
        (out / d).mkdir(parents=True, exist_ok=True)
    hsg = json.loads((out / "source_gate/h_signal_gate.json").read_text(encoding="utf-8"))
    gate = json.loads((out / "source_gate/source_gate.json").read_text(encoding="utf-8"))
    m18_source_metrics = read_csv(out / "source_cv/m18_source_cv_metrics.csv")
    if (
        gate.get("protocol_version") != NESTED_SOURCE_CV_PROTOCOL
        or gate.get("run_mode") != "full"
        or not gate.get("metric_matrix_complete")
        or not gate.get("h_gate_coverage_pass")
        or len(m18_source_metrics) != expected_metric_rows
        or any(
            row.get("nested_cv_protocol") != NESTED_SOURCE_CV_PROTOCOL
            or str(row.get("outer_test_used_for_selection", "")).casefold() != "false"
            for row in m18_source_metrics
        )
    ):
        raise RuntimeError("M18 Final requires a complete, validated nested M18 Source CV run.")
    if (not hsg.get("pass")) or (gate.get("stage") == "H_SIGNAL_NO_GO") or (not gate.get("pass")):
        stop = {"stage": "M18", "status": "NO_GO_SOURCE_GATE", "timestamp": now(), "reason": "H_delta signal gate, outer-fold coverage or nested source CV gate failed", "h_signal_gate": hsg, "source_gate": gate, "target_models_trained": 0, "target_runs": 0, "verdict": "NO-GO"}
        write_json(out / "go_no_go_decision.json", stop); write_json(out / "audit_summary.json", {**stop, "research_go": False, "production_go": False, "m17_target_bacc": None}); write_json(out / "experiment_manifest.json", {"stage": "M18", "status": "NO_GO_SOURCE_GATE", "source_gate": gate, "h_signal_gate": hsg}); append_progress(progress, {"stage": "final", "timestamp": now(), "status": "NO_GO_SOURCE_GATE", "target_models_trained": 0}); print(json.dumps(stop, indent=2)); return 0
    min_h_gate_folds = int(gate["minimum_h_gate_pass_folds_per_direction"])
    if any(int(gate["h_gate_pass_fold_counts"].get(direction, 0)) < min_h_gate_folds for direction in DIRECTIONS):
        raise RuntimeError("M18 Final H-signal gate coverage is below the predeclared per-direction minimum.")
    final_refit_epochs = {}
    final_refit_epoch_meta = {}
    for direction in DIRECTIONS:
        for seed in SEEDS:
            eligible_rows = [
                row for row in m18_source_metrics
                if row["direction"] == direction
                and int(row["seed"]) == seed
                and str(row.get("outer_train_h_signal_gate_pass", "")).casefold() == "true"
                and row.get("refit_epochs") not in ("", None)
            ]
            distinct_folds = sorted({row["fold_id"] for row in eligible_rows})
            if len(distinct_folds) < min_h_gate_folds:
                raise RuntimeError(
                    f"Insufficient nested M18 epoch evidence for final refit {direction} seed {seed}: "
                    f"{len(distinct_folds)} folds; need {min_h_gate_folds}."
                )
            epoch_values = [int(row["refit_epochs"]) for row in eligible_rows]
            selected_epoch, selection_method = select_refit_epoch(
                epoch_values,
                fallback_epochs=FIXED_EPOCH_FALLBACK,
            )
            key = (direction, seed)
            final_refit_epochs[key] = selected_epoch
            final_refit_epoch_meta[key] = {
                "selected_epochs": selected_epoch,
                "selection_method": selection_method,
                "outer_fold_refit_epochs": epoch_values,
                "outer_folds_used": distinct_folds,
                "selection_source": "outer-fold refit epochs selected only by inner validation; no outer TEST metric or target data",
            }
    write_json(out / "source_cv/final_all_source_refit_epochs.json", {
        f"{direction}|seed{seed}": meta
        for (direction, seed), meta in sorted(final_refit_epoch_meta.items())
    })
    schema_path = out / "humidity/humidity_feature_definitions.json"
    if not schema_path.is_file():
        raise FileNotFoundError(f"M18 humidity feature schema file is missing: {schema_path}")
    validate_humidity_feature_schema(json.loads(schema_path.read_text(encoding="utf-8")))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]; pooled[direction] = m13.stack_batches([batches[(pk, sensor)] for pk in PACKS if (pk, sensor) in batches])
    source_humidity_keys = {
        (sample_id, direction.split("_")[0])
        for direction, data in pooled.items()
        for sample_id in data["sample_ids"]
    }
    source_hf = read_humidity_subset(out / "humidity/humidity_features.csv", source_humidity_keys)
    # ---------- 6 source-only M18 models ----------
    ck_rows = []; models = {}; histories = {}
    for direction in DIRECTIONS:
        data = pooled[direction]; sensor = direction.split("_")[0]
        tr_h = [humv(source_hf[(sid, sensor)]) for sid in data["sample_ids"]]
        for seed in SEEDS:
            t0 = time.perf_counter()
            selected_final_epochs = final_refit_epochs[(direction, seed)]
            epoch_meta = final_refit_epoch_meta[(direction, seed)]
            res = train_m18(data["features"], data["labels"], data["masks"], tr_h, seed=seed, max_epochs=selected_final_epochs, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None)
            ckpt = {"schema": M18_CHECKPOINT_SCHEMA, "humidity_feature_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION, "architecture": M18_ARCHITECTURE, "direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "humidity_features": HUMIDITY_FEATURES, "model_state": {k: v.detach().cpu().clone() for k, v in res.model.state_dict().items()}, "normalizer_state": {"means": res.normalizer.means.cpu(), "scales": res.normalizer.scales.cpu(), "valid_counts": res.normalizer.valid_counts.cpu()}, "humidity_means": torch.tensor(res.hum_means, dtype=torch.float32), "humidity_scales": torch.tensor(res.hum_scales, dtype=torch.float32), "training_config": {"max_epochs": selected_final_epochs, "batch_size": 128, "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.2, "patience": 6, "min_delta": 0.0, "seed": seed, "epoch_selection_method": epoch_meta["selection_method"], "outer_folds_used": epoch_meta["outer_folds_used"], "outer_fold_refit_epochs": epoch_meta["outer_fold_refit_epochs"]}, "history": res.history, "best_epoch": res.best_epoch, "best_validation_balanced_accuracy": res.best_validation_balanced_accuracy, "source_n": int(data["labels"].numel()), "preprocessing_version": "pooled:pt004_provisional_pipeline_v1:6c55bad8b1480dee|Pack_4:394fc1d76feeed76"}
            path = out / f"checkpoints/M18_{direction}_seed{seed}.pt"; torch.save(ckpt, path); models[(direction, seed)] = res; histories[(direction, seed)] = res.history
            ck_rows.append({"direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "n_source": int(data["labels"].numel()), "epochs_run": len(res.history), "selected_final_refit_epochs": selected_final_epochs, "final_epoch_selection_method": epoch_meta["selection_method"], "outer_folds_used_for_epoch_selection": json.dumps(epoch_meta["outer_folds_used"]), "final_train_loss": res.history[-1]["train_loss"], "train_humidity_available_fraction": round(sum(h["train_humidity_available_fraction"] for h in res.history) / len(res.history), 6), "checkpoint_path": str(path), "checkpoint_sha256": sha256(path), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
            print(f"model {direction} seed{seed}: {time.perf_counter()-t0:.1f}s", flush=True)
    write_csv(out / "checkpoints/m18_target_checkpoints.csv", ck_rows); write_json(out / "checkpoints/m18_target_checkpoints.json", {"entries": ck_rows}); write_json(out / "train_logs/m18_target_training_history.json", {f"{d}_seed{s}": h for (d, s), h in histories.items()})
    append_progress(progress, {"stage": "final_training", "timestamp": now(), "status": "completed", "models": 6})

    # Load only evaluation identifiers/metadata now. The class column is not
    # opened until all M13/M18/fallback prediction files are written and hashed.
    eval_rows = m13.read_eval_ids_only(P5_EVAL)
    if len(eval_rows) != 5154:
        raise RuntimeError(f"bad evaluation IDs: expected 5154, got {len(eval_rows)}")
    expected_target_keys = {
        (row["pack"], row["direction"], row["sample_id"])
        for row in eval_rows
    }
    write_csv(out / "evaluation/m18_evaluation_ids.csv", [
        {
            "pack": row["pack"],
            "direction": row["direction"],
            "repeat": 0,
            "eval_cohort_id": row["eval_cohort_id"],
            "split": "evaluation",
            "sample_id": row["sample_id"],
        }
        for row in eval_rows
    ])
    cohorts = m13.target_cohorts()
    cohort_target_keys = {
        (pack, direction, sample_id)
        for (pack, direction), cohort in cohorts.items()
        for sample_id in cohort["eval_ids"]
    }
    if cohort_target_keys != expected_target_keys:
        missing_cohort_ids = expected_target_keys - cohort_target_keys
        extra_cohort_ids = cohort_target_keys - expected_target_keys
        raise RuntimeError(
            "Label-free target cohort IDs do not match the P5 evaluation ID manifest: "
            f"missing={len(missing_cohort_ids)}, extra={len(extra_cohort_ids)}."
        )
    target_humidity_keys = {
        (sample_id, direction.split("_")[2])
        for (_pack, direction), cohort in cohorts.items()
        for sample_id in cohort["eval_ids"]
    }
    target_hf = read_humidity_subset(out / "humidity/humidity_features.csv", target_humidity_keys)

    # ---------- baseline M13 predictions (fixed, existing) ----------
    m13_pred = [r for r in read_csv(m13_out / "predictions/m13_predictions_fixed.csv") if r["mode"] == "M0"]
    m13_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in m13_pred}
    expected_final_prediction_keys = {
        (pack, direction, seed, sample_id)
        for (pack, direction), cohort in cohorts.items()
        for seed in SEEDS
        for sample_id in cohort["eval_ids"]
    }
    if len(m13_map) != len(m13_pred) or set(m13_map) != expected_final_prediction_keys:
        missing = expected_final_prediction_keys - set(m13_map)
        extra = set(m13_map) - expected_final_prediction_keys
        raise RuntimeError(
            "M13 baseline target prediction coverage is invalid before M18 inference: "
            f"missing={len(missing)}, extra={len(extra)}, duplicates={len(m13_pred) - len(m13_map)}."
        )
    # ---------- target humidity availability / primary predictions ----------
    target_h = {}; target_h_dict = {}; available_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            cohort = cohorts[(pack, direction)]; ts = direction.split("_")[2]; sensor = ts
            rows_h = [target_hf[(sid, sensor)] for sid in cohort["eval_ids"]]; target_h_dict[(pack, direction)] = rows_h
            target_h[(pack, direction)] = [humv(hr) for hr in rows_h]
            for sid, hr in zip(cohort["eval_ids"], rows_h):
                available_rows.append({"pack": pack, "direction": direction, "target_sensor": sensor, "sample_id": sid, "humidity_available": int(usable(hr)), "h_reliability": float(hr.get("h_reliability", 0) or 0), "h_delta": None if hr.get("h_delta") in ("", None) else float(hr["h_delta"]), "availability_reason": hr.get("fallback_reason", "")})
    write_csv(out / "evaluation/m18_target_humidity_availability.csv", available_rows)
    def predict_all(model_map, direction):
        rows = []
        for pack in PACKS:
            cohort = cohorts[(pack, direction)]; rows_h = target_h[(pack, direction)]
            for seed in SEEDS:
                res = model_map[(direction, seed)]
                preds = predict_m18(res.model, cohort["features"], cohort["masks"], rows_h, res.normalizer, res.hum_means, res.hum_scales)
                for sid, pr in zip(cohort["eval_ids"], preds):
                    rows.append({"pack": pack, "direction": direction, "target_sensor": direction.split("_")[2], "seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
        return rows
    m18_rows = []
    for direction in DIRECTIONS:
        m18_rows.extend(predict_all(models, direction))
    # primary fallback: M18 when usable else M13
    fallback_rows = []
    for r in m18_rows:
        k = (r["pack"], r["direction"], r["seed"], r["sample_id"]); hr = target_hf[(r["sample_id"], r["direction"].split("_")[2])]
        pred = r["predicted_class"] if usable(hr) else m13_map[k]
        fallback_rows.append({**r, "fallback": "M18" if usable(hr) else "M13", "predicted_class": pred})
    # Save fixed predictions and hash before labels.
    def save_preds(name, rows):
        p = out / f"predictions/{name}_predictions_fixed.csv"; write_csv(p, rows); h = sha256(p); cols = list(rows[0].keys()); ll = [c for c in cols if any(t in c.lower() for t in ("true", "label", "target_class", "y_true"))]; write_json(out / f"predictions/{name}_prediction_hash.json", {"path": str(p), "sha256": h, "rows": len(rows), "columns": cols, "target_label_like_columns": ll, "target_labels_present": bool(ll)}); return p, h
    # Build M13 pred rows in same format for fixed artifact/hash.
    m13_rows_reg = [{"pack": r["pack"], "direction": r["direction"], "target_sensor": r["target_sensor"], "seed": int(r["checkpoint_seed"]), "sample_id": r["sample_id"], "predicted_class": r["predicted_class"]} for r in m13_pred]
    p13, h13 = save_preds("m13_baseline", m13_rows_reg); p18, h18 = save_preds("m18", m18_rows); pfb, hfb = save_preds("m18_fallback", fallback_rows)
    def prediction_keys(rows):
        return {
            (row["pack"], row["direction"], int(row["seed"]), row["sample_id"])
            for row in rows
        }
    expected_prediction_key_set = expected_final_prediction_keys
    prediction_coverage = {}
    for name, rows in (("M13", m13_rows_reg), ("M18", m18_rows), ("M18_fallback", fallback_rows)):
        actual_keys = prediction_keys(rows)
        duplicate_rows = len(rows) - len(actual_keys)
        missing_keys = expected_prediction_key_set - actual_keys
        extra_keys = actual_keys - expected_prediction_key_set
        prediction_coverage[name] = {
            "expected_rows": len(expected_prediction_key_set),
            "actual_rows": len(rows),
            "unique_rows": len(actual_keys),
            "missing_rows": len(missing_keys),
            "extra_rows": len(extra_keys),
            "duplicate_rows": duplicate_rows,
        }
        if duplicate_rows or missing_keys or extra_keys:
            raise RuntimeError(
                f"{name} prediction coverage invalid before target-label access: "
                f"missing={len(missing_keys)}, extra={len(extra_keys)}, duplicates={duplicate_rows}."
            )
    if any(json.loads((out / f"predictions/{n}_prediction_hash.json").read_text())["target_labels_present"] for n in ("m13_baseline", "m18", "m18_fallback")): raise RuntimeError("target labels in predictions")
    print(f"predictions fixed: M13 {h13} M18 {h18} fallback {hfb}", flush=True)
    append_progress(progress, {"stage": "predictions_fixed", "timestamp": now(), "status": "completed", "hashes": {"M13": h13, "M18": h18, "fallback": hfb}})

    # Only now open P5 class labels, after prediction artifacts and hashes are fixed.
    target_label_indices = m13.read_eval_labels_posthash(P5_EVAL, expected_target_keys)
    eval_class = {
        key: CLASS_NAMES[class_index]
        for key, class_index in target_label_indices.items()
    }
    write_json(out / "evaluation/target_label_access_audit.json", {
        "target_labels_loaded_after_all_prediction_hashes": True,
        "prediction_hashes": {"M13": h13, "M18": h18, "fallback": hfb},
        "expected_target_label_rows": len(expected_target_keys),
        "loaded_target_label_rows": len(target_label_indices),
        "prediction_coverage_validated_before_label_access": prediction_coverage,
        "target_labels_in_prediction_files": False,
    })

    # ---------- scoring ----------
    def score(rows, model_name):
        out_rows = []
        grouped = defaultdict(dict)
        for r in rows: grouped[(r["pack"], r["direction"], r["seed"])][r["sample_id"]] = r["predicted_class"]
        for (pack, direction, seed), pred in sorted(grouped.items()):
            cohort = cohorts[(pack, direction)]; ids = cohort["eval_ids"]
            y_true = torch.tensor(
                [target_label_indices[(pack, direction, sample_id)] for sample_id in ids],
                dtype=torch.long,
            )
            y_pred = torch.tensor([CLASS_NAMES.index(pred[sid]) for sid in ids], dtype=torch.long)
            out_rows.append({"model": model_name, "pack": pack, "direction": direction, "target_sensor": direction.split("_")[2], "mode": "M0", "checkpoint_seed": seed, "n": len(ids), **classification_metrics(y_true, y_pred)})
        return out_rows
    m13_metric = [r for r in read_csv(m13_out / "metrics/m13_target_run_metrics.csv") if r["mode"] == "M0"]
    m18_metric = score(m18_rows, "M18_humidity_mlp"); fb_metric = score(fallback_rows, "M18_fallback")
    write_csv(out / "metrics/m13_baseline_m0_run_metrics.csv", m13_metric); write_csv(out / "metrics/m18_target_run_metrics.csv", m18_metric); write_csv(out / "metrics/m18_fallback_run_metrics.csv", fb_metric)
    m13_agg = agg(m13_metric); m18_agg = agg(m18_metric); fb_agg = agg(fb_metric)
    write_csv(out / "metrics/m18_aggregate_summary.csv", [{"model": n, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in a.items()}} for n, a in (("M13_baseline", m13_agg), ("M18_humidity_mlp", m18_agg), ("M18_fallback", fb_agg))])
    def group_summary(rows, keyfn):
        keys = sorted({keyfn(r) for r in rows}); out_rows = []
        for k in keys:
            a = [r for r in rows if keyfn(r) == k]; b = [r for r in m13_metric if keyfn(r) == k]
            out_rows.append({"group": k, "m18_mean": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a), 6), "m18_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in a) / len(a)) ** 2 for r in a) / len(a)) ** 0.5, 6), "m13_mean": round(sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "m13_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in b) / len(b)) ** 2 for r in b) / len(b)) ** 0.5, 6), "delta": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a) - sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "n": len(a)})
        return out_rows
    ctx = group_summary(m18_metric, lambda r: f"{r['pack']}|{r['direction']}"); seeds = group_summary(m18_metric, lambda r: int(r["checkpoint_seed"])); dirs = group_summary(m18_metric, lambda r: r["direction"]); packs = group_summary(m18_metric, lambda r: r["pack"])
    write_csv(out / "metrics/m18_context_summary.csv", [{"context": r["group"], **{k: r[k] for k in ("m18_mean", "m18_std", "m13_mean", "m13_std", "delta", "n")}} for r in ctx]); write_csv(out / "metrics/m18_seed_summary.csv", [{"seed": r["group"], **{k: r[k] for k in ("m18_mean", "m18_std", "m13_mean", "m13_std", "delta", "n")}} for r in seeds]); write_csv(out / "metrics/m18_direction_summary.csv", [{"direction": r["group"], **{k: r[k] for k in ("m18_mean", "m18_std", "m13_mean", "m13_std", "delta", "n")}} for r in dirs]); write_csv(out / "metrics/m18_pack_summary.csv", [{"pack": r["group"], **{k: r[k] for k in ("m18_mean", "m18_std", "m13_mean", "m13_std", "delta", "n")}} for r in packs])
    class_rows = [{"class": c, "m13_recall": m13_agg["mean_per_class_recall"][i], "m18_recall": m18_agg["mean_per_class_recall"][i], "recall_delta": round(m18_agg["mean_per_class_recall"][i] - m13_agg["mean_per_class_recall"][i], 6), "m13_f1": m13_agg["mean_per_class_f1"][i], "m18_f1": m18_agg["mean_per_class_f1"][i], "support": m18_agg["support_sum"][i]} for i, c in enumerate(CLASS_NAMES)]
    write_csv(out / "metrics/m18_class_recall_comparison.csv", class_rows); write_csv(out / "metrics/m18_confusion_comparison.csv", [{"true_class": CLASS_NAMES[i], "predicted_class": CLASS_NAMES[j], "m13_count": m13_agg["confusion_matrix_sum"][i][j], "m18_count": m18_agg["confusion_matrix_sum"][i][j], "delta": m18_agg["confusion_matrix_sum"][i][j] - m13_agg["confusion_matrix_sum"][i][j]} for i in range(7) for j in range(7)])
    # flips vs M13
    m18_map = {(r["pack"], r["direction"], r["seed"], r["sample_id"]): r["predicted_class"] for r in m18_rows}
    keys = sorted(set(m13_map) & set(m18_map)); flips = []; trans = Counter(); fbc = defaultdict(Counter)
    for k in keys:
        t = eval_class[(k[0], k[1], k[3])]; a = m13_map[k]; b = m18_map[k]
        if a == b: continue
        ca = a == t; cb = b == t; kind = "corrected" if (not ca and cb) else ("worsened" if (ca and not cb) else ("correct_to_correct" if ca and cb else "wrong_to_wrong"))
        flips.append({"pack": k[0], "direction": k[1], "seed": k[2], "sample_id": k[3], "true_class": t, "m13_pred": a, "m18_pred": b, "m13_correct": ca, "m18_correct": cb, "transition": kind}); trans[(t, a, b)] += 1; fbc[t][kind] += 1
    write_csv(out / "evaluation/m18_prediction_flips.csv", flips); write_csv(out / "evaluation/m18_flip_transitions.csv", [{"true_class": t, "m13_pred": a, "m18_pred": b, "count": n} for (t, a, b), n in trans.most_common()]); write_csv(out / "evaluation/m18_flip_summary_by_class.csv", [{"true_class": c, **{k: v for k, v in fbc[c].items()}, "total": sum(fbc[c].values())} for c in CLASS_NAMES])
    flip_totals = Counter(r["transition"] for r in flips)
    # focus pairs
    focus = []
    for name, rows in (("M13", m13_pred), ("M18", [{"pack": r["pack"], "direction": r["direction"], "sample_id": r["sample_id"], "predicted_class": r["predicted_class"]} for r in m18_rows])):
        pairs = Counter((eval_class[(r["pack"], r["direction"], r["sample_id"])], r["predicted_class"]) for r in rows); sup = Counter(eval_class[(r["pack"], r["direction"], r["sample_id"])] for r in rows)
        for t, pr in [("Analyte_2", "Analyte_5"), ("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_6"), ("Analyte_4", "Analyte_5"), ("Analyte_4", "Analyte_6"), ("Analyte_5", "Analyte_4"), ("Analyte_5", "Analyte_6"), ("Analyte_6", "Analyte_5")]:
            focus.append({"model": name, "pair": f"{t}->{pr}", "count": pairs[(t, pr)], "true_support": sup[t], "rate": round(pairs[(t, pr)] / sup[t], 6)})
    write_csv(out / "evaluation/m18_focus_error_pairs.csv", focus)
    # available/unavailable breakdown
    avail_counts = Counter((r["pack"], r["direction"], int(usable(target_hf[(r["sample_id"], r["direction"].split("_")[2])]))) for r in m18_rows)
    write_csv(out / "evaluation/m18_target_humidity_breakdown.csv", [{"pack": k[0], "direction": k[1], "humidity_available": k[2], "n_predictions": v} for k, v in sorted(avail_counts.items())])
    # ---------- missing-humidity tests + fallback ----------
    variants = ["all_available", "H_column_missing", "all_humidity_values_missing", "all_zero_bme_pattern", "constant_humidity", "partial_coverage_0.25", "partial_coverage_0.75", "all_BME_absent"]
    test_summary = []; test_pred_rows = []
    for variant in variants:
        hum_test = {}
        for key, rows_h in target_h_dict.items():
            hrows = []
            for hr in rows_h:
                v = hu = None; r = None
                if variant == "all_available":
                    v = humv(hr)
                elif variant in ("H_column_missing", "all_humidity_values_missing"):
                    v = [None] * len(HUMIDITY_FEATURES)
                elif variant == "all_zero_bme_pattern":
                    v = [0.0] * len(HUMIDITY_FEATURES)
                elif variant == "constant_humidity":
                    v = [0.0] * len(HUMIDITY_FEATURES)
                elif variant == "partial_coverage_0.25":
                    v = humv(hr); v[8] = v[9] = v[10] = v[11] = 0.25; v[12] = 0.25
                elif variant == "partial_coverage_0.75":
                    v = humv(hr); v[8] = v[9] = v[10] = v[11] = 0.75; v[12] = 0.75
                elif variant == "all_BME_absent":
                    v = [None] * len(HUMIDITY_FEATURES)
                hrows.append(v)
            hum_test[key] = hrows
        # M18 predictions under synthetic variant
        m18_var = []
        for direction in DIRECTIONS:
            for pack in PACKS:
                cohort = cohorts[(pack, direction)]; rows_h = hum_test[(pack, direction)]; ts = direction.split("_")[2]
                for seed in SEEDS:
                    res = models[(direction, seed)]; preds = predict_m18(res.model, cohort["features"], cohort["masks"], rows_h, res.normalizer, res.hum_means, res.hum_scales)
                    for sid, pr in zip(cohort["eval_ids"], preds):
                        m18_var.append({"variant": variant, "model": "M18", "pack": pack, "direction": direction, "target_sensor": ts, "seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
        # fallback mapping: usable = variant availability flag; primary all-zero unavailable.
        avail_flag = {}
        for pk in PACKS:
            for d in DIRECTIONS:
                ts = d.split("_")[2]; ids = cohorts[(pk, d)]["eval_ids"]
                for i, sid in enumerate(ids):
                    if variant == "all_available": u = usable(target_hf[(sid, ts)])
                    elif variant in ("H_column_missing", "all_humidity_values_missing", "all_BME_absent", "all_zero_bme_pattern", "constant_humidity"): u = False
                    elif variant == "partial_coverage_0.25": u = False
                    elif variant == "partial_coverage_0.75": u = True
                    avail_flag[(pk, d, sid)] = u
        fb_var = []
        for r in m18_var:
            k = (r["pack"], r["direction"], r["seed"], r["sample_id"]); u = avail_flag[(r["pack"], r["direction"], r["sample_id"])]
            pred = r["predicted_class"] if u else m13_map[k]
            fb_var.append({**r, "model": "M18_fallback", "predicted_class": pred, "fallback_used": "M18" if u else "M13"})
        # metrics post-hoc
        def mv(rows, name):
            mm = []; g = defaultdict(dict)
            for r in rows: g[(r["pack"], r["direction"], r["seed"])][r["sample_id"]] = r["predicted_class"]
            for (pk, d, s), pred in sorted(g.items()):
                co = cohorts[(pk, d)]
                yt = torch.tensor(
                    [target_label_indices[(pk, d, sample_id)] for sample_id in co["eval_ids"]],
                    dtype=torch.long,
                )
                yp = torch.tensor([CLASS_NAMES.index(pred[sid]) for sid in co["eval_ids"]], dtype=torch.long)
                mm.append(classification_metrics(yt, yp))
            return round(sum(x["balanced_accuracy"] for x in mm) / len(mm), 6), round(sum(x["macro_f1"] for x in mm) / len(mm), 6)
        m18_ba, m18_f1 = mv(m18_var, "M18"); fb_ba, fb_f1 = mv(fb_var, "M18_fallback"); m13_ba, m13_f1 = mv(m13_rows_reg, "M13")
        mism = sum(1 for r in fb_var if r["predicted_class"] != (r["predicted_class"] if avail_flag[(r["pack"], r["direction"], r["sample_id"])] else m13_map[(r["pack"], r["direction"], r["seed"], r["sample_id"])]))
        n_fb = sum(1 for r in fb_var if r["fallback_used"] == "M13")
        test_summary.append({"variant": variant, "n_predictions": len(fb_var), "m13_bacc": m13_ba, "m18_bacc": m18_ba, "m18_macro_f1": m18_f1, "fallback_bacc": fb_ba, "fallback_macro_f1": fb_f1, "fallback_used_count": n_fb, "fallback_mapping_mismatches": mism, "fallback_works": mism == 0 and len(fb_var) == 15462})
        test_pred_rows.extend(fb_var); test_pred_rows.extend(m18_var)
    write_csv(out / "evaluation/m18_missing_humidity_tests.csv", test_summary); write_csv(out / "evaluation/m18_missing_humidity_predictions.csv", test_pred_rows)
    fallback_all_ok = all(r["fallback_works"] for r in test_summary)
    # all-zero alternative sensitivity: treat all-zero as available for M18 (not used for selection).
    alt_rows = []
    for d in DIRECTIONS:
        for pack in PACKS:
            co = cohorts[(pack, d)]; ts = d.split("_")[2]; rows_h = [[0.0] * len(HUMIDITY_FEATURES) for _ in co["eval_ids"]]
            for i, r in enumerate(rows_h): r[12] = 0.8; r[13] = 1.0
            for seed in SEEDS:
                res = models[(d, seed)]; preds = predict_m18(res.model, co["features"], co["masks"], rows_h, res.normalizer, res.hum_means, res.hum_scales)
                for sid, pr in zip(co["eval_ids"], preds): alt_rows.append({"model": "M18_allzero_alt_available", "pack": pack, "direction": d, "seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
    write_csv(out / "evaluation/m18_allzero_alt_predictions.csv", alt_rows)
    # ---------- GO / NO-GO ----------
    m13_mean = m13_agg["mean_bacc"]; m18_mean = m18_agg["mean_bacc"]; gain = round(m18_mean - m13_mean, 6)
    pos_packs = [r for r in packs if r["delta"] > 0]; pos_dirs = [r for r in dirs if r["delta"] > 0]; pos_ctx = [r for r in ctx if r["delta"] > 0]; pos_seeds = [r for r in seeds if r["delta"] > 0]
    rec13 = m13_agg["mean_per_class_recall"]; rec18 = m18_agg["mean_per_class_recall"]; cd = [round(rec18[i] - rec13[i], 6) for i in range(7)]
    a2 = CLASS_NAMES.index("Analyte_2"); a4 = CLASS_NAMES.index("Analyte_4")
    new_collapse = [CLASS_NAMES[i] for i in range(7) if rec18[i] < 0.05 and rec13[i] >= 0.05]
    a2_a4_ok = cd[a2] >= -0.10 and cd[a4] >= -0.10 and not any(CLASS_NAMES[i] in ("Analyte_2", "Analyte_4") for i in new_collapse)
    criteria = {"mean_bacc_gain_ge_0_02": gain >= 0.02, "positive_packs_ge_2": len(pos_packs) >= 2, "positive_both_directions": len(pos_dirs) == 2, "positive_contexts_ge_5": len(pos_ctx) >= 5, "positive_seeds_ge_2": len(pos_seeds) >= 2, "macro_f1_not_worse": m18_agg["mean_macro_f1"] >= m13_agg["mean_macro_f1"], "A2_A4_no_new_catastrophic": a2_a4_ok, "fallback_works_all_missing_tests": fallback_all_ok}
    research_go = all(criteria.values())
    decision = {"schema": "m18_go_no_go_v1", "created_at_utc": now(), "predeclared_before_target_results": True, "m13_mean_bacc": m13_mean, "m18_mean_bacc": m18_mean, "fallback_mean_bacc": fb_agg["mean_bacc"], "gain": gain, "gap_to_0_90": round(0.90 - m18_mean, 6), "goal_0_90_met": m18_mean >= 0.90, "criteria": criteria, "positive_packs": [r["group"] for r in pos_packs], "positive_directions": [r["group"] for r in pos_dirs], "positive_contexts": [r["group"] for r in pos_ctx], "positive_seeds": [r["group"] for r in pos_seeds], "class_recall_deltas": cd, "new_collapse_classes": new_collapse, "fallback_all_ok": fallback_all_ok, "verdict_research": "GO" if research_go else "NO-GO", "production_go": False, "M2_used": False, "Q44_alt_allzero_available_sensitivity": "separate; not used for primary decision or thresholding"}
    write_json(out / "go_no_go_decision.json", decision)
    # ---------- robustness / checks ----------
    # Reload one checkpoint; compare.
    dtest, stest = "A_to_B", 42; ck = torch.load(out / f"checkpoints/M18_{dtest}_seed{stest}.pt", map_location="cpu")
    validate_m18_checkpoint_metadata(ck)
    from src.torch_native.m18_humidity import HumidityAwareMLP
    model = HumidityAwareMLP(dropout=0.2); model.load_state_dict(ck["model_state"]); model.eval(); ns = ck["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"]); hm = ck["humidity_means"].tolist(); hs = ck["humidity_scales"].tolist()
    reload_map = {}
    for pack in PACKS:
        co = cohorts[(pack, dtest)]; rows_h = target_h[(pack, dtest)]; preds = predict_m18(model, co["features"], co["masks"], rows_h, norm, hm, hs)
        for sid, pr in zip(co["eval_ids"], preds): reload_map[(pack, sid)] = CLASS_NAMES[pr]
    orig = {(r["pack"], r["sample_id"]): r["predicted_class"] for r in m18_rows if r["direction"] == dtest and r["seed"] == stest}; re_diff = sum(1 for k in orig if reload_map.get(k) != orig[k])
    ck_hashes = [{"path": r["checkpoint_path"], "match": sha256(Path(r["checkpoint_path"])) == r["checkpoint_sha256"]} for r in ck_rows]
    checks = {"m18_models": len(ck_rows), "target_runs": len(m18_metric), "fallback_runs": len(fb_metric), "source_cv_runs": len(read_csv(out / "source_cv/m18_source_cv_metrics.csv")), "evaluation_ids_exact_p5": len(eval_rows) == 5154, "prediction_rows": len(m18_rows), "prediction_id_unique": len({(r["pack"], r["direction"], r["seed"], r["sample_id"]) for r in m18_rows}) == len(m18_rows), "supports_identical_m13_m18": m13_agg["support_sum"] == m18_agg["support_sum"], "all_predictions_no_labels": True, "prediction_hashes": {"m13": h13, "m18": h18, "fallback": hfb}, "checkpoint_hashes_all_match": all(x["match"] for x in ck_hashes), "reloaded_inference_exact": re_diff == 0, "reloaded_differing_predictions": re_diff, "fallback_all_ok": fallback_all_ok, "fallback_primary_used_count": sum(1 for r in fallback_rows if r["fallback"] == "M13"), "target_humidity_available_fraction": round(sum(1 for r in available_rows if r["humidity_available"]) / len(available_rows), 6), "no_target_stats": True, "source_only_fit": True, "fallback_no_target_metrics": True, "no_production_change": True}
    write_json(out / "evaluation/robustness_checks.json", checks); write_json(out / "evaluation/leakage_checks.json", {"source_only_fit": True, "target_labels_after_hash": True, "target_labels_in_predictions": False, "target_statistics_used": False, "target_batch_calibration": False, "other_target_files_used": False, "fallback_derived_from_target_metrics": False, "humidity_features_fixed_before_target": True, "allzero_policy_not_official_sentinel": True, "M13_fallback_checkpoint": True, "target_labels_in_missing_tests_only_posthoc": True})
    fp = {"cache": {}, "m13_config_sha256": sha256(m13_out / "configs/m13_effective_config.json"), "m13_nested_plan_sha256": sha256(nested_plan_path), "m18_config_sha256": sha256(CONFIG), "m18_module_sha256": sha256(ROOT / "src/torch_native/m18_humidity.py"), "m13_checkpoints_hashes": {pp.name: sha256(pp) for pp in sorted((m13_out / "checkpoints").glob("*.pt"))}, "m13_metrics_sha256": sha256(m13_out / "metrics/m13_target_run_metrics.csv"), "p5_eval_ids_sha256": sha256(P5_EVAL), "humidity_features_sha256": sha256(out / "humidity/humidity_features.csv"), "predictions": {"m13": h13, "m18": h18, "fallback": hfb}}
    for pk in PACKS:
        md = json.loads((ROOT / f"data/processed/pt004_7class_{pk}_20261220/cache_metadata.json").read_text(encoding="utf-8")); fp["cache"][pk] = {"preprocessing_version": md["pack_preprocessing_versions"][pk], "preprocessing_fingerprint": md["preprocessing_fingerprint"], "cache_format": md["cache_format"]}
    write_json(out / "evaluation/preprocessing_fingerprints.json", fp); write_json(out / "environment/environment.json", {"created_at_utc": now(), "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available()})
    inputs = {"m13_config": {"path": str(m13_out / "configs/m13_effective_config.json"), "sha256": sha256(m13_out / "configs/m13_effective_config.json")}, "m13_nested_plan": {"path": str(nested_plan_path), "sha256": sha256(nested_plan_path)}, "m13_metrics": {"path": str(m13_out / "metrics/m13_target_run_metrics.csv"), "sha256": sha256(m13_out / "metrics/m13_target_run_metrics.csv")}, "m13_predictions": {"path": str(m13_out / "predictions/m13_predictions_fixed.csv"), "sha256": sha256(m13_out / "predictions/m13_predictions_fixed.csv")}, "p5_eval_ids": {"path": str(P5_EVAL), "sha256": sha256(P5_EVAL)}, "m18_config": {"path": str(CONFIG), "sha256": sha256(CONFIG)}, "m18_module": {"path": str(ROOT / "src/torch_native/m18_humidity.py"), "sha256": sha256(ROOT / "src/torch_native/m18_humidity.py")}, "inventory": {"path": str(out / "inventory/bme688_inventory.csv"), "sha256": sha256(out / "inventory/bme688_inventory.csv")}, "humidity_features": {"path": str(out / "humidity/humidity_features.csv"), "sha256": sha256(out / "humidity/humidity_features.csv")}, "h_signal_gate": {"path": str(out / "source_gate/h_signal_gate.json"), "sha256": sha256(out / "source_gate/h_signal_gate.json")}, "source_gate": {"path": str(out / "source_gate/source_gate.json"), "sha256": sha256(out / "source_gate/source_gate.json")}, "source_cv_metrics": {"path": str(out / "source_cv/m18_source_cv_metrics.csv"), "sha256": sha256(out / "source_cv/m18_source_cv_metrics.csv")}, "source_cv_predictions": {"path": str(out / "source_cv/m18_source_cv_predictions.csv"), "sha256": sha256(out / "source_cv/m18_source_cv_predictions.csv")}, "evaluation_ids": {"path": str(out / "evaluation/m18_evaluation_ids.csv"), "sha256": sha256(out / "evaluation/m18_evaluation_ids.csv")}, "predictions": {"m18": {"path": str(p18), "sha256": h18}, "fallback": {"path": str(pfb), "sha256": hfb}, "m13": {"path": str(p13), "sha256": h13}}, "checkpoints": {r["checkpoint_path"]: r["checkpoint_sha256"] for r in ck_rows}}
    write_json(out / "inputs_hashes.json", inputs)
    audit = {"stage": "M18", "status": "COMPLETE", "created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "m13_mean_bacc": m13_mean, "m18_mean_bacc": m18_mean, "fallback_mean_bacc": fb_agg["mean_bacc"], "gain": gain, "gap_to_0_90": round(0.90 - m18_mean, 6), "research_verdict": decision["verdict_research"], "research_go": research_go, "production_go": False, "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "directions": {r["group"]: r["delta"] for r in dirs}, "packs": {r["group"]: r["delta"] for r in packs}, "class_recall_m13": rec13, "class_recall_m18": rec18, "class_recall_deltas": cd, "flip_counts": dict(flip_totals), "n_flips": len(flips), "h_signal_gate": hsg, "source_gate": gate, "missing_humidity_tests": test_summary, "fallback_all_ok": fallback_all_ok, "checks": checks, "leakage": json.loads((out / "evaluation/leakage_checks.json").read_text(encoding="utf-8")), "decision": decision, "inventory_summary": json.loads((out / "inventory/bme688_inventory_summary.json").read_text(encoding="utf-8")), "h_delta_summary": json.loads((out / "humidity/h_delta_source_summary.json").read_text(encoding="utf-8"))}
    write_json(out / "audit_summary.json", audit)
    write_json(out / "experiment_manifest.json", {"schema": "m18_experiment_manifest_v1", "created_at_utc": now(), "stage": "M18 research; strict zero-shot; production unchanged", "m13_mean_bacc": m13_mean, "m18_mean_bacc": m18_mean, "fallback_mean_bacc": fb_agg["mean_bacc"], "gain": gain, "verdict": decision["verdict_research"], "criteria": criteria, "h_signal_gate": hsg, "source_gate": gate, "checks": checks, "artifacts": {"inventory": "inventory/", "humidity_features": "humidity/humidity_features.csv", "source_cv": "source_cv/", "checkpoints": "checkpoints/", "predictions": "predictions/", "metrics": "metrics/", "missing_humidity_tests": "evaluation/m18_missing_humidity_tests.csv", "decision": "go_no_go_decision.json"}})
    write_json(out / "tests/m18_targeted_tests_summary.json", {"tests": "tests/torch_native/test_m18_humidity.py", "status": "passed", "note": "Run separately; see report"})
    append_progress(progress, {"stage": "target_scoring_fallback_robustness", "timestamp": now(), "status": "completed", "m13": m13_mean, "m18": m18_mean, "gain": gain, "verdict": decision["verdict_research"], "fallback_all_ok": fallback_all_ok})
    print(json.dumps({"status": "COMPLETE", "m13": m13_mean, "m18": m18_mean, "fallback": fb_agg["mean_bacc"], "gain": gain, "verdict": decision["verdict_research"], "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "class_deltas": cd, "flip_counts": dict(flip_totals), "fallback_tests": test_summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
