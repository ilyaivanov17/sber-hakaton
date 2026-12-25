#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M22 square-root Pack-by-class-balanced loss: source-only nested CV and source gate."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import hashlib
import json
import math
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
    HUMIDITY_FEATURES,
    humidity_usable,
    humidity_values_from_row,
    validate_humidity_feature_schema,
)
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    M22_OBJECTIVE,
    _validate_alpha,
    pack_class_sample_weights,
    predict_m22,
    train_m22,
)
from src.torch_native.nested_source_cv import (  # noqa: E402
    FIXED_EPOCH_FALLBACK,
    INNER_FOLD_COUNT,
    NESTED_SOURCE_CV_PROTOCOL,
    build_nested_source_cv_plan,
    select_refit_epoch,
)
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402

OUT = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225"
M13 = ROOT / "artifacts/m13_nested_source_cv_20261224"
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
M20 = ROOT / "artifacts/m20_residual_humidity_gating_20261225"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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
            f"M20 humidity CSV is missing {len(missing)} required source rows; examples={preview}"
        )
    return found


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_progress(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f: f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_m20", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def humv(row):
    return humidity_values_from_row(row)


def h_available(row):
    return bool(int(float(row.get("humidity_available", 0) or 0))) and (float(row.get("h_reliability", 0) or 0) >= 0.5)


def metrics_row(y, pred, extra):
    m = compute_classification_metrics(y, pred, require_all_true_classes=True)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    cm = m.confusion_matrix.tolist(); total = sum(sum(r) for r in cm)
    return {**extra, "n": len(y), "balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / total, 6), "macro_f1": round(float(f1.mean().item()), 6), "per_class_recall": json.dumps([round(float(v), 6) for v in recall.tolist()]), "per_class_f1": json.dumps([round(float(v), 6) for v in f1.tolist()]), "per_class_support": json.dumps([int(v) for v in support.tolist()]), "confusion_matrix": json.dumps(cm)}


def eta(groups):
    vals = [v for g in groups.values() for v in g]
    if len(vals) < 3: return None
    m = sum(vals) / len(vals); sst = sum((v - m) ** 2 for v in vals); ssb = sum(len(g) * (sum(g) / len(g) - m) ** 2 for g in groups.values() if g)
    return round(ssb / sst, 6) if sst > 0 else None


def pearson(xs, ys):
    n = len(xs)
    if n < 3: return None
    mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return round(sxy / math.sqrt(sxx * syy), 6) if sxx > 0 and syy > 0 else None


def outer_train_h_signal_eta(data, humidity_rows, sensor, indices):
    """H_delta class eta-squared using only one outer TRAIN partition."""
    grouped = defaultdict(list)
    for index in indices:
        sample_id = data["sample_ids"][index]
        row = humidity_rows.get((sample_id, sensor))
        if row is None or not h_available(row):
            continue
        raw = row.get("h_delta")
        if raw in ("", None):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            grouped[data["canonical_labels"][index]].append(value)
    if set(grouped) != set(CLASS_NAMES):
        return None
    return eta(grouped)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--m13-out", default=str(M13), help="M13 output directory produced by the nested Source CV runner.")
    ap.add_argument("--m18-out", default=str(M18), help="Validated M18 nested Source CV baseline and humidity-feature source.")
    ap.add_argument("--m20-out", default=str(M20), help="Validated M20 nested Source CV source-only control.")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--preflight-only", action="store_true", help="Validate M13/M18 source inputs and alignment without fitting M22.")
    args = ap.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    m13_out = Path(args.m13_out).resolve()
    m18_out = Path(args.m18_out).resolve()
    m20_out = Path(args.m20_out).resolve()
    for d in ("humidity", "source_cv/runs", "source_cv/inner_predictions", "source_cv/weight_diagnostics", "tests", "source_gate", "configs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    progress = out / "m22_progress.jsonl"
    config = json.loads((ROOT / "configs/m22_pack_class_balanced_loss.json").read_text(encoding="utf-8"))
    pack_balance_alpha = _validate_alpha(config["intervention"]["alpha"])
    if abs(pack_balance_alpha - M22_ALPHA) > 1e-12:
        raise RuntimeError("M22 alpha must match the fixed pre-registered value 0.5.")
    schema_path = m18_out / "humidity/humidity_feature_definitions.json"
    if not schema_path.is_file():
        raise FileNotFoundError(f"M18 humidity feature schema file is missing: {schema_path}")
    validate_humidity_feature_schema(json.loads(schema_path.read_text(encoding="utf-8")))
    min_h_gate_folds = int(config["source_gate"]["minimum_outer_train_h_signal_gate_pass_folds_per_direction"])
    if min_h_gate_folds < 1 or min_h_gate_folds > 12:
        raise ValueError("minimum_outer_train_h_signal_gate_pass_folds_per_direction must be between 1 and 12.")
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([batches[(pk, sensor)] for pk in PACKS if (pk, sensor) in batches])
    source_humidity_keys = {
        (sample_id, direction.split("_")[0])
        for direction, data in pooled.items()
        for sample_id in data["sample_ids"]
    }
    humidity_csv_path = m18_out / "humidity/humidity_features.csv"
    humidity_csv_sha256 = sha256(humidity_csv_path)
    declared_humidity_sha256 = config["feature_contract"]["humidity_features_csv_sha256"]
    if humidity_csv_sha256 != declared_humidity_sha256:
        raise RuntimeError(
            "M22 refuses a different M18 humidity feature CSV: "
            f"expected={declared_humidity_sha256}, actual={humidity_csv_sha256}"
        )
    hf = read_humidity_subset(humidity_csv_path, source_humidity_keys)
    write_json(out / "configs/m22_pack_class_balanced_loss.json", config)
    write_json(out / "inputs_hashes.json", {
        "m13_source_metrics_sha256": sha256(m13_out / "source_cv/m13_source_cv_metrics.csv"),
        "m13_source_predictions_sha256": sha256(m13_out / "source_cv/m13_source_cv_predictions.csv"),
        "m13_nested_plan_sha256": sha256(m13_out / "source_cv/nested_cv_plan.json"),
        "m13_fold_sample_ids_sha256": sha256(m13_out / "source_cv/source_cv_fold_sample_ids.csv"),
        "m18_source_metrics_sha256": sha256(m18_out / "source_cv/m18_source_cv_metrics.csv"),
        "m18_source_predictions_sha256": sha256(m18_out / "source_cv/m18_source_cv_predictions.csv"),
        "m18_humidity_features_sha256": humidity_csv_sha256,
        "m18_humidity_schema_sha256": sha256(schema_path),
        "m20_source_metrics_sha256": sha256(m20_out / "source_cv/m20_source_cv_metrics.csv"),
        "m20_source_predictions_sha256": sha256(m20_out / "source_cv/m20_source_cv_predictions.csv"),
        "m20_inner_metrics_sha256": sha256(m20_out / "source_cv/m20_nested_inner_metrics.csv"),
        "m20_source_gate_sha256": sha256(m20_out / "source_cv/source_gate.json"),
        "m20_config_sha256": sha256(ROOT / "configs/m20_residual_humidity_gating.json"),
        "m20_runner_sha256": sha256(ROOT / "scripts/run_m20_source_cv.py"),
        "m22_runner_sha256": sha256(Path(__file__)),
        "m22_model_sha256": sha256(ROOT / "src/torch_native/m22_pack_class_balanced_loss.py"),
        "m22_config_sha256": sha256(ROOT / "configs/m22_pack_class_balanced_loss.json"),
        "m22_precheck_script_sha256": sha256(ROOT / "scripts/analyze_m22_pack_class_balance.py"),
        "m22_partition_summary_sha256": sha256(ROOT / "artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic/source_pack_class_balance_summary.json"),
        "m22_precheck_report_sha256": sha256(ROOT / "artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic/SOURCE_PRECHECK_REPORT.md"),
        "target_data_used": False,
    })
    # ---------- H_delta source-only diagnostics (source samples only) ----------
    diag_rows = []; hd_by_class = defaultdict(list); hd_by_pack_class = defaultdict(list); hd_by_date = defaultdict(list); source_h_delta = {}
    for direction in DIRECTIONS:
        data = pooled[direction]; sensor = direction.split("_")[0]
        for sid, label in zip(data["sample_ids"], data["canonical_labels"]):
            cls = label.split("::")[-1]; hr = hf.get((sid, sensor))
            if not hr: continue
            useful = h_available(hr); hd = None if hr.get("h_delta") in ("", None) else float(hr["h_delta"])
            source_h_delta[(sid, sensor)] = hd
            if hd is not None:
                hd_by_class[cls].append(hd); hd_by_pack_class[(sid.split("__")[0], sensor, cls)].append(hd); hd_by_date[sid.split("__")[-1][:8]].append(hd)
            diag_rows.append({"direction": direction, "sample_id": sid, "pack": sid.split("__")[0], "sensor": sensor, "class": cls, "h_available": int(useful), "h_delta": hd, "h_reliability": float(hr.get("h_reliability", 0) or 0)})
    eta_overall = eta(hd_by_class)
    eta_pack = {}
    for pk in PACKS:
        for sensor in ("A", "B"):
            groups = {c: hd_by_pack_class[(pk, sensor, c)] for c in CLASS_NAMES}
            eta_pack[f"{pk}|{sensor}"] = eta(groups)
    # Correlation of H_delta with MOX summary features (source-only): R1/R2 means, mask mean, temp support.
    m15 = ROOT / "artifacts/m15_class_separability_audit_20261223/features/feature_sample_summary.csv"
    mox_rows = {(r["sample_id"], r["sensor"]): r for r in read_csv(m15)} if m15.exists() else {}
    corr = {}
    for name in ("cool_R1", "cool_R2", "mask_mean", "temp_support_cooling", "temp_range"):
        xs = []; ys = []
        for (sid, sensor), hd in source_h_delta.items():
            mr = mox_rows.get((sid, sensor))
            if hd is None or not mr: continue
            try: v = float(mr.get(name, ""))
            except Exception: continue
            xs.append(hd); ys.append(v)
        corr[name] = pearson(xs, ys)
    hdiag = {"created_at_utc": now(), "source_samples": len(source_h_delta), "h_delta_eta2_overall": eta_overall, "h_delta_eta2_by_pack_sensor": eta_pack, "class_stats_by_direction": {d: {c: {"n": len([r for r in diag_rows if r["direction"] == d and r["class"] == c and r["h_delta"] is not None]), "mean": round(sum([r["h_delta"] for r in diag_rows if r["direction"] == d and r["class"] == c and r["h_delta"] is not None]) / max(1, len([r for r in diag_rows if r["direction"] == d and r["class"] == c and r["h_delta"] is not None])), 6)} for c in CLASS_NAMES} for d in DIRECTIONS}, "date_eta2": eta({k: [r["h_delta"] for r in diag_rows if r["h_delta"] is not None and r["sample_id"].split("__")[-1][:8] == k] for k in sorted({r["sample_id"].split("__")[-1][:8] for r in diag_rows})}), "correlation_with_mox": corr, "source_humidity_available_fraction": round(sum(1 for r in diag_rows if r["h_available"]) / len(diag_rows), 6), "note": "source samples only; target labels not used; H definition fixed before diagnostics"}
    write_csv(out / "humidity/h_delta_source_diagnostics.csv", diag_rows)
    write_json(out / "humidity/h_delta_source_summary.json", hdiag)
    # This full-source summary is descriptive only. It is deliberately NOT a
    # training gate: each outer fold computes its own H signal using outer TRAIN.
    h_signal_diagnostic = {
        "created_at_utc": now(),
        "scope": "all_source_samples_descriptive_only",
        "criterion_reference": "eta2(H_delta across seven classes) >= 0.01",
        "eta2_overall": eta_overall,
        "eta2_by_pack_sensor": eta_pack,
        "pass_descriptive_only": bool(eta_overall is not None and eta_overall >= 0.01),
        "used_for_training_or_model_selection": False,
        "outer_test_may_contribute_to_this_descriptive_summary": True,
        "target_used": False,
    }
    write_json(out / "source_gate/h_signal_diagnostic.json", h_signal_diagnostic)
    append_progress(progress, {
        "stage": "h_delta_diagnostics",
        "timestamp": now(),
        "status": "completed",
        "eta2_overall": eta_overall,
        "diagnostic_only": True,
        "source_humidity_available_fraction": hdiag["source_humidity_available_fraction"],
        "artifact": "humidity/h_delta_source_summary.json",
    })
    print("H signal diagnostic", json.dumps({
        "eta2": eta_overall,
        "diagnostic_only": True,
        "avail": hdiag["source_humidity_available_fraction"],
        "corr": corr,
    }, ensure_ascii=False), flush=True)
    # ---------- nested source CV; same outer/inner splits and seeds as M13 ----------
    m13_fold_metrics = read_csv(m13_out / "source_cv/m13_source_cv_metrics.csv")
    fold_meta = {}
    for row in m13_fold_metrics:
        fold_meta[row["fold_id"]] = (row["pack"], row["test_date"])
    folds = sorted(fold_meta)
    fold_sample_rows = read_csv(m13_out / "source_cv/source_cv_fold_sample_ids.csv")
    fold_ids_by_direction = {
        (direction, fold): {
            row["sample_id"] for row in fold_sample_rows
            if row["direction"] == direction
            and row["fold_id"] == fold
            and row["split"] == "OUTER_TEST"
        }
        for direction in DIRECTIONS
        for fold in folds
    }
    m13_cv_pred = read_csv(m13_out / "source_cv/m13_source_cv_predictions.csv")
    m13_cv_map = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"]): row["predicted_class"]
        for row in m13_cv_pred
    }
    m13_metric_keys = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in m13_fold_metrics
    }
    if len(m13_metric_keys) != len(m13_fold_metrics):
        raise RuntimeError("M13 nested Source CV contains duplicate direction/fold/seed metric keys.")
    cv_seeds = tuple(sorted({seed for _direction, _fold, seed in m13_metric_keys}))
    if not cv_seeds:
        raise RuntimeError("M13 nested Source CV contains no completed metric rows.")
    expected_m13_prediction_keys = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        for row in m13_cv_pred
    }
    if len(expected_m13_prediction_keys) != len(m13_cv_pred):
        raise RuntimeError("M13 nested Source CV contains duplicate outer-test prediction keys.")
    m13_nested_plan = json.loads((m13_out / "source_cv/nested_cv_plan.json").read_text(encoding="utf-8"))
    if m13_nested_plan.get("protocol_version") != NESTED_SOURCE_CV_PROTOCOL:
        raise RuntimeError("M13 output does not use the required nested Source CV protocol.")
    run_mode = m13_nested_plan.get("run_mode")
    expected_metric_rows = int(m13_nested_plan.get("expected_metric_rows", 0))
    if run_mode != "full" or expected_metric_rows != 72:
        raise RuntimeError("M22 requires the full 72-row M13 nested Source CV plan.")
    m18_cv = read_csv(m18_out / "source_cv/m18_source_cv_metrics.csv")
    m18_cv_pred = read_csv(m18_out / "source_cv/m18_source_cv_predictions.csv")
    m18_metric_keys = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in m18_cv
    }
    if (
        len(m18_metric_keys) != len(m18_cv)
        or m18_metric_keys != m13_metric_keys
        or len(m18_cv) != expected_metric_rows
        or any(
            row.get("nested_cv_protocol") != NESTED_SOURCE_CV_PROTOCOL
            or str(row.get("outer_test_used_for_selection", "")).casefold() != "false"
            for row in m18_cv
        )
    ):
        raise RuntimeError("M22 requires 72 valid M18 nested source baseline rows with exact M13 keys.")
    m18_prediction_keys = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        for row in m18_cv_pred
    }
    if len(m18_prediction_keys) != len(m18_cv_pred) or m18_prediction_keys != expected_m13_prediction_keys:
        raise RuntimeError("M18 nested source prediction IDs do not exactly match the M13 source TEST IDs.")
    m18_gate = json.loads((m18_out / "source_gate/source_gate.json").read_text(encoding="utf-8"))
    if (
        m18_gate.get("run_mode") != "full"
        or m18_gate.get("metric_matrix_complete") is not True
        or m18_gate.get("pass") is not True
        or m18_gate.get("target_used") is not False
    ):
        raise RuntimeError("M22 requires a completed, source-only M18 gate-passing reference run.")

    m20_cv = read_csv(m20_out / "source_cv/m20_source_cv_metrics.csv")
    m20_cv_pred = read_csv(m20_out / "source_cv/m20_source_cv_predictions.csv")
    m20_inner_baseline = read_csv(m20_out / "source_cv/m20_nested_inner_metrics.csv")
    m20_gate = json.loads((m20_out / "source_cv/source_gate.json").read_text(encoding="utf-8"))
    m20_metric_keys = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in m20_cv
    }
    m20_prediction_keys = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        for row in m20_cv_pred
    }
    m20_true_class_by_key = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"]): row["true_class"]
        for row in m20_cv_pred
    }
    if (
        len(m20_metric_keys) != len(m20_cv)
        or m20_metric_keys != m13_metric_keys
        or len(m20_cv) != expected_metric_rows
        or any(
            row.get("nested_cv_protocol") != NESTED_SOURCE_CV_PROTOCOL
            or str(row.get("outer_test_used_for_selection", "")).casefold() != "false"
            for row in m20_cv
        )
    ):
        raise RuntimeError("M22 requires the exact 72-row M20 source-only metric control.")
    if (
        len(m20_prediction_keys) != len(m20_cv_pred)
        or m20_prediction_keys != expected_m13_prediction_keys
        or any(not row.get("true_class") for row in m20_cv_pred)
    ):
        raise RuntimeError("M20 source-control prediction key/true-class coverage is invalid.")
    if (
        m20_gate.get("run_mode") != "full"
        or m20_gate.get("metric_matrix_complete") is not True
        or m20_gate.get("pass") is not True
        or m20_gate.get("target_used") is not False
    ):
        raise RuntimeError("M22 requires a completed, source-only M20 control with its source gate PASS.")

    if args.preflight_only:
        summary = {
            "stage": "M22_PREFLIGHT",
            "status": "PASS",
            "protocol": NESTED_SOURCE_CV_PROTOCOL,
            "m13_metric_rows": len(m13_metric_keys),
            "m18_metric_rows": len(m18_metric_keys),
            "prediction_keys_m13": len(expected_m13_prediction_keys),
            "prediction_keys_m18": len(m18_prediction_keys),
            "m20_metric_rows": len(m20_metric_keys),
            "prediction_keys_m20": len(m20_prediction_keys),
            "humidity_features_sha256": humidity_csv_sha256,
            "source_samples_A": len(pooled["A_to_B"]["sample_ids"]),
            "source_samples_B": len(pooled["B_to_A"]["sample_ids"]),
            "target_used": False,
            "training_started": False,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return 0
    for direction, fold, seed in m13_metric_keys:
        expected_ids = fold_ids_by_direction[(direction, fold)]
        actual_ids = {
            sample_id for pred_direction, pred_fold, pred_seed, sample_id in m13_cv_map
            if (pred_direction, pred_fold, pred_seed) == (direction, fold, seed)
        }
        if actual_ids != expected_ids:
            raise RuntimeError(
                f"M13 outer-test prediction coverage mismatch for {direction} {fold} seed {seed}: "
                f"expected={len(expected_ids)} actual={len(actual_ids)}."
            )
    m13_nested_plan = json.loads((m13_out / "source_cv/nested_cv_plan.json").read_text(encoding="utf-8"))
    if m13_nested_plan.get("protocol_version") != NESTED_SOURCE_CV_PROTOCOL:
        raise RuntimeError("M13 output does not use the required nested Source CV protocol.")
    run_mode = m13_nested_plan.get("run_mode")
    if run_mode not in {"full", "smoke"}:
        raise RuntimeError(f"M13 nested plan has invalid run_mode: {run_mode!r}.")
    expected_metric_rows = int(m13_nested_plan.get("expected_metric_rows", 0))
    if expected_metric_rows <= 0:
        raise RuntimeError("M13 nested plan is missing expected_metric_rows.")
    run_files = sorted((out / "source_cv/runs").glob("*.json"))
    runs = {}
    for path in run_files:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("nested_cv_protocol") != NESTED_SOURCE_CV_PROTOCOL:
            raise RuntimeError(
                f"Stale pre-nested M20 run found at {path}; use a fresh --out directory."
            )
        runs[(record["direction"], record["fold_id"], int(record["seed"]))] = record
    total_runs = len(m13_metric_keys)
    if set(runs) - m13_metric_keys:
        raise RuntimeError("M22 output contains runs that are absent from the current M13 nested Source CV.")
    print(f"nested source CV total={total_runs} existing={len(runs)} seeds={cv_seeds}", flush=True)
    signal_gates = []
    m22_inner_rows = []

    for direction in DIRECTIONS:
        data = pooled[direction]
        sensor = direction.split("_")[0]
        for fold in folds:
            assigned_test_ids = fold_ids_by_direction[(direction, fold)]
            loaded_sample_ids = set(data["sample_ids"])
            expected_test_ids = {
                sample_id for index, sample_id in enumerate(data["sample_ids"])
                if data["group_keys"][index] == (fold_meta[fold][0], fold_meta[fold][1])
            }
            if assigned_test_ids & loaded_sample_ids != expected_test_ids:
                raise RuntimeError(
                    f"{direction} {fold}: M13 outer TEST sample IDs do not match "
                    "M20 Pack/date source records."
                )
            outer_test_indices = tuple(
                index for index, sample_id in enumerate(data["sample_ids"])
                if sample_id in assigned_test_ids
            )
            outer_train_indices = tuple(
                index for index, sample_id in enumerate(data["sample_ids"])
                if sample_id not in assigned_test_ids
            )
            if not outer_test_indices:
                continue
            test_labels = data["labels"].index_select(
                0, torch.tensor(outer_test_indices, dtype=torch.long)
            )
            if sorted({int(value) for value in test_labels.tolist()}) != list(range(CLASS_COUNT)):
                continue
            plan = build_nested_source_cv_plan(
                sample_ids=data["sample_ids"],
                labels=data["labels"],
                group_keys=data["group_keys"],
                outer_train_indices=outer_train_indices,
                outer_test_indices=outer_test_indices,
                class_count=CLASS_COUNT,
                fold_count=INNER_FOLD_COUNT,
            )
            plan_key = f"{direction}|{fold}"
            saved_plan = m13_nested_plan.get("assignments", {}).get(plan_key)
            if saved_plan is None:
                raise RuntimeError(f"M13 nested plan is missing {plan_key}.")
            expected_status = "nested_inner_cv" if plan.uses_inner_cv else "fixed_epoch_fallback"
            if saved_plan.get("status") != expected_status:
                raise RuntimeError(f"M13/M22 nested status mismatch for {plan_key}.")
            if (
                int(saved_plan.get("candidate_group_count", -1)) != plan.candidate_group_count
                or saved_plan.get("fallback_reason") != plan.fallback_reason
            ):
                raise RuntimeError(
                    f"M13/M22 nested fallback metadata mismatch for {plan_key}: "
                    f"M13={saved_plan.get('fallback_reason')!r}, "
                    f"M20={plan.fallback_reason!r}."
                )
            actual_groups = [
                [
                    {"pack": pack, "measurement_date": date}
                    for pack, date in inner.validation_groups
                ]
                for inner in plan.folds
            ]
            if saved_plan.get("inner_folds", []) != [
                {
                    "fold_id": inner.fold_id,
                    "validation_groups": groups,
                    "n_train": len(inner.train_indices),
                    "n_validation": len(inner.validation_indices),
                }
                for inner, groups in zip(plan.folds, actual_groups)
            ]:
                raise RuntimeError(f"M13/M22 inner group assignments differ for {plan_key}.")

            h_eta2 = outer_train_h_signal_eta(
                data, hf, sensor, outer_train_indices
            )
            h_gate_pass = h_eta2 is not None and h_eta2 >= 0.01
            signal_gates.append({
                "direction": direction,
                "fold_id": fold,
                "pack": fold_meta[fold][0],
                "test_date": fold_meta[fold][1],
                "outer_train_h_delta_eta2": h_eta2,
                "threshold": 0.01,
                "pass": bool(h_gate_pass),
                "outer_test_used": False,
            })

            x = data["features"]
            masks = data["masks"]
            labels = data["labels"]
            test_index = torch.tensor(outer_test_indices, dtype=torch.long)
            train_index = torch.tensor(outer_train_indices, dtype=torch.long)
            x_train = x.index_select(0, train_index)
            m_train = masks.index_select(0, train_index)
            y_train = labels.index_select(0, train_index)
            x_test = x.index_select(0, test_index)
            m_test = masks.index_select(0, test_index)
            y_test = labels.index_select(0, test_index)
            tr_ids = [data["sample_ids"][i] for i in outer_train_indices]
            te_ids = [data["sample_ids"][i] for i in outer_test_indices]
            tr_h = [humv(hf[(sid, sensor)]) for sid in tr_ids]
            te_h = [humv(hf[(sid, sensor)]) for sid in te_ids]
            # Pack IDs are metadata for loss weights only; derive them from this outer TRAIN.
            outer_train_pack_ids = [data["group_keys"][i][0] for i in outer_train_indices]
            _outer_train_weights, outer_train_weight_diagnostics = pack_class_sample_weights(
                y_train, outer_train_pack_ids, alpha=pack_balance_alpha
            )
            usable = [h_available(hf[(sid, sensor)]) for sid in te_ids]

            fold_seeds = tuple(
                seed for seed in cv_seeds if (direction, fold, seed) in m13_metric_keys
            )
            for seed in fold_seeds:
                key = (direction, fold, seed)
                if key in runs:
                    continue
                t0 = time.perf_counter()
                baseline_by_id = {}
                for sid in te_ids:
                    prediction_key = (direction, fold, seed, sid)
                    if prediction_key not in m13_cv_map:
                        raise RuntimeError(
                            f"M13 outer-test prediction missing for {prediction_key}."
                        )
                    baseline_by_id[sid] = CLASS_NAMES.index(m13_cv_map[prediction_key])
                baseline_predictions = [baseline_by_id[sid] for sid in te_ids]
                inner_best_epochs = []
                inner_validation_scores = []
                inner_run_records = []
                result = None

                if h_gate_pass:
                    if plan.uses_inner_cv:
                        for inner in plan.folds:
                            inner_train_index = torch.tensor(inner.train_indices, dtype=torch.long)
                            inner_validation_index = torch.tensor(inner.validation_indices, dtype=torch.long)
                            inner_train_ids = [data["sample_ids"][i] for i in inner.train_indices]
                            inner_validation_ids = [data["sample_ids"][i] for i in inner.validation_indices]
                            inner_train_h = [humv(hf[(sid, sensor)]) for sid in inner_train_ids]
                            inner_validation_h = [humv(hf[(sid, sensor)]) for sid in inner_validation_ids]
                            # Only the current inner TRAIN supplies Pack/class counts for weights.
                            inner_train_pack_ids = [data["group_keys"][i][0] for i in inner.train_indices]
                            inner_result = train_m22(
                                x.index_select(0, inner_train_index),
                                labels.index_select(0, inner_train_index),
                                masks.index_select(0, inner_train_index),
                                inner_train_h,
                                inner_train_pack_ids,
                                alpha=pack_balance_alpha,
                                seed=seed,
                                max_epochs=30,
                                batch_size=128,
                                lr=1e-3,
                                wd=1e-4,
                                dropout=0.2,
                                patience=6,
                                validation={
                                    "x": x.index_select(0, inner_validation_index),
                                    "y": labels.index_select(0, inner_validation_index),
                                    "mask": masks.index_select(0, inner_validation_index),
                                    "humidity": inner_validation_h,
                                },
                            )
                            inner_best_epochs.append(inner_result.best_epoch)
                            inner_validation_scores.append(inner_result.best_validation_balanced_accuracy)
                            if (
                                inner_result.best_validation_metrics is None
                                or inner_result.best_validation_predictions is None
                                or inner_result.best_validation_gate_values is None
                            ):
                                raise RuntimeError("M22 inner validation diagnostics were not retained.")
                            validation_true = [
                                CLASS_NAMES[int(labels[index].item())]
                                for index in inner.validation_indices
                            ]
                            validation_predictions = [
                                {
                                    "sample_id": sample_id,
                                    "true_class": true_class,
                                    "predicted_class": CLASS_NAMES[int(prediction)],
                                    "gate_value": round(float(gate_value), 8),
                                }
                                for sample_id, true_class, prediction, gate_value in zip(
                                    inner_validation_ids,
                                    validation_true,
                                    inner_result.best_validation_predictions,
                                    inner_result.best_validation_gate_values,
                                )
                            ]
                            if len(validation_predictions) != len(inner.validation_indices):
                                raise RuntimeError("M22 inner validation prediction coverage mismatch.")
                            inner_run_records.append({
                                "inner_fold_id": inner.fold_id,
                                "best_epoch": inner_result.best_epoch,
                                "best_validation_balanced_accuracy": inner_result.best_validation_balanced_accuracy,
                                "epochs_run": len(inner_result.history),
                                "n_inner_train": len(inner.train_indices),
                                "n_inner_validation": len(inner.validation_indices),
                                "validation_groups": [
                                    {"pack": pack, "measurement_date": date}
                                    for pack, date in inner.validation_groups
                                ],
                                "best_validation_metrics": inner_result.best_validation_metrics,
                                "train_weight_diagnostics": inner_result.train_weight_diagnostics,
                                "best_validation_gate_mean": round(
                                    sum(inner_result.best_validation_gate_values)
                                    / len(inner_result.best_validation_gate_values), 8
                                ),
                                "validation_predictions": validation_predictions,
                                "history": inner_result.history,
                            })
                            inner_metrics_payload = inner_result.best_validation_metrics
                            m22_inner_rows.append({
                                "direction": direction,
                                "outer_fold_id": fold,
                                "inner_fold_id": inner.fold_id,
                                "seed": seed,
                                "n_inner_train": len(inner.train_indices),
                                "n_inner_validation": len(inner.validation_indices),
                                "best_epoch": inner_result.best_epoch,
                                "best_validation_balanced_accuracy": inner_result.best_validation_balanced_accuracy,
                                "best_validation_gate_mean": inner_run_records[-1]["best_validation_gate_mean"],
                                "train_weight_mean": inner_result.train_weight_diagnostics["mean_sample_weight"],
                                "train_weight_min": inner_result.train_weight_diagnostics["sample_weight_min"],
                                "train_weight_max": inner_result.train_weight_diagnostics["sample_weight_max"],
                                "train_weight_max_to_min": inner_result.train_weight_diagnostics["sample_weight_max_to_min"],
                                "train_weight_max_class_mass_error": inner_result.train_weight_diagnostics["max_class_mass_absolute_error"],
                                "train_weight_diagnostics": json.dumps(inner_result.train_weight_diagnostics, sort_keys=True),
                                "per_class_precision": json.dumps(inner_metrics_payload["per_class_precision"]),
                                "per_class_recall": json.dumps(inner_metrics_payload["per_class_recall"]),
                                "per_class_f1": json.dumps(inner_metrics_payload["per_class_f1"]),
                                "per_class_support": json.dumps(inner_metrics_payload["per_class_support"]),
                                "confusion_matrix": json.dumps(inner_metrics_payload["confusion_matrix"]),
                                "validation_groups": json.dumps(inner_run_records[-1]["validation_groups"]),
                                "outer_test_used_for_selection": False,
                            })
                    selected_epochs, epoch_selection_method = select_refit_epoch(
                        inner_best_epochs,
                        fallback_epochs=FIXED_EPOCH_FALLBACK,
                    )
                    result = train_m22(
                        x_train,
                        y_train,
                        m_train,
                        tr_h,
                        outer_train_pack_ids,
                        alpha=pack_balance_alpha,
                        seed=seed,
                        max_epochs=selected_epochs,
                        batch_size=128,
                        lr=1e-3,
                        wd=1e-4,
                        dropout=0.2,
                        patience=6,
                    )
                    if (
                        abs(
                            result.train_weight_diagnostics["mean_sample_weight"]
                            - outer_train_weight_diagnostics["mean_sample_weight"]
                        ) > 1e-8
                        or abs(
                            result.train_weight_diagnostics["max_class_mass_absolute_error"]
                            - outer_train_weight_diagnostics["max_class_mass_absolute_error"]
                        ) > 1e-8
                        or result.train_weight_diagnostics["pack_class_counts"]
                        != outer_train_weight_diagnostics["pack_class_counts"]
                    ):
                        raise RuntimeError("M22 outer TRAIN weight diagnostics differ from the pre-fit TRAIN-only audit.")
                    outer_train_weight_diagnostics = result.train_weight_diagnostics
                    predictions = predict_m22(
                        result, x_test, m_test, te_h,
                    )
                    fit_status = "nested_refit" if plan.uses_inner_cv else "fixed_epoch_fallback"
                else:
                    selected_epochs = None
                    epoch_selection_method = "outer_train_h_signal_gate_fallback_to_m13"
                    predictions = baseline_predictions
                    fit_status = "skipped_outer_train_h_signal_no_go"

                fallback_predictions = [
                    predictions[index] if h_gate_pass and usable[index]
                    else baseline_predictions[index]
                    for index in range(len(te_ids))
                ]
                ys = y_test.tolist()
                model_metrics = metrics_row(torch.tensor(ys), torch.tensor(predictions), {
                    "model": "M22_sqrt_pack_class_balanced_loss",
                    "direction": direction,
                    "fold_id": fold,
                    "pack": fold_meta[fold][0],
                    "test_date": fold_meta[fold][1],
                    "seed": seed,
                    "model_fit_status": fit_status,
                    "outer_train_h_delta_eta2": h_eta2,
                    "outer_train_h_signal_gate_pass": bool(h_gate_pass),
                    "best_epoch": selected_epochs,
                    "best_validation_balanced_accuracy": "",
                    "epochs_run": len(result.history) if result is not None else 0,
                    "pack_balance_alpha": pack_balance_alpha,
                    "outer_train_weight_mean": outer_train_weight_diagnostics["mean_sample_weight"],
                    "outer_train_weight_min": outer_train_weight_diagnostics["sample_weight_min"],
                    "outer_train_weight_max": outer_train_weight_diagnostics["sample_weight_max"],
                    "outer_train_weight_max_to_min": outer_train_weight_diagnostics["sample_weight_max_to_min"],
                    "outer_train_weight_max_class_mass_error": outer_train_weight_diagnostics["max_class_mass_absolute_error"],
                    "nested_cv_protocol": NESTED_SOURCE_CV_PROTOCOL,
                    "inner_cv_status": "nested_inner_cv" if plan.uses_inner_cv else "fixed_epoch_fallback",
                    "inner_fold_count": len(plan.folds),
                    "inner_fallback_reason": plan.fallback_reason or "",
                    "inner_best_epochs": json.dumps(inner_best_epochs),
                    "inner_validation_bacc": json.dumps(inner_validation_scores),
                    "epoch_selection_method": epoch_selection_method,
                    "refit_epochs": selected_epochs,
                    "outer_test_used_for_selection": False,
                    "humidity_available_fraction": round(sum(1 for value in usable if value) / max(1, len(usable)), 6),
                    "fallback_frequency": round(
                        sum(1 for value in usable if not (h_gate_pass and value)) / max(1, len(usable)), 6
                    ),
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                })
                fallback_metrics = metrics_row(torch.tensor(ys), torch.tensor(fallback_predictions), {
                    "model": "M22_with_M13_fallback",
                    "direction": direction,
                    "fold_id": fold,
                    "pack": fold_meta[fold][0],
                    "test_date": fold_meta[fold][1],
                    "seed": seed,
                })
                model_metrics["fallback_balanced_accuracy"] = fallback_metrics["balanced_accuracy"]
                record = {
                    "direction": direction,
                    "fold_id": fold,
                    "pack": fold_meta[fold][0],
                    "test_date": fold_meta[fold][1],
                    "seed": seed,
                    "nested_cv_protocol": NESTED_SOURCE_CV_PROTOCOL,
                    "model_fit_status": fit_status,
                    "outer_train_h_delta_eta2": h_eta2,
                    "outer_train_h_signal_gate_pass": bool(h_gate_pass),
                    "selected_refit_epochs": selected_epochs,
                    "epoch_selection_method": epoch_selection_method,
                    "inner_best_epochs": inner_best_epochs,
                    "inner_validation_bacc": inner_validation_scores,
                    "inner_runs": inner_run_records,
                    "outer_train_weight_diagnostics": outer_train_weight_diagnostics,
                    "metrics": model_metrics,
                    "history": result.history if result is not None else [],
                    "predictions": [
                        {
                            "sample_id": sid,
                            "true_class": CLASS_NAMES[truth],
                            "predicted_class": CLASS_NAMES[prediction],
                            "humidity_available": int(is_usable),
                            "fallback_predicted_class": CLASS_NAMES[fallback_prediction],
                            "m13_outer_test_predicted_class": CLASS_NAMES[baseline],
                        }
                        for sid, truth, prediction, is_usable, fallback_prediction, baseline in zip(
                            te_ids, ys, predictions, usable, fallback_predictions, baseline_predictions
                        )
                    ],
                }
                path = out / f"source_cv/runs/{direction}_{fold}_seed{seed}.json"
                path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
                runs[key] = record
                print(
                    f"Nested CV {direction} {fold} seed{seed} "
                    f"BACC={model_metrics['balanced_accuracy']:.4f} "
                    f"fallback={fallback_metrics['balanced_accuracy']:.4f} "
                    f"fit={fit_status} epochs={selected_epochs} "
                    f"({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                if len(runs) % 6 == 0:
                    append_progress(progress, {
                        "stage": "nested_source_cv",
                        "timestamp": now(),
                        "completed_runs": len(runs),
                        "total_runs": total_runs,
                        "artifact": str(path.relative_to(out)),
                    })

    # Rebuild the inner-metric table from all persisted run records so a
    # resumed M20 CV run does not silently omit inner folds completed earlier.
    m22_inner_rows = [
        {
            "direction": record["direction"],
            "outer_fold_id": record["fold_id"],
            "inner_fold_id": inner["inner_fold_id"],
            "seed": record["seed"],
            "n_inner_train": inner["n_inner_train"],
            "n_inner_validation": inner["n_inner_validation"],
            "best_epoch": inner["best_epoch"],
            "best_validation_balanced_accuracy": inner["best_validation_balanced_accuracy"],
            "best_validation_gate_mean": inner["best_validation_gate_mean"],
            "train_weight_mean": inner["train_weight_diagnostics"]["mean_sample_weight"],
            "train_weight_min": inner["train_weight_diagnostics"]["sample_weight_min"],
            "train_weight_max": inner["train_weight_diagnostics"]["sample_weight_max"],
            "train_weight_max_to_min": inner["train_weight_diagnostics"]["sample_weight_max_to_min"],
            "train_weight_max_class_mass_error": inner["train_weight_diagnostics"]["max_class_mass_absolute_error"],
            "train_weight_diagnostics": json.dumps(inner["train_weight_diagnostics"], sort_keys=True),
            "epochs_run": inner["epochs_run"],
            "validation_groups": json.dumps(inner["validation_groups"]),
            "per_class_precision": json.dumps(inner["best_validation_metrics"]["per_class_precision"]),
            "per_class_recall": json.dumps(inner["best_validation_metrics"]["per_class_recall"]),
            "per_class_f1": json.dumps(inner["best_validation_metrics"]["per_class_f1"]),
            "per_class_support": json.dumps(inner["best_validation_metrics"]["per_class_support"]),
            "confusion_matrix": json.dumps(inner["best_validation_metrics"]["confusion_matrix"]),
            "outer_test_used_for_selection": False,
        }
        for record in runs.values()
        for inner in record.get("inner_runs", [])
    ]
    m22_inner_prediction_rows = [
        {
            "direction": record["direction"],
            "outer_fold_id": record["fold_id"],
            "inner_fold_id": inner["inner_fold_id"],
            "seed": record["seed"],
            **prediction,
        }
        for record in runs.values()
        for inner in record.get("inner_runs", [])
        for prediction in inner.get("validation_predictions", [])
    ]
    inner_prediction_keys = {
        (
            row["direction"], row["outer_fold_id"], row["inner_fold_id"],
            int(row["seed"]), row["sample_id"]
        )
        for row in m22_inner_prediction_rows
    }
    expected_inner_prediction_rows = sum(
        int(row["n_inner_validation"]) for row in m22_inner_rows
    )
    inner_prediction_integrity = bool(
        len(inner_prediction_keys) == len(m22_inner_prediction_rows)
        and len(m22_inner_prediction_rows) == expected_inner_prediction_rows
    )
    inner_metric_keys = {
        (row["direction"], row["outer_fold_id"], int(row["seed"]), row["inner_fold_id"])
        for row in m22_inner_rows
    }
    m20_inner_metric_keys = {
        (row["direction"], row["outer_fold_id"], int(row["seed"]), row["inner_fold_id"])
        for row in m20_inner_baseline
    }
    m20_inner_groups = {
        (row["direction"], row["outer_fold_id"], int(row["seed"]), row["inner_fold_id"]):
        json.loads(row["validation_groups"])
        for row in m20_inner_baseline
    }
    m22_inner_groups = {
        (row["direction"], row["outer_fold_id"], int(row["seed"]), row["inner_fold_id"]):
        json.loads(row["validation_groups"])
        for row in m22_inner_rows
    }
    inner_split_parity = bool(
        len(m20_inner_metric_keys) == len(m20_inner_baseline)
        and m20_inner_metric_keys == inner_metric_keys
        and m20_inner_groups == m22_inner_groups
        and all(
            str(row.get("outer_test_used_for_selection", "")).casefold() == "false"
            for row in m20_inner_baseline
        )
    )
    inner_metric_keys_unique = len(inner_metric_keys) == len(m22_inner_rows)
    inner_selection_clean = all(
        not bool(row.get("outer_test_used_for_selection")) for row in m22_inner_rows
    )
    expected_inner_rows = sum(len(record.get("inner_runs", [])) for record in runs.values())
    declared_inner_rows = int(config["source_cv"]["expected_inner_metric_rows"])
    inner_metric_complete = (
        len(m22_inner_rows) == expected_inner_rows
        and len(m22_inner_rows) == declared_inner_rows
    )
    inner_metric_integrity = bool(
        inner_metric_keys_unique and inner_selection_clean and inner_metric_complete
        and inner_split_parity and inner_prediction_integrity
    )
    # Aggregate train-only weight audit; no labels/features/predictions are included.
    train_weight_diagnostic_rows = []
    for record in runs.values():
        outer_diag = record.get("outer_train_weight_diagnostics")
        if outer_diag is not None:
            train_weight_diagnostic_rows.append({
                "direction": record["direction"],
                "outer_fold_id": record["fold_id"],
                "seed": record["seed"],
                "inner_fold_id": "OUTER_REFIT",
                "partition_type": "OUTER_TRAIN",
                "n_train": outer_diag["n_train"],
                "alpha": outer_diag["alpha"],
                "mean_sample_weight": outer_diag["mean_sample_weight"],
                "sample_weight_min": outer_diag["sample_weight_min"],
                "sample_weight_max": outer_diag["sample_weight_max"],
                "sample_weight_max_to_min": outer_diag["sample_weight_max_to_min"],
                "max_class_mass_absolute_error": outer_diag["max_class_mass_absolute_error"],
                "active_pack_count_by_class": json.dumps(outer_diag["active_pack_count_by_class"], sort_keys=True),
                "pack_class_counts": json.dumps(outer_diag["pack_class_counts"], sort_keys=True),
            })
        for inner in record.get("inner_runs", []):
            inner_diag = inner.get("train_weight_diagnostics")
            if inner_diag is None:
                continue
            train_weight_diagnostic_rows.append({
                "direction": record["direction"],
                "outer_fold_id": record["fold_id"],
                "seed": record["seed"],
                "inner_fold_id": inner["inner_fold_id"],
                "partition_type": "INNER_TRAIN",
                "n_train": inner_diag["n_train"],
                "alpha": inner_diag["alpha"],
                "mean_sample_weight": inner_diag["mean_sample_weight"],
                "sample_weight_min": inner_diag["sample_weight_min"],
                "sample_weight_max": inner_diag["sample_weight_max"],
                "sample_weight_max_to_min": inner_diag["sample_weight_max_to_min"],
                "max_class_mass_absolute_error": inner_diag["max_class_mass_absolute_error"],
                "active_pack_count_by_class": json.dumps(inner_diag["active_pack_count_by_class"], sort_keys=True),
                "pack_class_counts": json.dumps(inner_diag["pack_class_counts"], sort_keys=True),
            })
    write_csv(out / "source_cv/m22_train_weight_diagnostics.csv", train_weight_diagnostic_rows)

    weight_diagnostic_keys = {
        (
            row["direction"], row["outer_fold_id"], int(row["seed"]),
            row["partition_type"], row["inner_fold_id"]
        )
        for row in train_weight_diagnostic_rows
    }
    expected_weight_diagnostic_rows = (
        len(runs) + sum(len(record.get("inner_runs", [])) for record in runs.values())
    )
    weight_diagnostics_integrity = bool(
        len(weight_diagnostic_keys) == len(train_weight_diagnostic_rows)
        and len(train_weight_diagnostic_rows) == expected_weight_diagnostic_rows
        and all(
            abs(float(row["mean_sample_weight"]) - 1.0) <= 1e-6
            and float(row["sample_weight_min"]) > 0.0
            and float(row["sample_weight_max"]) >= float(row["sample_weight_min"])
            and float(row["max_class_mass_absolute_error"]) <= 1e-6
            and abs(float(row["alpha"]) - M22_ALPHA) <= 1e-12
            for row in train_weight_diagnostic_rows
        )
    )
    m22_inner_gate_history_rows = [
        {
            "direction": record["direction"],
            "outer_fold_id": record["fold_id"],
            "inner_fold_id": inner["inner_fold_id"],
            "seed": record["seed"],
            **epoch_row,
        }
        for record in runs.values()
        for inner in record.get("inner_runs", [])
        for epoch_row in inner.get("history", [])
    ]
    write_csv(out / "source_cv/m22_nested_inner_metrics.csv", m22_inner_rows)
    write_csv(out / "source_cv/m22_inner_validation_predictions.csv", m22_inner_prediction_rows)
    write_csv(out / "source_cv/m22_inner_gate_history.csv", m22_inner_gate_history_rows)

    write_csv(out / "source_gate/outer_train_h_signal_gates.csv", signal_gates)
    recs = list(runs.values()); mrows = [r["metrics"] for r in recs]; prows = [{"direction": r["direction"], "fold_id": r["fold_id"], "seed": r["seed"], **p} for r in recs for p in r["predictions"]]
    mrows.sort(key=lambda r: (r["direction"], r["fold_id"], int(r["seed"]))); prows.sort(key=lambda r: (r["direction"], r["fold_id"], int(r["seed"]), r["sample_id"]))
    write_csv(out / "source_cv/m22_source_cv_metrics.csv", mrows); write_csv(out / "source_cv/m22_source_cv_predictions.csv", prows)
    m13_cv = read_csv(m13_out / "source_cv/m13_source_cv_metrics.csv")
    if not mrows or not m13_cv or not m18_cv:
        raise RuntimeError("Nested M13/M18/M22 Source CV produced no comparable metric rows.")

    m13_metric_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in m13_cv
    }
    m18_metric_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in m18_cv
    }
    m20_metric_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in m20_cv
    }
    m22_metric_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]))
        for row in mrows
    }
    if (
        len(m13_metric_key_set) != len(m13_cv)
        or len(m18_metric_key_set) != len(m18_cv)
        or len(m20_metric_key_set) != len(m20_cv)
        or len(m22_metric_key_set) != len(mrows)
    ):
        raise RuntimeError("M13/M18/M20/M22 nested Source CV contains duplicate direction/fold/seed metric keys.")
    if not (
        m13_metric_key_set == m18_metric_key_set == m20_metric_key_set == m22_metric_key_set
    ):
        raise RuntimeError(
            "M13/M18/M22 nested Source CV metric keys differ: "
            f"M13={len(m13_metric_key_set)}, M18={len(m18_metric_key_set)}, M20={len(m20_metric_key_set)}."
        )

    m13_prediction_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        for row in m13_cv_pred
    }
    m18_prediction_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        for row in m18_cv_pred
    }
    m22_prediction_key_set = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        for row in prows
    }
    m22_true_class_by_key = {
        (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"]): row["true_class"]
        for row in prows
    }
    outer_true_class_parity_vs_m20 = bool(
        m22_prediction_key_set == m20_prediction_keys
        and m22_true_class_by_key == m20_true_class_by_key
    )
    if not (
        m13_prediction_key_set == m18_prediction_key_set == m20_prediction_keys == m22_prediction_key_set
        and outer_true_class_parity_vs_m20
    ):
        raise RuntimeError(
            "M13/M18/M20/M22 outer-test prediction IDs or true classes differ: "
            f"M13={len(m13_prediction_key_set)}, M18={len(m18_prediction_key_set)}, M20={len(m20_prediction_keys)}, M22={len(m22_prediction_key_set)}, true_class_parity={outer_true_class_parity_vs_m20}."
        )

    def summarize(rows):
        per = [
            sum(float(json.loads(row["per_class_recall"])[i]) for row in rows) / len(rows)
            for i in range(7)
        ]
        mean_bacc = sum(float(row["balanced_accuracy"]) for row in rows) / len(rows)
        return {
            "n_runs": len(rows),
            "mean_bacc": round(mean_bacc, 6),
            "std_bacc": round(
                (
                    sum((float(row["balanced_accuracy"]) - mean_bacc) ** 2 for row in rows)
                    / len(rows)
                ) ** 0.5,
                6,
            ),
            "mean_macro_f1": round(
                sum(float(row["macro_f1"]) for row in rows) / len(rows), 6
            ),
            "per_class_recall_mean": [round(value, 6) for value in per],
            "by_pack": {
                pack: round(
                    sum(float(row["balanced_accuracy"]) for row in rows if row["pack"] == pack)
                    / len([row for row in rows if row["pack"] == pack]),
                    6,
                )
                for pack in PACKS if any(row["pack"] == pack for row in rows)
            },
            "by_direction": {
                direction: round(
                    sum(float(row["balanced_accuracy"]) for row in rows if row["direction"] == direction)
                    / len([row for row in rows if row["direction"] == direction]),
                    6,
                )
                for direction in DIRECTIONS
            },
            "by_seed": {
                str(seed): round(
                    sum(float(row["balanced_accuracy"]) for row in rows if int(row["seed"]) == seed)
                    / len([row for row in rows if int(row["seed"]) == seed]),
                    6,
                )
                for seed in SEEDS
            },
        }

    def summarize_contexts(rows):
        summary = {}
        for pack in PACKS:
            for direction in DIRECTIONS:
                values = [
                    float(row["balanced_accuracy"])
                    for row in rows
                    if row["pack"] == pack and row["direction"] == direction
                ]
                if values:
                    summary[f"{pack}|{direction}"] = round(sum(values) / len(values), 6)
        return summary

    baseline_m13 = summarize(m13_cv)
    baseline_m18 = summarize(m18_cv)
    baseline_m20 = summarize(m20_cv)
    candidate = summarize(mrows)
    baseline_contexts = summarize_contexts(m20_cv)
    candidate_contexts = summarize_contexts(mrows)
    context_deltas = {
        key: round(candidate_contexts[key] - baseline_contexts[key], 6)
        for key in sorted(set(baseline_contexts) & set(candidate_contexts))
    }
    context_above_m20 = [key for key, delta in context_deltas.items() if delta > 0.0]
    context_noninferior_m20 = [
        key for key, delta in context_deltas.items() if delta >= -0.01
    ]
    seed_bacc_above_m20 = [
        seed for seed in SEEDS
        if candidate["by_seed"].get(str(seed), float("-inf"))
        > baseline_m20["by_seed"].get(str(seed), float("inf"))
    ]
    fallback_bacc = [float(row["fallback_balanced_accuracy"]) for row in mrows]
    class_recall_drops = [
        baseline_m18["per_class_recall_mean"][index]
        - candidate["per_class_recall_mean"][index]
        for index in range(7)
    ]
    max_class_recall_drop = max(class_recall_drops)
    h_gate_pass_folds_by_direction = {
        direction: sorted({
            row["fold_id"] for row in signal_gates
            if row["direction"] == direction and bool(row["pass"])
        })
        for direction in DIRECTIONS
    }
    minimum_h_gate_folds = int(
        config["source_gate"]["minimum_outer_train_h_signal_gate_pass_folds_per_direction"]
    )
    h_gate_pass_fold_counts = {
        direction: len(folds_passed)
        for direction, folds_passed in h_gate_pass_folds_by_direction.items()
    }
    h_gate_coverage_pass = all(
        h_gate_pass_fold_counts[direction] >= minimum_h_gate_folds
        for direction in DIRECTIONS
    )
    metric_matrix_complete = bool(
        run_mode == "full"
        and expected_metric_rows == 72
        and len(m13_metric_key_set) == expected_metric_rows
        and len(m18_metric_key_set) == expected_metric_rows
        and len(m20_metric_key_set) == expected_metric_rows
        and len(m22_metric_key_set) == expected_metric_rows
        and len(m13_prediction_key_set) == len(m18_prediction_key_set) == len(m20_prediction_keys) == len(m22_prediction_key_set)
        and outer_true_class_parity_vs_m20
    )
    thresholds = config["source_gate"]
    expected_bacc_threshold = round(baseline_m20["mean_bacc"], 6)
    expected_macro_threshold = round(baseline_m20["mean_macro_f1"], 6)
    if (
        abs(float(thresholds["mean_bacc_min"]) - expected_bacc_threshold) > 1e-6
        or abs(float(thresholds["mean_macro_f1_min"]) - expected_macro_threshold) > 1e-6
    ):
        raise RuntimeError("M22 predeclared source thresholds do not match the exact frozen M20 source means.")
    max_recall_drop_limit = float(thresholds["maximum_mean_class_recall_drop_vs_M18"])
    source_gate_pass = bool(
        metric_matrix_complete
        and inner_metric_integrity
        and weight_diagnostics_integrity
        and h_gate_coverage_pass
        and candidate["mean_bacc"] >= float(thresholds["mean_bacc_min"])
        and candidate["mean_macro_f1"] >= float(thresholds["mean_macro_f1_min"])
        and max_class_recall_drop <= max_recall_drop_limit
        and len(context_above_m20) >= int(thresholds["minimum_pack_direction_contexts_with_BACC_above_M20"])
        and len(context_noninferior_m20) >= int(thresholds["minimum_pack_direction_contexts_with_BACC_at_least_M20_minus_0_01"])
        and len(seed_bacc_above_m20) >= int(thresholds["minimum_seed_means_with_BACC_above_M20"])
        and len(context_deltas) == 8
    )
    gate = {
        "stage": "M22_SOURCE_CV",
        "protocol_version": NESTED_SOURCE_CV_PROTOCOL,
        "run_mode": run_mode,
        "expected_metric_rows": expected_metric_rows,
        "observed_m13_metric_rows": len(m13_metric_key_set),
        "observed_m18_metric_rows": len(m18_metric_key_set),
        "observed_m20_metric_rows": len(m20_metric_key_set),
        "observed_m22_metric_rows": len(m22_metric_key_set),
        "metric_matrix_complete": metric_matrix_complete,
        "inner_metric_rows": len(m22_inner_rows),
        "inner_metric_integrity": inner_metric_integrity,
        "inner_prediction_integrity": inner_prediction_integrity,
        "inner_split_parity_vs_m20": inner_split_parity,
        "weight_diagnostic_rows": len(train_weight_diagnostic_rows),
        "expected_weight_diagnostic_rows": expected_weight_diagnostic_rows,
        "weight_diagnostics_integrity": weight_diagnostics_integrity,
        "outer_prediction_key_and_true_class_parity_vs_m20": outer_true_class_parity_vs_m20,
        "minimum_h_gate_pass_folds_per_direction": minimum_h_gate_folds,
        "h_gate_pass_folds_by_direction": h_gate_pass_folds_by_direction,
        "h_gate_pass_fold_counts": h_gate_pass_fold_counts,
        "h_gate_coverage_pass": h_gate_coverage_pass,
        "baseline_m13_source_cv": baseline_m13,
        "baseline_m18_source_cv": baseline_m18,
        "baseline_m20_source_cv": baseline_m20,
        "m22_source_cv": candidate,
        "delta_bacc_vs_m13": round(candidate["mean_bacc"] - baseline_m13["mean_bacc"], 6),
        "delta_bacc_vs_m18": round(candidate["mean_bacc"] - baseline_m18["mean_bacc"], 6),
        "delta_macro_f1_vs_m18": round(candidate["mean_macro_f1"] - baseline_m18["mean_macro_f1"], 6),
        "delta_bacc_vs_m20": round(candidate["mean_bacc"] - baseline_m20["mean_bacc"], 6),
        "delta_macro_f1_vs_m20": round(candidate["mean_macro_f1"] - baseline_m20["mean_macro_f1"], 6),
        "mean_class_recall_drops_vs_m18": class_recall_drops,
        "max_class_recall_drop_vs_m18": round(max_class_recall_drop, 6),
        "largest_class_recall_drop": CLASS_NAMES[class_recall_drops.index(max_class_recall_drop)],
        "pack_direction_contexts_m22": candidate_contexts,
        "pack_direction_contexts_m20": baseline_contexts,
        "pack_direction_contexts_m18": summarize_contexts(m18_cv),
        "pack_direction_context_deltas_vs_m20": context_deltas,
        "contexts_above_m20": context_above_m20,
        "contexts_noninferior_to_m20_minus_0_01": context_noninferior_m20,
        "seed_means_above_m20": seed_bacc_above_m20,
        "fallback_mean_bacc": round(sum(fallback_bacc) / len(fallback_bacc), 6),
        "humidity_available_fraction_mean": round(
            sum(float(row["humidity_available_fraction"]) for row in mrows) / len(mrows), 6
        ),
        "fallback_frequency_mean": round(
            sum(float(row["fallback_frequency"]) for row in mrows) / len(mrows), 6
        ),
        "thresholds": {
            "mean_bacc_min": round(float(thresholds["mean_bacc_min"]), 6),
            "mean_macro_f1_min": round(float(thresholds["mean_macro_f1_min"]), 6),
            "maximum_mean_class_recall_drop_vs_M18": max_recall_drop_limit,
            "minimum_contexts_above_M20": int(thresholds["minimum_pack_direction_contexts_with_BACC_above_M20"]),
            "minimum_contexts_noninferior_to_M20_minus_0_01": int(thresholds["minimum_pack_direction_contexts_with_BACC_at_least_M20_minus_0_01"]),
            "minimum_seed_means_above_M20": int(thresholds["minimum_seed_means_with_BACC_above_M20"]),
            "context_bacc_tolerance_vs_M20": -0.01,
        },
        "pass": source_gate_pass,
        "target_used": False,
        "target_inference_authorized": bool(source_gate_pass),
        "note": "M22 Source CV only. A passing source gate authorizes a separate six-model source finalization and frozen target-inference stage; this runner never opens target data.",
        "h_signal_diagnostic": h_signal_diagnostic,
        "outer_train_signal_gates": signal_gates,
    }
    write_json(out / "source_cv/source_gate.json", gate); write_json(out / "source_gate/source_gate.json", gate)
    # This all-source signal gate is reserved for the later all-source M22 Final
    # refit. It is deliberately written only after the nested metric parity
    # check and never participates in outer-fold fit/selection/scoring.
    final_h_signal_eta2_by_direction = {}
    for direction in DIRECTIONS:
        data = pooled[direction]
        sensor = direction.split("_")[0]
        final_h_signal_eta2_by_direction[direction] = outer_train_h_signal_eta(
            data, hf, sensor, range(len(data["sample_ids"]))
        )
    final_h_signal_gate = {
        "created_at_utc": now(),
        "scope": "all_source_train_for_final_refit_after_nested_cv",
        "criterion": "usable/reliable H_delta eta2 across seven classes >= 0.01 independently for each direction",
        "eta2_by_direction": final_h_signal_eta2_by_direction,
        "threshold": 0.01,
        "minimum_outer_train_h_signal_gate_pass_folds_per_direction": min_h_gate_folds,
        "outer_fold_h_gate_pass_folds_by_direction": h_gate_pass_folds_by_direction,
        "pass": bool(all(
            value is not None and value >= 0.01
            for value in final_h_signal_eta2_by_direction.values()
        )),
        "uses_only_available_reliable_humidity_rows": True,
        "used_for_outer_fold_training_or_selection": False,
        "outer_fold_gates_artifact": "source_gate/outer_train_h_signal_gates.csv",
        "target_used": False,
        "note": "The per-direction all-source gate is evaluated only after nested Source CV and only controls the later full-source M22 refit. Outer-fold M22 fits use their own outer-TRAIN-only gate; gate eta excludes unavailable or low-reliability humidity rows.",
    }
    write_json(out / "source_gate/h_signal_gate.json", final_h_signal_gate)
    append_progress(progress, {"stage": "source_cv_and_gate", "timestamp": now(), "completed_runs": len(mrows), "mean_source_bacc": candidate["mean_bacc"], "baseline_m13": baseline_m13["mean_bacc"], "baseline_m18": baseline_m18["mean_bacc"], "delta_vs_m18": gate["delta_bacc_vs_m18"], "fallback_mean_bacc": gate["fallback_mean_bacc"], "pass": gate["pass"]})
    print(json.dumps(gate, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
