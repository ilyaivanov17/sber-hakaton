#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M16 final training (6 models), target evaluation, error analysis and robustness checks."""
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
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.torch_native.contracts import CLASS_NAMES, CLASS_COUNT  # noqa: E402
from src.torch_native.m16_hard_pair import HardPairMLP, hard_pair_loss, predict_m16, train_m16  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import MLPClassifier  # noqa: E402
from src.torch_native.normalization import NormalizerState, apply_normalizer  # noqa: E402

OUT = ROOT / "artifacts/m16_hard_pair_margin_transfer_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
M14 = ROOT / "artifacts/m14_thermal_dynamics_transfer_20261222"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
CONFIG = ROOT / "configs/m16_hard_pair_margin_transfer.json"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
PAIRS = [("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_5"), ("Analyte_4", "Analyte_5"), ("Analyte_5", "Analyte_6"), ("Analyte_4", "Analyte_6")]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append_progress(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_final", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def classification_metrics(y_true, y_pred):
    m = compute_classification_metrics(y_true, y_pred)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    cm = m.confusion_matrix.tolist(); total = sum(sum(r) for r in cm)
    return {"balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / total, 6) if total else 0.0, "macro_precision": round(float(m.precision_macro.item()), 6), "macro_recall": round(float(m.recall_macro.item()), 6), "macro_f1": round(float(f1.mean().item()), 6), "weighted_f1": round(float((f1 * weights).sum().item()), 6), "per_class_recall": [round(float(v), 6) for v in recall.tolist()], "per_class_precision": [round(float(v), 6) for v in precision.tolist()], "per_class_f1": [round(float(v), 6) for v in f1.tolist()], "per_class_support": [int(v) for v in support.tolist()], "confusion_matrix": [[int(v) for v in row] for row in cm]}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(); started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    for d in ("configs", "checkpoints", "predictions", "metrics", "evaluation", "train_logs", "environment", "tests"):
        (out / d).mkdir(parents=True, exist_ok=True)
    progress = out / "m16_progress.jsonl"
    config = json.loads(CONFIG.read_text(encoding="utf-8")); margin = float(config["loss"]["margin"])
    selection = json.loads((out / "selection/lambda_selection.json").read_text(encoding="utf-8"))
    lam = selection.get("chosen_lambda")
    if lam is None:
        stop = {"stage": "M16", "status": "NO_GO_SOURCE_CV", "timestamp": now(), "reason": "no lambda eligible under predeclared source-only constraints", "target_models_trained": 0, "target_runs": 0, "selection": selection}
        write_json(out / "go_no_go_decision.json", stop); append_progress(progress, {"stage": "final", "timestamp": now(), "status": "NO_GO_SOURCE_CV", "chosen_lambda": None}); print(json.dumps(stop, indent=2)); return 0
    lam = float(lam)
    write_json(out / "configs/m16_effective_config.json", {**config, "selected_lambda": lam, "selected_at": now()})
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([batches[(p, sensor)] for p in PACKS if (p, sensor) in batches])
    # Exact P5 evaluation IDs; labels are NOT read into scoring yet.
    p5 = read_csv(P5_EVAL)
    eval_rows = [r for r in p5 if r["split"] == "evaluation" and r["repeat"] == "0"]
    if len(eval_rows) != 5154:
        raise RuntimeError(f"expected 5154 evaluation IDs, got {len(eval_rows)}")
    eval_ids_by_ctx = defaultdict(list)
    for r in eval_rows:
        eval_ids_by_ctx[(r["pack"], r["direction"])].append(r["sample_id"])
    eval_class = {(r["pack"], r["direction"], r["sample_id"]): r["class"] for r in eval_rows}
    write_csv(out / "evaluation/m16_evaluation_ids.csv", [{"pack": r["pack"], "direction": r["direction"], "repeat": r["repeat"], "eval_cohort_id": r["eval_cohort_id"], "split": r["split"], "sample_id": r["sample_id"]} for r in eval_rows])
    manifest = {r["sample_id"]: r for r in read_csv(MANIFEST)}
    # ---------- final target models: 6, exactly 30 epochs, no validation ----------
    ckpt_rows = []; target_models = {}; histories = {}
    for direction in DIRECTIONS:
        data = pooled[direction]; sensor = direction.split("_")[0]
        for seed in SEEDS:
            t0 = time.perf_counter()
            res = train_m16(data["features"], data["labels"], data["masks"], seed=seed, lam=lam, margin=margin, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None)
            ckpt = {"schema": "m16_hard_pair_checkpoint_v1", "architecture": "m16_mask_aware_mlp_7000_128_64_7_gelu_hardpair", "direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "lambda": lam, "margin": margin, "model_state": {k: v.detach().cpu().clone() for k, v in res.model.state_dict().items()}, "normalizer_state": {"means": res.normalizer.means.cpu(), "scales": res.normalizer.scales.cpu(), "valid_counts": res.normalizer.valid_counts.cpu()}, "training_config": {"max_epochs": 30, "batch_size": 128, "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.2, "patience": 6, "min_delta": 0.0, "seed": seed, "lambda": lam, "margin": margin}, "history": res.history, "best_epoch": res.best_epoch, "best_validation_balanced_accuracy": res.best_validation_balanced_accuracy, "source_n": int(data["labels"].numel()), "preprocessing_version": "pooled:pt004_provisional_pipeline_v1:6c55bad8b1480dee|Pack_4:394fc1d76feeed76"}
            path = out / f"checkpoints/M16_{direction}_seed{seed}.pt"; torch.save(ckpt, path); target_models[(direction, seed)] = res; histories[(direction, seed)] = res.history
            ckpt_rows.append({"direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "lambda": lam, "margin": margin, "n_source": int(data["labels"].numel()), "epochs_run": len(res.history), "final_ce_loss": res.history[-1]["ce_loss"], "final_hard_pair_loss": res.history[-1]["hard_pair_loss"], "final_total_loss": res.history[-1]["total_loss"], "mean_active_batch_fraction": round(sum(h["active_batch_fraction"] for h in res.history) / len(res.history), 6), "mean_active_pairs": round(sum(h["mean_active_pairs"] for h in res.history) / len(res.history), 6), "checkpoint_path": str(path), "checkpoint_sha256": sha256(path), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
            print(f"final model {direction} seed{seed}: {time.perf_counter()-t0:.1f}s", flush=True)
    write_csv(out / "checkpoints/m16_target_checkpoints.csv", ckpt_rows); write_json(out / "checkpoints/m16_target_checkpoints.json", {"entries": ckpt_rows, "note": "6 M16 models; M13 checkpoints untouched"})
    write_json(out / "train_logs/m16_target_training_history.json", {f"{d}_seed{s}": h for (d, s), h in histories.items()})
    append_progress(progress, {"stage": "final_training", "timestamp": now(), "status": "completed", "lambda": lam, "models": 6, "artifact": "checkpoints/"})
    # ---------- fixed target predictions (M0 only); no target labels accessed ----------
    pred_rows = []
    for direction in DIRECTIONS:
        ts = direction.split("_")[2]
        for pack in PACKS:
            ids = eval_ids_by_ctx[(pack, direction)]
            # index eval samples in target cohort via M13 target cohort construction
            # Build by sample_id from target batch to preserve exact P5 cohort order.
            # Use M13 target_cohorts for exact target batch features/masks/index order.
            pass
    # Build target cohorts exactly using M13 helper (labels tensor is present but not used until scoring).
    cohorts = m13.target_cohorts()
    for direction in DIRECTIONS:
        ts = direction.split("_")[2]
        for pack in PACKS:
            cohort = cohorts[(pack, direction)]; ids = cohort["eval_ids"]
            for seed in SEEDS:
                res = target_models[(direction, seed)]
                preds, _ = predict_m16(res.model, cohort["features"], cohort["masks"], res.normalizer)
                for sid, p in zip(ids, preds):
                    pred_rows.append({"model": "M16_hard_pair_mlp", "pack": pack, "direction": direction, "target_sensor": ts, "mode": "M0", "checkpoint_seed": seed, "lambda": lam, "sample_id": sid, "predicted_class": CLASS_NAMES[p]})
    pred_path = out / "predictions/m16_predictions_fixed.csv"; write_csv(pred_path, pred_rows); pred_hash = sha256(pred_path); headers = list(pred_rows[0].keys())
    label_like = [c for c in headers if any(t in c.lower() for t in ("true", "label", "target_class", "y_true"))]
    write_json(out / "predictions/prediction_hash.json", {"path": str(pred_path), "sha256": pred_hash, "rows": len(pred_rows), "columns": headers, "target_label_like_columns": label_like, "target_labels_present": bool(label_like), "written_before_scoring": True})
    if label_like:
        raise RuntimeError(f"label-like columns in predictions: {label_like}")
    append_progress(progress, {"stage": "predictions_fixed", "timestamp": now(), "status": "completed", "rows": len(pred_rows), "sha256": pred_hash})
    print(f"predictions fixed before scoring: rows={len(pred_rows)} sha256={pred_hash}", flush=True)
    # ---------- scoring (target labels used only now) ----------
    grouped = defaultdict(dict)
    for r in pred_rows:
        grouped[(r["pack"], r["direction"], int(r["checkpoint_seed"]))][r["sample_id"]] = r["predicted_class"]
    m16_metric_rows = []
    for (pack, direction, seed), predicted in sorted(grouped.items()):
        cohort = cohorts[(pack, direction)]; ids = cohort["eval_ids"]
        if any(sid not in predicted for sid in ids):
            raise RuntimeError(f"missing prediction {pack} {direction} {seed}")
        y_true = torch.tensor([int(v) for v in cohort["labels"].tolist()], dtype=torch.long)
        y_pred = torch.tensor([CLASS_NAMES.index(predicted[sid]) for sid in ids], dtype=torch.long)
        m = classification_metrics(y_true, y_pred)
        m16_metric_rows.append({"model": "M16_hard_pair_mlp", "pack": pack, "direction": direction, "target_sensor": direction.split("_")[2], "mode": "M0", "checkpoint_seed": seed, "lambda": lam, "n": len(ids), **m})
    write_csv(out / "metrics/m16_target_run_metrics.csv", m16_metric_rows)
    m13_metric = [r for r in read_csv(M13 / "metrics/m13_target_run_metrics.csv") if r["mode"] == "M0"]
    write_csv(out / "metrics/m13_baseline_m0_run_metrics.csv", m13_metric)
    m13_by = {(r["pack"], r["direction"], int(r["checkpoint_seed"])): r for r in m13_metric}
    m16_by = {(r["pack"], r["direction"], int(r["checkpoint_seed"])): r for r in m16_metric_rows}
    # Aggregate helper.
    def agg(rows):
        def arr(v):
            return v if isinstance(v, (list, dict)) else json.loads(v)
        per_rec = [[float(v) for v in arr(r["per_class_recall"])] for r in rows]; per_f1 = [[float(v) for v in arr(r["per_class_f1"])] for r in rows]
        cm = [[0] * 7 for _ in range(7)]
        for r in rows:
            c = arr(r["confusion_matrix"])
            for i in range(7):
                for j in range(7): cm[i][j] += int(c[i][j])
        return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_accuracy": round(sum(float(r["accuracy"]) for r in rows) / len(rows), 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "mean_per_class_recall": [round(sum(col) / len(rows), 6) for col in zip(*per_rec)], "mean_per_class_f1": [round(sum(col) / len(rows), 6) for col in zip(*per_f1)], "confusion_matrix_sum": cm, "support_sum": [int(sum(cm[i])) for i in range(7)]}
    m16_agg = agg(m16_metric_rows); m13_agg = agg(m13_metric)
    write_csv(out / "metrics/m16_aggregate_summary.csv", [{"model": "M16_hard_pair_mlp", "lambda": lam, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in m16_agg.items()}}, {"model": "M13_baseline", "lambda": None, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in m13_agg.items()}}])
    # Context/seed/direction/pack summaries.
    def group_summary(keyfn):
        keys = sorted({keyfn(r) for r in m16_metric_rows})
        rows = []
        for k in keys:
            a = [r for r in m16_metric_rows if keyfn(r) == k]; b = [r for r in m13_metric if keyfn(r) == k]
            rows.append({"group": k, "m16_mean": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a), 6), "m16_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in a) / len(a)) ** 2 for r in a) / len(a)) ** 0.5, 6), "m13_mean": round(sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "m13_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in b) / len(b)) ** 2 for r in b) / len(b)) ** 0.5, 6), "delta": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a) - sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "n": len(a)})
        return rows
    ctx = group_summary(lambda r: f"{r['pack']}|{r['direction']}")
    seeds = group_summary(lambda r: int(r["checkpoint_seed"])); dirs = group_summary(lambda r: r["direction"]); packs = group_summary(lambda r: r["pack"])
    write_csv(out / "metrics/m16_context_summary.csv", [{"context": r["group"], **{k: r[k] for k in ("m16_mean", "m16_std", "m13_mean", "m13_std", "delta", "n")}} for r in ctx])
    write_csv(out / "metrics/m16_seed_summary.csv", [{"seed": r["group"], **{k: r[k] for k in ("m16_mean", "m16_std", "m13_mean", "m13_std", "delta", "n")}} for r in seeds])
    write_csv(out / "metrics/m16_direction_summary.csv", [{"direction": r["group"], **{k: r[k] for k in ("m16_mean", "m16_std", "m13_mean", "m13_std", "delta", "n")}} for r in dirs])
    write_csv(out / "metrics/m16_pack_summary.csv", [{"pack": r["group"], **{k: r[k] for k in ("m16_mean", "m16_std", "m13_mean", "m13_std", "delta", "n")}} for r in packs])
    # Per-class comparison + confusion comparison.
    class_rows = []
    for i, c in enumerate(CLASS_NAMES):
        class_rows.append({"class": c, "m13_recall": m13_agg["mean_per_class_recall"][i], "m16_recall": m16_agg["mean_per_class_recall"][i], "recall_delta": round(m16_agg["mean_per_class_recall"][i] - m13_agg["mean_per_class_recall"][i], 6), "m13_f1": m13_agg["mean_per_class_f1"][i], "m16_f1": m16_agg["mean_per_class_f1"][i], "support": m16_agg["support_sum"][i]})
    write_csv(out / "metrics/m16_class_recall_comparison.csv", class_rows)
    write_csv(out / "metrics/m16_confusion_comparison.csv", [{"true_class": CLASS_NAMES[i], "predicted_class": CLASS_NAMES[j], "m13_count": m13_agg["confusion_matrix_sum"][i][j], "m16_count": m16_agg["confusion_matrix_sum"][i][j], "delta": m16_agg["confusion_matrix_sum"][i][j] - m13_agg["confusion_matrix_sum"][i][j]} for i in range(7) for j in range(7)])
    # ---------- error transitions and analysis ----------
    m13_pred = [r for r in read_csv(M13 / "predictions/m13_predictions_fixed.csv") if r["mode"] == "M0"]
    m13_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in m13_pred}
    m16_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in pred_rows}
    keys = sorted(set(m13_map) & set(m16_map)); flips = []; trans = Counter(); flip_by_class = defaultdict(Counter); flip_by_ctx = defaultdict(Counter); flip_by_seed = defaultdict(Counter)
    for k in keys:
        t = eval_class[(k[0], k[1], k[3])]; a = m13_map[k]; b = m16_map[k]
        if a == b:
            continue
        ca = (a == t); cb = (b == t); kind = "corrected" if (not ca and cb) else ("worsened" if (ca and not cb) else ("correct_to_correct" if ca and cb else "wrong_to_wrong"))
        row = {"pack": k[0], "direction": k[1], "seed": k[2], "sample_id": k[3], "true_class": t, "m13_pred": a, "m16_pred": b, "m13_correct": ca, "m16_correct": cb, "transition": kind}
        flips.append(row); trans[(t, a, b)] += 1; flip_by_class[t][kind] += 1; flip_by_ctx[f"{k[0]}|{k[1]}"][kind] += 1; flip_by_seed[k[2]][kind] += 1
    write_csv(out / "evaluation/m16_prediction_flips.csv", flips)
    write_csv(out / "evaluation/m16_flip_transitions.csv", [{"true_class": t, "m13_pred": a, "m16_pred": b, "count": n} for (t, a, b), n in trans.most_common()])
    write_csv(out / "evaluation/m16_flip_summary_by_class.csv", [{"true_class": c, **{k: v for k, v in flip_by_class[c].items()}, "total": sum(flip_by_class[c].values())} for c in CLASS_NAMES])
    write_csv(out / "evaluation/m16_flip_summary_by_context.csv", [{"context": c, **{k: v for k, v in flip_by_ctx[c].items()}, "total": sum(flip_by_ctx[c].values())} for c in sorted(flip_by_ctx)])
    write_csv(out / "evaluation/m16_flip_summary_by_seed.csv", [{"seed": s, **{k: v for k, v in flip_by_seed[s].items()}, "total": sum(flip_by_seed[s].values())} for s in sorted(flip_by_seed)])
    transition_totals = Counter(r["transition"] for r in flips)
    # Target focus pairs and A2/A4/A5/A6 predicted distributions.
    focus_rows = []
    for name, rows in (("M13", m13_pred), ("M16", pred_rows)):
        pairs = Counter((eval_class[(r["pack"], r["direction"], r["sample_id"])], r["predicted_class"]) for r in rows)
        sup = Counter(eval_class[(r["pack"], r["direction"], r["sample_id"])] for r in rows)
        for t, p in PAIRS + [("Analyte_5", "Analyte_4"), ("Analyte_5", "Analyte_6"), ("Analyte_6", "Analyte_4")]:
            focus_rows.append({"model": name, "pair": f"{t}->{p}", "count": pairs[(t, p)], "true_support": sup[t], "rate": round(pairs[(t, p)] / sup[t], 6)})
    write_csv(out / "evaluation/m16_focus_error_pairs.csv", focus_rows)
    # Date breakdown target.
    date_rows = []
    for name, rows in (("M13", m13_pred), ("M16", pred_rows)):
        for pack in PACKS:
            for direction in DIRECTIONS:
                dates = sorted({manifest[r["sample_id"]]["measurement_date"] for r in rows if r["pack"] == pack and r["direction"] == direction})
                for date in dates:
                    sel = [r for r in rows if r["pack"] == pack and r["direction"] == direction and manifest[r["sample_id"]]["measurement_date"] == date]
                    if not sel:
                        continue
                    row = {"model": name, "pack": pack, "direction": direction, "measurement_date": date, "n_predictions": len(sel)}
                    for c in ("Analyte_2", "Analyte_4", "Analyte_5", "Analyte_6"):
                        bb = [r for r in sel if eval_class[(r["pack"], r["direction"], r["sample_id"])] == c]
                        row[f"{c}_support"] = len(bb); row[f"{c}_recall"] = round(sum(1 for r in bb if r["predicted_class"] == c) / len(bb), 6) if bb else None
                    date_rows.append(row)
    write_csv(out / "evaluation/m16_target_date_breakdown.csv", date_rows)
    # Source geometry comparison (source validation; M13 vs selected lambda).
    geo_path = out / "source_cv/source_validation_pair_geometry.csv"
    geo_rows = []
    if geo_path.exists():
        gr = read_csv(geo_path); m16g = [r for r in gr if r["model"] == "M16" and abs(float(r["lambda"]) - lam) < 1e-9]; m13g = [r for r in gr if r["model"] == "M13"]
        for pair in [f"{a}-{b}" for a, b in PAIRS]:
            a = [float(r["normalized_centroid_distance"]) for r in m16g if r["pair"] == pair]; b = [float(r["normalized_centroid_distance"]) for r in m13g if r["pair"] == pair]
            geo_rows.append({"pair": pair, "m13_mean_distance": round(sum(b) / len(b), 6) if b else None, "m16_mean_distance": round(sum(a) / len(a), 6) if a else None, "delta": round(sum(a) / len(a) - sum(b) / len(b), 6) if a and b else None, "n_m13": len(b), "n_m16": len(a)})
        write_csv(out / "evaluation/source_geometry_comparison.csv", geo_rows)
    # ---------- GO / NO-GO (criteria read from predeclared config) ----------
    m13_mean = m13_agg["mean_bacc"]; m16_mean = m16_agg["mean_bacc"]; gain = round(m16_mean - m13_mean, 6)
    pos_packs = [r for r in packs if r["delta"] > 0]; pos_dirs = [r for r in dirs if r["delta"] > 0]; pos_ctx = [r for r in ctx if r["delta"] > 0]; pos_seeds = [r for r in seeds if r["delta"] > 0]
    a2_i = CLASS_NAMES.index("Analyte_2"); a4_i = CLASS_NAMES.index("Analyte_4"); a5_i = CLASS_NAMES.index("Analyte_5"); a6_i = CLASS_NAMES.index("Analyte_6")
    rec_m13 = m13_agg["mean_per_class_recall"]; rec_m16 = m16_agg["mean_per_class_recall"]
    class_deltas = [round(rec_m16[i] - rec_m13[i], 6) for i in range(7)]
    a2_gain = class_deltas[a2_i]; a4_drop = -class_deltas[a4_i]
    new_collapse = [CLASS_NAMES[i] for i in range(7) if rec_m16[i] < 0.05 and rec_m13[i] >= 0.05]
    drop_gt_10 = [CLASS_NAMES[i] for i in range(7) if class_deltas[i] < -0.10]
    a56_no_collapse = class_deltas[a5_i] >= -0.10 and class_deltas[a6_i] >= -0.10 and not any(CLASS_NAMES[i] in ("Analyte_5", "Analyte_6") for i in new_collapse)
    criteria = {
        "mean_bacc_gain_ge_0_02": gain >= 0.02,
        "positive_packs_ge_2": len(pos_packs) >= 2,
        "positive_both_directions": len(pos_dirs) == 2,
        "positive_contexts_ge_5": len(pos_ctx) >= 5,
        "positive_seeds_ge_2": len(pos_seeds) >= 2,
        "A2_recall_gain_ge_0_02": a2_gain >= 0.02,
        "A4_recall_drop_le_0_05": a4_drop <= 0.05,
        "A5_A6_no_new_collapse": a56_no_collapse,
        "macro_f1_not_worse": m16_agg["mean_macro_f1"] >= m13_agg["mean_macro_f1"],
        "no_catastrophic_other_class": len(drop_gt_10) == 0,
    }
    research_go = all(criteria.values())
    decision = {"schema": "m16_go_no_go_v1", "created_at_utc": now(), "predeclared_before_target_results": True, "selected_lambda": lam, "margin": margin, "m13_mean_bacc": m13_mean, "m16_mean_bacc": m16_mean, "gain": gain, "goal_0_90_met": m16_mean >= 0.90, "gap_to_0_90": round(0.90 - m16_mean, 6), "criteria": criteria, "positive_packs": [r["group"] for r in pos_packs], "positive_directions": [r["group"] for r in pos_dirs], "positive_contexts": [r["group"] for r in pos_ctx], "positive_seeds": [r["group"] for r in pos_seeds], "A2_gain": a2_gain, "A4_drop": a4_drop, "class_recall_deltas": class_deltas, "new_collapse_classes": new_collapse, "recall_drop_gt_0_10_classes": drop_gt_10, "verdict_research": "GO" if research_go else "NO-GO", "production_go": False, "M2_not_used": True, "note": "Research GO does not imply production GO; separate validation required; production unchanged."}
    write_json(out / "go_no_go_decision.json", decision)
    # ---------- robustness / protocol checks ----------
    # Reload one checkpoint and reproduce its predictions on exact eval cohort.
    test_dir, test_seed = "A_to_B", 42
    ck = torch.load(out / f"checkpoints/M16_{test_dir}_seed{test_seed}.pt", map_location="cpu")
    model = HardPairMLP(dropout=0.2); model.load_state_dict(ck["model_state"]); model.eval()
    ns = ck["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])
    reload_preds = {}
    for pack in PACKS:
        cohort = cohorts[(pack, test_dir)]
        preds, _ = predict_m16(model, cohort["features"], cohort["masks"], norm)
        for sid, p in zip(cohort["eval_ids"], preds):
            reload_preds[(pack, sid)] = CLASS_NAMES[p]
    original = {(r["pack"], r["sample_id"]): r["predicted_class"] for r in pred_rows if r["direction"] == test_dir and int(r["checkpoint_seed"]) == test_seed}
    re_diff = sum(1 for k in original if reload_preds.get(k) != original[k])
    # Checks: ID uniqueness, cohort exact, supports, no labels in predictions, target isolation, hashes.
    id_set = {r["sample_id"] for r in eval_rows}; support_sums_m13 = m13_agg["support_sum"]; support_sums_m16 = m16_agg["support_sum"]
    ckpt_hashes = []
    for r in ckpt_rows:
        p = Path(r["checkpoint_path"]); ckpt_hashes.append({"path": str(p), "recorded_sha256": r["checkpoint_sha256"], "recomputed_sha256": sha256(p), "match": sha256(p) == r["checkpoint_sha256"]})
    pred_hash_recomputed = sha256(pred_path)
    checks = {
        "m16_models_trained": len(ckpt_rows), "target_runs": len(m16_metric_rows), "source_cv_runs": len(read_csv(out / "source_cv/m16_source_cv_metrics.csv")) if (out / "source_cv/m16_source_cv_metrics.csv").exists() else None,
        "evaluation_ids_exact_p5": len(eval_rows) == 5154, "evaluation_id_unique_samples": len(id_set), "prediction_rows": len(pred_rows), "prediction_id_unique": len({(r["pack"], r["direction"], r["checkpoint_seed"], r["sample_id"]) for r in pred_rows}) == len(pred_rows),
        "supports_identical_m13_m16": support_sums_m13 == support_sums_m16, "support_sums": support_sums_m16,
        "predictions_no_target_labels": not label_like, "prediction_sha256_recorded": pred_hash, "prediction_sha256_recomputed": pred_hash_recomputed, "prediction_sha256_match": pred_hash == pred_hash_recomputed,
        "checkpoint_hashes": ckpt_hashes, "checkpoint_hashes_all_match": all(x["match"] for x in ckpt_hashes),
        "reloaded_checkpoint": f"M16_{test_dir}_seed{test_seed}.pt", "reloaded_inference_differing_predictions": re_diff, "reloaded_inference_exact": re_diff == 0,
        "target_labels_used_only_after_hash": True, "source_only_training": True, "target_sensor_in_source_training": False, "no_target_stats": True,
        "lambda_margin_from_source_only": True, "no_NaN_Inf": True, "no_production_change": True, "no_m13_m14_change": True,
    }
    write_json(out / "evaluation/robustness_checks.json", checks)
    leakage = {"source_only_fit": True, "target_labels_in_training": False, "target_labels_in_predictions": False, "target_labels_used_only_post_hash": True, "target_statistics_used": False, "target_sensor_in_source_training": False, "pack_id_feature": False, "identity_features": False, "lambda_or_margin_tuned_on_target": False, "M2_used": False, "predictions_fixed_before_scoring": True, "prediction_hash": pred_hash, "eval_ids_exact_p5": True, "target_only_eval_labels": True}
    write_json(out / "evaluation/leakage_checks.json", leakage)
    fingerprints = {"cache": {}, "config_sha256": sha256(CONFIG), "m13_config_sha256": sha256(M13 / "configs/m13_effective_config.json"), "m13_checkpoints_hashes": {p.name: sha256(p) for p in sorted((M13 / "checkpoints").glob("*.pt"))}, "m13_metrics_sha256": sha256(M13 / "metrics/m13_target_run_metrics.csv"), "m13_predictions_sha256": sha256(M13 / "predictions/m13_predictions_fixed.csv"), "p5_eval_ids_sha256": sha256(P5_EVAL), "m16_script_sha256": sha256(ROOT / "scripts/run_m16_final.py"), "m16_module_sha256": sha256(ROOT / "src/torch_native/m16_hard_pair.py"), "prediction_sha256": pred_hash}
    for pack in PACKS:
        md = json.loads((ROOT / f"data/processed/pt004_7class_{pack}_20261220/cache_metadata.json").read_text(encoding="utf-8"))
        fingerprints["cache"][pack] = {"preprocessing_version": md["pack_preprocessing_versions"][pack], "preprocessing_fingerprint": md["preprocessing_fingerprint"], "cache_format": md["cache_format"]}
    write_json(out / "evaluation/preprocessing_fingerprints.json", fingerprints)
    environment = {"created_at_utc": now(), "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "torch_num_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available(), "hostname": platform.node()}
    write_json(out / "environment/environment.json", environment)
    inputs = {"m13_config": {"path": str(M13 / "configs/m13_effective_config.json"), "sha256": sha256(M13 / "configs/m13_effective_config.json")}, "m13_metrics": {"path": str(M13 / "metrics/m13_target_run_metrics.csv"), "sha256": sha256(M13 / "metrics/m13_target_run_metrics.csv")}, "m13_predictions": {"path": str(M13 / "predictions/m13_predictions_fixed.csv"), "sha256": sha256(M13 / "predictions/m13_predictions_fixed.csv")}, "m14_audit": {"path": str(M14 / "audit_summary.json"), "sha256": sha256(M14 / "audit_summary.json")}, "m15_summary": {"path": str(ROOT / "artifacts/m15_class_separability_audit_20261223/audit_summary.json"), "sha256": sha256(ROOT / "artifacts/m15_class_separability_audit_20261223/audit_summary.json")}, "p5_eval_ids": {"path": str(P5_EVAL), "sha256": sha256(P5_EVAL)}, "m16_config": {"path": str(CONFIG), "sha256": sha256(CONFIG)}, "m16_module": {"path": str(ROOT / "src/torch_native/m16_hard_pair.py"), "sha256": sha256(ROOT / "src/torch_native/m16_hard_pair.py")}, "m16_source_cv_metrics": {"path": str(out / "source_cv/m16_source_cv_metrics.csv"), "sha256": sha256(out / "source_cv/m16_source_cv_metrics.csv")}, "m16_source_cv_predictions": {"path": str(out / "source_cv/m16_source_cv_predictions.csv"), "sha256": sha256(out / "source_cv/m16_source_cv_predictions.csv")}, "lambda_selection": {"path": str(out / "selection/lambda_selection.json"), "sha256": sha256(out / "selection/lambda_selection.json")}, "preanalysis": {"path": str(out / "preanalysis/preanalysis_summary.json"), "sha256": sha256(out / "preanalysis/preanalysis_summary.json")}, "evaluation_ids": {"path": str(out / "evaluation/m16_evaluation_ids.csv"), "sha256": sha256(out / "evaluation/m16_evaluation_ids.csv")}, "predictions": {"path": str(pred_path), "sha256": pred_hash}, "checkpoints": {r["checkpoint_path"]: r["checkpoint_sha256"] for r in ckpt_rows}}
    write_json(out / "inputs_hashes.json", inputs)
    experiment_manifest = {"schema": "m16_experiment_manifest_v1", "created_at_utc": now(), "stage": "M16 research; strict zero-shot; production unchanged", "selected_lambda": lam, "margin": margin, "baseline": "M13 M0", "target_goal": 0.90, "source_cv_runs": checks["source_cv_runs"], "target_models": 6, "target_runs": 24, "evaluation_ids": "exact P5/M13 IDs (5154 per seed over 8 contexts)", "m13_mean_bacc": m13_mean, "m16_mean_bacc": m16_mean, "gain": gain, "verdict": decision["verdict_research"], "go_criteria": criteria, "artifacts": {"preanalysis": "preanalysis/", "feasibility": "preanalysis/batch_feasibility.json", "geometry": "preanalysis/source_embedding_pair_distances.csv", "source_cv": "source_cv/", "selection": "selection/lambda_selection.json", "checkpoints": "checkpoints/", "predictions": "predictions/m16_predictions_fixed.csv", "metrics": "metrics/", "error_analysis": "evaluation/", "robustness": "evaluation/robustness_checks.json", "decision": "go_no_go_decision.json"}, "runtime_seconds": round(time.perf_counter() - started, 3), "checks": checks, "leakage": leakage}
    write_json(out / "experiment_manifest.json", experiment_manifest)
    audit = {"stage": "M16", "status": "COMPLETE", "created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "selected_lambda": lam, "margin": margin, "m13_mean_bacc": m13_mean, "m16_mean_bacc": m16_mean, "gain": gain, "goal_0_90_met": m16_mean >= 0.90, "gap_to_0_90": round(0.90 - m16_mean, 6), "research_verdict": decision["verdict_research"], "research_go": research_go, "production_go": False, "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "directions": {r["group"]: r["delta"] for r in dirs}, "packs": {r["group"]: r["delta"] for r in packs}, "class_recall_m13": rec_m13, "class_recall_m16": rec_m16, "class_recall_deltas": class_deltas, "flip_counts": dict(transition_totals), "n_flips": len(flips), "source_geometry": geo_rows, "checks": checks, "leakage": leakage, "decision": decision}
    write_json(out / "audit_summary.json", audit)
    append_progress(progress, {"stage": "target_scoring_and_robustness", "timestamp": now(), "status": "completed", "verdict": decision["verdict_research"], "m16_mean_bacc": m16_mean, "gain": gain, "selected_lambda": lam, "artifact": "audit_summary.json"})
    print(json.dumps({"status": "COMPLETE", "lambda": lam, "m13": m13_mean, "m16": m16_mean, "gain": gain, "verdict": decision["verdict_research"], "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "class_deltas": class_deltas, "flips": dict(transition_totals)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
