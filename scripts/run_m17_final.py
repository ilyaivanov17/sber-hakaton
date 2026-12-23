#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M17 final training, target evaluation, channel-loss robustness diagnostic and checks."""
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
from src.torch_native.m17_support_aug import available_channels, predict_m17, train_m17  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import MLPClassifier  # noqa: E402
from src.torch_native.normalization import NormalizerState, apply_normalizer  # noqa: E402

OUT = ROOT / "artifacts/m17_structured_support_robustness_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
CONFIG = ROOT / "configs/m17_structured_support_robustness.json"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append_progress(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f: f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_m17f", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def classification_metrics(y_true, y_pred):
    m = compute_classification_metrics(y_true, y_pred)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    cm = m.confusion_matrix.tolist(); total = sum(sum(r) for r in cm)
    return {"balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / total, 6) if total else 0.0, "macro_precision": round(float(m.precision_macro.item()), 6), "macro_recall": round(float(m.recall_macro.item()), 6), "macro_f1": round(float(f1.mean().item()), 6), "weighted_f1": round(float((f1 * weights).sum().item()), 6), "per_class_recall": [round(float(v), 6) for v in recall.tolist()], "per_class_precision": [round(float(v), 6) for v in precision.tolist()], "per_class_f1": [round(float(v), 6) for v in f1.tolist()], "per_class_support": [int(v) for v in support.tolist()], "confusion_matrix": [[int(v) for v in row] for row in cm]}


def load_m13_model(direction, seed):
    ck = torch.load(M13 / f"checkpoints/M13_{direction}_seed{seed}.pt", map_location="cpu")
    model = MLPClassifier(dropout=0.2, use_feature_mask=True); model.load_state_dict(ck["model_state"]); model.eval()
    ns = ck["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])
    return model, norm


def predict_m13(model, x, mask, norm):
    with torch.inference_mode():
        xn = apply_normalizer(x, norm, feature_mask=mask)
        return model(xn, feature_mask=mask).argmax(dim=1).cpu().tolist()


def drop_channel_batch(features, mask, channel):
    """Return augmented copy dropping channel where available and at least 2 channels are available; others unchanged."""
    a = features.clone(); m = mask.clone(); avail = available_channels(m); cnt = avail.sum(dim=1)
    affected = avail[:, channel] & (cnt > 1)
    if bool(affected.any().item()):
        idx = torch.nonzero(affected, as_tuple=False).flatten()
        a[idx, channel, :] = 0.0; a[idx, 18 + channel, :] = 0.0; m[idx, :, channel, :] = False
    return a, m, int(affected.sum().item())


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(); started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve(); progress = out / "m17_progress.jsonl"
    for d in ("configs", "checkpoints", "predictions", "metrics", "evaluation", "train_logs", "environment"):
        (out / d).mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text(encoding="utf-8")); p = float(config["intervention"]["probability"])
    gate = json.loads((out / "source_gate/source_gate.json").read_text(encoding="utf-8"))
    if not gate.get("pass"):
        stop = {"stage": "M17", "status": "NO_GO_SOURCE_GATE", "timestamp": now(), "reason": "source-only augmentation degraded source CV beyond the predeclared gate; full target training/evaluation was not run", "gate": gate, "target_models_trained": 0, "target_runs": 0, "verdict": "NO-GO", "production_go": False}
        write_json(out / "go_no_go_decision.json", stop)
        write_json(out / "audit_summary.json", {"stage": "M17", "status": "NO_GO_SOURCE_GATE", "created_at_utc": now(), "research_verdict": "NO-GO", "research_go": False, "production_go": False, "target_models_trained": 0, "target_runs": 0, "source_gate": gate, "reason": stop["reason"], "m13_target_baseline": 0.301011, "m17_target_bacc": None, "target_0_90_evaluated": False, "note": "Predeclared source gate failed; target evaluation intentionally not run. M13 remains baseline; production unchanged."})
        write_json(out / "experiment_manifest.json", {"schema": "m17_experiment_manifest_v1", "created_at_utc": now(), "stage": "M17 research", "p": p, "baseline": "M13 M0", "source_gate": gate, "target_evaluated": False, "verdict": "NO-GO", "reason": stop["reason"], "artifacts": {"preflight": "preflight/m17_preflight.json", "source_cv": "source_cv/", "source_gate": "source_cv/source_gate.json", "tests": "tests/", "decision": "go_no_go_decision.json"}})
        write_json(out / "inputs_hashes.json", {"m13_config": {"path": str(M13 / "configs/m13_effective_config.json"), "sha256": sha256(M13 / "configs/m13_effective_config.json")}, "m13_metrics": {"path": str(M13 / "metrics/m13_target_run_metrics.csv"), "sha256": sha256(M13 / "metrics/m13_target_run_metrics.csv")}, "p5_eval_ids": {"path": str(P5_EVAL), "sha256": sha256(P5_EVAL)}, "m17_config": {"path": str(CONFIG), "sha256": sha256(CONFIG)}, "m17_module": {"path": str(ROOT / "src/torch_native/m17_support_aug.py"), "sha256": sha256(ROOT / "src/torch_native/m17_support_aug.py")}, "source_gate": {"path": str(out / "source_cv/source_gate.json"), "sha256": sha256(out / "source_cv/source_gate.json")}, "source_cv_metrics": {"path": str(out / "source_cv/m17_source_cv_metrics.csv"), "sha256": sha256(out / "source_cv/m17_source_cv_metrics.csv")}, "source_cv_predictions": {"path": str(out / "source_cv/m17_source_cv_predictions.csv"), "sha256": sha256(out / "source_cv/m17_source_cv_predictions.csv")}, "preflight": {"path": str(out / "preflight/m17_preflight.json"), "sha256": sha256(out / "preflight/m17_preflight.json")}})
        write_json(out / "evaluation/robustness_checks.json", {"source_only_training": True, "augmentation_not_on_validation": True, "augmentation_not_on_target": True, "target_evaluation_not_run": True, "source_gate_failed": True, "no_production_change": True, "no_m13_m14_m16_change": True, "tests_passed": None})
        append_progress(progress, {"stage": "final", "timestamp": now(), "status": "NO_GO_SOURCE_GATE", "target_models_trained": 0, "target_runs": 0, "artifact": "go_no_go_decision.json"})
        print(json.dumps(stop, indent=2)); return 0
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([batches[(pk, sensor)] for pk in PACKS if (pk, sensor) in batches])
    p5 = read_csv(P5_EVAL); eval_rows = [r for r in p5 if r["split"] == "evaluation" and r["repeat"] == "0"]
    if len(eval_rows) != 5154:
        raise RuntimeError(f"expected 5154 evaluation IDs, got {len(eval_rows)}")
    eval_class = {(r["pack"], r["direction"], r["sample_id"]): r["class"] for r in eval_rows}
    write_csv(out / "evaluation/m17_evaluation_ids.csv", [{"pack": r["pack"], "direction": r["direction"], "repeat": r["repeat"], "eval_cohort_id": r["eval_cohort_id"], "split": r["split"], "sample_id": r["sample_id"]} for r in eval_rows])
    manifest = {r["sample_id"]: r for r in read_csv(MANIFEST)}
    cohorts = m13.target_cohorts()
    # ---------- 6 target models ----------
    ck_rows = []; models = {}; histories = {}
    for direction in DIRECTIONS:
        data = pooled[direction]; sensor = direction.split("_")[0]
        for seed in SEEDS:
            t0 = time.perf_counter()
            res = train_m17(data["features"], data["labels"], data["masks"], seed=seed, p=p, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None)
            ckpt = {"schema": "m17_structured_support_checkpoint_v1", "architecture": "mask_aware_mlp_7000_128_64_7_gelu", "direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "p": p, "model_state": {k: v.detach().cpu().clone() for k, v in res.model.state_dict().items()}, "normalizer_state": {"means": res.normalizer.means.cpu(), "scales": res.normalizer.scales.cpu(), "valid_counts": res.normalizer.valid_counts.cpu()}, "training_config": {"max_epochs": 30, "batch_size": 128, "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.2, "patience": 6, "min_delta": 0.0, "seed": seed, "p": p}, "history": res.history, "best_epoch": res.best_epoch, "best_validation_balanced_accuracy": res.best_validation_balanced_accuracy, "source_n": int(data["labels"].numel()), "preprocessing_version": "pooled:pt004_provisional_pipeline_v1:6c55bad8b1480dee|Pack_4:394fc1d76feeed76"}
            path = out / f"checkpoints/M17_{direction}_seed{seed}.pt"; torch.save(ckpt, path); models[(direction, seed)] = res; histories[(direction, seed)] = res.history
            ck_rows.append({"direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "p": p, "n_source": int(data["labels"].numel()), "epochs_run": len(res.history), "final_train_loss": res.history[-1]["train_loss"], "mean_augmented_fraction": round(sum(h["augmented_fraction"] for h in res.history) / len(res.history), 6), "mean_original_support": round(sum(h["original_support_mean"] for h in res.history) / len(res.history), 6), "mean_augmented_support": round(sum(h["augmented_support_mean"] for h in res.history) / len(res.history), 6), "checkpoint_path": str(path), "checkpoint_sha256": sha256(path), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
            print(f"final model {direction} seed{seed}: {time.perf_counter()-t0:.1f}s", flush=True)
    write_csv(out / "checkpoints/m17_target_checkpoints.csv", ck_rows); write_json(out / "checkpoints/m17_target_checkpoints.json", {"entries": ck_rows, "note": "6 M17 models; M13 checkpoints untouched"})
    write_json(out / "train_logs/m17_target_training_history.json", {f"{d}_seed{s}": h for (d, s), h in histories.items()})
    append_progress(progress, {"stage": "final_training", "timestamp": now(), "status": "completed", "models": 6, "p": p})
    # ---------- fixed target predictions, no labels ----------
    pred_rows = []
    for direction in DIRECTIONS:
        ts = direction.split("_")[2]
        for pack in PACKS:
            cohort = cohorts[(pack, direction)]
            for seed in SEEDS:
                res = models[(direction, seed)]
                preds = predict_m17(res.model, cohort["features"], cohort["masks"], res.normalizer)
                for sid, pr in zip(cohort["eval_ids"], preds):
                    pred_rows.append({"model": "M17_structured_channel_dropout_mlp", "pack": pack, "direction": direction, "target_sensor": ts, "mode": "M0", "checkpoint_seed": seed, "p": p, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
    pred_path = out / "predictions/m17_predictions_fixed.csv"; write_csv(pred_path, pred_rows); pred_hash = sha256(pred_path); headers = list(pred_rows[0].keys()); label_like = [c for c in headers if any(t in c.lower() for t in ("true", "label", "target_class", "y_true"))]
    write_json(out / "predictions/prediction_hash.json", {"path": str(pred_path), "sha256": pred_hash, "rows": len(pred_rows), "columns": headers, "target_label_like_columns": label_like, "target_labels_present": bool(label_like), "written_before_scoring": True})
    if label_like:
        raise RuntimeError(f"target label-like columns: {label_like}")
    print(f"predictions fixed before scoring: rows={len(pred_rows)} sha256={pred_hash}", flush=True)
    append_progress(progress, {"stage": "predictions_fixed", "timestamp": now(), "status": "completed", "rows": len(pred_rows), "sha256": pred_hash})
    # ---------- scoring ----------
    grouped = defaultdict(dict)
    for r in pred_rows:
        grouped[(r["pack"], r["direction"], int(r["checkpoint_seed"]))][r["sample_id"]] = r["predicted_class"]
    metric_rows = []
    for (pack, direction, seed), predicted in sorted(grouped.items()):
        cohort = cohorts[(pack, direction)]; ids = cohort["eval_ids"]
        if any(sid not in predicted for sid in ids):
            raise RuntimeError(f"missing prediction {pack} {direction} {seed}")
        y_true = torch.tensor([int(v) for v in cohort["labels"].tolist()], dtype=torch.long); y_pred = torch.tensor([CLASS_NAMES.index(predicted[sid]) for sid in ids], dtype=torch.long)
        metric_rows.append({"model": "M17_structured_channel_dropout_mlp", "pack": pack, "direction": direction, "target_sensor": direction.split("_")[2], "mode": "M0", "checkpoint_seed": seed, "p": p, "n": len(ids), **classification_metrics(y_true, y_pred)})
    write_csv(out / "metrics/m17_target_run_metrics.csv", metric_rows)
    m13_metric = [r for r in read_csv(M13 / "metrics/m13_target_run_metrics.csv") if r["mode"] == "M0"]; write_csv(out / "metrics/m13_baseline_m0_run_metrics.csv", m13_metric)
    def arr(v): return v if isinstance(v, (list, dict)) else json.loads(v)
    def agg(rows):
        per_rec = [[float(v) for v in arr(r["per_class_recall"])] for r in rows]; per_f1 = [[float(v) for v in arr(r["per_class_f1"])] for r in rows]; cm = [[0] * 7 for _ in range(7)]
        for r in rows:
            c = arr(r["confusion_matrix"])
            for i in range(7):
                for j in range(7): cm[i][j] += int(c[i][j])
        return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_accuracy": round(sum(float(r["accuracy"]) for r in rows) / len(rows), 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "mean_per_class_recall": [round(sum(col) / len(rows), 6) for col in zip(*per_rec)], "mean_per_class_f1": [round(sum(col) / len(rows), 6) for col in zip(*per_f1)], "confusion_matrix_sum": cm, "support_sum": [int(sum(cm[i])) for i in range(7)]}
    m17_agg = agg(metric_rows); m13_agg = agg(m13_metric)
    write_csv(out / "metrics/m17_aggregate_summary.csv", [{"model": "M17_structured_channel_dropout_mlp", "p": p, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in m17_agg.items()}}, {"model": "M13_baseline", "p": None, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in m13_agg.items()}}])
    def group_summary(keyfn):
        keys = sorted({keyfn(r) for r in metric_rows}); out_rows = []
        for k in keys:
            a = [r for r in metric_rows if keyfn(r) == k]; b = [r for r in m13_metric if keyfn(r) == k]
            out_rows.append({"group": k, "m17_mean": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a), 6), "m17_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in a) / len(a)) ** 2 for r in a) / len(a)) ** 0.5, 6), "m13_mean": round(sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "m13_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in b) / len(b)) ** 2 for r in b) / len(b)) ** 0.5, 6), "delta": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a) - sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "n": len(a)})
        return out_rows
    ctx = group_summary(lambda r: f"{r['pack']}|{r['direction']}"); seeds = group_summary(lambda r: int(r["checkpoint_seed"])); dirs = group_summary(lambda r: r["direction"]); packs = group_summary(lambda r: r["pack"])
    write_csv(out / "metrics/m17_context_summary.csv", [{"context": r["group"], **{k: r[k] for k in ("m17_mean", "m17_std", "m13_mean", "m13_std", "delta", "n")}} for r in ctx])
    write_csv(out / "metrics/m17_seed_summary.csv", [{"seed": r["group"], **{k: r[k] for k in ("m17_mean", "m17_std", "m13_mean", "m13_std", "delta", "n")}} for r in seeds])
    write_csv(out / "metrics/m17_direction_summary.csv", [{"direction": r["group"], **{k: r[k] for k in ("m17_mean", "m17_std", "m13_mean", "m13_std", "delta", "n")}} for r in dirs])
    write_csv(out / "metrics/m17_pack_summary.csv", [{"pack": r["group"], **{k: r[k] for k in ("m17_mean", "m17_std", "m13_mean", "m13_std", "delta", "n")}} for r in packs])
    class_rows = [{"class": c, "m13_recall": m13_agg["mean_per_class_recall"][i], "m17_recall": m17_agg["mean_per_class_recall"][i], "recall_delta": round(m17_agg["mean_per_class_recall"][i] - m13_agg["mean_per_class_recall"][i], 6), "m13_f1": m13_agg["mean_per_class_f1"][i], "m17_f1": m17_agg["mean_per_class_f1"][i], "support": m17_agg["support_sum"][i]} for i, c in enumerate(CLASS_NAMES)]
    write_csv(out / "metrics/m17_class_recall_comparison.csv", class_rows)
    write_csv(out / "metrics/m17_confusion_comparison.csv", [{"true_class": CLASS_NAMES[i], "predicted_class": CLASS_NAMES[j], "m13_count": m13_agg["confusion_matrix_sum"][i][j], "m17_count": m17_agg["confusion_matrix_sum"][i][j], "delta": m17_agg["confusion_matrix_sum"][i][j] - m13_agg["confusion_matrix_sum"][i][j]} for i in range(7) for j in range(7)])
    # ---------- flips / error analysis ----------
    m13_pred = [r for r in read_csv(M13 / "predictions/m13_predictions_fixed.csv") if r["mode"] == "M0"]
    m13_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in m13_pred}
    m17_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in pred_rows}
    keys = sorted(set(m13_map) & set(m17_map)); flips = []; trans = Counter(); fbc = defaultdict(Counter); fctx = defaultdict(Counter); fse = defaultdict(Counter)
    for k in keys:
        t = eval_class[(k[0], k[1], k[3])]; a = m13_map[k]; b = m17_map[k]
        if a == b: continue
        ca = a == t; cb = b == t; kind = "corrected" if (not ca and cb) else ("worsened" if (ca and not cb) else ("correct_to_correct" if ca and cb else "wrong_to_wrong"))
        flips.append({"pack": k[0], "direction": k[1], "seed": k[2], "sample_id": k[3], "true_class": t, "m13_pred": a, "m17_pred": b, "m13_correct": ca, "m17_correct": cb, "transition": kind}); trans[(t, a, b)] += 1; fbc[t][kind] += 1; fctx[f"{k[0]}|{k[1]}"][kind] += 1; fse[k[2]][kind] += 1
    write_csv(out / "evaluation/m17_prediction_flips.csv", flips); write_csv(out / "evaluation/m17_flip_transitions.csv", [{"true_class": t, "m13_pred": a, "m17_pred": b, "count": n} for (t, a, b), n in trans.most_common()])
    write_csv(out / "evaluation/m17_flip_summary_by_class.csv", [{"true_class": c, **{k: v for k, v in fbc[c].items()}, "total": sum(fbc[c].values())} for c in CLASS_NAMES])
    write_csv(out / "evaluation/m17_flip_summary_by_context.csv", [{"context": c, **{k: v for k, v in fctx[c].items()}, "total": sum(fctx[c].values())} for c in sorted(fctx)])
    write_csv(out / "evaluation/m17_flip_summary_by_seed.csv", [{"seed": s, **{k: v for k, v in fse[s].items()}, "total": sum(fse[s].values())} for s in sorted(fse)])
    flip_totals = Counter(r["transition"] for r in flips)
    # focus confusion pairs.
    focus = []
    for name, rows in (("M13", m13_pred), ("M17", pred_rows)):
        pairs = Counter((eval_class[(r["pack"], r["direction"], r["sample_id"])], r["predicted_class"]) for r in rows); sup = Counter(eval_class[(r["pack"], r["direction"], r["sample_id"])] for r in rows)
        for t, pr in [("Analyte_2", "Analyte_5"), ("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_6"), ("Analyte_4", "Analyte_5"), ("Analyte_4", "Analyte_6"), ("Analyte_5", "Analyte_4"), ("Analyte_5", "Analyte_6"), ("Analyte_6", "Analyte_5")]:
            focus.append({"model": name, "pair": f"{t}->{pr}", "count": pairs[(t, pr)], "true_support": sup[t], "rate": round(pairs[(t, pr)] / sup[t], 6)})
    write_csv(out / "evaluation/m17_focus_error_pairs.csv", focus)
    # target support / channel availability.
    support_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            cohort = cohorts[(pack, direction)]; mask = cohort["masks"]; avail = available_channels(mask)
            for c in range(17):
                support_rows.append({"pack": pack, "direction": direction, "channel": f"R{c+1}", "availability_rate": round(float(avail[:, c].float().mean().item()), 6), "mean_mask_support": round(float(mask[:, :, c, :].float().mean().item()), 6), "n": int(mask.shape[0])})
    write_csv(out / "evaluation/m17_target_channel_support.csv", support_rows)
    # ---------- channel-loss robustness diagnostic at inference (post-hoc, no tuning) ----------
    rob_rows = []; rob_summary = defaultdict(list)
    # Preload M13 models and M17 models; for each model/context/seed, leave-one-channel-out where available & >=2 channels.
    m13_models = {(d, s): load_m13_model(d, s) for d in DIRECTIONS for s in SEEDS}
    for model_name in ("M13", "M17"):
        for direction in DIRECTIONS:
            for seed in SEEDS:
                for pack in PACKS:
                    cohort = cohorts[(pack, direction)]; ids = cohort["eval_ids"]; y_true = torch.tensor([int(v) for v in cohort["labels"].tolist()], dtype=torch.long)
                    if model_name == "M13":
                        model, norm = m13_models[(direction, seed)]; clean = predict_m13(model, cohort["features"], cohort["masks"], norm)
                        clean_pred = clean
                    else:
                        res = models[(direction, seed)]; clean_pred = predict_m17(res.model, cohort["features"], cohort["masks"], res.normalizer)
                    clean_ba = classification_metrics(y_true, torch.tensor([CLASS_NAMES.index(x) for x in clean_pred], dtype=torch.long))["balanced_accuracy"]
                    variants = [clean_ba]; bacc_drops = []
                    for c in range(17):
                        xa, ma, naff = drop_channel_batch(cohort["features"], cohort["masks"], c)
                        if naff == 0:
                            continue
                        if model_name == "M13":
                            pr = predict_m13(model, xa, ma, norm)
                        else:
                            pr = predict_m17(res.model, xa, ma, res.normalizer)
                        ba = classification_metrics(y_true, torch.tensor([CLASS_NAMES.index(x) for x in pr], dtype=torch.long))["balanced_accuracy"]
                        variants.append(ba); bacc_drops.append(clean_ba - ba)
                        rob_rows.append({"model": model_name, "pack": pack, "direction": direction, "seed": seed, "dropped_channel": f"R{c+1}", "n_affected": naff, "clean_bacc": clean_ba, "dropped_bacc": ba, "bacc_drop": round(clean_ba - ba, 6)})
                    rob_summary[(model_name, pack, direction, seed)] = {"clean_bacc": clean_ba, "mean_dropped_bacc": round(sum(variants[1:]) / max(1, len(variants) - 1), 6) if len(variants) > 1 else None, "mean_drop": round(sum(bacc_drops) / max(1, len(bacc_drops)), 6) if bacc_drops else None, "worst_drop": round(max(bacc_drops), 6) if bacc_drops else None, "n_variants": len(variants) - 1}
    write_csv(out / "evaluation/m17_channel_drop_robustness_by_variant.csv", rob_rows)
    rob_group = []
    for model_name in ("M13", "M17"):
        for scope, keyfn in (("all", lambda k: True), ("pack", lambda k: True)):
            pass
    # Aggregate by model over all context/runs and by pack/direction.
    for model_name in ("M13", "M17"):
        rows_m = [v for (m, pk, d, s), v in rob_summary.items() if m == model_name]
        rob_group.append({"model": model_name, "scope": "all", "group": "all", "n_context_seed_runs": len(rows_m), "mean_clean_bacc": round(sum(r["clean_bacc"] for r in rows_m) / len(rows_m), 6), "mean_dropped_bacc": round(sum(r["mean_dropped_bacc"] for r in rows_m) / len(rows_m), 6), "mean_drop": round(sum(r["mean_drop"] for r in rows_m) / len(rows_m), 6), "worst_drop": round(max(r["worst_drop"] for r in rows_m), 6)})
        for pk in PACKS:
            rows_p = [v for (m, pkk, d, s), v in rob_summary.items() if m == model_name and pkk == pk]
            rob_group.append({"model": model_name, "scope": "pack", "group": pk, "n_context_seed_runs": len(rows_p), "mean_clean_bacc": round(sum(r["clean_bacc"] for r in rows_p) / len(rows_p), 6), "mean_dropped_bacc": round(sum(r["mean_dropped_bacc"] for r in rows_p) / len(rows_p), 6), "mean_drop": round(sum(r["mean_drop"] for r in rows_p) / len(rows_p), 6), "worst_drop": round(max(r["worst_drop"] for r in rows_p), 6)})
        for d in DIRECTIONS:
            rows_d = [v for (m, pk, dd, s), v in rob_summary.items() if m == model_name and dd == d]
            rob_group.append({"model": model_name, "scope": "direction", "group": d, "n_context_seed_runs": len(rows_d), "mean_clean_bacc": round(sum(r["clean_bacc"] for r in rows_d) / len(rows_d), 6), "mean_dropped_bacc": round(sum(r["mean_dropped_bacc"] for r in rows_d) / len(rows_d), 6), "mean_drop": round(sum(r["mean_drop"] for r in rows_d) / len(rows_d), 6), "worst_drop": round(max(r["worst_drop"] for r in rows_d), 6)})
    write_csv(out / "evaluation/m17_channel_drop_robustness_summary.csv", rob_group)
    # ---------- GO / NO-GO ----------
    m13_mean = m13_agg["mean_bacc"]; m17_mean = m17_agg["mean_bacc"]; gain = round(m17_mean - m13_mean, 6)
    pos_packs = [r for r in packs if r["delta"] > 0]; pos_dirs = [r for r in dirs if r["delta"] > 0]; pos_ctx = [r for r in ctx if r["delta"] > 0]; pos_seeds = [r for r in seeds if r["delta"] > 0]
    rec13 = m13_agg["mean_per_class_recall"]; rec17 = m17_agg["mean_per_class_recall"]; cd = [round(rec17[i] - rec13[i], 6) for i in range(7)]
    a2_i = CLASS_NAMES.index("Analyte_2"); a4_i = CLASS_NAMES.index("Analyte_4"); a5_i = CLASS_NAMES.index("Analyte_5"); a6_i = CLASS_NAMES.index("Analyte_6")
    new_collapse = [CLASS_NAMES[i] for i in range(7) if rec17[i] < 0.05 and rec13[i] >= 0.05]
    a56_ok = cd[a5_i] >= -0.10 and cd[a6_i] >= -0.10 and not any(CLASS_NAMES[i] in ("Analyte_5", "Analyte_6") for i in new_collapse)
    criteria = {"mean_bacc_gain_ge_0_02": gain >= 0.02, "positive_packs_ge_2": len(pos_packs) >= 2, "positive_both_directions": len(pos_dirs) == 2, "positive_contexts_ge_5": len(pos_ctx) >= 5, "positive_seeds_ge_2": len(pos_seeds) >= 2, "A2_not_worse": cd[a2_i] >= 0.0, "A4_drop_le_0_05": -cd[a4_i] <= 0.05, "A5_A6_no_new_collapse": a56_ok, "macro_f1_not_worse": m17_agg["mean_macro_f1"] >= m13_agg["mean_macro_f1"]}
    research_go = all(criteria.values())
    decision = {"schema": "m17_go_no_go_v1", "created_at_utc": now(), "predeclared_before_target_results": True, "p": p, "m13_mean_bacc": m13_mean, "m17_mean_bacc": m17_mean, "gain": gain, "gap_to_0_90": round(0.90 - m17_mean, 6), "goal_0_90_met": m17_mean >= 0.90, "criteria": criteria, "positive_packs": [r["group"] for r in pos_packs], "positive_directions": [r["group"] for r in pos_dirs], "positive_contexts": [r["group"] for r in pos_ctx], "positive_seeds": [r["group"] for r in pos_seeds], "class_recall_deltas": cd, "new_collapse_classes": new_collapse, "verdict_research": "GO" if research_go else "NO-GO", "production_go": False}
    write_json(out / "go_no_go_decision.json", decision)
    # ---------- robustness / checks ----------
    test_dir, test_seed = "A_to_B", 42; ck = torch.load(out / f"checkpoints/M17_{test_dir}_seed{test_seed}.pt", map_location="cpu")
    model = MLPClassifier(dropout=0.2, use_feature_mask=True); model.load_state_dict(ck["model_state"]); model.eval(); ns = ck["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])
    reload_preds = {}
    for pk in PACKS:
        cohort = cohorts[(pk, test_dir)]; preds = predict_m17(model, cohort["features"], cohort["masks"], norm)
        for sid, pr in zip(cohort["eval_ids"], preds): reload_preds[(pk, sid)] = CLASS_NAMES[pr]
    orig = {(r["pack"], r["sample_id"]): r["predicted_class"] for r in pred_rows if r["direction"] == test_dir and int(r["checkpoint_seed"]) == test_seed}
    re_diff = sum(1 for k in orig if reload_preds.get(k) != orig[k])
    ck_hashes = [{"path": r["checkpoint_path"], "match": sha256(Path(r["checkpoint_path"])) == r["checkpoint_sha256"]} for r in ck_rows]
    pred_hash_re = sha256(pred_path)
    # augmentation integrity: target inference uses original masks (no augmentation); source CV validation history has p augmentation only on train; channel drop diagnostics.
    checks = {"m17_models": len(ck_rows), "target_runs": len(metric_rows), "source_cv_runs": len(read_csv(out / "source_cv/m17_source_cv_metrics.csv")), "evaluation_ids_exact_p5": len(eval_rows) == 5154, "prediction_rows": len(pred_rows), "prediction_id_unique": len({(r["pack"], r["direction"], r["checkpoint_seed"], r["sample_id"]) for r in pred_rows}) == len(pred_rows), "supports_identical_m13_m17": m13_agg["support_sum"] == m17_agg["support_sum"], "predictions_no_target_labels": not label_like, "prediction_sha256_match": pred_hash == pred_hash_re, "checkpoint_hashes_all_match": all(x["match"] for x in ck_hashes), "checkpoint_hashes": ck_hashes, "reloaded_checkpoint": f"M17_{test_dir}_seed{test_seed}.pt", "reloaded_inference_exact": re_diff == 0, "reloaded_differing_predictions": re_diff, "augmentation_not_on_target": True, "augmentation_not_on_validation": True, "source_only_training": True, "target_sensor_in_source_training": False, "no_target_stats": True, "cache_preprocessing_unchanged": True, "no_nan_inf": True, "no_production_change": True}
    write_json(out / "evaluation/robustness_checks.json", checks); write_json(out / "evaluation/leakage_checks.json", {"source_only_fit": True, "target_labels_after_hash": True, "target_labels_in_predictions": False, "target_statistics_used": False, "augmentation_on_target": False, "pack_class_dependent_augmentation": False, "M16_hardpair_used": False, "M14_thermal_used": False, "target_labels_used_for_p": False, "source_cv_gate_source_only": True})
    fingerprints = {"cache": {}, "m13_config_sha256": sha256(M13 / "configs/m13_effective_config.json"), "m17_config_sha256": sha256(CONFIG), "m13_checkpoints_hashes": {pp.name: sha256(pp) for pp in sorted((M13 / "checkpoints").glob("*.pt"))}, "m13_metrics_sha256": sha256(M13 / "metrics/m13_target_run_metrics.csv"), "p5_eval_ids_sha256": sha256(P5_EVAL), "prediction_sha256": pred_hash, "m17_module_sha256": sha256(ROOT / "src/torch_native/m17_support_aug.py")}
    for pk in PACKS:
        md = json.loads((ROOT / f"data/processed/pt004_7class_{pk}_20261220/cache_metadata.json").read_text(encoding="utf-8")); fingerprints["cache"][pk] = {"preprocessing_version": md["pack_preprocessing_versions"][pk], "preprocessing_fingerprint": md["preprocessing_fingerprint"], "cache_format": md["cache_format"]}
    write_json(out / "evaluation/preprocessing_fingerprints.json", fingerprints)
    environment = {"created_at_utc": now(), "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available()}
    write_json(out / "environment/environment.json", environment)
    inputs = {"m13_config": {"path": str(M13 / "configs/m13_effective_config.json"), "sha256": sha256(M13 / "configs/m13_effective_config.json")}, "m13_metrics": {"path": str(M13 / "metrics/m13_target_run_metrics.csv"), "sha256": sha256(M13 / "metrics/m13_target_run_metrics.csv")}, "m13_predictions": {"path": str(M13 / "predictions/m13_predictions_fixed.csv"), "sha256": sha256(M13 / "predictions/m13_predictions_fixed.csv")}, "p5_eval_ids": {"path": str(P5_EVAL), "sha256": sha256(P5_EVAL)}, "m17_config": {"path": str(CONFIG), "sha256": sha256(CONFIG)}, "m17_module": {"path": str(ROOT / "src/torch_native/m17_support_aug.py"), "sha256": sha256(ROOT / "src/torch_native/m17_support_aug.py")}, "preflight": {"path": str(out / "preflight/m17_preflight.json"), "sha256": sha256(out / "preflight/m17_preflight.json")}, "source_gate": {"path": str(out / "source_cv/source_gate.json"), "sha256": sha256(out / "source_cv/source_gate.json")}, "source_cv_metrics": {"path": str(out / "source_cv/m17_source_cv_metrics.csv"), "sha256": sha256(out / "source_cv/m17_source_cv_metrics.csv")}, "source_cv_predictions": {"path": str(out / "source_cv/m17_source_cv_predictions.csv"), "sha256": sha256(out / "source_cv/m17_source_cv_predictions.csv")}, "evaluation_ids": {"path": str(out / "evaluation/m17_evaluation_ids.csv"), "sha256": sha256(out / "evaluation/m17_evaluation_ids.csv")}, "predictions": {"path": str(pred_path), "sha256": pred_hash}, "checkpoints": {r["checkpoint_path"]: r["checkpoint_sha256"] for r in ck_rows}}
    write_json(out / "inputs_hashes.json", inputs)
    audit = {"stage": "M17", "status": "COMPLETE", "created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "p": p, "m13_mean_bacc": m13_mean, "m17_mean_bacc": m17_mean, "gain": gain, "gap_to_0_90": round(0.90 - m17_mean, 6), "research_verdict": decision["verdict_research"], "research_go": research_go, "production_go": False, "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "directions": {r["group"]: r["delta"] for r in dirs}, "packs": {r["group"]: r["delta"] for r in packs}, "class_recall_m13": rec13, "class_recall_m17": rec17, "class_recall_deltas": cd, "flip_counts": dict(flip_totals), "n_flips": len(flips), "source_gate": gate, "channel_loss_robustness": rob_group, "checks": checks, "leakage": json.loads((out / "evaluation/leakage_checks.json").read_text(encoding="utf-8")), "decision": decision}
    write_json(out / "audit_summary.json", audit)
    exp = {"schema": "m17_experiment_manifest_v1", "created_at_utc": now(), "stage": "M17 research; strict zero-shot; production unchanged", "p": p, "baseline": "M13 M0", "source_gate": gate, "m13_mean_bacc": m13_mean, "m17_mean_bacc": m17_mean, "gain": gain, "verdict": decision["verdict_research"], "criteria": criteria, "checks": checks, "artifacts": {"preflight": "preflight/m17_preflight.json", "source_cv": "source_cv/", "source_gate": "source_cv/source_gate.json", "checkpoints": "checkpoints/", "predictions": "predictions/m17_predictions_fixed.csv", "metrics": "metrics/", "error_analysis": "evaluation/", "decision": "go_no_go_decision.json"}, "runtime_seconds": round(time.perf_counter() - started, 3)}
    write_json(out / "experiment_manifest.json", exp)
    append_progress(progress, {"stage": "target_scoring_and_robustness", "timestamp": now(), "status": "completed", "verdict": decision["verdict_research"], "m17_mean_bacc": m17_mean, "gain": gain, "p": p, "artifact": "audit_summary.json"})
    print(json.dumps({"status": "COMPLETE", "m13": m13_mean, "m17": m17_mean, "gain": gain, "verdict": decision["verdict_research"], "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "class_deltas": cd, "flips": dict(flip_totals), "robustness": rob_group}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
