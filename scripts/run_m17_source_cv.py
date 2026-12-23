#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M17 preflight, p=0 equivalence, and source-only CV for structured channel dropout."""
from __future__ import annotations

import argparse
import csv
import importlib.util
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
from src.torch_native.m17_support_aug import (  # noqa: E402
    available_channels,
    predict_m17,
    structured_channel_dropout,
    train_m17,
)
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.contracts import validate_feature_batch, validate_feature_mask_batch  # noqa: E402

OUT = ROOT / "artifacts/m17_structured_support_robustness_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
P = 0.20


def now():
    return datetime.now(timezone.utc).isoformat()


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
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_progress(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_m17", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def metrics_row(y, pred, extra):
    m = compute_classification_metrics(y, pred, require_all_true_classes=True)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    cm = m.confusion_matrix.tolist(); total = sum(sum(r) for r in cm)
    return {**extra, "n": len(y), "balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / total, 6), "macro_f1": round(float(f1.mean().item()), 6), "per_class_recall": json.dumps([round(float(v), 6) for v in recall.tolist()]), "per_class_f1": json.dumps([round(float(v), 6) for v in f1.tolist()]), "per_class_support": json.dumps([int(v) for v in support.tolist()]), "confusion_matrix": json.dumps(cm)}


def support_stats(data):
    m = data["masks"]; avail = available_channels(m); n = len(avail); cnt = avail.sum(dim=1)
    support = m.float().mean(dim=(1, 2, 3))
    def avail_rate(c): return round(float(avail[:, c].float().mean().item()), 6)
    return {"n": n, "support_mean": round(float(support.mean().item()), 6), "support_min": round(float(support.min().item()), 6), "support_p50": round(float(support.median().item()), 6), "available_channels_per_sample_mean": round(float(cnt.float().mean().item()), 6), "available_channels_min": int(cnt.min().item()), "available_channels_max": int(cnt.max().item()), "available_channel_count_distribution": {str(k): int(v) for k, v in sorted(Counter(int(x) for x in cnt.tolist()).items())}, "fraction_with_lt2_available_channels": round(float((cnt < 2).float().mean().item()), 6), "fraction_with_only_one_available_channel": round(float((cnt == 1).float().mean().item()), 6), "channel_availability": {f"R{i+1}": avail_rate(i) for i in range(17)}, "R1_R2_R11_R12_availability": {f"R{k}": avail_rate(k - 1) for k in (1, 2, 11, 12)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(); started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    for d in ("preflight", "source_cv/runs", "tests", "source_gate", "configs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    progress = out / "m17_progress.jsonl"
    config = json.loads((ROOT / "configs/m17_structured_support_robustness.json").read_text(encoding="utf-8"))
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([batches[(p, sensor)] for p in PACKS if (p, sensor) in batches])
    # ---------- preflight ----------
    preflight = {"created_at_utc": now(), "feature_tensor": {"shape": list(pooled["A_to_B"]["features"].shape), "rows": "0-16 cooling R1-R17; 17 shared temperature-support; 18-34 heating R1-R17; 35 shared temperature-support"}, "feature_mask": {"shape": list(pooled["A_to_B"]["masks"].shape), "layout": "[N,2(cooling,heating),17 R1-R17,100 temperature grid]", "missing_semantics": "mask=False; signal features exactly 0 sentinel; shared support rows 17/35 binary and unchanged by channel dropout; validate_feature_mask_batch enforces semantics"}, "augmentation": {"p": P, "one_channel": True, "only_available": True, "skip_if_lt2_available": True, "training_only": True, "cache_change": False}, "source_support": {d: support_stats(pooled[d]) for d in DIRECTIONS}}
    # M13 target support from M15 artifact (no target labels read).
    m15 = json.loads((ROOT / "artifacts/m15_class_separability_audit_20261223/audit_summary.json").read_text(encoding="utf-8"))
    preflight["note_target_support"] = "Target-side support and class separability are documented in M15; no target features/labels are used for augmentation design or selection."
    preflight["tests_planned"] = ["mask semantics", "no-augmentation identity", "channel exclusion mask/values", "labels unchanged", "no NaN/Inf", "determinism", "model input dimension"]
    write_json(out / "preflight/m17_preflight.json", preflight)
    write_json(out / "configs/m17_effective_config.json", {**config, "p_fixed": P, "preflight_at": now()})
    append_progress(progress, {"stage": "preflight", "timestamp": now(), "status": "completed", "artifact": "preflight/m17_preflight.json", "source_support": {d: {k: preflight["source_support"][d][k] for k in ("n", "support_mean", "available_channels_per_sample_mean", "available_channel_count_distribution", "fraction_with_lt2_available_channels")} for d in DIRECTIONS}})
    print(json.dumps({"preflight": {d: {k: preflight["source_support"][d][k] for k in ("n", "support_mean", "support_min", "available_channels_per_sample_mean", "available_channel_count_distribution", "fraction_with_lt2_available_channels", "R1_R2_R11_R12_availability")} for d in DIRECTIONS}}, indent=2), flush=True)
    # ---------- p=0 equivalence with M13 (one fold/seed) ----------
    fold_meta = {}
    for r in read_csv(M13 / "source_cv/m13_source_cv_metrics.csv"):
        fold_meta[r["fold_id"]] = (r["pack"], r["test_date"])
    folds = sorted(fold_meta)
    fold_ids = {fold: {r["sample_id"] for r in read_csv(M13 / "source_cv/source_cv_fold_sample_ids.csv") if r["fold_id"] == fold and r["split"] == "VALIDATION"} for fold in folds}
    eq_path = out / "tests/p0_equivalence.json"
    if not eq_path.exists():
        direction = "A_to_B"; fold = folds[0]; seed = 42; data = pooled[direction]
        val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool); train_mask = ~val_mask
        res = train_m17(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], seed=seed, p=0.0, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask]})
        preds = predict_m17(res.model, data["features"][val_mask], data["masks"][val_mask], res.normalizer)
        m13_row = next(r for r in read_csv(M13 / "source_cv/m13_source_cv_metrics.csv") if r["direction"] == direction and r["fold_id"] == fold and int(r["seed"]) == seed)
        m13_preds = {(r["sample_id"], r["true_class"]): r["predicted_class"] for r in read_csv(M13 / "source_cv/m13_source_cv_predictions.csv") if r["direction"] == direction and r["fold_id"] == fold and int(r["seed"]) == seed}
        ids = [data["sample_ids"][i] for i, flag in enumerate(val_mask.tolist()) if flag]; ys = [int(data["labels"][i].item()) for i, flag in enumerate(val_mask.tolist()) if flag]
        diffs = sum(1 for sid, y, pr in zip(ids, ys, preds) if CLASS_NAMES[pr] != m13_preds[(sid, CLASS_NAMES[y])])
        eq = {"direction": direction, "fold_id": fold, "seed": seed, "n_validation": len(ids), "differing_predictions": diffs, "m13_balanced_accuracy": float(m13_row["balanced_accuracy"]), "m17_p0_balanced_accuracy": metrics_row(torch.tensor(ys), torch.tensor(preds), {"seed": seed})["balanced_accuracy"], "m13_best_epoch": int(m13_row["best_epoch"]), "m17_best_epoch": res.best_epoch, "exact_match": diffs == 0 and abs(float(m13_row["balanced_accuracy"]) - metrics_row(torch.tensor(ys), torch.tensor(preds), {"seed": seed})["balanced_accuracy"]) < 1e-6}
        write_json(eq_path, eq); append_progress(progress, {"stage": "p0_equivalence", "timestamp": now(), "status": "completed", "exact_match": eq["exact_match"], "differing_predictions": diffs})
        print("p0 equivalence", eq, flush=True)
    # ---------- source CV (72 runs) ----------
    run_files = sorted((out / "source_cv/runs").glob("*.json")); runs = {(d["direction"], d["fold_id"], d["seed"]): d for d in (json.loads(p.read_text(encoding="utf-8")) for p in run_files)}
    total_runs = len(DIRECTIONS) * len(folds) * len(SEEDS); print(f"source CV total={total_runs} existing={len(runs)}", flush=True)
    for direction in DIRECTIONS:
        data = pooled[direction]
        for fold in folds:
            val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool); train_mask = ~val_mask
            present = sorted({int(v) for v in data["labels"][val_mask].tolist()})
            if present != list(range(CLASS_COUNT)):
                continue
            for seed in SEEDS:
                key = (direction, fold, seed)
                if key in runs:
                    continue
                t0 = time.perf_counter()
                res = train_m17(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], seed=seed, p=P, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask]})
                preds = predict_m17(res.model, data["features"][val_mask], data["masks"][val_mask], res.normalizer)
                ids = [data["sample_ids"][i] for i, flag in enumerate(val_mask.tolist()) if flag]; ys = [int(data["labels"][i].item()) for i, flag in enumerate(val_mask.tolist()) if flag]
                m = metrics_row(torch.tensor(ys), torch.tensor(preds), {"model": "M17_channel_dropout", "p": P, "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "best_epoch": res.best_epoch, "best_validation_balanced_accuracy": res.best_validation_balanced_accuracy, "epochs_run": len(res.history)})
                hist = res.history
                m["train_loss_final"] = hist[-1]["train_loss"]; m["augmented_fraction_mean"] = round(sum(h["augmented_fraction"] for h in hist) / len(hist), 6); m["augmented_fraction_last"] = hist[-1]["augmented_fraction"]
                m["original_support_mean"] = round(sum(h["original_support_mean"] for h in hist) / len(hist), 6); m["augmented_support_mean"] = round(sum(h["augmented_support_mean"] for h in hist) / len(hist), 6)
                m["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
                rec = {"direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "metrics": m, "history": hist, "predictions": [{"sample_id": sid, "true_class": CLASS_NAMES[y], "predicted_class": CLASS_NAMES[p]} for sid, y, p in zip(ids, ys, preds)]}
                p = out / f"source_cv/runs/{direction}_{fold}_seed{seed}.json"; p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"); runs[key] = rec
                print(f"CV {direction} {fold} seed{seed} BACC={m['balanced_accuracy']:.4f} epochs={len(hist)} aug={m['augmented_fraction_mean']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if len(runs) % 6 == 0:
                    append_progress(progress, {"stage": "source_cv", "timestamp": now(), "completed_runs": len(runs), "total_runs": total_runs, "direction": direction, "fold_id": fold, "seed": seed, "artifact": str(p.relative_to(out))})
    # Aggregate.
    recs = list(runs.values()); mrows = [r["metrics"] for r in recs]; prows = [{"direction": r["direction"], "fold_id": r["fold_id"], "seed": r["seed"], **p} for r in recs for p in r["predictions"]]
    mrows.sort(key=lambda r: (r["direction"], r["fold_id"], int(r["seed"]))); prows.sort(key=lambda r: (r["direction"], r["fold_id"], int(r["seed"]), r["sample_id"]))
    write_csv(out / "source_cv/m17_source_cv_metrics.csv", mrows); write_csv(out / "source_cv/m17_source_cv_predictions.csv", prows)
    # Augmentation diagnostics aggregate.
    diag_rows = []; channel_totals = Counter(); total_aug = 0; total_skipped = 0; total_batches = 0
    for h in [h for r in recs for h in r["history"]]:
        # history entries do not store n_batches; use augmented_fraction weighted by no. not available; aggregate counts where present
        for c, n in h.get("channel_drop_counts", {}).items(): channel_totals[c] += n
    # derive per-run epoch stats for channel drop frequency
    for r in recs:
        hist = r["history"]
        drops = Counter()
        for h in hist:
            for c, n in h.get("channel_drop_counts", {}).items(): drops[c] += n
        diag_rows.append({"direction": r["direction"], "fold_id": r["fold_id"], "seed": r["seed"], "mean_augmented_fraction": round(sum(h["augmented_fraction"] for h in hist) / len(hist), 6), "original_support_mean": round(sum(h["original_support_mean"] for h in hist) / len(hist), 6), "augmented_support_mean": round(sum(h["augmented_support_mean"] for h in hist) / len(hist), 6), "channel_drop_counts": json.dumps(dict(drops)), "R1_drops": drops.get("R1", 0), "R2_drops": drops.get("R2", 0), "R11_drops": drops.get("R11", 0), "R12_drops": drops.get("R12", 0), "epochs": len(hist)})
    write_csv(out / "source_cv/m17_augmentation_diagnostics.csv", diag_rows)
    # Baseline and gate.
    m13_cv = read_csv(M13 / "source_cv/m13_source_cv_metrics.csv")
    def summarize(rows):
        per = [sum(float(json.loads(r["per_class_recall"])[i]) for r in rows) / len(rows) for i in range(7)]
        cm = [[0] * 7 for _ in range(7)]
        for r in rows:
            c = json.loads(r["confusion_matrix"])
            for i in range(7):
                for j in range(7): cm[i][j] += c[i][j]
        return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "per_class_recall_mean": [round(v, 6) for v in per], "by_pack": {pk: round(sum(float(r["balanced_accuracy"]) for r in rows if r["pack"] == pk) / len([r for r in rows if r["pack"] == pk]), 6) for pk in PACKS if any(r["pack"] == pk for r in rows)}, "by_direction": {d: round(sum(float(r["balanced_accuracy"]) for r in rows if r["direction"] == d) / len([r for r in rows if r["direction"] == d]), 6) for d in DIRECTIONS}, "by_seed": {str(s): round(sum(float(r["balanced_accuracy"]) for r in rows if int(r["seed"]) == s) / len([r for r in rows if int(r["seed"]) == s]), 6) for s in SEEDS}}
    b = summarize(m13_cv); m = summarize(mrows)
    drops = [b["per_class_recall_mean"][i] - m["per_class_recall_mean"][i] for i in range(7)]
    gate = {"baseline_m13_source_cv": b, "m17_source_cv": m, "delta_bacc": round(m["mean_bacc"] - b["mean_bacc"], 6), "delta_macro_f1": round(m["mean_macro_f1"] - b["mean_macro_f1"], 6), "max_class_recall_drop": round(max(drops), 6), "largest_drop_class": CLASS_NAMES[drops.index(max(drops))], "thresholds": {"mean_bacc_min": round(b["mean_bacc"] - 0.005, 6), "class_drop_max": 0.05, "macro_f1_min": round(b["mean_macro_f1"] - 0.01, 6)}, "pass": bool(m["mean_bacc"] >= b["mean_bacc"] - 0.005 and max(drops) <= 0.05 and m["mean_macro_f1"] >= b["mean_macro_f1"] - 0.01), "target_used": False}
    write_json(out / "source_cv/source_gate.json", gate)
    # channel drop totals & augmentation summary.
    write_json(out / "source_cv/m17_augmentation_summary.json", {"p": P, "runs": len(recs), "mean_augmented_fraction": round(sum(r["mean_augmented_fraction"] for r in diag_rows) / len(diag_rows), 6), "channel_drop_counts_all_runs": dict(channel_totals), "per_run_range_augmented_fraction": [min(r["mean_augmented_fraction"] for r in diag_rows), max(r["mean_augmented_fraction"] for r in diag_rows)], "source_support_before_after": [round(sum(r["original_support_mean"] for r in diag_rows) / len(diag_rows), 6), round(sum(r["augmented_support_mean"] for r in diag_rows) / len(diag_rows), 6)], "note": "training-only; validation never augmented"})
    append_progress(progress, {"stage": "source_cv_and_gate", "timestamp": now(), "completed_runs": len(mrows), "total_runs": total_runs, "mean_source_bacc": m["mean_bacc"], "baseline_source_bacc": b["mean_bacc"], "delta_bacc": gate["delta_bacc"], "gate_pass": gate["pass"], "artifact": "source_cv/source_gate.json"})
    write_json(out / "source_gate/source_gate.json", gate)
    print(json.dumps({"gate": gate, "augmentation": {"mean_augmented_fraction": round(sum(r["mean_augmented_fraction"] for r in diag_rows) / len(diag_rows), 6), "channel_drop_counts": dict(channel_totals)}}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
