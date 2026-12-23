#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M18 H_delta source diagnostics, source-only CV and source gate."""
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
from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_usable, predict_m18, train_m18  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402

OUT = ROOT / "artifacts/m18_optional_humidity_transfer_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)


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
    with p.open("a", encoding="utf-8") as f: f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_m18", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def humv(row):
    vals = []
    for f in HUMIDITY_FEATURES:
        v = row.get(f, "")
        if v in ("", None): vals.append(None)
        else:
            try: vals.append(float(v))
            except ValueError: vals.append(None)
    return vals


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


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(); started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    for d in ("humidity", "source_cv/runs", "tests", "source_gate", "configs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    progress = out / "m18_progress.jsonl"
    config = json.loads((ROOT / "configs/m18_optional_humidity_transfer.json").read_text(encoding="utf-8"))
    hf = {(r["sample_id"], r["sensor"]): r for r in read_csv(out / "humidity/humidity_features.csv")}
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([batches[(pk, sensor)] for pk in PACKS if (pk, sensor) in batches])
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
    signal_gate = {"created_at_utc": now(), "source_only": True, "criterion": "eta2(H_delta across 7 classes) >= 0.01", "eta2_overall": eta_overall, "eta2_by_pack_sensor": eta_pack, "pass": bool(eta_overall is not None and eta_overall >= 0.01), "target_used": False}
    write_json(out / "source_gate/h_signal_gate.json", signal_gate)
    append_progress(progress, {"stage": "h_delta_diagnostics", "timestamp": now(), "status": "completed", "eta2_overall": eta_overall, "signal_gate_pass": signal_gate["pass"], "source_humidity_available_fraction": hdiag["source_humidity_available_fraction"], "artifact": "humidity/h_delta_source_summary.json"})
    print("H signal", json.dumps({"eta2": eta_overall, "gate": signal_gate["pass"], "avail": hdiag["source_humidity_available_fraction"], "corr": corr}, ensure_ascii=False), flush=True)
    if not signal_gate["pass"]:
        write_json(out / "source_cv/source_gate.json", {"stage": "H_SIGNAL_NO_GO", "h_signal_gate": signal_gate, "pass": False, "target_used": False, "note": "H_delta source eta2 below 0.01; full training not run per predeclared signal gate"})
        write_json(out / "go_no_go_decision.json", {"stage": "M18", "status": "NO_GO_H_SIGNAL", "timestamp": now(), "reason": "source-only H_delta eta2 below 0.01", "h_signal_gate": signal_gate, "pass": False})
        return 0
    # ---------- source CV ----------
    fold_meta = {}
    for r in read_csv(M13 / "source_cv/m13_source_cv_metrics.csv"):
        fold_meta[r["fold_id"]] = (r["pack"], r["test_date"])
    folds = sorted(fold_meta)
    fold_ids = {fold: {r["sample_id"] for r in read_csv(M13 / "source_cv/source_cv_fold_sample_ids.csv") if r["fold_id"] == fold and r["split"] == "VALIDATION"} for fold in folds}
    m13_cv_pred = read_csv(M13 / "source_cv/m13_source_cv_predictions.csv")
    m13_cv_map = {(r["direction"], r["fold_id"], int(r["seed"]), r["sample_id"]): r["predicted_class"] for r in m13_cv_pred}
    run_files = sorted((out / "source_cv/runs").glob("*.json")); runs = {(d["direction"], d["fold_id"], d["seed"]): d for d in (json.loads(p.read_text(encoding="utf-8")) for p in run_files)}
    total_runs = 72
    print(f"source CV total={total_runs} existing={len(runs)}", flush=True)
    for direction in DIRECTIONS:
        data = pooled[direction]; sensor = direction.split("_")[0]
        for fold in folds:
            val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool); train_mask = ~val_mask
            present = sorted({int(v) for v in data["labels"][val_mask].tolist()})
            if present != list(range(CLASS_COUNT)): continue
            for seed in SEEDS:
                key = (direction, fold, seed)
                if key in runs: continue
                t0 = time.perf_counter()
                tr_ids = [data["sample_ids"][i] for i, f in enumerate(train_mask.tolist()) if f]; va_ids = [data["sample_ids"][i] for i, f in enumerate(val_mask.tolist()) if f]
                tr_h = [humv(hf[(sid, sensor)]) for sid in tr_ids]; va_h = [humv(hf[(sid, sensor)]) for sid in va_ids]
                res = train_m18(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], tr_h, seed=seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask], "humidity": va_h})
                preds = predict_m18(res.model, data["features"][val_mask], data["masks"][val_mask], va_h, res.normalizer, res.hum_means, res.hum_scales)
                ys = [int(data["labels"][i].item()) for i, f in enumerate(val_mask.tolist()) if f]
                usable = [h_available(hf[(sid, sensor)]) for sid in va_ids]
                fallback_preds = [preds[i] if usable[i] else CLASS_NAMES.index(m13_cv_map[(direction, fold, seed, va_ids[i])]) for i in range(len(va_ids))]
                m = metrics_row(torch.tensor(ys), torch.tensor(preds), {"model": "M18_humidity_mlp", "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "best_epoch": res.best_epoch, "best_validation_balanced_accuracy": res.best_validation_balanced_accuracy, "epochs_run": len(res.history), "humidity_available_fraction": round(sum(1 for u in usable if u) / max(1, len(usable)), 6), "fallback_frequency": round(sum(1 for u in usable if not u) / max(1, len(usable)), 6), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
                mf = metrics_row(torch.tensor(ys), torch.tensor(fallback_preds), {"model": "M18_fallback", "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed})
                m["fallback_balanced_accuracy"] = mf["balanced_accuracy"]
                rec = {"direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "metrics": m, "history": res.history, "predictions": [{"sample_id": sid, "true_class": CLASS_NAMES[y], "predicted_class": CLASS_NAMES[p], "humidity_available": int(u), "fallback_predicted_class": CLASS_NAMES[fp]} for sid, y, p, u, fp in zip(va_ids, ys, preds, usable, fallback_preds)]}
                p = out / f"source_cv/runs/{direction}_{fold}_seed{seed}.json"; p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"); runs[key] = rec
                print(f"CV {direction} {fold} seed{seed} BACC={m['balanced_accuracy']:.4f} fallback={mf['balanced_accuracy']:.4f} epochs={len(res.history)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if len(runs) % 6 == 0:
                    append_progress(progress, {"stage": "source_cv", "timestamp": now(), "completed_runs": len(runs), "total_runs": total_runs, "artifact": str(p.relative_to(out))})
    recs = list(runs.values()); mrows = [r["metrics"] for r in recs]; prows = [{"direction": r["direction"], "fold_id": r["fold_id"], "seed": r["seed"], **p} for r in recs for p in r["predictions"]]
    mrows.sort(key=lambda r: (r["direction"], r["fold_id"], int(r["seed"]))); prows.sort(key=lambda r: (r["direction"], r["fold_id"], int(r["seed"]), r["sample_id"]))
    write_csv(out / "source_cv/m18_source_cv_metrics.csv", mrows); write_csv(out / "source_cv/m18_source_cv_predictions.csv", prows)
    m13_cv = read_csv(M13 / "source_cv/m13_source_cv_metrics.csv")
    def summarize(rows):
        per = [sum(float(json.loads(r["per_class_recall"])[i]) for r in rows) / len(rows) for i in range(7)]
        return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "per_class_recall_mean": [round(v, 6) for v in per], "by_pack": {pk: round(sum(float(r["balanced_accuracy"]) for r in rows if r["pack"] == pk) / len([r for r in rows if r["pack"] == pk]), 6) for pk in PACKS if any(r["pack"] == pk for r in rows)}, "by_direction": {d: round(sum(float(r["balanced_accuracy"]) for r in rows if r["direction"] == d) / len([r for r in rows if r["direction"] == d]), 6) for d in DIRECTIONS}, "by_seed": {str(s): round(sum(float(r["balanced_accuracy"]) for r in rows if int(r["seed"]) == s) / len([r for r in rows if int(r["seed"]) == s]), 6) for s in SEEDS}}
    b = summarize(m13_cv); m = summarize(mrows)
    fb = [r["fallback_balanced_accuracy"] for r in mrows]
    drops = [b["per_class_recall_mean"][i] - m["per_class_recall_mean"][i] for i in range(7)]
    gate = {"baseline_m13_source_cv": b, "m18_source_cv": m, "fallback_mean_bacc": round(sum(fb) / len(fb), 6), "delta_bacc": round(m["mean_bacc"] - b["mean_bacc"], 6), "delta_macro_f1": round(m["mean_macro_f1"] - b["mean_macro_f1"], 6), "max_class_recall_drop": round(max(drops), 6), "largest_drop_class": CLASS_NAMES[drops.index(max(drops))], "humidity_available_fraction_mean": round(sum(float(r["humidity_available_fraction"]) for r in mrows) / len(mrows), 6), "fallback_frequency_mean": round(sum(float(r["fallback_frequency"]) for r in mrows) / len(mrows), 6), "thresholds": {"mean_bacc_min": round(b["mean_bacc"] - 0.005, 6), "class_drop_max": 0.05, "macro_f1_min": round(b["mean_macro_f1"] - 0.01, 6)}, "pass": bool(m["mean_bacc"] >= b["mean_bacc"] - 0.005 and max(drops) <= 0.05 and m["mean_macro_f1"] >= b["mean_macro_f1"] - 0.01), "target_used": False, "h_signal_gate": signal_gate}
    write_json(out / "source_cv/source_gate.json", gate); write_json(out / "source_gate/source_gate.json", gate)
    append_progress(progress, {"stage": "source_cv_and_gate", "timestamp": now(), "completed_runs": len(mrows), "mean_source_bacc": m["mean_bacc"], "baseline": b["mean_bacc"], "delta": gate["delta_bacc"], "fallback_mean_bacc": gate["fallback_mean_bacc"], "pass": gate["pass"]})
    print(json.dumps(gate, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
