#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M19 attribution source CV: fixed M13 folds + date-grouped heldout folds + candidate selection."""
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
from src.torch_native.m19_attribution import CANDIDATE_FEATURES, train_m19, predict_m19  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402

OUT = ROOT / "artifacts/m19_humidity_attribution_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261223"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
CONFIG = ROOT / "configs/m19_humidity_attribution.json"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
DATES = {"G1": ["2026-10-06", "2026-10-07", "2026-10-08"], "G2": ["2026-10-12", "2026-10-13"], "G3": ["2026-10-16", "2026-10-17", "2026-10-18", "2026-10-19", "2026-10-20", "2026-10-21"]}


def now(): return datetime.now(timezone.utc).isoformat()


def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))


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
    spec = importlib.util.spec_from_file_location("m13_m19", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def hrows_for(candidate, sid, sensor, hf):
    hr = hf[(sid, sensor)]; out = []
    for f in CANDIDATE_FEATURES[candidate]:
        v = hr.get(f, "")
        if v in ("", None): out.append(None)
        else:
            try: out.append(float(v))
            except ValueError: out.append(None)
    return out


def metrics_row(y, pred, extra):
    m = compute_classification_metrics(y, pred, require_all_true_classes=True)
    p = m.per_class_precision.double(); r = m.per_class_recall.double(); f1 = 2 * p * r / torch.clamp(p + r, min=1e-12); sup = m.confusion_matrix.sum(dim=1).double(); w = sup / sup.sum(); cm = m.confusion_matrix.tolist(); tot = sum(sum(x) for x in cm)
    return {**extra, "n": len(y), "balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / tot, 6), "macro_f1": round(float(f1.mean().item()), 6), "per_class_recall": json.dumps([round(float(v), 6) for v in r.tolist()]), "per_class_f1": json.dumps([round(float(v), 6) for v in f1.tolist()]), "per_class_support": json.dumps([int(v) for v in sup.tolist()]), "confusion_matrix": json.dumps(cm)}


def summarize(rows):
    per = [sum(float(json.loads(r["per_class_recall"])[i]) for r in rows) / len(rows) for i in range(7)]
    return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "per_class_recall_mean": [round(v, 6) for v in per], "by_pack": {pk: round(sum(float(r["balanced_accuracy"]) for r in rows if r.get("pack") == pk) / len([r for r in rows if r.get("pack") == pk]), 6) for pk in PACKS if any(r.get("pack") == pk for r in rows)}, "by_direction": {d: round(sum(float(r["balanced_accuracy"]) for r in rows if r["direction"] == d) / len([r for r in rows if r["direction"] == d]), 6) for d in DIRECTIONS}, "by_seed": {str(s): round(sum(float(r["balanced_accuracy"]) for r in rows if int(r["seed"]) == s) / len([r for r in rows if int(r["seed"]) == s]), 6) for s in SEEDS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(); started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve(); progress = out / "m19_progress.jsonl"
    for d in ("source_cv/fixed_folds/runs", "source_cv/date_heldout/runs", "selection", "features", "configs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    hf = {(r["sample_id"], r["sensor"]): r for r in read_csv(M18 / "humidity/humidity_features.csv")}
    manifest = {r["sample_id"]: r for r in read_csv(MANIFEST)}
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]; pooled[direction] = m13.stack_batches([batches[(pk, sensor)] for pk in PACKS if (pk, sensor) in batches])
    # feature manifests
    for cand in ("M13", "M18", "Delta-only", "Absolute-H-control"):
        write_json(out / f"features/m19_features_{cand}.json", {"candidate": cand, "features": CANDIDATE_FEATURES[cand], "n_features": len(CANDIDATE_FEATURES[cand]), "definition_source": "M18 builder; no changes to raw H; feature list predeclared in config", "all_zero_policy": "availability=0; not official sentinel; fallback M13", "temperature_segmentation": "not established; no deterministic production temperature phase-boundary segmentation; UserLabel phases used"})
    # ---------- fixed M13 folds: existing M13/M18 + fresh Delta/Absolute ----------
    fold_meta = {r["fold_id"]: (r["pack"], r["test_date"]) for r in read_csv(M13 / "source_cv/m13_source_cv_metrics.csv")}
    folds = sorted(fold_meta)
    fold_ids = {fold: {r["sample_id"] for r in read_csv(M13 / "source_cv/source_cv_fold_sample_ids.csv") if r["fold_id"] == fold and r["split"] == "VALIDATION"} for fold in folds}
    m13_base = read_csv(M13 / "source_cv/m13_source_cv_metrics.csv"); m18_base = read_csv(M18 / "source_cv/m18_source_cv_metrics.csv")
    for cand in ("Delta-only", "Absolute-H-control"):
        for direction in DIRECTIONS:
            data = pooled[direction]; sensor = direction.split("_")[0]
            for fold in folds:
                val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool); train_mask = ~val_mask
                if sorted({int(v) for v in data["labels"][val_mask].tolist()}) != list(range(CLASS_COUNT)): continue
                for seed in SEEDS:
                    p = out / f"source_cv/fixed_folds/runs/{cand}_{direction}_{fold}_seed{seed}.json"
                    if p.exists(): continue
                    t0 = time.perf_counter(); tr_ids = [data["sample_ids"][i] for i, f in enumerate(train_mask.tolist()) if f]; va_ids = [data["sample_ids"][i] for i, f in enumerate(val_mask.tolist()) if f]
                    tr_h = [hrows_for(cand, sid, sensor, hf) for sid in tr_ids]; va_h = [hrows_for(cand, sid, sensor, hf) for sid in va_ids]
                    res = train_m19(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], tr_h, len(CANDIDATE_FEATURES[cand]), candidate=cand, seed=seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask], "humidity": va_h})
                    preds = predict_m19(res, data["features"][val_mask], data["masks"][val_mask], va_h); ys = [int(data["labels"][i].item()) for i, f in enumerate(val_mask.tolist()) if f]
                    m = metrics_row(torch.tensor(ys), torch.tensor(preds), {"candidate": cand, "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "best_epoch": res.best_epoch, "epochs_run": len(res.history), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
                    rec = {"candidate": cand, "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "metrics": m, "history": res.history, "predictions": [{"sample_id": sid, "true_class": CLASS_NAMES[y], "predicted_class": CLASS_NAMES[pr]} for sid, y, pr in zip(va_ids, ys, preds)]}
                    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                    print(f"fixed {cand} {direction} {fold} seed{seed} BACC={m['balanced_accuracy']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    append_progress(progress, {"stage": "fixed_folds", "timestamp": now(), "candidate": cand, "direction": direction, "fold_id": fold, "seed": seed, "bacc": m["balanced_accuracy"], "artifact": str(p.relative_to(out))})
    # date-heldout folds: M13, M18, Delta, Absolute
    for cand in ("M13", "M18", "Delta-only", "Absolute-H-control"):
        for gname, gdates in DATES.items():
            for direction in DIRECTIONS:
                data = pooled[direction]; sensor = direction.split("_")[0]
                dates = [manifest[sid]["measurement_date"] for sid in data["sample_ids"]]
                val_mask = torch.tensor([d in gdates for d in dates], dtype=torch.bool); train_mask = ~val_mask
                if sorted({int(v) for v in data["labels"][val_mask].tolist()}) != list(range(CLASS_COUNT)):
                    continue
                for seed in SEEDS:
                    p = out / f"source_cv/date_heldout/runs/{cand}_{gname}_{direction}_seed{seed}.json"
                    if p.exists(): continue
                    t0 = time.perf_counter(); tr_ids = [data["sample_ids"][i] for i, f in enumerate(train_mask.tolist()) if f]; va_ids = [data["sample_ids"][i] for i, f in enumerate(val_mask.tolist()) if f]
                    tr_h = [hrows_for(cand, sid, sensor, hf) for sid in tr_ids]; va_h = [hrows_for(cand, sid, sensor, hf) for sid in va_ids]
                    res = train_m19(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], tr_h, len(CANDIDATE_FEATURES[cand]), candidate=cand, seed=seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask], "humidity": va_h})
                    preds = predict_m19(res, data["features"][val_mask], data["masks"][val_mask], va_h); ys = [int(data["labels"][i].item()) for i, f in enumerate(val_mask.tolist()) if f]
                    m = metrics_row(torch.tensor(ys), torch.tensor(preds), {"candidate": cand, "group": gname, "dates": "|".join(gdates), "direction": direction, "seed": seed, "best_epoch": res.best_epoch, "epochs_run": len(res.history), "n_val": len(va_ids), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
                    rec = {"candidate": cand, "group": gname, "dates": gdates, "direction": direction, "seed": seed, "metrics": m, "history": res.history, "predictions": [{"sample_id": sid, "true_class": CLASS_NAMES[y], "predicted_class": CLASS_NAMES[pr]} for sid, y, pr in zip(va_ids, ys, preds)]}
                    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                    print(f"date {cand} {gname} {direction} seed{seed} BACC={m['balanced_accuracy']:.4f} n={len(va_ids)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    append_progress(progress, {"stage": "date_heldout", "timestamp": now(), "candidate": cand, "group": gname, "direction": direction, "seed": seed, "bacc": m["balanced_accuracy"], "artifact": str(p.relative_to(out))})
    # ---------- aggregate fixed folds ----------
    def load_runs(sub, pattern):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / sub / "runs").glob(pattern))]
    fixed = {"M13": m13_base, "M18": m18_base}
    for cand in ("Delta-only", "Absolute-H-control"):
        recs = load_runs("source_cv/fixed_folds", f"{cand}_*.json"); fixed[cand] = [r["metrics"] for r in recs]
        write_csv(out / f"source_cv/fixed_folds/{cand}_metrics.csv", [r["metrics"] for r in recs])
        write_csv(out / f"source_cv/fixed_folds/{cand}_predictions.csv", [{"candidate": cand, **p} for r in recs for p in r["predictions"]])
    fixed_summary = {c: summarize(rows) for c, rows in fixed.items()}
    write_json(out / "source_cv/fixed_folds_summary.json", {"metrics": fixed_summary, "note": "M13/M18 reused from their artifacts; Delta-only/Absolute-H-control fresh on identical folds/seeds"})
    # ---------- date-heldout aggregate ----------
    date_summary = {}; date_rows = []
    for cand in ("M13", "M18", "Delta-only", "Absolute-H-control"):
        recs = load_runs("source_cv/date_heldout", f"{cand}_*.json"); date_summary[cand] = summarize([r["metrics"] for r in recs]); date_rows.extend([r["metrics"] for r in recs])
        write_csv(out / f"source_cv/date_heldout/{cand}_metrics.csv", [r["metrics"] for r in recs])
        write_csv(out / f"source_cv/date_heldout/{cand}_predictions.csv", [{"candidate": cand, **p} for r in recs for p in r["predictions"]])
    write_csv(out / "source_cv/date_heldout_all_metrics.csv", date_rows)
    write_json(out / "source_cv/date_heldout_summary.json", {"metrics": date_summary, "groups": DATES, "group_overlap": 0, "note": "leave-one-date-group-out; all Packs; source-only; group=measurement_date; groups G1/G2/G3; no target"})
    # ---------- selection ----------
    m18s = fixed_summary["M18"]; m13s = fixed_summary["M13"]; a2 = CLASS_NAMES.index("Analyte_2"); a4 = CLASS_NAMES.index("Analyte_4"); a5 = CLASS_NAMES.index("Analyte_5")
    eligibility = {}
    for cand in ("Delta-only", "Absolute-H-control"):
        s = fixed_summary[cand]
        drops = {CLASS_NAMES[i]: round(s["per_class_recall_mean"][i] - m18s["per_class_recall_mean"][i], 6) for i in (a2, a4, a5)}
        eligibility[cand] = {"source_bacc": s["mean_bacc"], "delta_vs_m18": round(s["mean_bacc"] - m18s["mean_bacc"], 6), "delta_vs_m13": round(s["mean_bacc"] - m13s["mean_bacc"], 6), "A2_A4_A5_recall_delta_vs_m18": drops, "eligible": bool(s["mean_bacc"] >= m18s["mean_bacc"] - 0.01 and s["mean_bacc"] > m13s["mean_bacc"] and drops["Analyte_2"] >= -0.05 and drops["Analyte_4"] >= -0.05 and drops["Analyte_5"] >= -0.05)}
    elig = {c: v for c, v in eligibility.items() if v["eligible"]}
    selected = None
    if elig:
        ranked = sorted(elig.items(), key=lambda kv: -kv[1]["source_bacc"])
        if len(ranked) > 1 and abs(ranked[0][1]["source_bacc"] - ranked[1][1]["source_bacc"]) <= 0.005 and ranked[0][0] == "Absolute-H-control" and ranked[1][0] == "Delta-only":
            selected = "Delta-only"
        else:
            selected = ranked[0][0]
    selection = {"created_at_utc": now(), "predeclared_rule": config["source_gate_and_selection"], "eligibility": eligibility, "eligible": list(elig), "selected_candidate": selected, "m18_source_bacc": m18s["mean_bacc"], "m13_source_bacc": m13s["mean_bacc"], "fixed_folds": fixed_summary, "date_heldout": date_summary, "target_used": False, "fallback": "M13 fallback; all H available in source; structural fallback checks in final"}
    write_json(out / "selection/m19_candidate_selection.json", selection)
    append_progress(progress, {"stage": "selection", "timestamp": now(), "status": "completed", "selected": selected, "fixed_folds": {c: fixed_summary[c]["mean_bacc"] for c in fixed_summary}, "date_heldout": {c: date_summary[c]["mean_bacc"] for c in date_summary}, "target_used": False})
    print(json.dumps({"fixed_folds": {c: {"bacc": fixed_summary[c]["mean_bacc"], "macro_f1": fixed_summary[c]["mean_macro_f1"]} for c in fixed_summary}, "date_heldout": {c: {"bacc": date_summary[c]["mean_bacc"], "macro_f1": date_summary[c]["mean_macro_f1"]} for c in date_summary}, "eligibility": eligibility, "selected": selected}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
