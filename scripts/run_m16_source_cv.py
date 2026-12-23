#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M16 source-only CV for lambda selection + M13 lambda=0 equivalence check + source validation geometry."""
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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.torch_native.contracts import CLASS_NAMES, CLASS_COUNT, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS  # noqa: E402
from src.torch_native.m16_hard_pair import HardPairMLP, hard_pair_loss, predict_m16, train_m16  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import MLPClassifier  # noqa: E402
from src.torch_native.normalization import NormalizerState, apply_normalizer  # noqa: E402

OUT = ROOT / "artifacts/m16_hard_pair_margin_transfer_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
LAMBDAS = (0.05, 0.10, 0.20)
SEEDS = (42, 43, 44)
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
PAIRS = [("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_5"), ("Analyte_4", "Analyte_5"), ("Analyte_5", "Analyte_6"), ("Analyte_4", "Analyte_6")]
PAIR_IDX = [(CLASS_NAMES.index(a), CLASS_NAMES.index(b)) for a, b in PAIRS]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_progress(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_cv", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def m13_embedding(ckpt_path, x, mask):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = MLPClassifier(dropout=0.2, use_feature_mask=True); model.load_state_dict(ckpt["model_state"]); model.eval()
    ns = ckpt["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])
    with torch.inference_mode():
        xn = apply_normalizer(x, norm, feature_mask=mask)
        mf = mask.to(dtype=x.dtype); masked = xn.clone()
        for d, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
            rr = list(rows); masked[:, rr, :] = xn[:, rr, :] * mf[:, d]
        inp = torch.cat((masked.flatten(start_dim=1), mf.flatten(start_dim=1)), dim=1)
        h = model.network[0](inp)
        for layer in model.network[1:7]:
            h = layer(h)
    return h


def pair_geometry(norm_emb, labels):
    """norm_emb already L2-normalized [N,64]; labels list[str]."""
    z = norm_emb
    labels = list(labels)
    cent = {}
    for c in CLASS_NAMES:
        idx = [i for i, l in enumerate(labels) if l == c]
        if idx:
            cent[c] = torch.nn.functional.normalize(z[idx].mean(dim=0), p=2, dim=0, eps=1e-8)
    rows = {}
    for a, b in PAIRS:
        rows[f"{a}-{b}"] = round(float((cent[a] - cent[b]).norm().item()), 6) if a in cent and b in cent else None
    within = {}
    for c in CLASS_NAMES:
        idx = [i for i, l in enumerate(labels) if l == c]
        if idx and c in cent:
            within[c] = round(float((z[idx] - cent[c].unsqueeze(0)).norm(dim=1).mean().item()), 6)
    return rows, within


def metrics_row(y, pred, labels, extra):
    m = compute_classification_metrics(y, pred, require_all_true_classes=True)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    cm = m.confusion_matrix.tolist(); total = sum(sum(r) for r in cm)
    return {**extra, "n": len(y), "balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / total, 6), "macro_f1": round(float(f1.mean().item()), 6), "per_class_recall": json.dumps([round(float(v), 6) for v in recall.tolist()]), "per_class_f1": json.dumps([round(float(v), 6) for v in f1.tolist()]), "per_class_support": json.dumps([int(v) for v in support.tolist()]), "confusion_matrix": json.dumps(cm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--lambdas", default="0.05,0.10,0.20"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--selection-only", action="store_true")
    args = ap.parse_args()
    started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve(); (out / "source_cv/runs").mkdir(parents=True, exist_ok=True); (out / "selection").mkdir(parents=True, exist_ok=True)
    progress = out / "m16_progress.jsonl"
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        pooled[direction] = m13.stack_batches([batches[(p, sensor)] for p in PACKS if (p, sensor) in batches])
    fold_meta = {}
    for r in read_csv(M13 / "source_cv/m13_source_cv_metrics.csv"):
        fold_meta[r["fold_id"]] = (r["pack"], r["test_date"])
    folds = sorted(fold_meta)
    fold_ids = {fold: {r["sample_id"] for r in read_csv(M13 / "source_cv/source_cv_fold_sample_ids.csv") if r["fold_id"] == fold and r["split"] == "VALIDATION"} for fold in folds}
    # ---------- lambda=0 equivalence test on one fold/seed ----------
    eq_path = out / "tests/lambda0_equivalence.json"
    if not eq_path.exists():
        (out / "tests").mkdir(exist_ok=True)
        direction = "A_to_B"; fold = folds[0]; seed = 42
        data = pooled[direction]; val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool); train_mask = ~val_mask
        t0 = time.perf_counter()
        res = train_m16(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], seed=seed, lam=0.0, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask]})
        preds, _ = predict_m16(res.model, data["features"][val_mask], data["masks"][val_mask], res.normalizer)
        m13_cv = read_csv(M13 / "source_cv/m13_source_cv_metrics.csv")
        m13_row = next(r for r in m13_cv if r["direction"] == direction and r["fold_id"] == fold and int(r["seed"]) == seed)
        m13_preds = {(r["sample_id"], r["true_class"]): r["predicted_class"] for r in read_csv(M13 / "source_cv/m13_source_cv_predictions.csv") if r["direction"] == direction and r["fold_id"] == fold and int(r["seed"]) == seed}
        ids = [data["sample_ids"][i] for i, flag in enumerate(val_mask.tolist()) if flag]
        ys = [int(data["labels"][i].item()) for i, flag in enumerate(val_mask.tolist()) if flag]
        pred_map = {sid: CLASS_NAMES[p] for sid, p in zip(ids, preds)}
        diffs = sum(1 for sid, y in zip(ids, ys) if pred_map[sid] != m13_preds[(sid, CLASS_NAMES[y])])
        m16_metrics = metrics_row(torch.tensor(ys), torch.tensor(preds), ids, {"model": "M16_lambda0", "direction": direction, "fold_id": fold, "seed": seed})
        eq = {"direction": direction, "fold_id": fold, "seed": seed, "n_validation": len(ids), "differing_predictions": diffs, "m13_balanced_accuracy": float(m13_row["balanced_accuracy"]), "m16_lambda0_balanced_accuracy": m16_metrics["balanced_accuracy"], "m13_best_epoch": int(m13_row["best_epoch"]), "m16_best_epoch": res.best_epoch, "exact_match": diffs == 0 and abs(float(m13_row["balanced_accuracy"]) - m16_metrics["balanced_accuracy"]) < 1e-6, "elapsed_seconds": round(time.perf_counter() - t0, 3), "note": "lambda=0 must reproduce M13 source CV training/evaluation under identical seed, fold, data and recipe."}
        write_json(eq_path, eq); append_progress(progress, {"stage": "lambda0_equivalence", "timestamp": now(), "status": "completed", "exact_match": eq["exact_match"], "differing_predictions": diffs, "artifact": "tests/lambda0_equivalence.json"})
        print("lambda0 equivalence", eq, flush=True)
    # ---------- source CV runs ----------
    completed = {}
    metrics_path = out / "source_cv/m16_source_cv_metrics.csv"
    if metrics_path.exists():
        for r in read_csv(metrics_path):
            completed[(float(r["lambda"]), r["direction"], r["fold_id"], int(r["seed"]))] = r
    run_files = sorted((out / "source_cv/runs").glob("*.json"))
    runs = {}
    for p in run_files:
        d = json.loads(p.read_text(encoding="utf-8")); runs[(d["lambda"], d["direction"], d["fold_id"], d["seed"])] = d
    total_runs = len(lambdas) * len(DIRECTIONS) * len(folds) * len(SEEDS); done = len(runs)
    print(f"source CV: total={total_runs} existing={done}", flush=True)
    for lam in lambdas:
        for direction in DIRECTIONS:
            data = pooled[direction]
            for fold in folds:
                val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool); train_mask = ~val_mask
                present = sorted({int(v) for v in data["labels"][val_mask].tolist()})
                if present != list(range(CLASS_COUNT)):
                    continue
                for seed in SEEDS:
                    key = (lam, direction, fold, seed)
                    if key in runs:
                        continue
                    t0 = time.perf_counter()
                    res = train_m16(data["features"][train_mask], data["labels"][train_mask], data["masks"][train_mask], seed=seed, lam=lam, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "mask": data["masks"][val_mask]})
                    preds, norm_emb = predict_m16(res.model, data["features"][val_mask], data["masks"][val_mask], res.normalizer)
                    ids = [data["sample_ids"][i] for i, flag in enumerate(val_mask.tolist()) if flag]
                    ys = [int(data["labels"][i].item()) for i, flag in enumerate(val_mask.tolist()) if flag]
                    labels = [CLASS_NAMES[y] for y in ys]
                    m = metrics_row(torch.tensor(ys), torch.tensor(preds), ids, {"model": "M16_hard_pair", "lambda": lam, "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "best_epoch": res.best_epoch, "best_validation_balanced_accuracy": res.best_validation_balanced_accuracy, "epochs_run": len(res.history)})
                    geo, within = pair_geometry(norm_emb, labels)
                    # training diagnostics summary
                    hist = res.history
                    m["ce_loss_final"] = hist[-1]["ce_loss"]; m["hard_pair_loss_final"] = hist[-1]["hard_pair_loss"]; m["total_loss_final"] = hist[-1]["total_loss"]
                    m["active_batch_fraction_mean"] = round(sum(h["active_batch_fraction"] for h in hist) / len(hist), 6)
                    m["mean_active_pairs_mean"] = round(sum(h["mean_active_pairs"] for h in hist) / len(hist), 6)
                    m["mean_grad_norm_mean"] = round(sum(h["mean_grad_norm"] for h in hist) / len(hist), 6)
                    m["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
                    rec = {"lambda": lam, "direction": direction, "fold_id": fold, "pack": fold_meta[fold][0], "test_date": fold_meta[fold][1], "seed": seed, "metrics": m, "geometry": geo, "within_class_distance": within, "predictions": [{"sample_id": sid, "true_class": CLASS_NAMES[y], "predicted_class": CLASS_NAMES[p]} for sid, y, p in zip(ids, ys, preds)], "history": hist}
                    p = out / f"source_cv/runs/lam{lam:.2f}_{direction}_{fold}_seed{seed}.json"; p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                    runs[key] = rec; done += 1
                    if done % 12 == 0:
                        append_progress(progress, {"stage": "source_cv", "timestamp": now(), "completed_runs": done, "total_runs": total_runs, "lambda": lam, "direction": direction, "fold_id": fold, "seed": seed, "artifact": str(p.relative_to(out)), "elapsed_seconds": rec["metrics"]["elapsed_seconds"]})
                    print(f"CV lambda={lam:.2f} {direction} {fold} seed{seed} BACC={m['balanced_accuracy']:.4f} epochs={len(hist)} hard={m['hard_pair_loss_final']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    if time.perf_counter() - started > 5000:
                        print("time budget stop; resume later", flush=True)
                        append_progress(progress, {"stage": "source_cv", "timestamp": now(), "status": "partial_time_stop", "completed_runs": done, "total_runs": total_runs}); return 0
    # Aggregate per-run metrics/predictions.
    recs = list(runs.values())
    mrows = [r["metrics"] for r in recs]
    prows = []
    for r in recs:
        for p in r["predictions"]:
            prows.append({"lambda": r["lambda"], "direction": r["direction"], "fold_id": r["fold_id"], "seed": r["seed"], **p})
    def write_csv(p, rows):
        p.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            p.write_text("", encoding="utf-8"); return
        fields = []
        for row in rows:
            for k in row:
                if k not in fields: fields.append(k)
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    mrows.sort(key=lambda r: (float(r["lambda"]), r["direction"], r["fold_id"], int(r["seed"])))
    prows.sort(key=lambda r: (float(r["lambda"]), r["direction"], r["fold_id"], int(r["seed"]), r["sample_id"]))
    write_csv(metrics_path, mrows); write_csv(out / "source_cv/m16_source_cv_predictions.csv", prows)
    # Geometry rows: M16 validation + M13 baseline validation.
    geo_rows = []
    for r in recs:
        for pair, d in r["geometry"].items():
            geo_rows.append({"model": "M16", "lambda": r["lambda"], "direction": r["direction"], "fold_id": r["fold_id"], "seed": r["seed"], "pair": pair, "normalized_centroid_distance": d})
    # M13 baseline source-validation geometry (no retraining).
    for direction in DIRECTIONS:
        data = pooled[direction]
        for seed in SEEDS:
            ck = M13 / f"checkpoints/M13_{direction}_seed{seed}.pt"
            for fold in folds:
                val_mask = torch.tensor([sid in fold_ids[fold] for sid in data["sample_ids"]], dtype=torch.bool)
                labels = [data["canonical_labels"][i].split("::")[-1] for i, flag in enumerate(val_mask.tolist()) if flag]
                emb = m13_embedding(ck, data["features"][val_mask], data["masks"][val_mask]); z = torch.nn.functional.normalize(emb, dim=1, eps=1e-8)
                geo, _ = pair_geometry(z, labels)
                for pair, d in geo.items():
                    geo_rows.append({"model": "M13", "lambda": None, "direction": direction, "fold_id": fold, "seed": seed, "pair": pair, "normalized_centroid_distance": d})
    write_csv(out / "source_cv/source_validation_pair_geometry.csv", geo_rows)
    # Lambda selection by predeclared source-only rules.
    m13_cv = read_csv(M13 / "source_cv/m13_source_cv_metrics.csv")
    def summarize(rows, key="lambda"):
        outd = {}
        keys = sorted({r[key] for r in rows if r.get(key) is not None})
        for k in keys:
            sub = [r for r in rows if r.get(key) == k]
            rec = [float(v) for r in sub for v in json.loads(r["per_class_recall"])]
            # class means
            per_class = [sum(float(json.loads(r["per_class_recall"])[i]) for r in sub) / len(sub) for i in range(7)]
            cm = [[0] * 7 for _ in range(7)]
            for r in sub:
                c = json.loads(r["confusion_matrix"])
                for i in range(7):
                    for j in range(7): cm[i][j] += c[i][j]
            pairs = {f"{a}-{b}": cm[CLASS_NAMES.index(a)][CLASS_NAMES.index(b)] for a, b in PAIRS}
            outd[str(k)] = {"n_runs": len(sub), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in sub) / len(sub), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in sub) / len(sub)) ** 2 for r in sub) / len(sub)) ** 0.5, 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in sub) / len(sub), 6), "per_class_recall_mean": [round(v, 6) for v in per_class], "hard_pair_confusion": pairs, "by_pack": {pk: round(sum(float(r["balanced_accuracy"]) for r in sub if r["pack"] == pk) / len([r for r in sub if r["pack"] == pk]), 6) for pk in PACKS if any(r["pack"] == pk for r in sub)}, "by_direction": {d: round(sum(float(r["balanced_accuracy"]) for r in sub if r["direction"] == d) / len([r for r in sub if r["direction"] == d]), 6) for d in DIRECTIONS}, "fold_means": {f: round(sum(float(r["balanced_accuracy"]) for r in sub if r["fold_id"] == f) / len([r for r in sub if r["fold_id"] == f]), 6) for f in folds if any(r["fold_id"] == f for r in sub)}}
        return outd
    base = summarize(m13_cv, key=None) if False else None
    # Baseline summary (no lambda key).
    m13_sum = {"n_runs": len(m13_cv), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in m13_cv) / len(m13_cv), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in m13_cv) / len(m13_cv)) ** 2 for r in m13_cv) / len(m13_cv)) ** 0.5, 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in m13_cv) / len(m13_cv), 6), "per_class_recall_mean": [round(sum(float(json.loads(r["per_class_recall"])[i]) for r in m13_cv) / len(m13_cv), 6) for i in range(7)]}
    cm13 = [[0] * 7 for _ in range(7)]
    for r in m13_cv:
        c = json.loads(r["confusion_matrix"])
        for i in range(7):
            for j in range(7): cm13[i][j] += c[i][j]
    m13_sum["hard_pair_confusion"] = {f"{a}-{b}": cm13[CLASS_NAMES.index(a)][CLASS_NAMES.index(b)] for a, b in PAIRS}
    lam_sum = summarize(mrows) if mrows else {}
    # Selection constraints.
    sel = {}
    for lam, s in lam_sum.items():
        if s["n_runs"] < 72:
            continue
        drops = [m13_sum["per_class_recall_mean"][i] - s["per_class_recall_mean"][i] for i in range(7)]
        sel[lam] = {"eligible": s["mean_bacc"] >= m13_sum["mean_bacc"] - 0.005 and max(drops) <= 0.05 and s["mean_macro_f1"] >= m13_sum["mean_macro_f1"] - 0.01, "mean_bacc": s["mean_bacc"], "delta_bacc": round(s["mean_bacc"] - m13_sum["mean_bacc"], 6), "max_class_recall_drop": round(max(drops), 6), "macro_f1_delta": round(s["mean_macro_f1"] - m13_sum["mean_macro_f1"], 6)}
    eligible = [(lam, v) for lam, v in sel.items() if v["eligible"]]
    chosen = None; reason = ""
    if eligible:
        best = max(v["mean_bacc"] for _, v in eligible)
        close = [(lam, v) for lam, v in eligible if best - v["mean_bacc"] <= 0.005]
        chosen = min(close, key=lambda x: float(x[0]))[0]; reason = "highest eligible source-CV BACC; if within 0.005 of best, smaller lambda preferred"
    else:
        reason = "no lambda satisfied source-only constraints"
    collapse = all(v["mean_bacc"] < m13_sum["mean_bacc"] - 0.02 or v["max_class_recall_drop"] > 0.10 for v in sel.values()) if sel else True
    selection = {"created_at_utc": now(), "source_only": True, "baseline_m13_source_cv": m13_sum, "lambda_summaries": lam_sum, "selection_rule": "mean source CV BACC over 72 runs; constraints: mean BACC >= M13-0.005, no class recall drop >0.05, macro-F1 >= M13-0.01; tie within 0.005 -> smaller lambda", "per_lambda_eligibility": sel, "chosen_lambda": chosen, "reason": reason, "all_lambdas_collapse": collapse, "target_used": False, "target_go_criteria_predeclared": "configs/m16_hard_pair_margin_transfer.json", "source_cv_runs": len(mrows)}
    write_json(out / "selection/lambda_selection.json", selection)
    write_json(out / "selection/source_cv_summary.json", {"baseline": m13_sum, "lambdas": lam_sum, "eligibility": sel, "chosen_lambda": chosen})
    append_progress(progress, {"stage": "lambda_selection", "timestamp": now(), "completed_runs": len(mrows), "total_runs": total_runs, "chosen_lambda": chosen, "status": "ready_for_target" if chosen is not None else "NO_GO_STOP", "artifact": "selection/lambda_selection.json"})
    print(json.dumps({"chosen_lambda": chosen, "baseline": m13_sum, "lambda_summaries": {k: {kk: v[kk] for kk in ("mean_bacc", "mean_macro_f1", "per_class_recall_mean", "hard_pair_confusion")} for k, v in lam_sum.items()}, "eligibility": sel}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
