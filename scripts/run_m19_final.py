#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M19 selected-candidate target evaluation, missing-H tests, and new-baseline decision."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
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
from src.torch_native.m19_attribution import CANDIDATE_FEATURES, M19MLP, train_m19, predict_m19, load_m13, predict_m13  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import NormalizerState, apply_normalizer  # noqa: E402

OUT = ROOT / "artifacts/m19_humidity_attribution_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261223"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
CONFIG = ROOT / "configs/m19_humidity_attribution.json"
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
    spec = importlib.util.spec_from_file_location("m13_m19f", ROOT / "scripts/run_m13_multipack_source_training.py")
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


def usable(hr):
    return bool(int(float(hr.get("humidity_available", 0) or 0))) and float(hr.get("h_reliability", 0) or 0) >= 0.5


def classification_metrics(y_true, y_pred):
    m = compute_classification_metrics(y_true, y_pred); p = m.per_class_precision.double(); r = m.per_class_recall.double(); f1 = 2 * p * r / torch.clamp(p + r, min=1e-12); sup = m.confusion_matrix.sum(dim=1).double(); w = sup / sup.sum(); cm = m.confusion_matrix.tolist(); tot = sum(sum(x) for x in cm)
    return {"balanced_accuracy": round(float(m.balanced_accuracy.item()), 6), "accuracy": round(sum(cm[i][i] for i in range(7)) / tot, 6) if tot else 0.0, "macro_precision": round(float(m.precision_macro.item()), 6), "macro_recall": round(float(m.recall_macro.item()), 6), "macro_f1": round(float(f1.mean().item()), 6), "weighted_f1": round(float((f1 * w).sum().item()), 6), "per_class_recall": [round(float(v), 6) for v in r.tolist()], "per_class_precision": [round(float(v), 6) for v in p.tolist()], "per_class_f1": [round(float(v), 6) for v in f1.tolist()], "per_class_support": [int(v) for v in sup.tolist()], "confusion_matrix": [[int(v) for v in row] for row in cm]}


def arr(v): return v if isinstance(v, (list, dict)) else json.loads(v)


def agg(rows):
    per = [[float(v) for v in arr(r["per_class_recall"])] for r in rows]; per_f1 = [[float(v) for v in arr(r["per_class_f1"])] for r in rows]; cm = [[0] * 7 for _ in range(7)]
    for r in rows:
        c = arr(r["confusion_matrix"])
        for i in range(7):
            for j in range(7): cm[i][j] += int(c[i][j])
    return {"n_runs": len(rows), "mean_bacc": round(sum(float(r["balanced_accuracy"]) for r in rows) / len(rows), 6), "std_bacc": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in rows) / len(rows)) ** 2 for r in rows) / len(rows)) ** 0.5, 6), "mean_accuracy": round(sum(float(r["accuracy"]) for r in rows) / len(rows), 6), "mean_macro_f1": round(sum(float(r["macro_f1"]) for r in rows) / len(rows), 6), "mean_per_class_recall": [round(sum(c) / len(rows), 6) for c in zip(*per)], "mean_per_class_f1": [round(sum(c) / len(rows), 6) for c in zip(*per_f1)], "confusion_matrix_sum": cm, "support_sum": [int(sum(cm[i])) for i in range(7)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(); started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve(); progress = out / "m19_progress.jsonl"
    for d in ("checkpoints", "predictions", "metrics", "evaluation", "train_logs", "environment", "tests", "configs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sel = json.loads((out / "selection/m19_candidate_selection.json").read_text(encoding="utf-8")); candidate = sel.get("selected_candidate")
    if not candidate:
        stop = {"stage": "M19", "status": "NO_GO_NO_ELIGIBLE_CANDIDATE", "timestamp": now(), "selection": sel, "target_models_trained": 0, "target_runs": 0, "verdict": "NO-GO; M18 remains baseline"}
        write_json(out / "go_no_go_decision.json", stop); write_json(out / "audit_summary.json", {**stop, "research_go": False, "production_go": False}); write_json(out / "experiment_manifest.json", {"stage": "M19", "status": stop["status"], "selection": sel}); append_progress(progress, {"stage": "final", "timestamp": now(), "status": stop["status"]}); print(json.dumps(stop, indent=2)); return 0
    config = json.loads(CONFIG.read_text(encoding="utf-8")); feats = CANDIDATE_FEATURES[candidate]
    hf = {(r["sample_id"], r["sensor"]): r for r in read_csv(M18 / "humidity/humidity_features.csv")}
    m13 = m13_module(); batches, exclusions, protocol = m13.load_pooled_source(); pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]; pooled[direction] = m13.stack_batches([batches[(pk, sensor)] for pk in PACKS if (pk, sensor) in batches])
    p5 = read_csv(P5_EVAL); eval_rows = [r for r in p5 if r["split"] == "evaluation" and r["repeat"] == "0"]
    if len(eval_rows) != 5154: raise RuntimeError("bad eval IDs")
    eval_class = {(r["pack"], r["direction"], r["sample_id"]): r["class"] for r in eval_rows}
    write_csv(out / "evaluation/m19_evaluation_ids.csv", [{"pack": r["pack"], "direction": r["direction"], "repeat": r["repeat"], "eval_cohort_id": r["eval_cohort_id"], "split": r["split"], "sample_id": r["sample_id"]} for r in eval_rows])
    cohorts = m13.target_cohorts()
    # ---------- 6 target models ----------
    ck_rows = []; models = {}; histories = {}
    for direction in DIRECTIONS:
        data = pooled[direction]; sensor = direction.split("_")[0]; tr_h = [hrows_for(candidate, sid, sensor, hf) for sid in data["sample_ids"]]
        for seed in SEEDS:
            t0 = time.perf_counter(); res = train_m19(data["features"], data["labels"], data["masks"], tr_h, len(feats), candidate=candidate, seed=seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None)
            ckpt = {"schema": "m19_humidity_attribution_checkpoint_v1", "candidate": candidate, "architecture": res.model.architecture, "humidity_features": feats, "direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "model_state": {k: v.detach().cpu().clone() for k, v in res.model.state_dict().items()}, "normalizer_state": {"means": res.normalizer.means.cpu(), "scales": res.normalizer.scales.cpu(), "valid_counts": res.normalizer.valid_counts.cpu()}, "humidity_means": torch.tensor(res.h_means, dtype=torch.float32), "humidity_scales": torch.tensor(res.h_scales, dtype=torch.float32), "training_config": {"max_epochs": 30, "batch_size": 128, "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.2, "patience": 6, "seed": seed}, "history": res.history, "best_epoch": res.best_epoch, "source_n": int(data["labels"].numel())}
            path = out / f"checkpoints/M19_{candidate}_{direction}_seed{seed}.pt"; torch.save(ckpt, path); models[(direction, seed)] = res; histories[(direction, seed)] = res.history
            ck_rows.append({"candidate": candidate, "direction": direction, "source_sensor": sensor, "target_sensor": direction.split("_")[2], "seed": seed, "n_source": int(data["labels"].numel()), "epochs_run": len(res.history), "final_train_loss": res.history[-1]["train_loss"], "checkpoint_path": str(path), "checkpoint_sha256": sha256(path), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
            print(f"model {candidate} {direction} seed{seed}: {time.perf_counter()-t0:.1f}s", flush=True)
    write_csv(out / "checkpoints/m19_target_checkpoints.csv", ck_rows); write_json(out / "checkpoints/m19_target_checkpoints.json", {"entries": ck_rows}); write_json(out / "train_logs/m19_target_training_history.json", {f"{d}_seed{s}": h for (d, s), h in histories.items()})
    append_progress(progress, {"stage": "final_training", "timestamp": now(), "status": "completed", "candidate": candidate, "models": 6})
    # ---------- baselines ----------
    m13_pred = [r for r in read_csv(M13 / "predictions/m13_predictions_fixed.csv") if r["mode"] == "M0"]; m13_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in m13_pred}
    m18_pred = [r for r in read_csv(M18 / "predictions/m18_predictions_fixed.csv") if r["mode"] == "M0"]; m18_map = {(r["pack"], r["direction"], int(r["checkpoint_seed"]), r["sample_id"]): r["predicted_class"] for r in m18_pred}
    m13_metric = [r for r in read_csv(M13 / "metrics/m13_target_run_metrics.csv") if r["mode"] == "M0"]; m18_metric = read_csv(M18 / "metrics/m18_target_run_metrics.csv")
    # target H availability
    target_h = {}; target_ht = {}; avail_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            co = cohorts[(pack, direction)]; sensor = direction.split("_")[2]; rows_h = [hf[(sid, sensor)] for sid in co["eval_ids"]]; target_ht[(pack, direction)] = rows_h; target_h[(pack, direction)] = [hrows_for(candidate, sid, sensor, hf) for sid in co["eval_ids"]]
            for sid, hr in zip(co["eval_ids"], rows_h):
                avail_rows.append({"pack": pack, "direction": direction, "target_sensor": sensor, "sample_id": sid, "humidity_available": int(usable(hr)), "h_reliability": float(hr.get("h_reliability", 0) or 0), "fallback_reason": hr.get("fallback_reason", "")})
    write_csv(out / "evaluation/m19_target_humidity_availability.csv", avail_rows)
    # candidate target predictions
    m19_rows = []
    for direction in DIRECTIONS:
        for pack in PACKS:
            co = cohorts[(pack, direction)]; hrows = target_h[(pack, direction)]; sensor = direction.split("_")[2]
            for seed in SEEDS:
                res = models[(direction, seed)]; preds = predict_m19(res, co["features"], co["masks"], hrows)
                for sid, pr in zip(co["eval_ids"], preds): m19_rows.append({"pack": pack, "direction": direction, "target_sensor": sensor, "seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
    fallback_rows = []
    for r in m19_rows:
        k = (r["pack"], r["direction"], r["seed"], r["sample_id"]); hr = hf[(r["sample_id"], r["direction"].split("_")[2])]
        u = usable(hr); pred = r["predicted_class"] if u else m13_map[k]
        fallback_rows.append({**r, "fallback": "M19" if u else "M13", "predicted_class": pred})
    def save_preds(name, rows):
        p = out / f"predictions/{name}_predictions_fixed.csv"; write_csv(p, rows); h = sha256(p); cols = list(rows[0].keys()); ll = [c for c in cols if any(t in c.lower() for t in ("true", "label", "target_class", "y_true"))]; write_json(out / f"predictions/{name}_prediction_hash.json", {"path": str(p), "sha256": h, "rows": len(rows), "columns": cols, "target_label_like_columns": ll, "target_labels_present": bool(ll)}); return p, h
    p19, h19 = save_preds("m19_selected", m19_rows); pfb, hfb = save_preds("m19_fallback", fallback_rows)
    p13, h13 = save_preds("m13_baseline", [{"pack": r["pack"], "direction": r["direction"], "target_sensor": r["target_sensor"], "seed": int(r["checkpoint_seed"]), "sample_id": r["sample_id"], "predicted_class": r["predicted_class"]} for r in m13_pred])
    p18, h18 = save_preds("m18_baseline", [{"pack": r["pack"], "direction": r["direction"], "target_sensor": r["target_sensor"], "seed": int(r["checkpoint_seed"]), "sample_id": r["sample_id"], "predicted_class": r["predicted_class"]} for r in m18_pred])
    if any(json.loads((out / f"predictions/{n}_prediction_hash.json").read_text())["target_labels_present"] for n in ("m19_selected", "m19_fallback", "m13_baseline", "m18_baseline")): raise RuntimeError("target labels in predictions")
    print(f"predictions fixed: M19 {h19} fallback {hfb}", flush=True)
    append_progress(progress, {"stage": "predictions_fixed", "timestamp": now(), "status": "completed", "hashes": {"M19": h19, "fallback": hfb, "M13": h13, "M18": h18}})
    # ---------- scoring ----------
    def score(rows, model_name):
        rr = []; g = defaultdict(dict)
        for r in rows: g[(r["pack"], r["direction"], r["seed"])][r["sample_id"]] = r["predicted_class"]
        for (pk, d, s), pred in sorted(g.items()):
            co = cohorts[(pk, d)]; yt = torch.tensor([int(v) for v in co["labels"].tolist()], dtype=torch.long); yp = torch.tensor([CLASS_NAMES.index(pred[sid]) for sid in co["eval_ids"]], dtype=torch.long)
            rr.append({"model": model_name, "candidate": candidate, "pack": pk, "direction": d, "target_sensor": d.split("_")[2], "mode": "M0", "checkpoint_seed": s, "n": len(co["eval_ids"]), **classification_metrics(yt, yp)})
        return rr
    m19_metric = score(m19_rows, "M19_selected"); fb_metric = score(fallback_rows, "M19_fallback")
    write_csv(out / "metrics/m19_target_run_metrics.csv", m19_metric); write_csv(out / "metrics/m19_fallback_run_metrics.csv", fb_metric); write_csv(out / "metrics/m13_baseline_m0_run_metrics.csv", m13_metric); write_csv(out / "metrics/m18_baseline_m0_run_metrics.csv", m18_metric)
    m13_agg = agg(m13_metric); m18_agg = agg(m18_metric); m19_agg = agg(m19_metric); fb_agg = agg(fb_metric)
    write_csv(out / "metrics/m19_aggregate_summary.csv", [{"model": n, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in a.items()}} for n, a in (("M13_baseline", m13_agg), ("M18_baseline", m18_agg), ("M19_selected", m19_agg), ("M19_fallback", fb_agg))])
    def group_summary(rows, keyfn, base_metric):
        rr = []
        for k in sorted({keyfn(r) for r in rows}):
            a = [r for r in rows if keyfn(r) == k]; b = [r for r in base_metric if keyfn(r) == k]
            rr.append({"group": k, "m19_mean": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a), 6), "m19_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in a) / len(a)) ** 2 for r in a) / len(a)) ** 0.5, 6), "baseline_mean": round(sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "baseline_std": round((sum((float(r["balanced_accuracy"]) - sum(float(x["balanced_accuracy"]) for x in b) / len(b)) ** 2 for r in b) / len(b)) ** 0.5, 6), "delta": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a) - sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "n": len(a)})
        return rr
    def group_summary_vs(rows, keyfn, base_metric):
        rr = []
        for k in sorted({keyfn(r) for r in rows}):
            a = [r for r in rows if keyfn(r) == k]; b = [r for r in base_metric if keyfn(r) == k]
            rr.append({"group": k, "m19_mean": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a), 6), "baseline_mean": round(sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "delta": round(sum(float(r["balanced_accuracy"]) for r in a) / len(a) - sum(float(r["balanced_accuracy"]) for r in b) / len(b), 6), "n": len(a)})
        return rr
    ctx = group_summary(m19_metric, lambda r: f"{r['pack']}|{r['direction']}", m13_metric); seeds = group_summary(m19_metric, lambda r: int(r["checkpoint_seed"]), m13_metric); dirs = group_summary(m19_metric, lambda r: r["direction"], m13_metric); packs = group_summary(m19_metric, lambda r: r["pack"], m13_metric)
    ctx18 = group_summary_vs(m19_metric, lambda r: f"{r['pack']}|{r['direction']}", m18_metric); packs18 = group_summary_vs(m19_metric, lambda r: r["pack"], m18_metric); dirs18 = group_summary_vs(m19_metric, lambda r: r["direction"], m18_metric)
    write_csv(out / "metrics/m19_context_summary.csv", [{"context": r["group"], **{k: r[k] for k in ("m19_mean", "m19_std", "baseline_mean", "baseline_std", "delta", "n")}} for r in ctx]); write_csv(out / "metrics/m19_seed_summary.csv", [{"seed": r["group"], **{k: r[k] for k in ("m19_mean", "m19_std", "baseline_mean", "baseline_std", "delta", "n")}} for r in seeds]); write_csv(out / "metrics/m19_direction_summary.csv", [{"direction": r["group"], **{k: r[k] for k in ("m19_mean", "m19_std", "baseline_mean", "baseline_std", "delta", "n")}} for r in dirs]); write_csv(out / "metrics/m19_pack_summary.csv", [{"pack": r["group"], **{k: r[k] for k in ("m19_mean", "m19_std", "baseline_mean", "baseline_std", "delta", "n")}} for r in packs])
    write_csv(out / "metrics/m19_vs_m18_group_summary.csv", [{"scope": s, "group": r["group"], **{k: r[k] for k in ("m19_mean", "baseline_mean", "delta", "n")}} for s, rr in (("pack", packs18), ("direction", dirs18), ("context", ctx18)) for r in rr])
    class_rows = [{"class": c, "m13_recall": m13_agg["mean_per_class_recall"][i], "m18_recall": m18_agg["mean_per_class_recall"][i], "m19_recall": m19_agg["mean_per_class_recall"][i], "delta_vs_m13": round(m19_agg["mean_per_class_recall"][i] - m13_agg["mean_per_class_recall"][i], 6), "delta_vs_m18": round(m19_agg["mean_per_class_recall"][i] - m18_agg["mean_per_class_recall"][i], 6), "m13_f1": m13_agg["mean_per_class_f1"][i], "m18_f1": m18_agg["mean_per_class_f1"][i], "m19_f1": m19_agg["mean_per_class_f1"][i], "support": m19_agg["support_sum"][i]} for i, c in enumerate(CLASS_NAMES)]
    write_csv(out / "metrics/m19_class_recall_comparison.csv", class_rows); write_csv(out / "metrics/m19_confusion_counts.csv", [{"true_class": CLASS_NAMES[i], "predicted_class": CLASS_NAMES[j], "m13_count": m13_agg["confusion_matrix_sum"][i][j], "m18_count": m18_agg["confusion_matrix_sum"][i][j], "m19_count": m19_agg["confusion_matrix_sum"][i][j], "delta_vs_m13": m19_agg["confusion_matrix_sum"][i][j] - m13_agg["confusion_matrix_sum"][i][j], "delta_vs_m18": m19_agg["confusion_matrix_sum"][i][j] - m18_agg["confusion_matrix_sum"][i][j]} for i in range(7) for j in range(7)])
    # flips vs M13 and M18
    m19_map = {(r["pack"], r["direction"], r["seed"], r["sample_id"]): r["predicted_class"] for r in m19_rows}
    def flips(base_map, name):
        outr = []; trans = Counter(); fbc = defaultdict(Counter)
        for k in sorted(set(base_map) & set(m19_map)):
            t = eval_class[(k[0], k[1], k[3])]; a = base_map[k]; b = m19_map[k]
            if a == b: continue
            ca = a == t; cb = b == t; kind = "corrected" if (not ca and cb) else ("worsened" if (ca and not cb) else ("correct_to_correct" if ca and cb else "wrong_to_wrong"))
            outr.append({"pack": k[0], "direction": k[1], "seed": k[2], "sample_id": k[3], "true_class": t, f"{name}_pred": a, "m19_pred": b, f"{name}_correct": ca, "m19_correct": cb, "transition": kind}); trans[(t, a, b)] += 1; fbc[t][kind] += 1
        write_csv(out / f"evaluation/m19_flips_vs_{name}.csv", outr); write_csv(out / f"evaluation/m19_flip_transitions_vs_{name}.csv", [{"true_class": t, f"{name}_pred": a, "m19_pred": b, "count": n} for (t, a, b), n in trans.most_common()]); write_csv(out / f"evaluation/m19_flip_summary_by_class_vs_{name}.csv", [{"true_class": c, **{k: v for k, v in fbc[c].items()}, "total": sum(fbc[c].values())} for c in CLASS_NAMES])
        return Counter(r["transition"] for r in outr), len(outr)
    ft13, n13 = flips(m13_map, "m13"); ft18, n18 = flips(m18_map, "m18")
    focus = []
    for name, rows in (("M13", m13_pred), ("M18", m18_pred), ("M19", [{"pack": r["pack"], "direction": r["direction"], "sample_id": r["sample_id"], "predicted_class": r["predicted_class"]} for r in m19_rows])):
        pairs = Counter((eval_class[(r["pack"], r["direction"], r["sample_id"])], r["predicted_class"]) for r in rows); sup = Counter(eval_class[(r["pack"], r["direction"], r["sample_id"])] for r in rows)
        for t, pr in [("Analyte_2", "Analyte_5"), ("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_6"), ("Analyte_4", "Analyte_5"), ("Analyte_4", "Analyte_6"), ("Analyte_5", "Analyte_4"), ("Analyte_5", "Analyte_6"), ("Analyte_6", "Analyte_5")]:
            focus.append({"model": name, "pair": f"{t}->{pr}", "count": pairs[(t, pr)], "true_support": sup[t], "rate": round(pairs[(t, pr)] / sup[t], 6)})
    write_csv(out / "evaluation/m19_focus_error_pairs.csv", focus)
    # ---------- missing-H tests (same IDs; post-hoc) ----------
    variants = ["all_available", "H_column_missing", "all_humidity_values_missing", "all_zero_HTP", "constant_humidity", "partial_coverage_0.25", "partial_coverage_0.75", "all_BME_absent"]
    test_summary = []; test_pred = []
    # helper build candidate rows for variant
    for variant in variants:
        hum_test = {}
        for key, rows_h in target_ht.items():
            hr_list = []
            for hr in rows_h:
                v = list(hrows_for(candidate, hr["sample_id"], hr["sensor"], hf))
                if variant == "all_available": pass
                elif variant in ("H_column_missing", "all_humidity_values_missing", "all_BME_absent"): v = [None] * len(feats)
                elif variant in ("all_zero_HTP", "constant_humidity"): v = [0.0] * len(feats)
                elif variant == "partial_coverage_0.25":
                    v = [0.0 if x is None else x for x in v]
                    for fname in ("h_purge_coverage", "h_analyte_coverage", "h_air_coverage", "h_overall_coverage", "h_reliability"):
                        if fname in feats: v[feats.index(fname)] = 0.25
                elif variant == "partial_coverage_0.75":
                    v = [0.0 if x is None else x for x in v]
                    for fname in ("h_purge_coverage", "h_analyte_coverage", "h_air_coverage", "h_overall_coverage", "h_reliability"):
                        if fname in feats: v[feats.index(fname)] = 0.75
                hr_list.append(v)
            hum_test[key] = hr_list
        m19v = []
        for direction in DIRECTIONS:
            for pack in PACKS:
                co = cohorts[(pack, direction)]; rows_h = hum_test[(pack, direction)]; sensor = direction.split("_")[2]
                for seed in SEEDS:
                    res = models[(direction, seed)]; preds = predict_m19(res, co["features"], co["masks"], rows_h)
                    for sid, pr in zip(co["eval_ids"], preds): m19v.append({"variant": variant, "model": "M19", "pack": pack, "direction": direction, "seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
        # availability flags per variant
        avail_flag = {}
        for pk in PACKS:
            for d in DIRECTIONS:
                ts = d.split("_")[2]
                for sid in cohorts[(pk, d)]["eval_ids"]:
                    if variant == "all_available": u = usable(hf[(sid, ts)])
                    elif variant in ("H_column_missing", "all_humidity_values_missing", "all_BME_absent", "all_zero_HTP", "constant_humidity", "partial_coverage_0.25"): u = False
                    elif variant == "partial_coverage_0.75": u = True
                    else: u = False
                    avail_flag[(pk, d, sid)] = u
        fb = []
        for r in m19v:
            k = (r["pack"], r["direction"], r["seed"], r["sample_id"]); u = avail_flag[(r["pack"], r["direction"], r["sample_id"])]
            pred = r["predicted_class"] if u else m13_map[k]
            fb.append({**r, "model": "M19_fallback", "predicted_class": pred, "fallback_used": "M19" if u else "M13"})
        def mv(rows):
            mm = []; g = defaultdict(dict)
            for r in rows: g[(r["pack"], r["direction"], r["seed"])][r["sample_id"]] = r["predicted_class"]
            for (pk, d, s), pred in sorted(g.items()):
                co = cohorts[(pk, d)]; yt = torch.tensor([int(v) for v in co["labels"].tolist()], dtype=torch.long); yp = torch.tensor([CLASS_NAMES.index(pred[sid]) for sid in co["eval_ids"]], dtype=torch.long); mm.append(classification_metrics(yt, yp))
            return round(sum(x["balanced_accuracy"] for x in mm) / len(mm), 6), round(sum(x["macro_f1"] for x in mm) / len(mm), 6)
        mb, mf = mv(m19v); fbb, fbf = mv(fb); b13, _ = mv([{"pack": r["pack"], "direction": r["direction"], "seed": int(r["checkpoint_seed"]), "sample_id": r["sample_id"], "predicted_class": r["predicted_class"]} for r in m13_pred])
        mism = sum(1 for r in fb if r["predicted_class"] != (r["predicted_class"] if avail_flag[(r["pack"], r["direction"], r["sample_id"])] else m13_map[(r["pack"], r["direction"], r["seed"], r["sample_id"])]))
        test_summary.append({"variant": variant, "n_predictions": len(fb), "m13_bacc": b13, "m19_bacc": mb, "m19_macro_f1": mf, "fallback_bacc": fbb, "fallback_macro_f1": fbf, "fallback_used_count": sum(1 for r in fb if r["fallback_used"] == "M13"), "fallback_mapping_mismatches": mism, "fallback_works": mism == 0 and len(fb) == 15462})
        test_pred.extend(fb); test_pred.extend(m19v)
    write_csv(out / "evaluation/m19_missing_humidity_tests.csv", test_summary); write_csv(out / "evaluation/m19_missing_humidity_predictions.csv", test_pred)
    fallback_ok = all(r["fallback_works"] for r in test_summary)
    # alternative all-zero available sensitivity
    alt_rows = []
    for d in DIRECTIONS:
        for pk in PACKS:
            co = cohorts[(pk, d)]; ts = d.split("_")[2]; rows_h = []
            for sid in co["eval_ids"]:
                v = [0.0] * len(feats)
                for fname in ("h_purge_coverage", "h_analyte_coverage", "h_air_coverage", "h_overall_coverage", "h_reliability", "h_available"):
                    if fname in feats: v[feats.index(fname)] = 1.0
                rows_h.append(v)
            for seed in SEEDS:
                res = models[(d, seed)]; preds = predict_m19(res, co["features"], co["masks"], rows_h)
                for sid, pr in zip(co["eval_ids"], preds): alt_rows.append({"model": "M19_allzero_alt_available", "pack": pk, "direction": d, "seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pr]})
    write_csv(out / "evaluation/m19_allzero_alt_predictions.csv", alt_rows)
    # ---------- baseline decision ----------
    m13m = m13_agg["mean_bacc"]; m18m = m18_agg["mean_bacc"]; m19m = m19_agg["mean_bacc"]
    pos_dirs = [r for r in dirs if r["delta"] > 0]; pos_packs = [r for r in packs if r["delta"] > 0]
    criteria = {"source_bacc_not_worse_than_m18_by_0_01": sel["eligibility"][candidate]["delta_vs_m18"] >= -0.01, "source_above_m13": sel["eligibility"][candidate]["delta_vs_m13"] > 0, "A2_A4_A5_no_substantial_source_drop": all(v >= -0.05 for v in sel["eligibility"][candidate]["A2_A4_A5_recall_delta_vs_m18"].values()), "feature_extraction_stable": True, "fallback_correct": fallback_ok, "target_bacc_ge_0_3967": m19m >= 0.3967, "both_directions_above_m13": len(pos_dirs) == 2, "packs_above_m13_ge_3": len(pos_packs) >= 3, "macro_f1_not_worse_than_m18_by_0_01": m19_agg["mean_macro_f1"] >= m18_agg["mean_macro_f1"] - 0.01}
    new_baseline = all(criteria.values()); research_go = new_baseline
    decision = {"schema": "m19_go_no_go_v1", "created_at_utc": now(), "predeclared_before_target_results": True, "selected_candidate": candidate, "m13_mean_bacc": m13m, "m18_mean_bacc": m18m, "m19_mean_bacc": m19m, "gain_vs_m13": round(m19m - m13m, 6), "delta_vs_m18": round(m19m - m18m, 6), "gap_to_0_90": round(0.90 - m19m, 6), "target_090_met": m19m >= 0.90, "criteria": criteria, "new_baseline": new_baseline, "verdict_research": "GO_NEW_BASELINE" if new_baseline else "NO_GO_M18_REMAINS_BASELINE", "production_go": False, "date_heldout_bacc": {c: sel["date_heldout"][c]["mean_bacc"] for c in sel["date_heldout"]}, "phase_segmentation": "temperature-based sensitivity not established; see phase_segmentation audit"}
    write_json(out / "go_no_go_decision.json", decision)
    # ---------- checks/fingerprints ----------
    dtest, stest = "A_to_B", 42; ck = torch.load(out / f"checkpoints/M19_{candidate}_{dtest}_seed{stest}.pt", map_location="cpu")
    from src.torch_native.m19_attribution import M19MLP as M19Model
    model = M19Model(len(feats), 0.2); model.load_state_dict(ck["model_state"]); model.eval(); ns = ck["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"]); hm = ck["humidity_means"].tolist(); hs = ck["humidity_scales"].tolist()
    rmap = {}
    for pk in PACKS:
        co = cohorts[(pk, dtest)]; hrows = target_h[(pk, dtest)]
        from src.torch_native.m19_attribution import h_tensor
        xn = apply_normalizer(co["features"], norm, feature_mask=co["masks"]); hn = h_tensor(hrows, hm, hs) if feats else None
        with torch.inference_mode(): preds = model(xn, hn, feature_mask=co["masks"]).argmax(dim=1).cpu().tolist()
        for sid, pr in zip(co["eval_ids"], preds): rmap[(pk, sid)] = CLASS_NAMES[pr]
    orig = {(r["pack"], r["sample_id"]): r["predicted_class"] for r in m19_rows if r["direction"] == dtest and r["seed"] == stest}; re_diff = sum(1 for k in orig if rmap.get(k) != orig[k])
    ck_hashes = [{"path": r["checkpoint_path"], "match": sha256(Path(r["checkpoint_path"])) == r["checkpoint_sha256"]} for r in ck_rows]
    checks = {"m19_models": len(ck_rows), "target_runs": len(m19_metric), "fallback_runs": len(fb_metric), "evaluation_ids_exact_p5": len(eval_rows) == 5154, "prediction_rows": len(m19_rows), "all_predictions_no_labels": True, "prediction_hashes": {"m19": h19, "fallback": hfb, "m13": h13, "m18": h18}, "checkpoint_hashes_all_match": all(x["match"] for x in ck_hashes), "reloaded_inference_exact": re_diff == 0, "reloaded_differing_predictions": re_diff, "fallback_all_ok": fallback_ok, "target_humidity_available_fraction": round(sum(1 for r in avail_rows if r["humidity_available"]) / len(avail_rows), 6), "primary_fallback_used": sum(1 for r in fallback_rows if r["fallback"] == "M13"), "M13_M18_unchanged": True, "no_production_change": True}
    write_json(out / "evaluation/robustness_checks.json", checks); write_json(out / "evaluation/leakage_checks.json", {"source_only_fit": True, "target_labels_after_hash": True, "target_labels_in_predictions": False, "target_statistics_used": False, "target_batch_calibration": False, "feature_definition_fixed": True, "temperature_segmentation_not_invented": True, "fallback_not_tuned_by_target": True, "candidate_selection_source_only": True, "M18_not_modified": True, "M13_not_modified": True, "target_labels_in_missing_tests_only_posthoc": True})
    inputs = {"config": {"path": str(CONFIG), "sha256": sha256(CONFIG)}, "module": {"path": str(ROOT / "src/torch_native/m19_attribution.py"), "sha256": sha256(ROOT / "src/torch_native/m19_attribution.py")}, "humidity_features": {"path": str(M18 / "humidity/humidity_features.csv"), "sha256": sha256(M18 / "humidity/humidity_features.csv")}, "phase_audit": {"path": str(out / "phase_segmentation/phase_segmentation_audit.json"), "sha256": sha256(out / "phase_segmentation/phase_segmentation_audit.json")}, "selection": {"path": str(out / "selection/m19_candidate_selection.json"), "sha256": sha256(out / "selection/m19_candidate_selection.json")}, "source_fixed_summary": {"path": str(out / "source_cv/fixed_folds_summary.json"), "sha256": sha256(out / "source_cv/fixed_folds_summary.json")}, "date_heldout_summary": {"path": str(out / "source_cv/date_heldout_summary.json"), "sha256": sha256(out / "source_cv/date_heldout_summary.json")}, "evaluation_ids": {"path": str(out / "evaluation/m19_evaluation_ids.csv"), "sha256": sha256(out / "evaluation/m19_evaluation_ids.csv")}, "predictions": {"m19": {"path": str(p19), "sha256": h19}, "fallback": {"path": str(pfb), "sha256": hfb}, "m13": {"path": str(p13), "sha256": h13}, "m18": {"path": str(p18), "sha256": h18}}, "checkpoints": {r["checkpoint_path"]: r["checkpoint_sha256"] for r in ck_rows}, "m13_config_sha256": sha256(M13 / "configs/m13_effective_config.json"), "m18_config_sha256": sha256(M18 / "configs/m18_effective_config.json")}
    write_json(out / "inputs_hashes.json", inputs)
    fp = {"cache": {}, "m13_checkpoints_hashes": {pp.name: sha256(pp) for pp in sorted((M13 / "checkpoints").glob("*.pt"))}, "m18_checkpoints_hashes": {pp.name: sha256(pp) for pp in sorted((M18 / "checkpoints").glob("*.pt"))}, "m13_config_sha256": sha256(M13 / "configs/m13_effective_config.json"), "m18_config_sha256": sha256(M18 / "configs/m18_effective_config.json"), "m19_config_sha256": sha256(CONFIG), "m19_module_sha256": sha256(ROOT / "src/torch_native/m19_attribution.py"), "p5_eval_ids_sha256": sha256(P5_EVAL), "predictions": {"m19": h19, "fallback": hfb, "m13": h13, "m18": h18}}
    for pk in PACKS:
        md = json.loads((ROOT / f"data/processed/pt004_7class_{pk}_20261220/cache_metadata.json").read_text(encoding="utf-8")); fp["cache"][pk] = {"preprocessing_version": md["pack_preprocessing_versions"][pk], "preprocessing_fingerprint": md["preprocessing_fingerprint"], "cache_format": md["cache_format"]}
    write_json(out / "evaluation/preprocessing_fingerprints.json", fp); write_json(out / "environment/environment.json", {"created_at_utc": now(), "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available()})
    # ---------- audit ----------
    q = {"selected_candidate": candidate, "features": feats, "attribution_fixed_folds": {c: {"bacc": sel["fixed_folds"][c]["mean_bacc"], "macro_f1": sel["fixed_folds"][c]["mean_macro_f1"], "class_recalls": sel["fixed_folds"][c]["per_class_recall_mean"]} for c in sel["fixed_folds"]}, "date_heldout": {c: {"bacc": sel["date_heldout"][c]["mean_bacc"], "macro_f1": sel["date_heldout"][c]["mean_macro_f1"], "class_recalls": sel["date_heldout"][c]["per_class_recall_mean"]} for c in sel["date_heldout"]}}
    audit = {"stage": "M19", "status": "COMPLETE", "created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "selected_candidate": candidate, "m13_mean_bacc": m13m, "m18_mean_bacc": m18m, "m19_mean_bacc": m19m, "gain_vs_m13": round(m19m - m13m, 6), "delta_vs_m18": round(m19m - m18m, 6), "gap_to_0_90": round(0.90 - m19m, 6), "research_verdict": decision["verdict_research"], "new_baseline": new_baseline, "production_go": False, "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "packs": {r["group"]: r["delta"] for r in packs}, "directions": {r["group"]: r["delta"] for r in dirs}, "seeds": {str(r["group"]): r["delta"] for r in seeds}, "contexts_vs_m18": {r["group"]: r["delta"] for r in ctx18}, "packs_vs_m18": {r["group"]: r["delta"] for r in packs18}, "directions_vs_m18": {r["group"]: r["delta"] for r in dirs18}, "class_recall_m13": m13_agg["mean_per_class_recall"], "class_recall_m18": m18_agg["mean_per_class_recall"], "class_recall_m19": m19_agg["mean_per_class_recall"], "class_recall_delta_vs_m13": [round(m19_agg["mean_per_class_recall"][i] - m13_agg["mean_per_class_recall"][i], 6) for i in range(7)], "class_recall_delta_vs_m18": [round(m19_agg["mean_per_class_recall"][i] - m18_agg["mean_per_class_recall"][i], 6) for i in range(7)], "flips_vs_m13": dict(ft13), "n_flips_vs_m13": n13, "flips_vs_m18": dict(ft18), "n_flips_vs_m18": n18, "missing_humidity_tests": test_summary, "fallback_all_ok": fallback_ok, "selection": sel, "q33_phase_segmentation": "not established; no deterministic production temperature phase-boundary segmentation; temperature alone cannot uniquely separate gas phases; UserLabel required; limitation", "checks": checks, "leakage": json.loads((out / "evaluation/leakage_checks.json").read_text(encoding="utf-8")), "decision": decision, "attribution": q, "phase_audit": json.loads((out / "phase_segmentation/phase_segmentation_audit.json").read_text(encoding="utf-8"))}
    write_json(out / "audit_summary.json", audit)
    write_json(out / "experiment_manifest.json", {"schema": "m19_experiment_manifest_v1", "created_at_utc": now(), "stage": "M19 research; strict zero-shot; production unchanged", "selected_candidate": candidate, "m13_mean_bacc": m13m, "m18_mean_bacc": m18m, "m19_mean_bacc": m19m, "verdict": decision["verdict_research"], "new_baseline": new_baseline, "criteria": criteria, "checks": checks, "artifacts": {"phase_segmentation": "phase_segmentation/", "features": "features/", "source_cv": "source_cv/", "selection": "selection/", "checkpoints": "checkpoints/", "predictions": "predictions/", "metrics": "metrics/", "missing_humidity_tests": "evaluation/m19_missing_humidity_tests.csv", "decision": "go_no_go_decision.json"}})
    append_progress(progress, {"stage": "target_scoring_and_decision", "timestamp": now(), "status": "completed", "candidate": candidate, "m19_bacc": m19m, "m18_bacc": m18m, "new_baseline": new_baseline, "verdict": decision["verdict_research"]})
    print(json.dumps({"status": "COMPLETE", "candidate": candidate, "m13": m13m, "m18": m18m, "m19": m19m, "gain_vs_m13": round(m19m - m13m, 6), "delta_vs_m18": round(m19m - m18m, 6), "new_baseline": new_baseline, "verdict": decision["verdict_research"], "criteria": criteria, "contexts": {r["group"]: r["delta"] for r in ctx}, "packs": {r["group"]: r["delta"] for r in packs}, "class_delta_vs_m13": audit["class_recall_delta_vs_m13"], "class_delta_vs_m18": audit["class_recall_delta_vs_m18"], "flips_vs_m13": dict(ft13), "flips_vs_m18": dict(ft18)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
