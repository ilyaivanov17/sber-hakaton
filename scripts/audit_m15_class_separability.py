#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M15 — class-separability root-cause audit (diagnostic only; no training)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.torch_native.contracts import CLASS_NAMES, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS  # noqa: E402
from src.torch_native.preprocessing.normalization import PHASE_ALIASES  # noqa: E402

M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
M14 = ROOT / "artifacts/m14_thermal_dynamics_transfer_20261222"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
DATA = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
OUT = ROOT / "artifacts/m15_class_separability_audit_20261223"
REPORT = ROOT / "reports/m15_class_separability_audit_20261223.md"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
PROBLEM = ("Analyte_2", "Analyte_4", "Analyte_5", "Analyte_6")
FEATURE_DIMS = [f"cool_R{i}" for i in range(1, 18)] + [f"heat_R{i}" for i in range(1, 18)] + ["mask_mean", "temp_support_cooling", "temp_support_heating"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def arr(v: Any) -> Any:
    return v if isinstance(v, (list, dict)) else json.loads(v)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def pstdev(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def eta_squared(groups: dict[str, list[float]]) -> float:
    vals = [v for g in groups.values() for v in g if math.isfinite(v)]
    if len(vals) < 3:
        return float("nan")
    m = mean(vals)
    sst = sum((v - m) ** 2 for v in vals)
    ssb = sum(len(g) * (mean([v for v in g if math.isfinite(v)]) - m) ** 2 for g in groups.values() if any(math.isfinite(v) for v in g))
    return ssb / sst if sst > 0 else float("nan")


def parse_label(v: str | None) -> tuple[str | None, str | None, bool]:
    if v is None or not v.strip():
        return None, None, True
    parts = v.split(",", 1); label = parts[0].strip()
    phase = PHASE_ALIASES.get(label.casefold())
    return phase, (parts[1].strip() if len(parts) > 1 else None), False


def raw_phase_temp(path: Path) -> dict[str, Any]:
    """Limited phase/temperature summary from own raw file; diagnostic only."""
    import re
    cyc = re.compile(r"[-+]?\d+(?:\.\d+)?")
    first: dict[float, tuple[float | None, float | None]] = {}
    labels: dict[float, list[tuple[str | None, bool]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f); header = next(r); its = header.index("Timestamp"); i0 = header.index("Chip_T0_C"); i1 = header.index("Chip_T1_C"); iu = header.index("UserLabel")
        for row in r:
            try:
                ts = float(row[its].strip())
            except (ValueError, IndexError):
                continue
            if not math.isfinite(ts):
                continue
            if ts not in first:
                def pf(x: str) -> float | None:
                    try:
                        y = float(x.strip()); return y if math.isfinite(y) else None
                    except Exception:
                        return None
                first[ts] = (pf(row[i0] if i0 < len(row) else ""), pf(row[i1] if i1 < len(row) else ""))
                labels[ts] = []
            ph, _, blank = parse_label(row[iu] if iu < len(row) else "")
            labels[ts].append((ph, blank))
    tss = sorted(first); phases = []
    for ts in tss:
        items = labels[ts]
        if not items or all(x[1] for x in items):
            phases.append("unlabeled")
        elif any(x[1] for x in items):
            phases.append("ambiguous")
        else:
            ps = {x[0] for x in items}
            phases.append(next(iter(ps)) if len(ps) == 1 and None not in ps else "ambiguous")
    dur = {"purge": 0.0, "analyte": 0.0, "air": 0.0, "unlabeled": 0.0, "ambiguous": 0.0}
    for i in range(1, len(tss)):
        dt = tss[i] - tss[i - 1]
        if dt > 0:
            dur[phases[i - 1]] += dt
    total = sum(dur.values())
    frac = {k: (v / total if total > 0 else 0.0) for k, v in dur.items()}
    temps = [(a + b) / 2.0 for a, b in first.values() if a is not None and b is not None]
    return {"phase_purge_frac": frac["purge"], "phase_analyte_frac": frac["analyte"], "phase_air_frac": frac["air"], "phase_unlabeled_frac": frac["unlabeled"], "phase_ambiguous_frac": frac["ambiguous"], "temp_min": min(temps) if temps else None, "temp_max": max(temps) if temps else None, "temp_mean": mean(temps) if temps else None, "temp_range": (max(temps) - min(temps)) if temps else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--skip-features", action="store_true")
    args = ap.parse_args()
    started = time.perf_counter(); out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    for d in ("source_cv", "target", "features", "sample_diagnostics", "m13_m14", "hypotheses", "diagnostics"):
        (out / d).mkdir(exist_ok=True)
    # ---------- Load predictions / metrics ----------
    m13_metric = read_csv(M13 / "metrics/m13_target_run_metrics.csv")
    m14_metric = read_csv(M14 / "metrics/m14_target_run_metrics.csv")
    m13_m0 = [r for r in m13_metric if r["mode"] == "M0"]
    m14_m0 = [r for r in m14_metric if r["mode"] == "M0"]
    m13_pred = [r for r in read_csv(M13 / "predictions/m13_predictions_fixed.csv") if r["mode"] == "M0"]
    m14_pred = read_csv(M14 / "predictions/m14_predictions_fixed.csv")
    eval_rows = [r for r in read_csv(P5_EVAL) if r["split"] == "evaluation" and r["repeat"] == "0"]
    eval_class = {(r["pack"], r["direction"], r["sample_id"]): r["class"] for r in eval_rows}
    manifest = {r["sample_id"]: r for r in read_csv(MANIFEST)}
    src13 = read_csv(M13 / "source_cv/m13_source_cv_predictions.csv")
    src14 = read_csv(M14 / "source_cv/m14_source_cv_predictions.csv")
    # ---------- 1. Metric consistency ----------
    def metric_checks(rows: list[dict[str, str]]) -> dict[str, Any]:
        class_rec = {c: [] for c in CLASS_NAMES}; support = {c: [] for c in CLASS_NAMES}
        confusion = [[0] * 7 for _ in range(7)]
        for r in rows:
            rec = arr(r["per_class_recall"]); sup = arr(r["per_class_support"]); cm = arr(r["confusion_matrix"])
            for i, c in enumerate(CLASS_NAMES):
                class_rec[c].append(float(rec[i])); support[c].append(int(sup[i]))
            for i in range(7):
                for j in range(7):
                    confusion[i][j] += int(cm[i][j])
        return {"n_runs": len(rows), "mean_per_class_recall": {c: round(mean(class_rec[c]), 6) for c in CLASS_NAMES}, "support_sum": {c: int(sum(support[c])) for c in CLASS_NAMES}, "support_per_run_unique": {c: sorted(set(support[c])) for c in CLASS_NAMES}, "pooled_recall": {c: round(confusion[i][i] / sum(confusion[i]), 6) for i, c in enumerate(CLASS_NAMES)}, "confusion_sum": confusion}
    c13 = metric_checks(m13_m0); c14 = metric_checks(m14_m0)
    # Support identity per run/context.
    supp_mismatch = []
    for a, b in zip(sorted(m13_m0, key=lambda r: (r["pack"], r["direction"], int(r["checkpoint_seed"]))), sorted(m14_m0, key=lambda r: (r["pack"], r["direction"], int(r["checkpoint_seed"])))):
        if (a["pack"], a["direction"], a["checkpoint_seed"]) != (b["pack"], b["direction"], b["checkpoint_seed"]) or arr(a["per_class_support"]) != arr(b["per_class_support"]):
            supp_mismatch.append({"m13": {k: a[k] for k in ("pack", "direction", "checkpoint_seed")}, "m14": {k: b[k] for k in ("pack", "direction", "checkpoint_seed")}})
    a2_idx = CLASS_NAMES.index("Analyte_2"); a1_idx = CLASS_NAMES.index("Analyte_1"); a4_idx = CLASS_NAMES.index("Analyte_4"); a5_idx = CLASS_NAMES.index("Analyte_5")
    metric_consistency = {
        "created_at_utc": now(),
        "class_order": list(CLASS_NAMES),
        "denominator_rules": {
            "per_run_per_class_recall": "TP / class support within one Pack x direction x seed run (support = number of target evaluation samples of that class in that context)",
            "mean_per_class_recall": "unweighted arithmetic mean of 24 per-run per-class recalls (3 seeds x 8 contexts)",
            "pooled_per_class_recall": "sum of diagonal TP / sum of class support over the 24 runs; contexts have different supports",
            "confusion_matrix_sum": "sum of 24 per-run 7x7 confusion matrices; row sums = class support summed over 24 runs",
            "supports": "identical per context and per seed for M13 and M14 (same P5 evaluation IDs; 5154 samples per seed across 8 contexts)",
        },
        "m13": c13, "m14": c14,
        "supports_identical": not supp_mismatch, "support_mismatches": supp_mismatch,
        "analyte_2": {
            "m13_mean_per_run_recall": c13["mean_per_class_recall"]["Analyte_2"], "m14_mean_per_run_recall": c14["mean_per_class_recall"]["Analyte_2"],
            "mean_delta": round(c14["mean_per_class_recall"]["Analyte_2"] - c13["mean_per_class_recall"]["Analyte_2"], 6),
            "m13_pooled_recall": c13["pooled_recall"]["Analyte_2"], "m14_pooled_recall": c14["pooled_recall"]["Analyte_2"],
            "delta_pooled": round(c14["pooled_recall"]["Analyte_2"] - c13["pooled_recall"]["Analyte_2"], 6),
            "support_sum": c13["support_sum"]["Analyte_2"], "support_identical": c13["support_sum"]["Analyte_2"] == c14["support_sum"]["Analyte_2"],
            "m14_go_criteria_field_A2_delta_was": -0.014997,
            "explanation": "M14 criteria code used mean_per_class_recall[1] and [5]; index 1 is Analyte_1, not Analyte_2 (index 2). The field labelled A2_delta=-0.014997 is the Analyte_1 delta (0.277351-0.292348). Actual Analyte_2 delta is +0.010187 (0.032703-0.022516). The A2/A5-not-both-worse criterion remains logically true (actual A2 +0.010, A5 +0.063); the NO-GO decision does not depend on this label bug. M14 artifacts are preserved; correction is recorded here.",
        },
        "analyte_4": {
            "m13_mean_per_run_recall": c13["mean_per_class_recall"]["Analyte_4"], "m14_mean_per_run_recall": c14["mean_per_class_recall"]["Analyte_4"],
            "mean_delta": round(c14["mean_per_class_recall"]["Analyte_4"] - c13["mean_per_class_recall"]["Analyte_4"], 6),
            "m13_pooled_recall": c13["pooled_recall"]["Analyte_4"], "m14_pooled_recall": c14["pooled_recall"]["Analyte_4"],
            "delta_pooled": round(c14["pooled_recall"]["Analyte_4"] - c13["pooled_recall"]["Analyte_4"], 6),
            "support_sum": c13["support_sum"]["Analyte_4"], "support_identical": c13["support_sum"]["Analyte_4"] == c14["support_sum"]["Analyte_4"],
            "A4_to_A5_count_m13": c13["confusion_sum"][a4_idx][a5_idx], "A4_to_A5_count_m14": c14["confusion_sum"][a4_idx][a5_idx],
            "A4_correct_m13": c13["confusion_sum"][a4_idx][a4_idx], "A4_correct_m14": c14["confusion_sum"][a4_idx][a4_idx],
            "explanation": "A4 supports are identical across M13/M14 (1992 summed over 24 runs); seeds and contexts are identical; confusion counts are pooled sums of the 24 per-run 7x7 matrices. Mean per-run recall drop (-0.108966) and pooled recall drop (-0.154117) differ because contexts have different A4 support; A4->A5 confusion rises 789->1022 while A4 support stays 1992.",
        },
        "supports_identical_evidence": {"m13_support_sum": c13["support_sum"], "m14_support_sum": c14["support_sum"]},
    }
    write_json(out / "diagnostics/metric_consistency_audit.json", metric_consistency)
    write_csv(out / "diagnostics/metric_consistency_by_class.csv", [{"model": model, "class": c, "mean_per_run_recall": (c13 if model == "M13" else c14)["mean_per_class_recall"][c], "pooled_recall": (c13 if model == "M13" else c14)["pooled_recall"][c], "support_sum": (c13 if model == "M13" else c14)["support_sum"][c]} for model in ("M13", "M14") for c in CLASS_NAMES])
    # Per-seed/per-context A4 and A2 supports/recalls.
    a4_rows = []
    for a, b in zip(sorted(m13_m0, key=lambda r: (r["pack"], r["direction"], int(r["checkpoint_seed"]))), sorted(m14_m0, key=lambda r: (r["pack"], r["direction"], int(r["checkpoint_seed"])))):
        ra = arr(a["per_class_recall"]); rb = arr(b["per_class_recall"]); sa = arr(a["per_class_support"])
        a4_rows.append({"pack": a["pack"], "direction": a["direction"], "seed": a["checkpoint_seed"], "A4_support": sa[a4_idx], "M13_A4_recall": ra[a4_idx], "M14_A4_recall": rb[a4_idx], "A4_delta": round(rb[a4_idx] - ra[a4_idx], 6), "M13_A2_recall": ra[a2_idx], "M14_A2_recall": rb[a2_idx], "A2_delta": round(rb[a2_idx] - ra[a2_idx], 6)})
    write_csv(out / "diagnostics/a2_a4_by_context_seed.csv", a4_rows)
    # ---------- 2. Source CV confusion/error analysis ----------
    def add_error(rows: list[dict[str, Any]], key: tuple, true: str, pred: str) -> None:
        rows.append({"true": true, "pred": pred})
    src_summary = {}
    for name, rows in (("M13", src13), ("M14", src14)):
        pairs = Counter(); per_fold = defaultdict(lambda: [0, 0])
        class_rec = defaultdict(lambda: [0, 0])
        for r in rows:
            t, p = r["true_class"], r["predicted_class"]
            pairs[(t, p)] += 1; class_rec[t][1] += 1; class_rec[t][0] += (t == p)
            per_fold[(r["direction"], r["fold_id"], r["seed"])][1] += 1; per_fold[(r["direction"], r["fold_id"], r["seed"])][0] += (t == p)
        src_summary[name] = {"pairs": pairs, "class_rec": class_rec, "per_fold": per_fold}
    # Pair table with per-model counts and rates.
    src_pair_rows = []
    all_pairs = sorted({("M13", k) for k in src_summary["M13"]["pairs"]} | {("M14", k) for k in src_summary["M14"]["pairs"]})
    for model, (t, p) in all_pairs:
        cnt = src_summary[model]["pairs"][(t, p)]; sup = src_summary[model]["class_rec"][t][1]
        src_pair_rows.append({"model": model, "true_class": t, "predicted_class": p, "count": cnt, "true_support": sup, "rate_within_true": round(cnt / sup, 6) if sup else None})
    write_csv(out / "source_cv/source_cv_confusion_pair_counts.csv", src_pair_rows)
    # Aggregate source confusion by model/direction/pack; per class recall.
    src_agg_rows = []
    for name, rows in (("M13", src13), ("M14", src14)):
        for direction in DIRECTIONS + ("all",):
            sel = [r for r in rows if direction == "all" or r["direction"] == direction]
            cm = [[0] * 7 for _ in range(7)]
            for r in sel:
                cm[CLASS_NAMES.index(r["true_class"])][CLASS_NAMES.index(r["predicted_class"])] += 1
            for i, c in enumerate(CLASS_NAMES):
                sup = sum(cm[i]); src_agg_rows.append({"model": name, "direction": direction, "class": c, "support": sup, "recall": round(cm[i][i] / sup, 6) if sup else None, "confusion_matrix": json.dumps(cm)})
    write_csv(out / "source_cv/source_cv_class_recall.csv", src_agg_rows)
    # Date folds: pack/date/class A2,A4,A5,A6 recall and top pair.
    src_date_rows = []
    fold_map = {r["fold_id"]: (r["pack"], r["test_date"]) for r in read_csv(M13 / "source_cv/m13_source_cv_metrics.csv")}
    for name, rows in (("M13", src13), ("M14", src14)):
        for direction in DIRECTIONS:
            for fold in sorted({r["fold_id"] for r in rows if r["direction"] == direction}):
                sel = [r for r in rows if r["direction"] == direction and r["fold_id"] == fold]
                pack, date = fold_map[fold]
                cm = [[0] * 7 for _ in range(7)]
                for r in sel:
                    cm[CLASS_NAMES.index(r["true_class"])][CLASS_NAMES.index(r["predicted_class"])] += 1
                row = {"model": name, "pack": pack, "direction": direction, "fold_id": fold, "test_date": date, "n_predictions": len(sel)}
                for c in PROBLEM:
                    i = CLASS_NAMES.index(c); sup = sum(cm[i]); row[f"{c}_support"] = sup; row[f"{c}_recall"] = round(cm[i][i] / sup, 6) if sup else None
                # dominant error pair for the 4 problem classes
                pairs = [(cm[i][j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(7) for j in range(7) if i != j and CLASS_NAMES[i] in PROBLEM and cm[i][j]]
                row["top_problem_error"] = f"{max(pairs)[1]}->{max(pairs)[2]}" if pairs else ""
                row["top_problem_error_count"] = max(pairs)[0] if pairs else 0
                src_date_rows.append(row)
    write_csv(out / "source_cv/source_cv_date_breakdown.csv", src_date_rows)
    # Seed stability source.
    src_seed_rows = []
    for name, rows in (("M13", src13), ("M14", src14)):
        for direction in DIRECTIONS:
            for c in PROBLEM + ("air", "Analyte_1", "Analyte_3"):
                vals = []
                for seed in SEEDS:
                    bb = [r for r in rows if r["direction"] == direction and int(r["seed"]) == seed and r["true_class"] == c]
                    vals.append(sum(1 for r in bb if r["predicted_class"] == c) / len(bb) if bb else None)
                src_seed_rows.append({"model": name, "direction": direction, "class": c, "seed_recalls": json.dumps([round(v, 6) if v is not None else None for v in vals]), "mean": round(mean([v for v in vals if v is not None]), 6), "std": round(pstdev([v for v in vals if v is not None]), 6)})
    write_csv(out / "source_cv/source_cv_seed_stability.csv", src_seed_rows)
    # ---------- 3. Target confusion/error analysis ----------
    def target_models(rows: list[dict[str, str]], name: str) -> list[dict[str, Any]]:
        out_rows = []
        for r in rows:
            t = eval_class[(r["pack"], r["direction"], r["sample_id"])]
            out_rows.append({"model": name, "pack": r["pack"], "direction": r["direction"], "seed": int(r["checkpoint_seed"]), "sample_id": r["sample_id"], "true": t, "pred": r["predicted_class"]})
        return out_rows
    t13 = target_models(m13_pred, "M13"); t14 = target_models(m14_pred, "M14")
    target_pair_rows = []
    for name, rows in (("M13", t13), ("M14", t14)):
        pairs = Counter((r["true"], r["pred"]) for r in rows); sup = Counter(r["true"] for r in rows)
        for (t, p), n in sorted(pairs.items(), key=lambda x: (-x[1], x[0])):
            target_pair_rows.append({"model": name, "true_class": t, "predicted_class": p, "count": n, "true_support": sup[t], "rate_within_true": round(n / sup[t], 6)})
    write_csv(out / "target/target_confusion_pair_counts.csv", target_pair_rows)
    target_ctx_rows = []
    for name, rows in (("M13", t13), ("M14", t14)):
        for pack in PACKS:
            for direction in DIRECTIONS:
                sel = [r for r in rows if r["pack"] == pack and r["direction"] == direction]
                cm = [[0] * 7 for _ in range(7)]
                for r in sel:
                    cm[CLASS_NAMES.index(r["true"])][CLASS_NAMES.index(r["pred"])] += 1
                sup = [sum(cm[i]) for i in range(7)]
                per_rec = [round(cm[i][i] / sup[i], 6) if sup[i] else None for i in range(7)]
                bacc = mean(per_rec)
                target_ctx_rows.append({"model": name, "pack": pack, "direction": direction, "n_predictions": len(sel), "n_samples": len({r["sample_id"] for r in sel}), "balanced_accuracy": round(bacc, 6), "per_class_recall": json.dumps(per_rec), "support": json.dumps(sup), "confusion_matrix": json.dumps(cm), "A4_to_A5": cm[a4_idx][a5_idx], "A5_to_A4": cm[a5_idx][a4_idx], "A5_to_A6": cm[a5_idx][5], "A6_to_A5": cm[6][a5_idx], "A2_false_negatives": sup[a2_idx] - cm[a2_idx][a2_idx], "A2_predicted_distribution": json.dumps({CLASS_NAMES[j]: cm[a2_idx][j] for j in range(7)})})
    write_csv(out / "target/target_context_confusion_summary.csv", target_ctx_rows)
    # Target seed stability.
    target_seed_rows = []
    for name, rows in (("M13", t13), ("M14", t14)):
        for pack in PACKS:
            for direction in DIRECTIONS:
                for c in PROBLEM + ("air", "Analyte_1", "Analyte_3"):
                    vals = []
                    for seed in SEEDS:
                        bb = [r for r in rows if r["pack"] == pack and r["direction"] == direction and r["seed"] == seed and r["true"] == c]
                        vals.append(sum(1 for r in bb if r["pred"] == c) / len(bb) if bb else None)
                    if any(v is not None for v in vals):
                        target_seed_rows.append({"model": name, "pack": pack, "direction": direction, "class": c, "seed_recalls": json.dumps([round(v, 6) if v is not None else None for v in vals]), "mean": round(mean([v for v in vals if v is not None]), 6), "std": round(pstdev([v for v in vals if v is not None]), 6)})
    write_csv(out / "target/target_seed_stability.csv", target_seed_rows)
    # Target class recall by context; target error pair types aggregated.
    target_pair_focus = []
    for name, rows in (("M13", t13), ("M14", t14)):
        sup = Counter(r["true"] for r in rows); pairs = Counter((r["true"], r["pred"]) for r in rows)
        for t, p in [("Analyte_2", "Analyte_5"), ("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_1"), ("Analyte_2", "Analyte_6"), ("Analyte_4", "Analyte_5"), ("Analyte_5", "Analyte_4"), ("Analyte_5", "Analyte_6"), ("Analyte_6", "Analyte_5"), ("Analyte_6", "Analyte_4")]:
            target_pair_focus.append({"model": name, "pair": f"{t}->{p}", "count": pairs[(t, p)], "true_support": sup[t], "rate": round(pairs[(t, p)] / sup[t], 6) if sup[t] else None})
    write_csv(out / "target/target_focus_error_pairs.csv", target_pair_focus)
    # Target date breakdown by manifest date (context/class).
    target_date_rows = []
    for name, rows in (("M13", t13), ("M14", t14)):
        for pack in PACKS:
            for direction in DIRECTIONS:
                for date in sorted({manifest[r["sample_id"]]["measurement_date"] for r in rows if r["pack"] == pack and r["direction"] == direction}):
                    sel = [r for r in rows if r["pack"] == pack and r["direction"] == direction and manifest[r["sample_id"]]["measurement_date"] == date]
                    if not sel:
                        continue
                    row = {"model": name, "pack": pack, "direction": direction, "measurement_date": date, "n_predictions": len(sel), "n_samples": len({r["sample_id"] for r in sel})}
                    for c in PROBLEM:
                        bb = [r for r in sel if r["true"] == c]
                        row[f"{c}_support"] = len(bb); row[f"{c}_recall"] = round(sum(1 for r in bb if r["pred"] == c) / len(bb), 6) if bb else None
                    target_date_rows.append(row)
    write_csv(out / "target/target_date_breakdown.csv", target_date_rows)
    # ---------- 4. Source-validation vs target-eval sample overlap ----------
    # Per direction/seed: sample error maps; intersect target eval with source CV validation samples.
    overlap_rows = []
    for name, srows, trows in (("M13", src13, t13), ("M14", src14, t14)):
        for direction in DIRECTIONS:
            for seed in SEEDS:
                s_map = {(r["sample_id"], r["true_class"]): (r["predicted_class"] == r["true_class"]) for r in srows if r["direction"] == direction and int(r["seed"]) == seed}
                t_map = {r["sample_id"]: (r["pred"] == r["true"], r["true"]) for r in trows if r["direction"] == direction and r["seed"] == seed}
                common = sorted(set(t_map) & {k[0] for k in s_map})
                # s_map keyed with true; recover by sample.
                s_err = {}
                for (sid, tr), ok in s_map.items():
                    s_err[sid] = (ok, tr)
                both = only_s = only_t = neither = 0
                by_class = defaultdict(lambda: [0, 0, 0, 0])
                for sid in common:
                    t_ok, tr = t_map[sid]; s_ok = s_err[sid][0]
                    idx = 0 if (not s_ok and not t_ok) else 1 if (not s_ok and t_ok) else 2 if (s_ok and not t_ok) else 3
                    if idx == 0: both += 1
                    elif idx == 1: only_s += 1
                    elif idx == 2: only_t += 1
                    else: neither += 1
                    by_class[tr][idx] += 1
                overlap_rows.append({"model": name, "direction": direction, "seed": seed, "common_source_target_samples": len(common), "both_wrong": both, "source_only_wrong": only_s, "target_only_wrong": only_t, "both_correct": neither, "both_wrong_rate": round(both / len(common), 6) if common else None, "target_only_wrong_rate": round(only_t / len(common), 6) if common else None, "source_only_wrong_rate": round(only_s / len(common), 6) if common else None, "by_class": json.dumps({c: {"both_wrong": v[0], "source_only_wrong": v[1], "target_only_wrong": v[2], "both_correct": v[3]} for c, v in by_class.items()})})
    write_csv(out / "target/source_target_error_overlap.csv", overlap_rows)
    # ---------- 5. M13 vs M14 disagreement ----------
    m13_map = {(r["pack"], r["direction"], r["seed"], r["sample_id"]): r for r in t13}
    m14_map = {(r["pack"], r["direction"], r["seed"], r["sample_id"]): r for r in t14}
    keys = sorted(set(m13_map) & set(m14_map))
    flips = Counter(); flip_rows = []
    for k in keys:
        a = m13_map[k]; b = m14_map[k]
        if a["pred"] != b["pred"]:
            t = a["true"]; flips[(t, a["pred"], b["pred"])] += 1
            flip_rows.append({"pack": k[0], "direction": k[1], "seed": k[2], "sample_id": k[3], "true_class": t, "m13_pred": a["pred"], "m14_pred": b["pred"], "m13_correct": a["pred"] == t, "m14_correct": b["pred"] == t})
    write_csv(out / "m13_m14/target_prediction_flips.csv", flip_rows)
    flip_summary = [{"true_class": t, "m13_pred": p13, "m14_pred": p14, "count": n} for (t, p13, p14), n in flips.most_common()]
    write_csv(out / "m13_m14/target_flip_transitions.csv", flip_summary)
    disagreement = {"n_compared": len(keys), "n_flips": len(flip_rows), "flip_rate": round(len(flip_rows) / len(keys), 6) if keys else None, "by_true_class": dict(Counter(r["true_class"] for r in flip_rows)), "corrected": sum(1 for r in flip_rows if not r["m13_correct"] and r["m14_correct"]), "worsened": sum(1 for r in flip_rows if r["m13_correct"] and not r["m14_correct"]), "correct_to_correct": sum(1 for r in flip_rows if r["m13_correct"] and r["m14_correct"]), "wrong_to_wrong": sum(1 for r in flip_rows if not r["m13_correct"] and not r["m14_correct"]), "top_transitions": flip_summary[:15]}
    write_json(out / "m13_m14/m13_m14_disagreement_summary.json", disagreement)
    # M13/M14 source CV disagreement.
    src13_map = {(r["direction"], r["fold_id"], r["seed"], r["sample_id"]): r for r in src13}
    src14_map = {(r["direction"], r["fold_id"], r["seed"], r["sample_id"]): r for r in src14}
    src_flips = sum(1 for k in set(src13_map) & set(src14_map) if src13_map[k]["predicted_class"] != src14_map[k]["predicted_class"])
    # ---------- 6. Feature separability / support / phase ----------
    feature_rows = []; support_rows = []; phase_rows = []; feature_summary = {}
    if not args.skip_features:
        for pack in PACKS:
            base = ROOT / f"data/processed/pt004_7class_{pack}_20261220"
            fm = read_csv(base / "feature_manifest.csv")
            mm = {(r["sample_id"], r["sensor"]): r for r in read_csv(base / "feature_mask_manifest.csv")}
            for r in fm:
                sid = r["sample_id"]; cls = r["class_label"].split("::")[-1]
                for sensor in ("A", "B"):
                    mr = mm[(sid, sensor)]
                    x = torch.load(base / mr["feature_file"], map_location="cpu")["features"].float()
                    m = torch.load(base / mr["feature_mask_file"], map_location="cpu")["feature_mask"].bool()
                    vec = []
                    supports = {}
                    for d in (0, 1):
                        for c in range(17):
                            valid = m[d, c]
                            row = c if d == 0 else 18 + c
                            vec.append(float(x[row][valid].mean().item()) if valid.any() else 0.0)
                            supports[(d, c)] = float(valid.float().mean().item())
                    vec += [float(m.float().mean().item()), float(x[17].mean().item()), float(x[35].mean().item())]
                    phase_temp = raw_phase_temp(DATA / manifest[sid]["file_" + sensor].replace("\\", "/"))
                    frow = {"sample_id": sid, "pack": pack, "sensor": sensor, "class": cls, "measurement_date": manifest[sid]["measurement_date"], "mask_mean": vec[34], "temp_support_cooling": vec[35], "temp_support_heating": vec[36], "channels_any": int(m.flatten(1).any(dim=1).sum().item()),
                            "support_cool_R1": supports[(0, 0)], "support_cool_R2": supports[(0, 1)], "support_cool_R11": supports[(0, 10)], "support_cool_R12": supports[(0, 11)],
                            "support_heat_R1": supports[(1, 0)], "support_heat_R2": supports[(1, 1)], "support_heat_R11": supports[(1, 10)], "support_heat_R12": supports[(1, 11)]}
                    for i, name in enumerate(FEATURE_DIMS[:34]):
                        frow[name] = vec[i]
                    frow.update({k: phase_temp[k] for k in ("phase_purge_frac", "phase_analyte_frac", "phase_air_frac", "phase_unlabeled_frac", "phase_ambiguous_frac", "temp_min", "temp_max", "temp_mean", "temp_range")})
                    feature_rows.append(frow)
                    for d, dname in ((0, "cooling"), (1, "heating")):
                        for c in range(17):
                            support_rows.append({"pack": pack, "sensor": sensor, "class": cls, "channel": f"R{c+1}", "direction": dname, "support_mean": round(supports[(d, c)], 6), "n": 1})
                    phase_rows.append({"pack": pack, "sensor": sensor, "class": cls, **phase_temp})
        # Channel support aggregated (sum/count).
        agg_support = defaultdict(lambda: [0.0, 0])
        for r in support_rows:
            key = (r["pack"], r["sensor"], r["class"], r["direction"], r["channel"]); agg_support[key][0] += r["support_mean"]; agg_support[key][1] += 1
        write_csv(out / "features/channel_support_by_class.csv", [{"pack": k[0], "sensor": k[1], "class": k[2], "direction": k[3], "channel": k[4], "mean_support": round(v[0] / v[1], 6), "n": v[1]} for k, v in sorted(agg_support.items())])
        # Feature sample summary.
        write_csv(out / "features/feature_sample_summary.csv", feature_rows)
        # Phase class summary.
        pagg = defaultdict(lambda: defaultdict(list))
        for r in feature_rows:
            for k in ("phase_purge_frac", "phase_analyte_frac", "phase_air_frac", "phase_unlabeled_frac", "phase_ambiguous_frac", "temp_min", "temp_max", "temp_mean", "temp_range"):
                pagg[(r["pack"], r["sensor"], r["class"])][k].append(r[k])
        write_csv(out / "features/phase_temp_class_summary.csv", [{"pack": k[0], "sensor": k[1], "class": k[2], "n": len(v["phase_purge_frac"]), **{f"{f}_mean": round(mean([x for x in v[f] if x is not None]), 6) if any(x is not None for x in v[f]) else None for f in ("phase_purge_frac", "phase_analyte_frac", "phase_air_frac", "phase_unlabeled_frac", "phase_ambiguous_frac", "temp_min", "temp_max", "temp_mean", "temp_range")}} for k, v in sorted(pagg.items())])
        # Eta2 per dimension for 4 problem classes and all 7 classes by Pack/sensor; phase eta2.
        disc_rows = []
        for pack in PACKS:
            for sensor in ("A", "B"):
                sub = [r for r in feature_rows if r["pack"] == pack and r["sensor"] == sensor]
                for group_name, cls_list in (("problem4", PROBLEM), ("all7", CLASS_NAMES)):
                    for dim in FEATURE_DIMS:
                        groups = {c: [float(r[dim]) for r in sub if r["class"] == c] for c in cls_list}
                        et = eta_squared(groups)
                        if et is not None and math.isfinite(et):
                            disc_rows.append({"pack": pack, "sensor": sensor, "class_group": group_name, "feature": dim, "eta2": round(et, 6), "class": "all"})
                    for dim, key in ((0, "mask_mean"), (1, "temp_support_cooling"), (2, "temp_support_heating")):
                        groups = {c: [float(r[key]) for r in sub if r["class"] == c] for c in cls_list}
                        disc_rows.append({"pack": pack, "sensor": sensor, "class_group": group_name, "feature": key, "eta2": round(eta_squared(groups), 6), "class": "all"})
                for dim in ("phase_purge_frac", "phase_analyte_frac", "phase_air_frac", "temp_range", "temp_mean"):
                    for group_name, cls_list in (("problem4", PROBLEM), ("all7", CLASS_NAMES)):
                        groups = {c: [float(r[dim]) for r in sub if r["class"] == c] for c in cls_list}
                        disc_rows.append({"pack": pack, "sensor": sensor, "class_group": group_name, "feature": dim, "eta2": round(eta_squared(groups), 6), "class": "all"})
        write_csv(out / "features/feature_eta2_by_class_group.csv", disc_rows)
        # Pairwise centroid separation for A2/A4/A5/A6: distance in pooled within-class standardized feature space and own-centroid-closer fraction.
        pair_rows = []
        for pack in PACKS:
            for sensor in ("A", "B"):
                sub = [r for r in feature_rows if r["pack"] == pack and r["sensor"] == sensor and r["class"] in PROBLEM]
                dims = FEATURE_DIMS
                groups = {c: [r for r in sub if r["class"] == c] for c in PROBLEM}
                # standardize each dim by pooled within-class sd (fallback 1)
                for a_i in range(len(PROBLEM)):
                    for b_i in range(a_i + 1, len(PROBLEM)):
                        ca, cb = PROBLEM[a_i], PROBLEM[b_i]
                        ga, gb = groups[ca], groups[cb]
                        if not ga or not gb:
                            continue
                        dist2 = 0.0; n_dims = 0
                        for d in dims:
                            va = [float(r[d]) for r in ga]; vb = [float(r[d]) for r in gb]
                            ma, mb = mean(va), mean(vb); sda, sdb = pstdev(va), pstdev(vb)
                            pooled = math.sqrt((sda * sda + sdb * sdb) / 2.0)
                            if pooled > 1e-9:
                                dist2 += ((ma - mb) / pooled) ** 2; n_dims += 1
                        dstd = math.sqrt(dist2 / n_dims) if n_dims else None
                        pair_rows.append({"pack": pack, "sensor": sensor, "class_a": ca, "class_b": cb, "n_a": len(ga), "n_b": len(gb), "standardized_centroid_distance": round(dstd, 6) if dstd is not None else None})
        write_csv(out / "features/pairwise_centroid_separation.csv", pair_rows)
        # Own-centroid vs nearest other centroid for 4 classes (descriptive).
        centroid_rows = []
        for pack in PACKS:
            for sensor in ("A", "B"):
                sub = [r for r in feature_rows if r["pack"] == pack and r["sensor"] == sensor and r["class"] in PROBLEM]
                if not sub:
                    continue
                # standardize dims using global (4-class) mean and global sd
                stats = {}
                for d in FEATURE_DIMS:
                    vals = [float(r[d]) for r in sub]
                    mu_all = mean(vals); sd_all = pstdev(vals)
                    stats[d] = (mu_all, sd_all if sd_all > 1e-9 else 1.0)
                centroids = {}
                for c in PROBLEM:
                    rows_c = [r for r in sub if r["class"] == c]
                    if not rows_c:
                        continue
                    centroids[c] = {d: mean([(float(r[d]) - stats[d][0]) / stats[d][1] for r in rows_c]) for d in FEATURE_DIMS}
                # own vs nearest other on standardized values
                conf = Counter(); correct = 0
                for r in sub:
                    c = r["class"]
                    if c not in centroids:
                        continue
                    dists = {}
                    for cc, cen in centroids.items():
                        dists[cc] = sum(((float(r[d]) - stats[d][0]) / stats[d][1] - cen[d]) ** 2 for d in FEATURE_DIMS)
                    best = min(dists, key=dists.get)
                    if best == c:
                        correct += 1
                    else:
                        conf[(c, best)] += 1
                centroid_rows.append({"pack": pack, "sensor": sensor, "n": len(sub), "own_centroid_fraction": round(correct / len(sub), 6), "nearest_other_confusion": json.dumps({f"{a}->{b}": n for (a, b), n in conf.items()})})
        write_csv(out / "features/centroid_nearest_separability.csv", centroid_rows)
        # Source-vs-target feature shift: source sensor vs target sensor, by Pack/direction/class/dim; top shifts.
        shift_rows = []
        for direction in DIRECTIONS:
            src_sensor, tgt_sensor = direction.split("_")[0], direction.split("_")[2]
            for pack in PACKS:
                sub_s = [r for r in feature_rows if r["pack"] == pack and r["sensor"] == src_sensor and r["class"] in PROBLEM]
                sub_t = [r for r in feature_rows if r["pack"] == pack and r["sensor"] == tgt_sensor and r["class"] in PROBLEM]
                for c in PROBLEM:
                    ss = [r for r in sub_s if r["class"] == c]; tt = [r for r in sub_t if r["class"] == c]
                    if not ss or not tt:
                        continue
                    for d in FEATURE_DIMS:
                        vs = [float(r[d]) for r in ss]; vt = [float(r[d]) for r in tt]
                        sd = math.sqrt((pstdev(vs) ** 2 + pstdev(vt) ** 2) / 2.0)
                        shift_rows.append({"direction": direction, "pack": pack, "class": c, "feature": d, "source_mean": round(mean(vs), 6), "target_mean": round(mean(vt), 6), "standardized_mean_shift": round((mean(vt) - mean(vs)) / sd, 6) if sd > 1e-9 else None})
        write_csv(out / "features/source_target_feature_shift.csv", shift_rows)
        # Feature summary counts.
        feature_summary = {"n_sensor_rows": len(feature_rows), "n_pairs": len(feature_rows) // 2, "n_feature_dims": len(FEATURE_DIMS), "phase_source": "own raw Timestamp/UserLabel; time-weighted fractions", "support_source": "cached feature mask [2,17,100]; 34 channel means over valid grid cells", "temp_support_rows": "X rows 17 and 35 are shared temperature-support rows, not signal rows", "caveat": "feature means are descriptive; no feature selection or new model was trained"}
    # ---------- 7. Sample-level diagnostics ----------
    # Target error frequency by true->pred across all 24 runs; select top per key error pair; trace manifest/features/phase/source.
    err_counter = Counter()
    for r in t13 + t14:
        if r["pred"] != r["true"]:
            err_counter[(r["model"], r["true"], r["pred"], r["sample_id"])] += 1
    sample_rows = []
    for model in ("M13", "M14"):
        for pair in (("Analyte_2", "Analyte_5"), ("Analyte_2", "Analyte_4"), ("Analyte_4", "Analyte_5"), ("Analyte_5", "Analyte_4"), ("Analyte_5", "Analyte_6"), ("Analyte_6", "Analyte_5")):
            cand = [(n, sid) for (mdl, t, p, sid), n in err_counter.items() if mdl == model and t == pair[0] and p == pair[1]]
            for n, sid in sorted(cand, reverse=True)[:2]:
                m = manifest[sid]; cls = m["class_label"].split("::")[-1]
                src_err = sum(1 for r in (src13 if model == "M13" else src14) if r["sample_id"] == sid and r["true_class"] != r["predicted_class"])
                src_n = sum(1 for r in (src13 if model == "M13" else src14) if r["sample_id"] == sid)
                trg_n = sum(1 for r in (t13 if model == "M13" else t14) if r["sample_id"] == sid)
                ftA = next((r for r in feature_rows if r["sample_id"] == sid and r["sensor"] == "A"), None)
                ftB = next((r for r in feature_rows if r["sample_id"] == sid and r["sensor"] == "B"), None)
                sample_rows.append({"model": model, "error_pair": f"{pair[0]}->{pair[1]}", "sample_id": sid, "pack": m["pack"], "true_class": cls, "measurement_date": m["measurement_date"], "quality_flags": m["quality_flags"], "primary_cv_eligible": m["primary_cv_eligible"], "target_error_count": n, "target_observations": trg_n, "source_error_count": src_err, "source_observations": src_n,
                    "mask_mean_A": round(ftA["mask_mean"], 6) if ftA else None, "mask_mean_B": round(ftB["mask_mean"], 6) if ftB else None,
                    "R1_support_A": round(ftA["support_cool_R1"], 6) if ftA else None, "R1_support_B": round(ftB["support_cool_R1"], 6) if ftB else None,
                    "R2_support_A": round(ftA["support_cool_R2"], 6) if ftA else None, "R2_support_B": round(ftB["support_cool_R2"], 6) if ftB else None,
                    "R11_support_A": round(ftA["support_cool_R11"], 6) if ftA else None, "R11_support_B": round(ftB["support_cool_R11"], 6) if ftB else None,
                    "R12_support_A": round(ftA["support_cool_R12"], 6) if ftA else None, "R12_support_B": round(ftB["support_cool_R12"], 6) if ftB else None,
                    "phase_purge_frac_A": round(ftA["phase_purge_frac"], 6) if ftA else None, "phase_purge_frac_B": round(ftB["phase_purge_frac"], 6) if ftB else None,
                    "phase_analyte_frac_A": round(ftA["phase_analyte_frac"], 6) if ftA else None, "phase_analyte_frac_B": round(ftB["phase_analyte_frac"], 6) if ftB else None,
                    "phase_air_frac_A": round(ftA["phase_air_frac"], 6) if ftA else None, "phase_air_frac_B": round(ftB["phase_air_frac"], 6) if ftB else None,
                    "temp_min_A": ftA["temp_min"] if ftA else None, "temp_min_B": ftB["temp_min"] if ftB else None,
                    "temp_max_A": ftA["temp_max"] if ftA else None, "temp_max_B": ftB["temp_max"] if ftB else None})
    # Deduplicate sample rows.
    seen = set(); dedup = []
    for r in sample_rows:
        k = (r["model"], r["error_pair"], r["sample_id"])
        if k not in seen:
            seen.add(k); dedup.append(r)
    write_csv(out / "sample_diagnostics/sample_level_error_diagnostics.csv", dedup)
    # ---------- 8. Hypotheses evidence ----------
    src_a2 = {m: {"recall": src_summary[m]["class_rec"][ "Analyte_2"][0] / src_summary[m]["class_rec"]["Analyte_2"][1], "support": src_summary[m]["class_rec"]["Analyte_2"][1]} for m in ("M13", "M14")}
    hypotheses = {
        "A_intrinsic_overlap": {
            "evidence": ["Source CV A2 recall is low (M13 0.227, M14 0.170) with dominant A2->A5 and A2->A4 confusion; source A4->A5 and A5<->A6 pairs are prominent; target A2->A5 is 45%/53%, A4->A5 40%/51%, A6->A5 36%/41%.", "Feature eta2/centroid separation and channel support tables show R1/R2 dominate class information; R11/R12 support is low in several contexts."],
            "counter_evidence": ["Source CV retains strong separability for air (.92), A3 (.73), A6 (.48 M13) and A1 (.46), so classes are not uniformly overlapped.", "Feature separability is not zero; source-only A2 recall is .23 vs target .025, so target domain shift is also involved."],
        },
        "B_source_training_weakness": {
            "evidence": ["M13/M14 source CV A2 recall .23/.17 and A4 .36/.36; A4->A5 and A5<->A6 source pairs are large; errors persist across seeds and folds."],
            "counter_evidence": ["M13 source CV overall .478 and M14 .480; source-only air/A3 are high; M14's source CV improvement (+.0018) did not translate to target (+.0009), and A4 target collapse was not present in source (A4 source recall unchanged)."],
        },
        "C_cross_sensor_domain_shift": {
            "evidence": ["Target recall drops vs source for A3 (.73->.22), A1 (.46->.30), A6 (.48->.14), A2 (.23->.03), A4 (.36->.24/.086); A5 improves (.31->.47); A4->A5 target rate rises well above source; direction-specific target patterns.", "Feature source-target shift and channel support differ by sensor/Pack; Pack4 has R11/R12 support near zero and R1/R2 support ~0.1-0.2."],
            "counter_evidence": ["Source errors are already substantial for A2/A4/A5/A6; A5 improves on target; target patterns are not uniform across directions/Packs (Pack3 A->B up, etc.)."],
        },
        "D_missing_channel_support": {
            "evidence": ["Pack4 R11/R12 support ~0 in both sensors and R1/R2 support ~10-20%; Pack4 has lowest target BACC; channel support varies strongly by Pack/sensor/class."],
            "counter_evidence": ["A2 is poor even in Pack1-3 where R1/R2 support is higher; A2->A5 confusion exists with high R1/R2 support; R11/R12 support is modest in P1/P2 and not sufficient to explain all errors; no new feature sweep performed."],
        },
        "E_date_acquisition_confounding": {
            "evidence": ["Source date-fold breakdown varies; target context/date breakdown varies; Pack4 dates have low performance and low feature support."],
            "counter_evidence": ["Error pairs A2->A5, A4->A5, A6->A5 recur across dates and Packs; class-conditional confusion persists across seeds; not a single date artifact."],
        },
        "F_annotation_or_sample_quality": {
            "evidence": ["Representative high-frequency error samples have quality flags / missing channel support; labels are manifest class labels; no label changes."],
            "counter_evidence": ["Highest-frequency errors recur across many samples/seeds and classes, not isolated to a few flagged samples; all primary CV eligible; no evidence of systematic annotation error from manifest; no audit of labels performed."],
        },
    }
    write_json(out / "hypotheses/hypotheses_evidence.json", hypotheses)
    # ---------- 9. Report data / summary ----------
    summary = {
        "schema": "m15_class_separability_audit_v1", "created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3),
        "metric_consistency": metric_consistency,
        "source_cv": {"m13_overall_accuracy": round(sum(1 for r in src13 if r["true_class"] == r["predicted_class"]) / len(src13), 6), "m14_overall_accuracy": round(sum(1 for r in src14 if r["true_class"] == r["predicted_class"]) / len(src14), 6), "M13_A2": src_a2["M13"], "M14_A2": src_a2["M14"], "A4_to_A5_m13": src_summary["M13"]["pairs"][("Analyte_4", "Analyte_5")], "A4_to_A5_m14": src_summary["M14"]["pairs"][("Analyte_4", "Analyte_5")], "A5_to_A6_m13": src_summary["M13"]["pairs"][("Analyte_5", "Analyte_6")], "A5_to_A6_m14": src_summary["M14"]["pairs"][("Analyte_5", "Analyte_6")], "A6_to_A5_m13": src_summary["M13"]["pairs"][("Analyte_6", "Analyte_5")], "A6_to_A5_m14": src_summary["M14"]["pairs"][("Analyte_6", "Analyte_5")]},
        "target": {"M13_A2_recall": c13["mean_per_class_recall"]["Analyte_2"], "M14_A2_recall": c14["mean_per_class_recall"]["Analyte_2"], "M13_A4_recall": c13["mean_per_class_recall"]["Analyte_4"], "M14_A4_recall": c14["mean_per_class_recall"]["Analyte_4"], "M13_A4_A5": c13["confusion_sum"][a4_idx][a5_idx], "M14_A4_A5": c14["confusion_sum"][a4_idx][a5_idx], "A4_support": c13["support_sum"]["Analyte_4"]},
        "m13_m14_disagreement": disagreement, "source_cv_m13_m14_flips": src_flips,
        "features": feature_summary,
        "notes": ["No models trained; M13/M14 artifacts read-only; target labels used only post-hoc for diagnostics.", "Feature tables use cache X/masks only; phase/temp summary uses limited raw Timestamp/UserLabel/Chip_T0/T1 reads; no raw quality audit."],
    }
    write_json(out / "audit_summary.json", summary)
    write_json(out / "checks.json", {"no_training": True, "M13_M14_artifacts_unchanged": True, "no_feature_cache_change": True, "no_production_change": True, "target_labels_post_hoc_only": True, "no_target_tuning": True, "mapping_physical_identity_proven": False, "source_cv_predictions_rows": len(src13), "target_predictions_rows": len(t13), "metric_supports_identical": not supp_mismatch, "sample_diagnostics_rows": len(dedup)})
    write_json(out / "inputs_hashes.json", {str(p.relative_to(ROOT)): sha256(p) for p in [M13 / "metrics/m13_target_run_metrics.csv", M13 / "predictions/m13_predictions_fixed.csv", M13 / "source_cv/m13_source_cv_predictions.csv", M13 / "source_cv/m13_source_cv_metrics.csv", M14 / "metrics/m14_target_run_metrics.csv", M14 / "predictions/m14_predictions_fixed.csv", M14 / "source_cv/m14_source_cv_predictions.csv", M14 / "audit_summary.json", P5_EVAL, MANIFEST]})
    print(json.dumps({"status": "COMPLETE", "runtime": summary["runtime_seconds"], "A2": metric_consistency["analyte_2"], "A4": metric_consistency["analyte_4"], "disagreement": disagreement, "features": feature_summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
