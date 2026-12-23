#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate 7-class transfer runs for seeds 42/43/44 across all Packs.

Read-only audit. It validates paired/source_only prediction cohort identity,
then summarizes BA and per-class recall. No model fitting or cache access.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SEEDS = (42, 43, 44)
VARIANTS = ("primary_paired", "source_only")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
MODELS = (
    "mask_aware_mlp_7000_128_64_7_gelu",
    "cnn1d_70_32_16_7_gelu",
)
CLASS_NAMES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)


def parse_recall(value: str, pack: str) -> dict[str, float]:
    try:
        raw = ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot parse per_class_recall for {pack}: {value[:120]!r}") from exc
    if not isinstance(raw, dict):
        raise ValueError("per_class_recall must be a dictionary.")
    expected = {f"{pack}::{name}" for name in CLASS_NAMES}
    if set(raw) != expected:
        raise ValueError(f"Per-class recall keys mismatch for {pack}: missing={sorted(expected-set(raw))}, extra={sorted(set(raw)-expected)}")
    result = {str(k): float(v) for k, v in raw.items()}
    if any(not math.isfinite(v) or v < 0 or v > 1 for v in result.values()):
        raise ValueError("Per-class recall contains a non-finite or out-of-range value.")
    return result


def metric_file_for_seed(seed: int, args: argparse.Namespace) -> tuple[Path, Path]:
    if seed == 42:
        return Path(args.seed42_metrics), Path(args.seed42_predictions)
    directory = Path(args.seed43_dir if seed == 43 else args.seed44_dir)
    return directory / "transfer_metrics.csv", directory / "transfer_predictions.csv"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed42-metrics", default="reports/competition_transfer_7class_eval_20261220/transfer_metrics.csv")
    p.add_argument("--seed42-predictions", default="reports/competition_transfer_7class_eval_20261220/transfer_predictions.csv")
    p.add_argument("--seed43-dir", default="reports/p6_allpack_transfer_seed43_20261221")
    p.add_argument("--seed44-dir", default="reports/p6_allpack_transfer_seed44_20261221")
    p.add_argument("--out", default="reports/p6_allpack_transfer_seed_aggregate_20261221")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, Any]] = []
    prediction_groups: dict[tuple[int, str, str, str, str], dict[str, tuple[str, str]]] = {}
    expected_keys = {
        (pack, direction, model, variant)
        for pack in PACKS for direction in DIRECTIONS for model in MODELS for variant in VARIANTS
    }
    source_files: dict[str, dict[str, str]] = {}

    for seed in SEEDS:
        metrics_path, predictions_path = metric_file_for_seed(seed, args)
        print(f"[read] seed={seed} metrics={metrics_path}", flush=True)
        print(f"[read] seed={seed} predictions={predictions_path}", flush=True)
        metrics = read_csv(metrics_path)
        predictions = read_csv(predictions_path)
        source_files[str(seed)] = {"metrics": str(metrics_path), "predictions": str(predictions_path)}

        seen_metric_keys: set[tuple[str, str, str, str]] = set()
        for row in metrics:
            key = (row.get("pack", ""), row.get("direction", ""), row.get("model", ""), row.get("variant", ""))
            if key not in expected_keys:
                continue
            if key in seen_metric_keys:
                raise ValueError(f"Duplicate metric row for seed={seed}, key={key}")
            seen_metric_keys.add(key)
            recall = parse_recall(row["per_class_recall"], row["pack"])
            record = {
                "seed": seed,
                "pack": row["pack"],
                "direction": row["direction"],
                "model": row["model"],
                "variant": row["variant"],
                "n_source_plan": int(row["n_source_plan"]),
                "n_source_loaded": int(row["n_source_loaded"]),
                "n_target": int(row["n_target"]),
                "balanced_accuracy": float(row["balanced_accuracy"]),
                "per_class_recall": recall,
            }
            if not math.isfinite(record["balanced_accuracy"]):
                raise ValueError(f"Non-finite BA in seed={seed}, key={key}")
            metric_rows.append(record)
        if seen_metric_keys != expected_keys:
            raise ValueError(f"Seed {seed}: metric run coverage mismatch; missing={sorted(expected_keys-seen_metric_keys)}")

        seen_pred_keys: set[tuple[str, str, str, str]] = set()
        mutable: dict[tuple[str, str, str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
        for row in predictions:
            key = (row.get("pack", ""), row.get("direction", ""), row.get("model", ""), row.get("variant", ""))
            if key not in expected_keys:
                continue
            sample_id = row.get("sample_id", "")
            truth = row.get("true_class", "")
            pred = row.get("predicted_class", "")
            if not sample_id or not truth or not pred:
                raise ValueError(f"Empty prediction identity/label in seed={seed}, key={key}")
            if truth not in {f"{key[0]}::{name}" for name in CLASS_NAMES} or pred not in {f"{key[0]}::{name}" for name in CLASS_NAMES}:
                raise ValueError(f"Unknown class label in seed={seed}, key={key}, sample={sample_id}")
            if sample_id in mutable[key]:
                raise ValueError(f"Duplicate prediction sample_id in seed={seed}, key={key}: {sample_id}")
            mutable[key][sample_id] = (truth, pred)
        if set(mutable) != expected_keys:
            raise ValueError(f"Seed {seed}: prediction run coverage mismatch; missing={sorted(expected_keys-set(mutable))}")
        for key, data in mutable.items():
            metric = next(r for r in metric_rows if r["seed"] == seed and (r["pack"], r["direction"], r["model"], r["variant"]) == key)
            if len(data) != metric["n_target"]:
                raise ValueError(f"Seed {seed}, {key}: expected {metric['n_target']} target rows, got {len(data)}")
            prediction_groups[(seed, *key)] = data

    # Verify paired/source_only identities within each seed, and stable cohort across seeds.
    cohort_checks = 0
    baseline_truth_maps: dict[tuple[str, str, str], dict[str, str]] = {}
    for pack in PACKS:
        for direction in DIRECTIONS:
            for model in MODELS:
                base_key = (pack, direction, model)
                for seed in SEEDS:
                    paired = prediction_groups[(seed, pack, direction, model, "primary_paired")]
                    source = prediction_groups[(seed, pack, direction, model, "source_only")]
                    if set(paired) != set(source):
                        raise ValueError(f"Target ID mismatch within seed={seed}, key={base_key}")
                    if {k: v[0] for k, v in paired.items()} != {k: v[0] for k, v in source.items()}:
                        raise ValueError(f"Target true-label mismatch within seed={seed}, key={base_key}")
                    truth_map = {k: v[0] for k, v in paired.items()}
                    if base_key not in baseline_truth_maps:
                        baseline_truth_maps[base_key] = truth_map
                    elif truth_map != baseline_truth_maps[base_key]:
                        raise ValueError(f"Target cohort/true-label mismatch across seeds for key={base_key}, seed={seed}")
                    cohort_checks += 1

    by_key = {(r["seed"], r["pack"], r["direction"], r["model"], r["variant"]): r for r in metric_rows}
    delta_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            for model in MODELS:
                deltas=[]
                for seed in SEEDS:
                    paired=by_key[(seed,pack,direction,model,"primary_paired")]
                    source=by_key[(seed,pack,direction,model,"source_only")]
                    delta=source["balanced_accuracy"]-paired["balanced_accuracy"]
                    deltas.append(delta)
                    delta_rows.append({
                        "seed":seed,"pack":pack,"direction":direction,"model":model,
                        "paired_BA":f"{paired['balanced_accuracy']:.9f}",
                        "source_only_BA":f"{source['balanced_accuracy']:.9f}",
                        "delta_BA":f"{delta:.9f}","delta_percentage_points":f"{delta*100:.4f}",
                        "paired_source_n":paired["n_source_loaded"],"source_only_source_n":source["n_source_loaded"],
                        "additional_source_n":source["n_source_loaded"]-paired["n_source_loaded"],
                        "target_n":paired["n_target"],
                    })
                mean_delta=statistics.fmean(deltas)
                sd_delta=statistics.stdev(deltas) if len(deltas)>1 else 0.0
                paired_mean=statistics.fmean(by_key[(seed,pack,direction,model,"primary_paired")]["balanced_accuracy"] for seed in SEEDS)
                source_mean=statistics.fmean(by_key[(seed,pack,direction,model,"source_only")]["balanced_accuracy"] for seed in SEEDS)
                comparison_rows.append({
                    "pack":pack,"direction":direction,"model":model,"n_seeds":len(SEEDS),
                    "paired_BA_mean":f"{paired_mean:.9f}","source_only_BA_mean":f"{source_mean:.9f}",
                    "delta_BA_mean":f"{mean_delta:.9f}","delta_percentage_points_mean":f"{mean_delta*100:.4f}",
                    "delta_BA_sd":f"{sd_delta:.9f}",
                    "source_only_better":sum(d>1e-12 for d in deltas),
                    "tied":sum(abs(d)<=1e-12 for d in deltas),
                    "source_only_worse":sum(d< -1e-12 for d in deltas),
                    "additional_source_n_per_seed":";".join(str(by_key[(seed,pack,direction,model,"source_only")]["n_source_loaded"]-by_key[(seed,pack,direction,model,"primary_paired")]["n_source_loaded"]) for seed in SEEDS),
                })

    class_rows: list[dict[str, Any]] = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            for model in MODELS:
                for class_name in CLASS_NAMES:
                    label=f"{pack}::{class_name}"
                    paired_values=[]; source_values=[]; deltas=[]
                    for seed in SEEDS:
                        paired=by_key[(seed,pack,direction,model,"primary_paired")]["per_class_recall"][label]
                        source=by_key[(seed,pack,direction,model,"source_only")]["per_class_recall"][label]
                        paired_values.append(paired); source_values.append(source); deltas.append(source-paired)
                    class_rows.append({
                        "pack":pack,"direction":direction,"model":model,"true_class":label,"n_seeds":len(SEEDS),
                        "paired_recall_mean":f"{statistics.fmean(paired_values):.9f}",
                        "source_only_recall_mean":f"{statistics.fmean(source_values):.9f}",
                        "delta_recall_mean":f"{statistics.fmean(deltas):.9f}",
                        "delta_recall_percentage_points":f"{statistics.fmean(deltas)*100:.4f}",
                        "delta_recall_sd":f"{(statistics.stdev(deltas) if len(deltas)>1 else 0.0):.9f}",
                        "seeds_improved":sum(d>1e-12 for d in deltas),
                        "seeds_tied":sum(abs(d)<=1e-12 for d in deltas),
                        "seeds_worsened":sum(d< -1e-12 for d in deltas),
                        "seed_deltas_pp":";".join(f"{d*100:.3f}" for d in deltas),
                    })

    write_csv(out/"per_run_metrics.csv", metric_rows, ["seed","pack","direction","model","variant","n_source_plan","n_source_loaded","n_target","balanced_accuracy","per_class_recall"])
    write_csv(out/"paired_vs_source_only_by_seed.csv", delta_rows, ["seed","pack","direction","model","paired_BA","source_only_BA","delta_BA","delta_percentage_points","paired_source_n","source_only_source_n","additional_source_n","target_n"])
    write_csv(out/"aggregate_comparison.csv", comparison_rows, ["pack","direction","model","n_seeds","paired_BA_mean","source_only_BA_mean","delta_BA_mean","delta_percentage_points_mean","delta_BA_sd","source_only_better","tied","source_only_worse","additional_source_n_per_seed"])
    write_csv(out/"aggregate_class_recall.csv", class_rows, ["pack","direction","model","true_class","n_seeds","paired_recall_mean","source_only_recall_mean","delta_recall_mean","delta_recall_percentage_points","delta_recall_sd","seeds_improved","seeds_tied","seeds_worsened","seed_deltas_pp"])

    summary={
        "status":"passed","seeds":list(SEEDS),"packs":list(PACKS),"directions":list(DIRECTIONS),
        "models":list(MODELS),"variants":list(VARIANTS),"metric_rows":len(metric_rows),
        "validated_prediction_groups":len(prediction_groups),"paired_source_target_identity_checks":cohort_checks,
        "target_n_by_pack":{pack:len(baseline_truth_maps[(pack,"A_to_B",MODELS[0])]) for pack in PACKS},
        "source_files":source_files,
        "notes":[
            "Seed 42 values are read from the committed 2026-12-20 run; seeds 43/44 are read from the local P6 outputs.",
            "Paired and source_only are compared on the same target IDs and true labels; target cohorts are verified across seeds.",
            "This is a local provisional-protocol experiment, not the organizer-approved official BA aggregation or TEST split.",
            "A source-only minus paired delta measures the effect of the full source_only workflow/configuration under this runner, not a causal effect of only one additional sample in every Pack.",
        ],
        "outputs":["per_run_metrics.csv","paired_vs_source_only_by_seed.csv","aggregate_comparison.csv","aggregate_class_recall.csv","summary.json"],
    }
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(f"\nWrote aggregate audit to: {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}",file=sys.stderr)
        raise SystemExit(2)
