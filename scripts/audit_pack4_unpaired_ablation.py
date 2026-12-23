#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize Pack_4 paired-vs-source_only transfer ablations across seeds 42/43/44.

Reads only existing report CSVs. Does not load raw data, caches, or models.
Writes aggregate metrics, per-class recall deltas, prediction-change counts, and JSON.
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

RUNS = (
    (42, Path("reports/competition_transfer_7class_eval_20261220")),
    (43, Path("reports/p6_pack4_unpaired_ablation_seed43_20261221")),
    (44, Path("reports/p6_pack4_unpaired_ablation_seed44_20261221")),
)
EXPECTED_DIRECTIONS = ("A_to_B", "B_to_A")
EXPECTED_MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
EXPECTED_VARIANTS = ("primary_paired", "source_only")
EXPECTED_SOURCE_COUNTS = {
    ("A_to_B", "primary_paired"): 485,
    ("A_to_B", "source_only"): 497,
    ("B_to_A", "primary_paired"): 485,
    ("B_to_A", "source_only"): 617,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required report CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def literal(value: str, field: str, path: Path) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot parse {field!r} in {path}: {value[:160]!r}") from exc


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    if not values:
        return float("nan"), None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default="reports/p6_pack4_unpaired_ablation_summary_20261221.json")
    ap.add_argument("--metrics-csv", default="reports/p6_pack4_unpaired_ablation_metrics_20261221.csv")
    ap.add_argument("--class-csv", default="reports/p6_pack4_unpaired_ablation_class_recall_20261221.csv")
    ap.add_argument("--prediction-csv", default="reports/p6_pack4_unpaired_ablation_prediction_changes_20261221.csv")
    args = ap.parse_args()

    metric_by_key: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    recall_by_key: dict[tuple[int, str, str, str], dict[str, float]] = {}
    prediction_by_key: dict[tuple[int, str, str, str], dict[str, dict[str, str]]] = {}

    for seed, run_dir in RUNS:
        metrics_path = run_dir / "transfer_metrics.csv"
        pred_path = run_dir / "transfer_predictions.csv"
        metric_rows = read_csv(metrics_path)
        pred_rows = read_csv(pred_path)

        for row in metric_rows:
            if row.get("pack") != "Pack_4":
                continue
            direction = row["direction"]
            variant = row["variant"]
            model = row["model"]
            if direction not in EXPECTED_DIRECTIONS or variant not in EXPECTED_VARIANTS:
                continue
            key = (seed, direction, model, variant)
            if key in metric_by_key:
                raise ValueError(f"Duplicate metrics row for {key}")
            n_target = int(row["n_target"])
            n_source = int(row["n_source_loaded"])
            expected_source = EXPECTED_SOURCE_COUNTS[(direction, variant)]
            if n_target != 485 or n_source != expected_source:
                raise ValueError(
                    f"Unexpected cohort size for {key}: source={n_source}, target={n_target}; "
                    f"expected source={expected_source}, target=485."
                )
            recalls = literal(row["per_class_recall"], "per_class_recall", metrics_path)
            if not isinstance(recalls, dict) or len(recalls) != 7:
                raise ValueError(f"Expected seven per-class recalls for {key}.")
            metric_by_key[key] = {
                "balanced_accuracy": float(row["balanced_accuracy"]),
                "n_source_loaded": n_source,
                "n_source_plan": int(row["n_source_plan"]),
                "n_target": n_target,
            }
            recall_by_key[key] = {str(k): float(v) for k, v in recalls.items()}

        for row in pred_rows:
            if row.get("pack") != "Pack_4":
                continue
            direction, variant, model = row["direction"], row["variant"], row["model"]
            key = (seed, direction, model, variant)
            sample_id = row["sample_id"]
            predictions = prediction_by_key.setdefault(key, {})
            if sample_id in predictions:
                raise ValueError(f"Duplicate prediction for {key}/{sample_id}")
            predictions[sample_id] = {
                "true_class": row["true_class"],
                "predicted_class": row["predicted_class"],
            }

    combinations = [
        (direction, model)
        for direction in EXPECTED_DIRECTIONS
        for model in EXPECTED_MODELS
    ]
    expected_keys = {
        (seed, direction, model, variant)
        for seed, _ in RUNS
        for direction, model in combinations
        for variant in EXPECTED_VARIANTS
    }
    missing = sorted(expected_keys - set(metric_by_key))
    if missing:
        raise ValueError(f"Missing metrics rows: {missing}")

    metrics_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    aggregate_class_rows: list[dict[str, Any]] = []

    for direction, model in combinations:
        deltas: list[float] = []
        paired_values: list[float] = []
        source_values: list[float] = []
        for seed, _ in RUNS:
            pk = (seed, direction, model, "primary_paired")
            sk = (seed, direction, model, "source_only")
            paired = metric_by_key[pk]["balanced_accuracy"]
            source = metric_by_key[sk]["balanced_accuracy"]
            delta = source - paired
            deltas.append(delta)
            paired_values.append(paired)
            source_values.append(source)

            metrics_rows.append({
                "seed": seed,
                "direction": direction,
                "model": model,
                "paired_BA": paired,
                "source_only_BA": source,
                "delta_BA_source_minus_paired": delta,
                "paired_source_loaded": metric_by_key[pk]["n_source_loaded"],
                "source_only_source_loaded": metric_by_key[sk]["n_source_loaded"],
                "target_n_paired": metric_by_key[pk]["n_target"],
                "target_n_source_only": metric_by_key[sk]["n_target"],
            })

            p_rec = recall_by_key[pk]
            s_rec = recall_by_key[sk]
            class_names = sorted(p_rec)
            for class_name in class_names:
                class_rows.append({
                    "seed": seed,
                    "direction": direction,
                    "model": model,
                    "class": class_name,
                    "paired_recall": p_rec[class_name],
                    "source_only_recall": s_rec[class_name],
                    "delta_recall_source_minus_paired": s_rec[class_name] - p_rec[class_name],
                })

            p_pred = prediction_by_key.get(pk, {})
            s_pred = prediction_by_key.get(sk, {})
            p_ids, s_ids = set(p_pred), set(s_pred)
            if p_ids != s_ids:
                raise ValueError(
                    f"Target ID mismatch for seed={seed}, {direction}, {model}: "
                    f"paired={len(p_ids)}, source_only={len(s_ids)}, "
                    f"only_paired={len(p_ids-s_ids)}, only_source={len(s_ids-p_ids)}"
                )
            changed = 0
            source_corrected = 0
            source_regressed = 0
            for sample_id in sorted(p_ids):
                true_p = p_pred[sample_id]["true_class"]
                true_s = s_pred[sample_id]["true_class"]
                if true_p != true_s:
                    raise ValueError(f"True-label mismatch for {sample_id}.")
                pred_p = p_pred[sample_id]["predicted_class"]
                pred_s = s_pred[sample_id]["predicted_class"]
                if pred_p != pred_s:
                    changed += 1
                    p_ok = pred_p == true_p
                    s_ok = pred_s == true_s
                    if s_ok and not p_ok:
                        source_corrected += 1
                    elif p_ok and not s_ok:
                        source_regressed += 1
            prediction_rows.append({
                "seed": seed,
                "direction": direction,
                "model": model,
                "target_ids_compared": len(p_ids),
                "predictions_changed": changed,
                "fraction_changed": changed / len(p_ids) if p_ids else 0.0,
                "wrong_to_correct": source_corrected,
                "correct_to_wrong": source_regressed,
                "net_correctness_change": source_corrected - source_regressed,
            })

        delta_mean, delta_sd = mean_sd(deltas)
        p_mean, p_sd = mean_sd(paired_values)
        s_mean, s_sd = mean_sd(source_values)
        aggregate_rows.append({
            "direction": direction,
            "model": model,
            "n_seeds": len(deltas),
            "paired_BA_mean": p_mean,
            "paired_BA_sd": p_sd,
            "source_only_BA_mean": s_mean,
            "source_only_BA_sd": s_sd,
            "delta_BA_mean": delta_mean,
            "delta_BA_sd": delta_sd,
            "seeds_source_only_better": sum(x > 0 for x in deltas),
            "seeds_tied": sum(x == 0 for x in deltas),
            "seeds_source_only_worse": sum(x < 0 for x in deltas),
        })

        all_classes = sorted({
            class_name
            for seed, _ in RUNS
            for class_name in recall_by_key[(seed, direction, model, "primary_paired")]
        })
        for class_name in all_classes:
            class_deltas = [
                recall_by_key[(seed, direction, model, "source_only")][class_name]
                - recall_by_key[(seed, direction, model, "primary_paired")][class_name]
                for seed, _ in RUNS
            ]
            c_mean, c_sd = mean_sd(class_deltas)
            aggregate_class_rows.append({
                "direction": direction,
                "model": model,
                "class": class_name,
                "n_seeds": len(class_deltas),
                "mean_delta_recall": c_mean,
                "sd_delta_recall": c_sd,
                "seeds_improved": sum(x > 0 for x in class_deltas),
                "seeds_tied": sum(x == 0 for x in class_deltas),
                "seeds_worsened": sum(x < 0 for x in class_deltas),
            })

    all_data = {
        "pack": "Pack_4",
        "seeds": [seed for seed, _ in RUNS],
        "source_only_minus_primary_paired": aggregate_rows,
        "per_class_recall_delta": aggregate_class_rows,
        "prediction_changes": prediction_rows,
        "interpretation_note": (
            "Three seeds are a small stability check, not a formal significance test. "
            "Target ID sets must match exactly between variants. Results use only already "
            "saved reports and do not retrain or alter data."
        ),
    }

    out_json = Path(args.out_json)
    for name in (out_json, Path(args.metrics_csv), Path(args.class_csv), Path(args.prediction_csv)):
        if name.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {name}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(Path(args.metrics_csv), metrics_rows + aggregate_rows, list(metrics_rows[0].keys()) + [
        "n_seeds", "paired_BA_mean", "paired_BA_sd", "source_only_BA_mean",
        "source_only_BA_sd", "delta_BA_mean", "delta_BA_sd",
        "seeds_source_only_better", "seeds_tied", "seeds_source_only_worse",
    ])
    write_csv(Path(args.class_csv), class_rows + aggregate_class_rows, list(class_rows[0].keys()) + [
        "n_seeds", "mean_delta_recall", "sd_delta_recall",
        "seeds_improved", "seeds_tied", "seeds_worsened",
    ])
    write_csv(Path(args.prediction_csv), prediction_rows, list(prediction_rows[0].keys()))

    print(json.dumps({
        "pack": "Pack_4",
        "seeds": [seed for seed, _ in RUNS],
        "aggregate": aggregate_rows,
        "prediction_change_totals": prediction_rows,
        "wrote": [str(out_json), args.metrics_csv, args.class_csv, args.prediction_csv],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
