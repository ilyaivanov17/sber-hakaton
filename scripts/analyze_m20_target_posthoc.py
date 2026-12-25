#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-hoc paired target error analysis for fixed M18/M20 predictions.

Descriptive only: no fitting, model selection, threshold tuning, or prediction changes.
Target labels are read exclusively via the existing post-hash scoring function.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import CLASS_NAMES
from src.torch_native.target_eval import read_eval_ids_only, read_eval_labels_posthash

M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
M20 = ROOT / "artifacts/m20_residual_humidity_gating_20261225"
P5_EVAL = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
SEEDS = (42, 43, 44)
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, q: float):
    if not values:
        return None
    xs = sorted(values)
    position = (len(xs) - 1) * q
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (position - lo)


def midranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def pearson(x, y):
    if len(x) != len(y) or len(x) < 2:
        return None
    mx, my = mean(x), mean(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    denominator = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    if denominator == 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denominator


def spearman(x, y):
    if len(x) != len(y) or len(x) < 2:
        return None
    return pearson(midranks(x), midranks(y))


def metric_values(y_true: list[str], y_pred: list[str]) -> dict:
    confusion = {actual: Counter() for actual in CLASS_NAMES}
    for actual, predicted in zip(y_true, y_pred):
        confusion[actual][predicted] += 1
    recalls, f1s = [], []
    for name in CLASS_NAMES:
        support = sum(confusion[name].values())
        tp = confusion[name][name]
        predicted_count = sum(confusion[actual][name] for actual in CLASS_NAMES)
        recall = tp / support if support else 0.0
        precision = tp / predicted_count if predicted_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)
    correct = sum(confusion[name][name] for name in CLASS_NAMES)
    total = len(y_true)
    return {
        "n": total,
        "accuracy": correct / total if total else 0.0,
        "balanced_accuracy": mean(recalls) if recalls else 0.0,
        "macro_f1": mean(f1s) if f1s else 0.0,
        "per_class_recall": recalls,
    }


def load_predictions(path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = sha256(path)
    if digest != manifest.get("sha256"):
        raise RuntimeError(f"Prediction hash/manifest mismatch: {path}")
    rows = read_csv(path)
    if len(rows) != 15462 or manifest.get("rows") != len(rows):
        raise RuntimeError(f"Unexpected prediction row count: {path} ({len(rows)})")
    result = {}
    for row in rows:
        key = (row["pack"], row["direction"], int(row["seed"]), row["sample_id"])
        if key in result:
            raise RuntimeError(f"Duplicate prediction key in {path}: {key}")
        if row["predicted_class"] not in CLASS_NAMES:
            raise RuntimeError(f"Unknown predicted class in {path}: {row['predicted_class']}")
        result[key] = row["predicted_class"]
    return result


def group_metrics(rows: list[dict], model: str) -> dict:
    return metric_values(
        [row["true_class"] for row in rows],
        [row[model + "_pred"] for row in rows],
    )


def gate_stats(values: list[float], prefix: str) -> dict:
    return {
        prefix + "_n": len(values),
        prefix + "_gate_mean": mean(values),
        prefix + "_gate_median": percentile(values, 0.50),
        prefix + "_gate_p25": percentile(values, 0.25),
        prefix + "_gate_p75": percentile(values, 0.75),
    }


def paired_counts(rows: list[dict]) -> dict:
    categories = Counter(row["paired_outcome"] for row in rows)
    return {
        "n_prediction_rows": len(rows),
        "n_unique_samples": len({(r["pack"], r["direction"], r["sample_id"]) for r in rows}),
        "both_correct": categories["both_correct"],
        "M20_only_correct": categories["M20_only_correct"],
        "M18_only_correct": categories["M18_only_correct"],
        "both_wrong": categories["both_wrong"],
        "net_M20_correct_rows": categories["M20_only_correct"] - categories["M18_only_correct"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(M20 / "posthoc_target_error_analysis_20261225"))
    args = parser.parse_args()
    out = Path(args.out).resolve()

    m18_path = M18 / "predictions/m18_predictions_fixed.csv"
    m20_path = M20 / "predictions/m20_predictions_fixed.csv"
    gate_path = M20 / "evaluation/m20_sample_gate_values.csv"
    m18_manifest_path = M18 / "predictions/m18_prediction_hash.json"
    m20_manifest_path = M20 / "predictions/m20_prediction_hash.json"

    m18_audit = json.loads((M18 / "audit_summary.json").read_text(encoding="utf-8"))
    m20_audit = json.loads((M20 / "audit_summary.json").read_text(encoding="utf-8"))
    if m18_audit.get("status") != "COMPLETE" or m20_audit.get("status") != "COMPLETE":
        raise RuntimeError("Both M18 and M20 audit summaries must be COMPLETE.")
    if m20_audit.get("production_go") is not False:
        raise RuntimeError("Unexpected M20 production decision; diagnostic stopped.")

    m18_predictions = load_predictions(m18_path, m18_manifest_path)
    m20_predictions = load_predictions(m20_path, m20_manifest_path)
    gate_digest = sha256(gate_path)
    gate_values = {}
    for row in read_csv(gate_path):
        key = (row["pack"], row["direction"], int(row["seed"]), row["sample_id"])
        if key in gate_values:
            raise RuntimeError(f"Duplicate gate key: {key}")
        gate_values[key] = {
            "gate": float(row["sample_gate"]),
            "humidity_usable": bool(int(row["humidity_usable"])),
        }

    # Check ID and prediction parity before opening target labels.
    eval_id_rows = read_eval_ids_only(P5_EVAL)
    eval_keys = {(r["pack"], r["direction"], r["sample_id"]) for r in eval_id_rows}
    if len(eval_id_rows) != 5154 or len(eval_keys) != 5154:
        raise RuntimeError(f"Unexpected P5 evaluation ID set: {len(eval_id_rows)} rows, {len(eval_keys)} keys.")
    expected_keys = {
        (pack, direction, seed, sample_id)
        for pack, direction, sample_id in eval_keys
        for seed in SEEDS
    }
    for name, mapping in (("M18", m18_predictions), ("M20", m20_predictions), ("M20 gate", gate_values)):
        if set(mapping) != expected_keys:
            missing = len(expected_keys - set(mapping))
            extra = len(set(mapping) - expected_keys)
            raise RuntimeError(f"{name} key coverage mismatch: missing={missing}, extra={extra}")

    p5_digest = sha256(P5_EVAL)
    declared_p5_digest = m20_audit.get("input_hashes", {}).get("p5_eval_ids_sha256")
    if declared_p5_digest and p5_digest != declared_p5_digest:
        raise RuntimeError("P5 evaluation ID hash differs from the M20 audited input.")

    # Target truth access occurs only after fixed prediction hashes and key parity pass.
    target_labels = read_eval_labels_posthash(P5_EVAL, eval_keys)
    if len(target_labels) != len(eval_keys):
        raise RuntimeError("Post-hash target label coverage mismatch.")

    records = []
    for pack, direction, seed, sample_id in sorted(expected_keys):
        true_class = CLASS_NAMES[target_labels[(pack, direction, sample_id)]]
        m18_pred = m18_predictions[(pack, direction, seed, sample_id)]
        m20_pred = m20_predictions[(pack, direction, seed, sample_id)]
        gate = gate_values[(pack, direction, seed, sample_id)]
        m18_correct, m20_correct = m18_pred == true_class, m20_pred == true_class
        if m18_correct and m20_correct:
            outcome = "both_correct"
        elif m20_correct:
            outcome = "M20_only_correct"
        elif m18_correct:
            outcome = "M18_only_correct"
        else:
            outcome = "both_wrong"
        records.append({
            "pack": pack, "direction": direction, "seed": seed, "sample_id": sample_id,
            "true_class": true_class, "M18_pred": m18_pred, "M20_pred": m20_pred,
            "sample_gate": gate["gate"], "humidity_usable": int(gate["humidity_usable"]),
            "M18_correct": int(m18_correct), "M20_correct": int(m20_correct),
            "paired_outcome": outcome, "correctness_delta": int(m20_correct) - int(m18_correct),
        })

    # Recompute the published 24-run target metrics from exact fixed predictions.
    run_groups = defaultdict(list)
    for row in records:
        run_groups[(row["pack"], row["direction"], row["seed"])].append(row)
    run_metrics = []
    for (pack, direction, seed), rows in sorted(run_groups.items()):
        for model in ("M18", "M20"):
            metrics = group_metrics(rows, model)
            run_metrics.append({
                "pack": pack, "direction": direction, "seed": seed, "model": model,
                "n": metrics["n"], "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"], "macro_f1": metrics["macro_f1"],
                "per_class_recall": json.dumps(metrics["per_class_recall"]),
            })
    write_csv(out / "run_metrics.csv", run_metrics)

    overall_metrics = {}
    for model in ("M18", "M20"):
        selected = [r for r in run_metrics if r["model"] == model]
        recalls = [json.loads(r["per_class_recall"]) for r in selected]
        overall_metrics[model] = {
            "n_runs": len(selected),
            "mean_bacc": mean([r["balanced_accuracy"] for r in selected]),
            "mean_accuracy": mean([r["accuracy"] for r in selected]),
            "mean_macro_f1": mean([r["macro_f1"] for r in selected]),
            "mean_per_class_recall": [mean([v[i] for v in recalls]) for i in range(len(CLASS_NAMES))],
        }
    overall_delta = {
        metric: overall_metrics["M20"][metric] - overall_metrics["M18"][metric]
        for metric in ("mean_bacc", "mean_accuracy", "mean_macro_f1")
    }

    # Pack × direction means and per-seed deltas.
    context_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            selected = [r for r in run_metrics if r["pack"] == pack and r["direction"] == direction]
            model_values = {}
            for model in ("M18", "M20"):
                mr = [r for r in selected if r["model"] == model]
                model_values[model] = {
                    "bacc": mean([r["balanced_accuracy"] for r in mr]),
                    "accuracy": mean([r["accuracy"] for r in mr]),
                    "macro_f1": mean([r["macro_f1"] for r in mr]),
                }
            paired = [r for r in records if r["pack"] == pack and r["direction"] == direction]
            context_rows.append({
                "pack": pack, "direction": direction,
                "M18_mean_bacc": model_values["M18"]["bacc"],
                "M20_mean_bacc": model_values["M20"]["bacc"],
                "delta_bacc_M20_minus_M18": model_values["M20"]["bacc"] - model_values["M18"]["bacc"],
                "M18_mean_macro_f1": model_values["M18"]["macro_f1"],
                "M20_mean_macro_f1": model_values["M20"]["macro_f1"],
                "delta_macro_f1": model_values["M20"]["macro_f1"] - model_values["M18"]["macro_f1"],
                **paired_counts(paired),
                "mean_gate": mean([r["sample_gate"] for r in paired]),
                "share_gate_ge_095": mean([int(r["sample_gate"] >= 0.95) for r in paired]),
            })
    write_csv(out / "context_metrics_and_paired_outcomes.csv", context_rows)

    seed_rows = []
    for seed in SEEDS:
        selected = [r for r in run_metrics if r["seed"] == seed]
        values = {
            model: mean([r["balanced_accuracy"] for r in selected if r["model"] == model])
            for model in ("M18", "M20")
        }
        seed_rows.append({
            "seed": seed, "M18_mean_bacc": values["M18"], "M20_mean_bacc": values["M20"],
            "delta_bacc": values["M20"] - values["M18"],
        })
    write_csv(out / "seed_metrics.csv", seed_rows)

    # Paired error outcomes and gate statistics over several useful groupings.
    group_specs = [
        ("overall", lambda r: ("ALL", "ALL", "ALL")),
        ("pack", lambda r: (r["pack"], "ALL", "ALL")),
        ("direction", lambda r: ("ALL", r["direction"], "ALL")),
        ("pack_direction", lambda r: (r["pack"], r["direction"], "ALL")),
        ("class", lambda r: ("ALL", "ALL", r["true_class"])),
        ("pack_direction_class", lambda r: (r["pack"], r["direction"], r["true_class"])),
    ]
    outcome_rows, gate_summary = [], []
    for level, key_fn in group_specs:
        groups = defaultdict(list)
        for row in records:
            groups[key_fn(row)].append(row)
        for key, rows in sorted(groups.items()):
            outcome_rows.append({
                "level": level, "pack": key[0], "direction": key[1], "true_class": key[2],
                **paired_counts(rows),
            })
            correct = [r["sample_gate"] for r in rows if r["M20_correct"]]
            incorrect = [r["sample_gate"] for r in rows if not r["M20_correct"]]
            categories = {
                name: [r["sample_gate"] for r in rows if r["paired_outcome"] == name]
                for name in ("M20_only_correct", "M18_only_correct", "both_correct", "both_wrong")
            }
            summary = {
                "level": level, "pack": key[0], "direction": key[1], "true_class": key[2],
                "n_prediction_rows": len(rows),
                "n_unique_samples": len({(r["pack"], r["direction"], r["sample_id"]) for r in rows}),
                "M20_accuracy": mean([r["M20_correct"] for r in rows]),
                "M18_accuracy": mean([r["M18_correct"] for r in rows]),
                "share_gate_ge_095": mean([int(r["sample_gate"] >= 0.95) for r in rows]),
            }
            summary.update(gate_stats(correct, "M20_correct"))
            summary.update(gate_stats(incorrect, "M20_incorrect"))
            for name, values in categories.items():
                summary.update(gate_stats(values, name))
            summary["gate_mean_correct_minus_incorrect"] = (
                mean(correct) - mean(incorrect) if correct and incorrect else None
            )
            gate_summary.append(summary)
    write_csv(out / "paired_error_outcomes.csv", outcome_rows)
    write_csv(out / "gate_correctness_by_pack_direction_class.csv", gate_summary)

    # Fixed gate bands are purely descriptive, not selection thresholds.
    def gate_band(value):
        if value < 0.50:
            return "lt_0.50"
        if value < 0.80:
            return "0.50_to_0.80"
        if value < 0.95:
            return "0.80_to_0.95"
        return "ge_0.95"

    bin_rows = []
    for level, key_fn in (
        ("overall", lambda r: ("ALL", "ALL")),
        ("pack_direction", lambda r: (r["pack"], r["direction"])),
    ):
        groups = defaultdict(list)
        for row in records:
            groups[key_fn(row)].append(row)
        for key, subset in sorted(groups.items()):
            for band in ("lt_0.50", "0.50_to_0.80", "0.80_to_0.95", "ge_0.95"):
                items = [r for r in subset if gate_band(r["sample_gate"]) == band]
                bin_rows.append({
                    "level": level, "pack": key[0], "direction": key[1], "gate_band": band,
                    "n_prediction_rows": len(items),
                    "n_unique_samples": len({(r["pack"], r["direction"], r["sample_id"]) for r in items}),
                    "M20_accuracy": mean([r["M20_correct"] for r in items]),
                    "M18_accuracy": mean([r["M18_correct"] for r in items]),
                    "net_correctness_delta_M20_minus_M18": mean([r["correctness_delta"] for r in items]),
                    "mean_gate": mean([r["sample_gate"] for r in items]),
                })
    write_csv(out / "gate_band_accuracy.csv", bin_rows)

    # One row per sample (mean over three seeds) avoids pseudo-replication in correlations.
    sample_groups = defaultdict(list)
    for row in records:
        sample_groups[(row["pack"], row["direction"], row["sample_id"])].append(row)
    sample_rows = []
    for (pack, direction, sample_id), items in sorted(sample_groups.items()):
        if len(items) != len(SEEDS):
            raise RuntimeError("Sample does not have exactly three seed-level predictions.")
        sample_rows.append({
            "pack": pack, "direction": direction, "sample_id": sample_id,
            "true_class": items[0]["true_class"],
            "mean_gate": mean([r["sample_gate"] for r in items]),
            "M20_correct_seeds": sum(r["M20_correct"] for r in items),
            "M18_correct_seeds": sum(r["M18_correct"] for r in items),
            "M20_correct_rate": mean([r["M20_correct"] for r in items]),
            "M18_correct_rate": mean([r["M18_correct"] for r in items]),
            "correctness_delta_rate": mean([r["correctness_delta"] for r in items]),
            "share_gate_ge_095": mean([int(r["sample_gate"] >= 0.95) for r in items]),
        })
    write_csv(out / "sample_level_three_seed_aggregate.csv", sample_rows)

    correlations = []
    for level, key_fn in (
        ("overall", lambda r: ("ALL", "ALL")),
        ("pack_direction", lambda r: (r["pack"], r["direction"])),
        ("class", lambda r: ("ALL", r["true_class"])),
    ):
        groups = defaultdict(list)
        for row in sample_rows:
            groups[key_fn(row)].append(row)
        for key, items in sorted(groups.items()):
            correlations.append({
                "level": level, "pack_or_all": key[0], "direction_or_class": key[1],
                "n_unique_samples": len(items),
                "spearman_mean_gate_vs_M20_correct_rate": spearman(
                    [r["mean_gate"] for r in items], [r["M20_correct_rate"] for r in items]
                ),
                "spearman_mean_gate_vs_paired_correctness_delta": spearman(
                    [r["mean_gate"] for r in items], [r["correctness_delta_rate"] for r in items]
                ),
                "mean_gate": mean([r["mean_gate"] for r in items]),
                "mean_paired_correctness_delta": mean([r["correctness_delta_rate"] for r in items]),
            })
    write_csv(out / "sample_level_gate_correlations.csv", correlations)

    class_rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        items = [r for r in records if r["true_class"] == class_name]
        correct = [r["sample_gate"] for r in items if r["M20_correct"]]
        incorrect = [r["sample_gate"] for r in items if not r["M20_correct"]]
        m18_run_recall = mean([
            json.loads(r["per_class_recall"])[class_index]
            for r in run_metrics if r["model"] == "M18"
        ])
        m20_run_recall = mean([
            json.loads(r["per_class_recall"])[class_index]
            for r in run_metrics if r["model"] == "M20"
        ])
        m18_pooled_recall = mean([r["M18_correct"] for r in items])
        m20_pooled_recall = mean([r["M20_correct"] for r in items])
        class_rows.append({
            "true_class": class_name,
            "n_prediction_rows": len(items),
            "n_unique_samples": len({(r["pack"], r["direction"], r["sample_id"]) for r in items}),
            "M18_pooled_recall": m18_pooled_recall,
            "M20_pooled_recall": m20_pooled_recall,
            "pooled_recall_delta_M20_minus_M18": m20_pooled_recall - m18_pooled_recall,
            "M18_mean_run_recall": m18_run_recall,
            "M20_mean_run_recall": m20_run_recall,
            "mean_run_recall_delta_M20_minus_M18": m20_run_recall - m18_run_recall,
            "M20_mean_gate_correct": mean(correct),
            "M20_mean_gate_incorrect": mean(incorrect),
            "M20_only_correct": sum(r["paired_outcome"] == "M20_only_correct" for r in items),
            "M18_only_correct": sum(r["paired_outcome"] == "M18_only_correct" for r in items),
        })
    write_csv(out / "class_error_summary.csv", class_rows)

    transitions = Counter(
        (r["true_class"], r["M18_pred"], r["M20_pred"], r["paired_outcome"])
        for r in records
    )
    write_csv(out / "prediction_transition_counts.csv", [
        {
            "true_class": key[0], "M18_pred": key[1], "M20_pred": key[2],
            "paired_outcome": key[3], "n_prediction_rows": count,
        }
        for key, count in sorted(transitions.items(), key=lambda item: (-item[1], item[0]))
    ])

    paired = paired_counts(records)
    correct_gates = [r["sample_gate"] for r in records if r["M20_correct"]]
    incorrect_gates = [r["sample_gate"] for r in records if not r["M20_correct"]]
    m20_only_gates = [r["sample_gate"] for r in records if r["paired_outcome"] == "M20_only_correct"]
    m18_only_gates = [r["sample_gate"] for r in records if r["paired_outcome"] == "M18_only_correct"]
    context_sorted = sorted(context_rows, key=lambda row: row["delta_bacc_M20_minus_M18"])
    input_hashes = {
        "M18_predictions_sha256": sha256(m18_path),
        "M20_predictions_sha256": sha256(m20_path),
        "M20_gate_values_sha256": gate_digest,
        "P5_eval_ids_sha256": p5_digest,
        "M18_prediction_manifest_sha256": sha256(m18_manifest_path),
        "M20_prediction_manifest_sha256": sha256(m20_manifest_path),
    }
    summary = {
        "stage": "M20_POSTHOC_TARGET_ERROR_ANALYSIS",
        "status": "COMPLETE",
        "descriptive_only": True,
        "target_labels_used_only_for_scoring_and_posthoc_description": True,
        "no_training_or_model_selection": True,
        "no_threshold_tuning": True,
        "production_go": False,
        "n_target_sample_keys": len(eval_keys),
        "n_prediction_rows_per_model": len(records),
        "n_pack_direction_seed_runs_per_model": len(run_groups),
        "class_order": list(CLASS_NAMES),
        "input_hashes": input_hashes,
        "overall_metrics_recomputed_from_fixed_predictions": overall_metrics,
        "overall_metric_deltas_M20_minus_M18": overall_delta,
        "paired_error_outcomes": paired,
        "M20_gate_mean_when_correct": mean(correct_gates),
        "M20_gate_mean_when_incorrect": mean(incorrect_gates),
        "M20_gate_mean_when_M20_only_correct": mean(m20_only_gates),
        "M20_gate_mean_when_M18_only_correct": mean(m18_only_gates),
        "spearman_mean_gate_vs_M20_correct_rate_sample_level": correlations[0]["spearman_mean_gate_vs_M20_correct_rate"],
        "spearman_mean_gate_vs_paired_correctness_delta_sample_level": correlations[0]["spearman_mean_gate_vs_paired_correctness_delta"],
        "worst_three_contexts_by_delta_bacc": context_sorted[:3],
        "best_three_contexts_by_delta_bacc": list(reversed(context_sorted[-3:])),
        "integrity": {
            "M18_M20_exact_prediction_key_parity": True,
            "gate_exact_prediction_key_parity": True,
            "P5_eval_id_keys": len(eval_keys),
            "posthash_target_labels_loaded": len(target_labels),
            "duplicate_prediction_keys": 0,
            "missing_or_extra_prediction_keys": 0,
        },
        "interpretation_guard": (
            "Gate/error associations are post-hoc descriptive correlations on one fixed target evaluation. "
            "They do not establish causality and must not be used to tune thresholds or select a model."
        ),
    }
    write_json(out / "posthoc_summary.json", summary)

    def number(value):
        return "n/a" if value is None else f"{value:.6f}"

    lines = [
        "# M20 post-hoc target error analysis",
        "",
        "**Status:** COMPLETE — descriptive only; no training, model selection, or threshold tuning.",
        "",
        "## Reproducibility and integrity",
        "",
        f"- Target sample keys: {len(eval_keys)}; seed-level prediction rows: {len(records)} per model.",
        "- M18 and M20 fixed predictions have exact key parity; M20 gate values cover the same keys.",
        "- Target labels were read through the existing post-hash scoring function only after prediction hashes and key coverage were checked.",
        "- Production remains unchanged (production_go = false).",
        "",
        "Input SHA-256:",
        "",
    ]
    for name, digest in input_hashes.items():
        lines.append(f"- {name}: {digest}")
    lines += [
        "",
        "## Metrics recomputed from fixed predictions",
        "",
        "| Model | Mean target BACC | Mean accuracy | Mean macro-F1 |",
        "|---|---:|---:|---:|",
        f"| M18 | {overall_metrics['M18']['mean_bacc']:.6f} | {overall_metrics['M18']['mean_accuracy']:.6f} | {overall_metrics['M18']['mean_macro_f1']:.6f} |",
        f"| M20 | {overall_metrics['M20']['mean_bacc']:.6f} | {overall_metrics['M20']['mean_accuracy']:.6f} | {overall_metrics['M20']['mean_macro_f1']:.6f} |",
        f"| Δ M20−M18 | {overall_delta['mean_bacc']:+.6f} | {overall_delta['mean_accuracy']:+.6f} | {overall_delta['mean_macro_f1']:+.6f} |",
        "",
        "## Paired prediction outcomes",
        "",
        "| Outcome | Prediction rows |",
        "|---|---:|",
        f"| Both correct | {paired['both_correct']} |",
        f"| M20 correct, M18 wrong | {paired['M20_only_correct']} |",
        f"| M18 correct, M20 wrong | {paired['M18_only_correct']} |",
        f"| Both wrong | {paired['both_wrong']} |",
        f"| Net M20 correct rows | {paired['net_M20_correct_rows']:+d} |",
        "",
        f"These are seed-level rows (three checkpoints per target sample), not independent samples. "
        f"There are {paired['n_unique_samples']} unique Pack/direction/sample_id keys.",
        "",
        "## Gate distribution and paired correctness",
        "",
        f"- Mean gate when M20 is correct: {number(mean(correct_gates))}.",
        f"- Mean gate when M20 is incorrect: {number(mean(incorrect_gates))}.",
        f"- Mean gate on M20-only wins: {number(mean(m20_only_gates))}.",
        f"- Mean gate on M18-only wins: {number(mean(m18_only_gates))}.",
        f"- Sample-level Spearman(mean gate, M20 correct rate): {correlations[0]['spearman_mean_gate_vs_M20_correct_rate']}.",
        f"- Sample-level Spearman(mean gate, M20−M18 correctness delta): {correlations[0]['spearman_mean_gate_vs_paired_correctness_delta']}.",
        "",
        "## Pack × direction BACC deltas",
        "",
        "| Pack | Direction | Δ BACC | Mean gate | Gate ≥0.95 | M20-only wins | M18-only wins |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in context_sorted:
        lines.append(
            f"| {row['pack']} | {row['direction']} | {row['delta_bacc_M20_minus_M18']:+.6f} "
            f"| {row['mean_gate']:.4f} | {row['share_gate_ge_095']:.1%} "
            f"| {row['M20_only_correct']} | {row['M18_only_correct']} |"
        )
    lines += [
        "",
        "## Pooled per-class recall (all seed-level prediction rows)",
        "",
        "This is sample-occurrence-weighted recall over all 15,462 prediction rows; each target sample occurs once per seed.",
        "",
        "| True class | M18 pooled | M20 pooled | Δ pooled | M20 gate correct | M20 gate incorrect |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in class_rows:
        lines.append(
            f"| {row['true_class']} | {row['M18_pooled_recall']:.4f} | {row['M20_pooled_recall']:.4f} "
            f"| {row['pooled_recall_delta_M20_minus_M18']:+.4f} "
            f"| {number(row['M20_mean_gate_correct'])} | {number(row['M20_mean_gate_incorrect'])} |"
        )
    lines += [
        "",
        "## Mean per-run recall (24 Pack × direction × seed runs equally weighted)",
        "",
        "This is the aggregation used by the M20 target class-recall guard; it can differ from pooled recall when class support varies by context.",
        "",
        "| True class | M18 mean-run | M20 mean-run | Δ mean-run |",
        "|---|---:|---:|---:|",
    ]
    for row in class_rows:
        lines.append(
            f"| {row['true_class']} | {row['M18_mean_run_recall']:.4f} | {row['M20_mean_run_recall']:.4f} "
            f"| {row['mean_run_recall_delta_M20_minus_M18']:+.4f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The tables locate where M20 changes decisions relative to M18 and whether those changes "
        "co-occur with larger or smaller gate values. Gate associations are descriptive only: target "
        "labels are used for post-hoc error accounting, not for fitting or choosing a threshold. "
        "A direction/Pack/class association is not evidence that the gate caused the error.",
        "",
        "Detailed outputs: run_metrics.csv, context_metrics_and_paired_outcomes.csv, "
        "paired_error_outcomes.csv, gate_correctness_by_pack_direction_class.csv, "
        "gate_band_accuracy.csv, sample_level_three_seed_aggregate.csv, "
        "sample_level_gate_correlations.csv, class_error_summary.csv, and "
        "prediction_transition_counts.csv.",
        "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "status": "COMPLETE",
        "out": str(out),
        "n_target_sample_keys": len(eval_keys),
        "n_prediction_rows": len(records),
        "metrics": overall_metrics,
        "delta": overall_delta,
        "paired": paired,
        "sample_level_spearman_gate_vs_delta": correlations[0]["spearman_mean_gate_vs_paired_correctness_delta"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
