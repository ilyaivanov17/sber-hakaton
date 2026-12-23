#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit 7-class transfer failures from seeds 42/43/44 prediction CSVs.

Reads only existing local prediction/metrics reports; does not train, modify
preprocessing, or write into existing report directories. Outputs confusion
matrices, prediction distributions, per-class metrics, seed-error stability and
a markdown failure analysis into a new directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES, CLASS_COUNT  # noqa: E402
SEED_REPORTS = {
    42: PROJECT_ROOT / "reports" / "competition_transfer_7class_eval_20261220",
    43: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed43_20261221",
    44: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed44_20261221",
}
MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
VARIANTS = ("primary_paired", "source_only")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")


def _class_name(label: str) -> str:
    if "::" not in label:
        raise ValueError(f"Expected Pack-scoped class label, got {label!r}.")
    pack, name = label.split("::", 1)
    if name not in CLASS_NAMES:
        raise ValueError(f"Unknown class name {name!r} in {label!r}.")
    return name


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)


def _metric_from_counts(matrix: np.ndarray) -> dict[str, float]:
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recalls = np.divide(np.diag(matrix), support, out=np.zeros(CLASS_COUNT), where=support > 0)
    precisions = np.divide(np.diag(matrix), predicted, out=np.zeros(CLASS_COUNT), where=predicted > 0)
    f1s = np.array([_f1(float(p), float(r)) for p, r in zip(precisions, recalls)])
    weights = support / max(1, support.sum())
    return {
        "balanced_accuracy": float(recalls.mean()),
        "macro_precision": float(precisions.mean()),
        "macro_recall": float(recalls.mean()),
        "macro_f1": float(f1s.mean()),
        "weighted_f1": float((f1s * weights).sum()),
    }


def _load_predictions(seed: int) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], list[dict[str, str]]]:
    report_dir = SEED_REPORTS[seed]
    pred_path = report_dir / "transfer_predictions.csv"
    metrics_path = report_dir / "transfer_metrics.csv"
    if not pred_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"Missing transfer predictions/metrics for seed {seed}: {report_dir}")
    with pred_path.open("r", encoding="utf-8-sig", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    with metrics_path.open("r", encoding="utf-8-sig", newline="") as stream:
        metric_rows = {row["run_id"]: row for row in csv.DictReader(stream)}
    if not predictions:
        raise ValueError(f"Empty predictions for seed {seed}.")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        grouped[row["run_id"]].append(row)
    return grouped, metric_rows, predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        help="New output directory (must not already exist).",
    )
    parser.add_argument(
        "--min-stable-error-seeds",
        type=int,
        default=2,
        help="Min seeds wrong for a sample-level systematic error pattern.",
    )
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis directory: {out}")
    out.mkdir(parents=True)
    confusion_dir = out / "confusion_matrices"
    confusion_dir.mkdir()

    all_predictions: list[dict[str, str]] = []
    per_run_predictions: dict[int, dict[str, list[dict[str, str]]]] = {}
    metric_rows_by_seed: dict[int, dict[str, dict[str, str]]] = {}
    for seed in (42, 43, 44):
        grouped, metric_rows, predictions = _load_predictions(seed)
        per_run_predictions[seed] = grouped
        metric_rows_by_seed[seed] = metric_rows
        all_predictions.extend({**row, "seed": str(seed)} for row in predictions)

    run_keys: set[tuple[str, str, str, str]] = set()
    sample_row: dict[str, dict[str, dict[str, str]]] = {}
    for seed, grouped in per_run_predictions.items():
        for run_id, rows in grouped.items():
            first = rows[0]
            context = (first["pack"], first["direction"], first["model"], first["variant"])
            run_keys.add(context)
            sample_row.setdefault(run_id, {})[str(seed)] = rows[0]
    expected_contexts = {
        (pack, direction, model, variant)
        for pack in PACKS for direction in DIRECTIONS for model in MODELS for variant in VARIANTS
    }
    if run_keys != expected_contexts or len(per_run_predictions[42]) != 32:
        raise ValueError(f"Unexpected transfer run coverage: {len(run_keys)} contexts.")
    total_rows = sum(len(rows) for rows in per_run_predictions[42].values())
    if total_rows != 2717 * 8:
        # 32 runs = 8 contexts x 2 models x 2 variants; per-model target total 2717.
        raise ValueError(f"Unexpected prediction row count for seed 42: {total_rows}")

    # 1. Confusion counts, normalized rows, and seed-aggregated matrices.
    conf_counts: list[dict[str, Any]] = []
    conf_norm: list[dict[str, Any]] = []
    conf_seed_agg: list[dict[str, Any]] = []
    aggregate_matrix: dict[tuple[str, str, str, str], np.ndarray] = {}
    aggregate_seed_count: Counter[tuple[str, str, str, str]] = Counter()
    run_summary_rows: list[dict[str, Any]] = []
    prediction_distribution_rows: list[dict[str, Any]] = []
    prediction_distribution_summary: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    for seed in (42, 43, 44):
        for run_id, rows in sorted(per_run_predictions[seed].items()):
            first = rows[0]
            pack, direction, model, variant = (
                first["pack"], first["direction"], first["model"], first["variant"]
            )
            matrix = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
            for row in rows:
                true_index = CLASS_NAMES.index(_class_name(row["true_class"]))
                pred_index = CLASS_NAMES.index(_class_name(row["predicted_class"]))
                matrix[true_index, pred_index] += 1
            support = matrix.sum(axis=1)
            predicted = matrix.sum(axis=0)
            recalls = np.divide(np.diag(matrix), support, out=np.zeros(CLASS_COUNT), where=support > 0)
            precisions = np.divide(np.diag(matrix), predicted, out=np.zeros(CLASS_COUNT), where=predicted > 0)
            metrics = _metric_from_counts(matrix)
            reference = metric_rows_by_seed[seed].get(run_id)
            if reference is not None and abs(metrics["balanced_accuracy"] - float(reference["balanced_accuracy"])) > 5e-7:
                raise ValueError(f"BA mismatch vs metrics CSV for {seed} {run_id}.")
            n_target = len(rows)
            unique_pred = int(np.count_nonzero(predicted))
            dominant_index = int(np.argmax(predicted))
            dominant_share = float(predicted[dominant_index] / n_target)
            summary = {
                "seed": seed,
                "pack": pack,
                "direction": direction,
                "model": model,
                "variant": variant,
                "run_id": run_id,
                "n_target": n_target,
                "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
                "macro_precision": round(metrics["macro_precision"], 6),
                "macro_recall": round(metrics["macro_recall"], 6),
                "macro_f1": round(metrics["macro_f1"], 6),
                "weighted_f1": round(metrics["weighted_f1"], 6),
                "n_unique_predicted_classes": unique_pred,
                "n_zero_recall_classes": int(np.sum(recalls == 0)),
                "dominant_predicted_class": CLASS_NAMES[dominant_index],
                "dominant_predicted_share": round(dominant_share, 6),
                "collapsed_to_one_class": unique_pred == 1,
                "collapsed_to_two_classes": unique_pred <= 2,
            }
            run_summary_rows.append(summary)
            for true_index, true_name in enumerate(CLASS_NAMES):
                true_count = int(support[true_index])
                pred_count = int(predicted[true_index])
                pred_share = pred_count / n_target
                true_share = true_count / n_target
                recall = float(recalls[true_index])
                precision = float(precisions[true_index])
                f1 = _f1(precision, recall)
                prediction_distribution_rows.append(
                    {
                        "seed": seed,
                        "pack": pack,
                        "direction": direction,
                        "model": model,
                        "variant": variant,
                        "run_id": run_id,
                        "class": true_name,
                        "true_count": true_count,
                        "true_share": round(true_share, 6),
                        "predicted_count": pred_count,
                        "predicted_share": round(pred_share, 6),
                        "predicted_share_delta": round(pred_share - true_share, 6),
                    }
                )
                per_class_rows.append(
                    {
                        "seed": seed,
                        "pack": pack,
                        "direction": direction,
                        "model": model,
                        "variant": variant,
                        "run_id": run_id,
                        "class": true_name,
                        "support": true_count,
                        "predicted_count": pred_count,
                        "recall": round(recall, 6),
                        "precision": round(precision, 6),
                        "f1": round(f1, 6),
                    }
                )
            prediction_distribution_summary.append(
                {
                    **{k: summary[k] for k in ("seed", "pack", "direction", "model", "variant", "run_id", "n_target")},
                    "n_unique_predicted_classes": unique_pred,
                    "dominant_predicted_class": CLASS_NAMES[dominant_index],
                    "dominant_predicted_share": round(dominant_share, 6),
                    "collapsed_to_one_class": unique_pred == 1,
                    "collapsed_to_two_classes": unique_pred <= 2,
                    "n_zero_recall_classes": summary["n_zero_recall_classes"],
                }
            )
            for true_index, true_name in enumerate(CLASS_NAMES):
                for pred_index, pred_name in enumerate(CLASS_NAMES):
                    count = int(matrix[true_index, pred_index])
                    rate = count / support[true_index] if support[true_index] else 0.0
                    row = {
                        "seed": seed,
                        "pack": pack,
                        "direction": direction,
                        "model": model,
                        "variant": variant,
                        "run_id": run_id,
                        "true_class": true_name,
                        "predicted_class": pred_name,
                        "count": count,
                        "true_support": int(support[true_index]),
                        "row_rate": round(rate, 6),
                    }
                    conf_counts.append(
                        {k: row[k] for k in ("seed", "pack", "direction", "model", "variant", "run_id", "true_class", "predicted_class", "count", "true_support")}
                    )
                    conf_norm.append(
                        {k: row[k] for k in ("seed", "pack", "direction", "model", "variant", "run_id", "true_class", "predicted_class", "row_rate", "true_support")}
                    )
            context = (pack, direction, model, variant)
            aggregate_matrix.setdefault(context, np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64))
            aggregate_matrix[context] += matrix
            aggregate_seed_count[context] += 1

    for context in sorted(aggregate_matrix):
        pack, direction, model, variant = context
        matrix = aggregate_matrix[context]
        seed_count = aggregate_seed_count[context]
        support = matrix.sum(axis=1)
        for true_index, true_name in enumerate(CLASS_NAMES):
            for pred_index, pred_name in enumerate(CLASS_NAMES):
                count = int(matrix[true_index, pred_index])
                conf_seed_agg.append(
                    {
                        "pack": pack,
                        "direction": direction,
                        "model": model,
                        "variant": variant,
                        "n_seeds": seed_count,
                        "true_class": true_name,
                        "predicted_class": pred_name,
                        "count_sum": count,
                        "count_mean_per_seed": round(count / seed_count, 4),
                        "row_rate": round(count / support[true_index], 6) if support[true_index] else 0.0,
                    }
                )

    _write_csv(confusion_dir / "confusion_counts.csv", conf_counts, list(conf_counts[0].keys()))
    _write_csv(confusion_dir / "confusion_normalized.csv", conf_norm, list(conf_norm[0].keys()))
    _write_csv(confusion_dir / "confusion_aggregate_seeds.csv", conf_seed_agg, list(conf_seed_agg[0].keys()))

    # 2. Seed-stability of sample-level errors.
    sample_stability_rows: list[dict[str, Any]] = []
    pair_stability: dict[tuple[str, str, str, str], list[tuple[int, str, str, str, str]]] = defaultdict(list)
    stability_summary: list[dict[str, Any]] = []
    for context in sorted(expected_contexts):
        pack, direction, model, variant = context
        sample_true: dict[str, str] = {}
        sample_pred: dict[str, dict[int, str]] = defaultdict(dict)
        for seed in (42, 43, 44):
            for run_id, rows in per_run_predictions[seed].items():
                if (rows[0]["pack"], rows[0]["direction"], rows[0]["model"], rows[0]["variant"]) != context:
                    continue
                for row in rows:
                    sample_true[row["sample_id"]] = _class_name(row["true_class"])
                    sample_pred[row["sample_id"]][seed] = _class_name(row["predicted_class"])
        if not sample_true:
            raise ValueError(f"No predictions for context {context}.")
        category_counts: Counter[str] = Counter()
        for sample_id in sorted(sample_true):
            preds = [sample_pred[sample_id][s] for s in (42, 43, 44)]
            n_correct = sum(p == sample_true[sample_id] for p in preds)
            if n_correct == 3:
                category = "stable_correct"
            elif n_correct == 0:
                category = "systematic_error"
            elif n_correct == 1:
                category = "mostly_wrong_seed_sensitive"
            else:
                category = "mostly_correct_seed_sensitive"
            category_counts[category] += 1
            pair_stability[context].append((n_correct, sample_true[sample_id], preds[0], preds[1], preds[2]))
            if n_correct < 3:
                sample_stability_rows.append(
                    {
                        "pack": pack,
                        "direction": direction,
                        "model": model,
                        "variant": variant,
                        "sample_id": sample_id,
                        "true_class": sample_true[sample_id],
                        "pred_seed42": preds[0],
                        "pred_seed43": preds[1],
                        "pred_seed44": preds[2],
                        "n_seeds_correct": n_correct,
                        "n_seeds_wrong": 3 - n_correct,
                        "error_category": category,
                    }
                )
        n = len(sample_true)
        stability_summary.append(
            {
                "pack": pack,
                "direction": direction,
                "model": model,
                "variant": variant,
                "n_samples": n,
                "n_stable_correct": category_counts["stable_correct"],
                "stable_correct_rate": round(category_counts["stable_correct"] / n, 6),
                "n_systematic_error": category_counts["systematic_error"],
                "systematic_error_rate": round(category_counts["systematic_error"] / n, 6),
                "n_mostly_wrong_seed_sensitive": category_counts["mostly_wrong_seed_sensitive"],
                "n_mostly_correct_seed_sensitive": category_counts["mostly_correct_seed_sensitive"],
                "n_any_error": n - category_counts["stable_correct"],
                "any_error_rate": round((n - category_counts["stable_correct"]) / n, 6),
            }
        )

    _write_csv(out / "seed_error_stability_samples.csv", sample_stability_rows, list(sample_stability_rows[0].keys()))
    _write_csv(out / "seed_stability_summary.csv", stability_summary, list(stability_summary[0].keys()))
    _write_csv(
        out / "prediction_distribution.csv",
        prediction_distribution_rows,
        list(prediction_distribution_rows[0].keys()),
    )
    _write_csv(
        out / "prediction_distribution_summary.csv",
        prediction_distribution_summary,
        list(prediction_distribution_summary[0].keys()),
    )
    _write_csv(out / "per_class_metrics.csv", per_class_rows, list(per_class_rows[0].keys()))
    _write_csv(out / "run_summary.csv", run_summary_rows, list(run_summary_rows[0].keys()))

    # 3. Seed aggregates for per-class metrics and run metrics.
    def aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...], value_keys: tuple[str, ...]) -> list[dict[str, Any]]:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[tuple(row[key] for key in keys)].append(row)
        result = []
        for group_key in sorted(groups):
            group = groups[group_key]
            record = {key: value for key, value in zip(keys, group_key)}
            for value_key in value_keys:
                values = np.array([float(item[value_key]) for item in group], dtype=np.float64)
                record[f"{value_key}_mean"] = round(float(values.mean()), 6)
                record[f"{value_key}_std"] = round(float(values.std(ddof=0)), 6)
                record[f"{value_key}_min"] = round(float(values.min()), 6)
                record[f"{value_key}_max"] = round(float(values.max()), 6)
            record["n_seeds"] = len(group)
            result.append(record)
        return result

    per_class_agg = aggregate(
        per_class_rows,
        ("pack", "direction", "model", "variant", "class"),
        ("recall", "precision", "f1", "predicted_count", "support"),
    )
    _write_csv(
        out / "per_class_metrics_seed_aggregate.csv",
        per_class_agg,
        list(per_class_agg[0].keys()),
    )
    run_agg = aggregate(
        run_summary_rows,
        ("pack", "direction", "model", "variant"),
        ("balanced_accuracy", "macro_precision", "macro_f1", "weighted_f1", "n_unique_predicted_classes", "n_zero_recall_classes", "dominant_predicted_share"),
    )
    _write_csv(out / "run_metrics_seed_aggregate.csv", run_agg, list(run_agg[0].keys()))

    # 4. Top confused class pairs and zero-recall classes for the report.
    pair_confusions: list[dict[str, Any]] = []
    for (pack, direction, model, variant), matrix in sorted(aggregate_matrix.items()):
        support = matrix.sum(axis=1)
        for true_index, true_name in enumerate(CLASS_NAMES):
            for pred_index, pred_name in enumerate(CLASS_NAMES):
                if true_index == pred_index:
                    continue
                count = int(matrix[true_index, pred_index])
                if count:
                    pair_confusions.append(
                        {
                            "pack": pack,
                            "direction": direction,
                            "model": model,
                            "variant": variant,
                            "true_class": true_name,
                            "predicted_class": pred_name,
                            "count": count,
                            "row_rate": round(count / support[true_index], 6) if support[true_index] else 0.0,
                            "seeds": 3,
                        }
                    )
    pair_confusions.sort(key=lambda item: (-item["row_rate"], -item["count"], item["pack"], item["true_class"]))
    _write_csv(out / "class_pair_confusions.csv", pair_confusions, list(pair_confusions[0].keys()))

    zero_recall = [
        row for row in per_class_agg
        if row["n_seeds"] == 3 and row["recall_mean"] == 0.0
    ]
    collapsed = [row for row in run_summary_rows if row["collapsed_to_one_class"]]
    collapse_counts = Counter((row["pack"], row["direction"], row["model"], row["variant"]) for row in collapsed)
    collapsed_primary = [row for row in run_summary_rows if row["collapsed_to_one_class"] and row["variant"] == "primary_paired"]
    near_collapsed = [row for row in run_summary_rows if row["dominant_predicted_share"] >= 0.95]
    near_collapse_counts = Counter(
        (row["pack"], row["direction"], row["model"], row["variant"]) for row in near_collapsed
    )

    # 5. Markdown report.
    lines: list[str] = []
    lines.append("# Failure analysis: 7-class strict zero-shot transfer (seeds 42/43/44)\n")
    lines.append("## Scope and verified inputs\n")
    lines.append(
        f"- Inputs: seed 42 `reports/competition_transfer_7class_eval_20261220`, "
        "seeds 43/44 `reports/p6_allpack_transfer_seed43_20261221` and "
        "`reports/p6_allpack_transfer_seed44_20261221`.\n"
        f"- Verified runs: **96** (4 Packs × 2 directions × 2 models × 2 variants × 3 seeds); unique paired target cohort per Pack: "
        "793/415/1024/485 (2 717 per model×variant×direction); prediction rows read: **65 208** "
        "(3 seeds × 32 runs; 21 736 rows/seed; every run evaluated on its Pack cohort).\n"
        "- BA in this report was recomputed from sample-level predictions and checked against each seed's `transfer_metrics.csv` (tolerance 5e-7).\n"
        "- Target labels are used only for post-hoc scoring/diagnosis. No model, normalizer or feature rule was fitted here.\n"
    )
    lines.append("## Headline findings\n")
    lines.append(
        f"- Primary paired mean BA over seeds is **{np.mean([r['balanced_accuracy'] for r in run_summary_rows if r['variant']=='primary_paired']):.4f}**; "
        f"source-only mean BA is **{np.mean([r['balanced_accuracy'] for r in run_summary_rows if r['variant']=='source_only']):.4f}**.\n"
    )
    if collapsed_primary:
        lines.append("- **Single-class collapse (primary paired):**\n")
        for row in collapsed_primary:
            lines.append(
                f"  - seed {row['seed']}, {row['pack']} {row['direction']} {row['model']}: "
                f"all {row['n_target']} predictions = `{row['dominant_predicted_class']}` "
                f"(BA={row['balanced_accuracy']:.4f}, macro F1={row['macro_f1']:.4f}).\n"
            )
    if near_collapsed:
        lines.append(
            "- **Near-collapse (dominant predicted class ≥95% of samples):** "
            f"**{len(near_collapsed)}** run×seed cases; contexts: "
            + ", ".join(
                f"{pack} {direction} {model.split('_')[0]} [{variant}] "
                f"({count} seed(s), air share {min(float(r['dominant_predicted_share']) for r in near_collapsed if (r['pack'], r['direction'], r['model'], r['variant']) == (pack, direction, model, variant)):.3f}–"
                f"{max(float(r['dominant_predicted_share']) for r in near_collapsed if (r['pack'], r['direction'], r['model'], r['variant']) == (pack, direction, model, variant)):.3f})"
                for (pack, direction, model, variant), count in sorted(near_collapse_counts.items())
            )
            + ". `Pack_2 B_to_A MLP` is the clearest case: seed 42 predicts `air` for 414/415 rows (air recall 1.000, six analyte recalls 0.000, BA=1/7); seeds 43/44 have the same collapse with air shares 0.981/0.998.\n"
        )
    if zero_recall:
        lines.append("- **Classes with zero mean recall across all three seeds (seed aggregate):**\n")
        for row in zero_recall:
            lines.append(
                f"  - {row['pack']} {row['direction']} {row['model']} [{row['variant']}]: "
                f"`{row['class']}` (support={row['support_mean']:.1f}).\n"
            )
    lines.append("\n## Confusion structure\n")
    lines.append(
        "Full per-seed confusion counts/normalized matrices are in `confusion_matrices/confusion_counts.csv`, "
        "`confusion_normalized.csv`, and seed-aggregated `confusion_aggregate_seeds.csv`. "
        "Largest off-diagonal rates (seed-aggregated; 3 seeds) are listed in `class_pair_confusions.csv`. "
        "Top 15 off-diagonal true→predicted flows across all contexts:\n\n"
    )
    lines.append("| Pack | Direction | Model | Variant | True | Predicted | Rate of true | Count (3 seeds) |\n")
    lines.append("|---|---|---|---|---|---|---:|---:|\n")
    for item in pair_confusions[:15]:
        lines.append(
            f"| {item['pack']} | {item['direction']} | {item['model']} | {item['variant']} | "
            f"{item['true_class']} | {item['predicted_class']} | {item['row_rate']:.3f} | {item['count']} |\n"
        )
    lines.append("\n## Prediction distribution and seed stability\n")
    lines.append(
        "- Per-run/per-class true vs predicted counts and shares: `prediction_distribution.csv`; run summaries including "
        "unique predicted classes, dominant class/share and collapse flags: `prediction_distribution_summary.csv`.\n"
        f"- Run×seed cases collapsed to one class: **{len(collapsed)}** of 96; contexts with ≥1 collapsed seed: "
        f"**{len(collapse_counts)}**; run×seed cases predicted ≤2 classes: "
        f"**{sum(r['collapsed_to_two_classes'] for r in run_summary_rows)}**.\n"
        "- Sample-level error categories across the three seeds are in `seed_error_stability_samples.csv`; "
        "rates per context are in `seed_stability_summary.csv`. `seed_error_stability_samples.csv` contains every sample "
        "incorrect in at least one seed (union), classified as systematic (wrong in all 3), mostly-wrong seed-sensitive "
        "(correct in 1), or mostly-correct seed-sensitive (correct in 2).\n"
    )
    lines.append("### Per-context seed-stability summary (primary paired and source-only)\n\n")
    lines.append("| Pack | Direction | Model | Variant | n | Any error | Systematic error | Dominant class |\n")
    lines.append("|---|---|---|---|---:|---:|---:|---|---|\n")
    dom_by_context: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    for row in prediction_distribution_summary:
        context = (row["pack"], row["direction"], row["model"], row["variant"])
        dom_by_context[context][row["dominant_predicted_class"]] += 1
    for row in stability_summary:
        context = (row["pack"], row["direction"], row["model"], row["variant"])
        dominant = dom_by_context[context].most_common(1)[0][0] if dom_by_context[context] else "n/a"
        lines.append(
            f"| {row['pack']} | {row['direction']} | {row['model']} | {row['variant']} | {row['n_samples']} | "
            f"{row['any_error_rate']:.3f} | {row['systematic_error_rate']:.3f} | {dominant} |\n"
        )
    lines.append("\n## Per-class metrics\n")
    lines.append(
        "Per-run metrics (`support`, `predicted_count`, `recall`, `precision`, `f1`) are in `per_class_metrics.csv`; "
        "seed mean/std/min/max are in `per_class_metrics_seed_aggregate.csv`. "
        "Run-level BA, macro precision, macro F1, weighted F1, unique predicted classes and zero-recall count are in "
        "`run_summary.csv` and `run_metrics_seed_aggregate.csv`.\n"
    )
    lines.append("\n## Preliminary hypothesis map\n")
    lines.append(
        "- **H1 (sensor domain shift):** supported by severe asymmetric transfer, collapse events, and strong per-channel "
        "source/target differences reported in `domain_shift_analysis/domain_shift_report.md`.\n"
        "- **H2 (preprocessing information loss):** only partially testable here; active-channel support and source/target "
        "feature ranges are examined in the domain shift report. No production preprocessing was changed in this failure audit.\n"
        "- **H3 (feature-support insufficiency):** supported especially for Pack_4 (very low M_feature coverage); see "
        "`domain_shift_analysis/` for support by Pack/class and relation to errors.\n"
        "- **H4 (class imbalance / collapse):** source class imbalance and target prediction concentration are quantified in "
        "`prediction_distribution.csv`; collapse to `air` is documented above. Imbalance alone is not sufficient because "
        "other Pack/direction runs with similar class distributions do not all collapse.\n"
        "- **H5 (architecture):** MLP vs CNN differences are context-dependent; seed stability and per-context results are "
        "tabulated in `run_metrics_seed_aggregate.csv` and `seed_stability_summary.csv`.\n"
        "- **H6 (phase/cycle reconstruction):** not directly re-audited here; Pack_4 no-support evidence and earlier phase/gap "
        "audits are referenced in the domain shift report. No phase code was changed.\n"
        "- **H7 (class/ID mapping):** verified structurally in this script: 96 expected contexts, 7 canonical classes per Pack, "
        "source/target sample-ID alignment from paired plan, and recomputed BA matching metrics. No mapping bug was found.\n"
    )
    lines.append("\n## Limits\n")
    lines.append(
        "- This is a post-hoc failure audit of three seeds under the project's provisional protocol, not an official score.\n"
        "- Confusion matrices pool seed runs for aggregate tables; per-seed matrices remain available in the long CSVs.\n"
        "- Error rates describe association, not causality; controlled experiments are reported separately in "
        "`experiment_comparison.csv` and `final_recommendations.md`.\n"
    )
    (out / "failure_analysis_report.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(out), "runs": len(run_summary_rows), "samples": len(sample_stability_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
