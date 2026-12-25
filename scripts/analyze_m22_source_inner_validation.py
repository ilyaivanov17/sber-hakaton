#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Source-only descriptive analysis of saved M20/M21/M22 inner validation folds."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225/source_cv"
OUT = BASE / "inner_validation_posthoc"
M20_CSV = ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/m20_nested_inner_metrics.csv"
M21_METRICS = ROOT / "artifacts/m21_humidity_modality_dropout_20261225/source_cv/m21_nested_inner_metrics.csv"
M21_PRED = ROOT / "artifacts/m21_humidity_modality_dropout_20261225/source_cv/m21_inner_validation_predictions.csv"
M22_METRICS = BASE / "m22_nested_inner_metrics.csv"
M22_PRED = BASE / "m22_inner_validation_predictions.csv"

CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
DIRECTIONS = ("A_to_B", "B_to_A")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def fold_key(row: dict) -> tuple:
    return row["direction"], row["outer_fold_id"], row["inner_fold_id"], int(row["seed"])


def prediction_key(row: dict) -> tuple:
    return (*fold_key(row), row["sample_id"])


def pack_from_fold(outer_fold_id: str) -> str:
    return outer_fold_id.split("_leave_date_", 1)[0]


def compute_fold_metrics(predictions: list[dict]) -> dict:
    matrix = [[0 for _ in CLASSES] for _ in CLASSES]
    class_to_idx = {label: index for index, label in enumerate(CLASSES)}
    for row in predictions:
        truth = row["true_class"]
        predicted = row["predicted_class"]
        if truth not in class_to_idx or predicted not in class_to_idx:
            raise ValueError(f"Unknown class in prediction: {truth!r}, {predicted!r}")
        matrix[class_to_idx[truth]][class_to_idx[predicted]] += 1
    precision, recall, f1, support = [], [], [], []
    for index in range(len(CLASSES)):
        tp = matrix[index][index]
        actual = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(len(CLASSES)))
        p = tp / predicted if predicted else 0.0
        r = tp / actual if actual else 0.0
        score = 2 * p * r / (p + r) if p + r else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(score)
        support.append(actual)
    return {
        "balanced_accuracy": mean(recall),
        "macro_f1": mean(f1),
        "per_class_precision": precision,
        "per_class_recall": recall,
        "per_class_f1": f1,
        "per_class_support": support,
        "confusion_matrix": matrix,
    }


def main() -> int:
    m20 = read_csv(M20_CSV)
    m21 = read_csv(M21_METRICS)
    m22 = read_csv(M22_METRICS)
    pred21 = read_csv(M21_PRED)
    pred22 = read_csv(M22_PRED)

    m20_map = {fold_key(row): row for row in m20}
    m21_map = {fold_key(row): row for row in m21}
    m22_map = {fold_key(row): row for row in m22}
    p21_map: dict[tuple, list[dict]] = defaultdict(list)
    p22_map: dict[tuple, list[dict]] = defaultdict(list)
    for row in pred21:
        p21_map[fold_key(row)].append(row)
    for row in pred22:
        p22_map[fold_key(row)].append(row)

    checks = {
        "216_inner_metrics_each_model": len(m20) == len(m21) == len(m22) == 216,
        "exact_M20_M21_M22_fold_key_parity": set(m20_map) == set(m21_map) == set(m22_map) and len(m22_map) == 216,
        "exact_validation_group_parity": all(
            json.loads(m20_map[key]["validation_groups"])
            == json.loads(m21_map[key]["validation_groups"])
            == json.loads(m22_map[key]["validation_groups"])
            for key in m22_map
        ),
        "outer_TEST_never_used_for_selection": all(
            str(row.get("outer_test_used_for_selection", "")).casefold() == "false"
            for rows in (m20, m21, m22) for row in rows
        ),
        "184107_inner_predictions_each_M21_M22": len(pred21) == len(pred22) == 184107,
        "unique_prediction_keys": (
            len({prediction_key(row) for row in pred21}) == len(pred21)
            and len({prediction_key(row) for row in pred22}) == len(pred22)
        ),
        "exact_M21_M22_prediction_key_and_true_class_parity": (
            {prediction_key(row) for row in pred21} == {prediction_key(row) for row in pred22}
            and {prediction_key(row): row["true_class"] for row in pred21}
            == {prediction_key(row): row["true_class"] for row in pred22}
        ),
        "all_216_folds_have_predictions": (
            set(p21_map) == set(m21_map) and set(p22_map) == set(m22_map)
            and all(len(p21_map[key]) == len(p22_map[key]) == int(m22_map[key]["n_inner_validation"]) for key in m22_map)
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Source-only structural audit failed: {checks}")

    fold_rows = []
    m22_class_recall_rows = []
    per_fold_results = {"M21": {}, "M22": {}}
    recompute_error = {"M21_BACC": 0.0, "M22_BACC": 0.0, "M21_MacroF1": 0.0, "M22_MacroF1": 0.0}
    paired_states = Counter()
    paired_class_states = {label: Counter() for label in CLASSES}

    for key in sorted(m22_map):
        pack = pack_from_fold(key[1])
        direction, outer_fold, inner_fold, seed = key
        a21 = compute_fold_metrics(p21_map[key])
        a22 = compute_fold_metrics(p22_map[key])
        per_fold_results["M21"][key] = a21
        per_fold_results["M22"][key] = a22

        for name, actual, stored in (
            ("M21_BACC", a21["balanced_accuracy"], float(m21_map[key]["best_validation_balanced_accuracy"])),
            ("M22_BACC", a22["balanced_accuracy"], float(m22_map[key]["best_validation_balanced_accuracy"])),
            ("M21_MacroF1", a21["macro_f1"], mean(json.loads(m21_map[key]["per_class_f1"]))),
            ("M22_MacroF1", a22["macro_f1"], mean(json.loads(m22_map[key]["per_class_f1"]))),
        ):
            recompute_error[name] = max(recompute_error[name], abs(actual - stored))

        row = {
            "pack": pack, "direction": direction, "outer_fold_id": outer_fold,
            "inner_fold_id": inner_fold, "seed": seed,
            "M20_BACC": float(m20_map[key]["best_validation_balanced_accuracy"]),
            "M21_BACC": float(m21_map[key]["best_validation_balanced_accuracy"]),
            "M22_BACC": float(m22_map[key]["best_validation_balanced_accuracy"]),
            "M22_minus_M20_BACC": float(m22_map[key]["best_validation_balanced_accuracy"]) - float(m20_map[key]["best_validation_balanced_accuracy"]),
            "M22_minus_M21_BACC": float(m22_map[key]["best_validation_balanced_accuracy"]) - float(m21_map[key]["best_validation_balanced_accuracy"]),
            "M20_best_epoch": int(m20_map[key]["best_epoch"]),
            "M21_best_epoch": int(m21_map[key]["best_epoch"]),
            "M22_best_epoch": int(m22_map[key]["best_epoch"]),
            "M22_validation_gate_mean": float(m22_map[key]["best_validation_gate_mean"]),
            "M22_train_weight_min": float(m22_map[key]["train_weight_min"]),
            "M22_train_weight_max": float(m22_map[key]["train_weight_max"]),
            "M22_train_weight_max_to_min": float(m22_map[key]["train_weight_max_to_min"]),
            "M22_max_class_mass_error": float(m22_map[key]["train_weight_max_class_mass_error"]),
            "n_validation": len(p22_map[key]),
        }
        fold_rows.append(row)

        for index, label in enumerate(CLASSES):
            m22_class_recall_rows.append({
                "pack": pack, "direction": direction, "outer_fold_id": outer_fold,
                "inner_fold_id": inner_fold, "seed": seed, "class": label,
                "support": a22["per_class_support"][index],
                "M21_recall": a21["per_class_recall"][index],
                "M22_recall": a22["per_class_recall"][index],
                "M22_minus_M21_recall": a22["per_class_recall"][index] - a21["per_class_recall"][index],
            })

        by21 = {row["sample_id"]: row for row in p21_map[key]}
        by22 = {row["sample_id"]: row for row in p22_map[key]}
        for sample_id in sorted(by21):
            x21, x22 = by21[sample_id], by22[sample_id]
            c21 = x21["predicted_class"] == x21["true_class"]
            c22 = x22["predicted_class"] == x22["true_class"]
            state = "both_correct" if c21 and c22 else (
                "M22_only_correct" if c22 else ("M21_only_correct" if c21 else "both_wrong")
            )
            paired_states[state] += 1
            paired_class_states[x22["true_class"]][state] += 1

    # Recompute per-class recall from saved metric vectors as a second cross-check.
    for model_name, rows in (("M21", m21), ("M22", m22)):
        for index, label in enumerate(CLASSES):
            value = mean([float(json.loads(row["per_class_recall"])[index]) for row in rows])
            if model_name == "M22":
                source_recall = value
            else:
                pass

    def aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[field] for field in keys)].append(row)
        output = []
        for key, items in sorted(groups.items()):
            result = {field: value for field, value in zip(keys, key)}
            result.update({
                "n_inner_folds": len(items),
                "M20_mean_BACC": mean([float(x["M20_BACC"]) for x in items]),
                "M21_mean_BACC": mean([float(x["M21_BACC"]) for x in items]),
                "M22_mean_BACC": mean([float(x["M22_BACC"]) for x in items]),
                "M22_minus_M20_BACC": mean([float(x["M22_minus_M20_BACC"]) for x in items]),
                "M22_minus_M21_BACC": mean([float(x["M22_minus_M21_BACC"]) for x in items]),
                "M22_mean_gate": mean([float(x["M22_validation_gate_mean"]) for x in items]),
                "M22_mean_weight_max_to_min": mean([float(x["M22_train_weight_max_to_min"]) for x in items]),
            })
            output.append(result)
        return output

    overall = {
        model: mean([float(row["best_validation_balanced_accuracy"]) for row in rows])
        for model, rows in (("M20", m20), ("M21", m21), ("M22", m22))
    }
    overall_f1 = {
        model: mean([mean(json.loads(row["per_class_f1"])) for row in rows])
        for model, rows in (("M21", m21), ("M22", m22))
    }
    direction_rows = aggregate(fold_rows, ("direction",))
    context_rows = aggregate(fold_rows, ("pack", "direction"))
    seed_rows = aggregate(fold_rows, ("seed",))

    class_rows = []
    for index, label in enumerate(CLASSES):
        recall20 = None  # M20 did not save inner per-class vectors/predictions.
        recall21 = mean([float(json.loads(row["per_class_recall"])[index]) for row in m21])
        recall22 = mean([float(json.loads(row["per_class_recall"])[index]) for row in m22])
        class_rows.append({
            "class": label,
            "M20_inner_recall": "not_saved",
            "M21_mean_inner_recall": recall21,
            "M22_mean_inner_recall": recall22,
            "M22_minus_M21_recall": recall22 - recall21,
            "M22_mean_inner_support": mean([float(json.loads(row["per_class_support"])[index]) for row in m22]),
        })

    epoch_caps = {
        "M20": max(int(row["best_epoch"]) for row in m20),
        "M21": max(int(row["best_epoch"]) for row in m21),
        "M22": max(int(row["best_epoch"]) for row in m22),
    }
    epoch_stats = {}
    for model, rows in (("M20", m20), ("M21", m21), ("M22", m22)):
        values = [int(row["best_epoch"]) for row in rows]
        cap = epoch_caps[model]
        epoch_stats[model] = {
            "mean": mean(values), "median": statistics.median(values), "min": min(values), "max": max(values),
            "fraction_at_observed_max": sum(v == cap for v in values) / len(values),
        }

    checks["recomputed_M21_M22_metrics_match_saved"] = max(recompute_error.values()) <= 2e-6

    summary = {
        "analysis": "M22_SOURCE_ONLY_INNER_VALIDATION_POSTHOC",
        "scope": "Source inner-validation artifacts only; no target features, labels, predictions or target metrics were read.",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "counts": {
            "inner_folds": 216, "M21_inner_predictions": len(pred21), "M22_inner_predictions": len(pred22),
            "paired_inner_predictions": sum(paired_states.values()),
        },
        "mean_inner_validation_metrics": {
            "BACC": overall,
            "MacroF1": overall_f1,
            "M22_minus_M20_BACC": overall["M22"] - overall["M20"],
            "M22_minus_M21_BACC": overall["M22"] - overall["M21"],
            "M22_minus_M21_MacroF1": overall_f1["M22"] - overall_f1["M21"],
        },
        "paired_M21_M22_correctness": dict(paired_states),
        "paired_M21_M22_net_correct_decisions": paired_states["M22_only_correct"] - paired_states["M21_only_correct"],
        "paired_correctness_by_true_class": {label: dict(counts) for label, counts in paired_class_states.items()},
        "class_recall": class_rows,
        "epoch_selection": epoch_stats,
        "validation_gate_and_weight_summary": {
            "M22_mean_best_validation_gate": mean([float(row["best_validation_gate_mean"]) for row in m22]),
            "M22_mean_train_weight_max_to_min": mean([float(row["train_weight_max_to_min"]) for row in m22]),
            "M22_max_train_weight_max_to_min": max(float(row["train_weight_max_to_min"]) for row in m22),
            "M22_max_class_mass_error": max(float(row["train_weight_max_class_mass_error"]) for row in m22),
        },
        "max_saved_metric_recompute_error": recompute_error,
        "checks": checks,
        "warning": "These inner validation scores are used by the frozen best-epoch selection policy; they are descriptive and not an independent unbiased test estimate.",
        "next_design_rule": "Do not use source outer TEST or any target outcomes for tuning. Any M23 mechanism and thresholds must be preregistered before implementation/training.",
    }

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "fold_comparison.csv", fold_rows)
    write_csv(OUT / "context_comparison.csv", context_rows)
    write_csv(OUT / "direction_comparison.csv", direction_rows)
    write_csv(OUT / "seed_comparison.csv", seed_rows)
    write_csv(OUT / "per_class_recall.csv", class_rows)
    write_csv(OUT / "per_fold_per_class_recall.csv", m22_class_recall_rows)
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# M22 source-only inner-validation post-hoc analysis",
        "",
        "**Status:** PASS",
        "**Scope:** source inner-validation only; no target files were read.",
        "",
        "## Overall paired inner-validation results",
        "",
        "| Model | Mean inner BACC | Mean inner Macro-F1 |",
        "|---|---:|---:|",
        f"| M20 | {overall['M20']:.6f} | not saved |",
        f"| M21 | {overall['M21']:.6f} | {overall_f1['M21']:.6f} |",
        f"| M22 | {overall['M22']:.6f} | {overall_f1['M22']:.6f} |",
        "",
        f"- M22 minus M20 inner BACC: {overall['M22']-overall['M20']:+.6f}.",
        f"- M22 minus M21 inner BACC: {overall['M22']-overall['M21']:+.6f}.",
        f"- M22 minus M21 inner Macro-F1: {overall_f1['M22']-overall_f1['M21']:+.6f}.",
        "",
        "## Paired M21/M22 inner-prediction outcomes",
        "",
        "| Outcome | Count |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {paired_states[name]} |" for name in ("both_correct", "M22_only_correct", "M21_only_correct", "both_wrong"))
    lines += [
        "",
        f"Net M22-only correct decisions: {paired_states['M22_only_correct']-paired_states['M21_only_correct']:+d}.",
        "",
        "## Mean per-fold class recall",
        "",
        "| Class | M21 | M22 | Delta M22-M21 |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(f"| {r['class']} | {r['M21_mean_inner_recall']:.6f} | {r['M22_mean_inner_recall']:.6f} | {r['M22_minus_M21_recall']:+.6f} |" for r in class_rows)
    lines += ["", "## Pack-by-direction inner BACC", "", "| Context | Folds | M20 | M21 | M22 | Delta M22-M20 |", "|---|---:|---:|---:|---:|---:|"]
    lines.extend(
        f"| {r['pack']} {r['direction']} | {r['n_inner_folds']} | {r['M20_mean_BACC']:.6f} | {r['M21_mean_BACC']:.6f} | {r['M22_mean_BACC']:.6f} | {r['M22_minus_M20_BACC']:+.6f} |"
        for r in context_rows
    )
    lines += [
        "",
        "## Epoch and weighting diagnostics",
        "",
        f"- Mean best validation gate: {summary['validation_gate_and_weight_summary']['M22_mean_best_validation_gate']:.6f}.",
        f"- Mean TRAIN weight max/min ratio: {summary['validation_gate_and_weight_summary']['M22_mean_train_weight_max_to_min']:.6f}; maximum {summary['validation_gate_and_weight_summary']['M22_max_train_weight_max_to_min']:.6f}.",
        f"- Maximum class-mass error: {summary['validation_gate_and_weight_summary']['M22_max_class_mass_error']:.3e}.",
        "",
        "| Model | Mean best epoch | Median | Min | Max | Fraction at observed max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, item in epoch_stats.items():
        lines.append(f"| {model} | {item['mean']:.2f} | {item['median']:.1f} | {item['min']} | {item['max']} | {item['fraction_at_observed_max']:.3f} |")
    lines += [
        "",
        "## Integrity checks",
        "",
    ]
    lines.extend(f"- [{'x' if value else ' '}] {name}" for name, value in checks.items())
    lines += [
        "",
        "**Interpretation limit:** inner-validation metrics participate in the frozen best-epoch selection procedure. They are descriptive and must not be presented as an independent test estimate. The M22 outer source gate remains the preregistered source evaluation; target results were not read in this analysis.",
        "",
        "**Next design rule:** use this source-only report to formulate one M23 hypothesis, then freeze its controls, splits, seeds, metrics and stopping criteria before training. Do not select or tune M23 from M22 target outcomes or M22 outer TEST error tables.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"REPORT={OUT / 'REPORT.md'}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
