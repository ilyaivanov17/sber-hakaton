#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Descriptive source-only M18/M20 nested-CV error analysis.

Uses frozen outer-test source predictions only. No target data, training,
model selection, or hyperparameter tuning is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
M20 = ROOT / "artifacts/m20_residual_humidity_gating_20261225"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
PROTOCOL = "nested_pack_date_grouped_3fold_v1"
EXPECTED_RUNS = 72
EXPECTED_ROWS = 16737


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


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values):
    return sum(values) / len(values) if values else None


def parse_json_cell(value: str):
    return json.loads(value) if isinstance(value, str) else value


def context_from_fold(fold_id: str) -> tuple[str, str]:
    match = re.fullmatch(r"(Pack_[1-4])_leave_date_(\d{4}-\d{2}-\d{2})", fold_id)
    if not match:
        raise RuntimeError(f"Unexpected nested source fold_id: {fold_id!r}")
    return match.group(1), match.group(2)


def metric_from_predictions(rows: list[dict], predicted_field: str) -> dict:
    confusion = {actual: Counter() for actual in CLASSES}
    for row in rows:
        actual, predicted = row["true_class"], row[predicted_field]
        if actual not in CLASSES or predicted not in CLASSES:
            raise RuntimeError(f"Unknown class in source prediction row: {actual!r}, {predicted!r}")
        confusion[actual][predicted] += 1
    recalls, f1s, supports = [], [], []
    for class_name in CLASSES:
        support = sum(confusion[class_name].values())
        tp = confusion[class_name][class_name]
        predicted_count = sum(confusion[actual][class_name] for actual in CLASSES)
        recall = tp / support if support else 0.0
        precision = tp / predicted_count if predicted_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
    n = len(rows)
    correct = sum(confusion[class_name][class_name] for class_name in CLASSES)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "balanced_accuracy": mean(recalls),
        "macro_f1": mean(f1s),
        "per_class_recall": recalls,
        "per_class_f1": f1s,
        "per_class_support": supports,
        "confusion_matrix": [[confusion[a][p] for p in CLASSES] for a in CLASSES],
    }


def paired_counts(rows: list[dict]) -> dict:
    counter = Counter(row["paired_outcome"] for row in rows)
    return {
        "n_prediction_rows": len(rows),
        "n_unique_source_samples": len({(r["pack"], r["direction"], r["test_date"], r["sample_id"]) for r in rows}),
        "both_correct": counter["both_correct"],
        "M20_only_correct": counter["M20_only_correct"],
        "M18_only_correct": counter["M18_only_correct"],
        "both_wrong": counter["both_wrong"],
        "net_M20_correct_rows": counter["M20_only_correct"] - counter["M18_only_correct"],
    }


def load_source_predictions(path: Path) -> dict:
    rows = read_csv(path)
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"{path}: expected {EXPECTED_ROWS} source prediction rows, got {len(rows)}")
    result = {}
    for row in rows:
        pack, date = context_from_fold(row["fold_id"])
        if row["direction"] not in DIRECTIONS or int(row["seed"]) not in SEEDS:
            raise RuntimeError(f"Unexpected direction/seed: {row}")
        if row["true_class"] not in CLASSES or row["predicted_class"] not in CLASSES:
            raise RuntimeError(f"Unknown class in {path}: {row}")
        key = (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])
        if key in result:
            raise RuntimeError(f"Duplicate source prediction key in {path}: {key}")
        result[key] = {
            **row, "pack": pack, "test_date": date, "seed": int(row["seed"]),
        }
    return result


def load_metric_rows(path: Path) -> dict:
    rows = read_csv(path)
    if len(rows) != EXPECTED_RUNS:
        raise RuntimeError(f"{path}: expected {EXPECTED_RUNS} metric rows, got {len(rows)}")
    result = {}
    for row in rows:
        key = (row["direction"], row["fold_id"], int(row["seed"]))
        if key in result:
            raise RuntimeError(f"Duplicate metric key in {path}: {key}")
        if row.get("nested_cv_protocol") != PROTOCOL:
            raise RuntimeError(f"Wrong nested source protocol in {path}: {row.get('nested_cv_protocol')}")
        if str(row.get("outer_test_used_for_selection", "")).casefold() != "false":
            raise RuntimeError(f"Outer TEST selection flag is not false: {path} {key}")
        if row.get("model_fit_status") != "nested_refit":
            raise RuntimeError(f"Unexpected model fit status: {path} {key}")
        result[key] = row
    if len(result) != EXPECTED_RUNS:
        raise RuntimeError(f"Metric keys are not unique: {path}")
    return result


def compare_saved_metric(recomputed: dict, saved: dict, model: str, key: tuple) -> list[dict]:
    checks = []
    for field in ("accuracy", "balanced_accuracy", "macro_f1"):
        diff = abs(float(recomputed[field]) - float(saved[field]))
        checks.append({
            "model": model, "run_key": "|".join(map(str, key)),
            "field": field, "absolute_difference": diff,
        })
    saved_recall = parse_json_cell(saved["per_class_recall"])
    for index, name in enumerate(CLASSES):
        checks.append({
            "model": model, "run_key": "|".join(map(str, key)),
            "field": "recall_" + name,
            "absolute_difference": abs(recomputed["per_class_recall"][index] - float(saved_recall[index])),
        })
    if recomputed["confusion_matrix"] != parse_json_cell(saved["confusion_matrix"]):
        raise RuntimeError(f"{model} confusion matrix does not reproduce saved metric row: {key}")
    if recomputed["n"] != int(saved["n"]):
        raise RuntimeError(f"{model} support count does not reproduce saved metric row: {key}")
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(M20 / "source_cv_comparison_M18_M20_20261225"))
    args = parser.parse_args()
    out = Path(args.out).resolve()

    m18_pred_path = M18 / "source_cv/m18_source_cv_predictions.csv"
    m20_pred_path = M20 / "source_cv/m20_source_cv_predictions.csv"
    m18_metric_path = M18 / "source_cv/m18_source_cv_metrics.csv"
    m20_metric_path = M20 / "source_cv/m20_source_cv_metrics.csv"
    m18_audit_path = M18 / "source_cv/autonomous_postrun_audit.json"
    m20_audit_path = M20 / "source_cv/m20_postrun_audit.json"
    m18_gate_path = M18 / "source_cv/source_gate.json"
    m20_gate_path = M20 / "source_cv/source_gate.json"

    m18_audit = json.loads(m18_audit_path.read_text(encoding="utf-8-sig"))
    m20_audit = json.loads(m20_audit_path.read_text(encoding="utf-8-sig"))
    m18_gate = json.loads(m18_gate_path.read_text(encoding="utf-8-sig"))
    m20_gate = json.loads(m20_gate_path.read_text(encoding="utf-8-sig"))
    if (
        m18_audit.get("SourceGatePass") is not True
        or m18_audit.get("HGateCoveragePass") is not True
        or m18_audit.get("TargetUsed") is not False
        or m18_audit.get("MetricKeyParity") is not True
        or m18_audit.get("PredictionIdParity") is not True
        or int(m18_audit.get("M18MetricRows", 0)) != EXPECTED_RUNS
        or int(m18_audit.get("M18PredictionRows", 0)) != EXPECTED_ROWS
    ):
        raise RuntimeError("M18 legacy source audit checks are incomplete or not passing.")
    if (
        m20_audit.get("status") != "PASS"
        or m20_audit.get("target_used") is not False
        or not all(value is True for value in m20_audit.get("checks", {}).values())
    ):
        raise RuntimeError("M20 source integrity audit is not PASS or target-unused.")
    if m18_gate.get("target_used", False) is not False or m20_gate.get("target_used", False) is not False:
        raise RuntimeError("M18/M20 source gate indicates target use.")
    if m18_gate.get("pass") is not True or m20_gate.get("pass") is not True:
        raise RuntimeError("M18/M20 source gate is not PASS.")

    m18_pred = load_source_predictions(m18_pred_path)
    m20_pred = load_source_predictions(m20_pred_path)
    if set(m18_pred) != set(m20_pred):
        raise RuntimeError(
            f"M18/M20 source key mismatch: M18-only={len(set(m18_pred)-set(m20_pred))}, "
            f"M20-only={len(set(m20_pred)-set(m18_pred))}"
        )
    for key in m18_pred:
        if m18_pred[key]["true_class"] != m20_pred[key]["true_class"]:
            raise RuntimeError(f"True-class mismatch for paired source row: {key}")

    m18_metrics = load_metric_rows(m18_metric_path)
    m20_metrics = load_metric_rows(m20_metric_path)
    if set(m18_metrics) != set(m20_metrics):
        raise RuntimeError("M18/M20 source metric run keys differ.")
    prediction_run_keys = {
        (row["direction"], row["fold_id"], row["seed"])
        for row in m18_pred.values()
    }
    if prediction_run_keys != set(m18_metrics):
        raise RuntimeError("Source prediction run keys do not match saved source metric run keys.")

    records = []
    for key in sorted(m18_pred):
        a, b = m18_pred[key], m20_pred[key]
        true_class = a["true_class"]
        m18_correct, m20_correct = a["predicted_class"] == true_class, b["predicted_class"] == true_class
        if m18_correct and m20_correct:
            outcome = "both_correct"
        elif m20_correct:
            outcome = "M20_only_correct"
        elif m18_correct:
            outcome = "M18_only_correct"
        else:
            outcome = "both_wrong"
        records.append({
            "direction": a["direction"], "fold_id": a["fold_id"], "seed": a["seed"],
            "pack": a["pack"], "test_date": a["test_date"], "sample_id": a["sample_id"],
            "true_class": true_class, "M18_pred": a["predicted_class"], "M20_pred": b["predicted_class"],
            "M18_correct": int(m18_correct), "M20_correct": int(m20_correct),
            "correctness_delta": int(m20_correct) - int(m18_correct), "paired_outcome": outcome,
            "humidity_available_M18": a.get("humidity_available", ""),
            "humidity_available_M20": b.get("humidity_available", ""),
            "M20_fallback_pred": b.get("fallback_predicted_class", ""),
        })

    run_groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        run_groups[(row["direction"], row["fold_id"], row["seed"])].append(row)
    checks, run_metrics = [], []
    for key, rows in sorted(run_groups.items()):
        pack, date = context_from_fold(key[1])
        for model in ("M18", "M20"):
            computed = metric_from_predictions(rows, model + "_pred")
            saved = (m18_metrics if model == "M18" else m20_metrics)[key]
            checks.extend(compare_saved_metric(computed, saved, model, key))
            run_metrics.append({
                "model": model, "pack": pack, "direction": key[0], "test_date": date,
                "fold_id": key[1], "seed": key[2], "n": computed["n"],
                "balanced_accuracy": computed["balanced_accuracy"],
                "accuracy": computed["accuracy"], "macro_f1": computed["macro_f1"],
                "per_class_recall": json.dumps(computed["per_class_recall"]),
                "per_class_support": json.dumps(computed["per_class_support"]),
            })
    if len(run_groups) != EXPECTED_RUNS:
        raise RuntimeError(f"Expected {EXPECTED_RUNS} unique source runs, got {len(run_groups)}")
    max_metric_diff = max(row["absolute_difference"] for row in checks)
    if max_metric_diff > 1e-6:
        raise RuntimeError(f"Saved source metric reproduction exceeded 1e-6: {max_metric_diff}")
    write_csv(out / "run_metrics_recomputed.csv", run_metrics)
    write_csv(out / "metric_reproduction_checks.csv", checks)

    context_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            dates = sorted({
                row["test_date"] for row in records
                if row["pack"] == pack and row["direction"] == direction
            })
            for date in dates:
                subset = [r for r in records if r["pack"] == pack and r["direction"] == direction and r["test_date"] == date]
                run_subset = [r for r in run_metrics if r["pack"] == pack and r["direction"] == direction and r["test_date"] == date]
                values = {}
                for model in ("M18", "M20"):
                    selected = [r for r in run_subset if r["model"] == model]
                    values[model] = {
                        field: mean([r[field] for r in selected])
                        for field in ("balanced_accuracy", "accuracy", "macro_f1")
                    }
                context_rows.append({
                    "pack": pack, "direction": direction, "test_date": date,
                    "n_unique_samples": len({r["sample_id"] for r in subset}) // len(SEEDS),
                    "n_prediction_rows": len(subset),
                    "M18_mean_seed_bacc": values["M18"]["balanced_accuracy"],
                    "M20_mean_seed_bacc": values["M20"]["balanced_accuracy"],
                    "delta_bacc_M20_minus_M18": values["M20"]["balanced_accuracy"] - values["M18"]["balanced_accuracy"],
                    "M18_mean_seed_macro_f1": values["M18"]["macro_f1"],
                    "M20_mean_seed_macro_f1": values["M20"]["macro_f1"],
                    "delta_macro_f1": values["M20"]["macro_f1"] - values["M18"]["macro_f1"],
                    **paired_counts(subset),
                })
    write_csv(out / "pack_direction_date_metrics.csv", context_rows)

    class_context_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            dates = sorted({
                row["test_date"] for row in records
                if row["pack"] == pack and row["direction"] == direction
            })
            for date in dates:
                base = [r for r in records if r["pack"] == pack and r["direction"] == direction and r["test_date"] == date]
                for class_name in CLASSES:
                    subset = [r for r in base if r["true_class"] == class_name]
                    if not subset:
                        continue
                    m18_rec = mean([r["M18_correct"] for r in subset])
                    m20_rec = mean([r["M20_correct"] for r in subset])
                    class_context_rows.append({
                        "pack": pack, "direction": direction, "test_date": date,
                        "true_class": class_name,
                        "n_unique_samples": len({r["sample_id"] for r in subset}) // len(SEEDS),
                        "n_prediction_rows": len(subset),
                        "M18_recall": m18_rec, "M20_recall": m20_rec,
                        "delta_recall_M20_minus_M18": m20_rec - m18_rec,
                        "M20_only_correct": sum(r["paired_outcome"] == "M20_only_correct" for r in subset),
                        "M18_only_correct": sum(r["paired_outcome"] == "M18_only_correct" for r in subset),
                    })
    write_csv(out / "class_recall_by_pack_direction_date.csv", class_context_rows)

    pack_dir_class_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            selected_runs = [r for r in run_metrics if r["pack"] == pack and r["direction"] == direction]
            for class_index, class_name in enumerate(CLASSES):
                model_recalls = {}
                for model in ("M18", "M20"):
                    rr = [
                        json.loads(r["per_class_recall"])[class_index]
                        for r in selected_runs if r["model"] == model
                    ]
                    model_recalls[model] = mean(rr)
                subset = [
                    r for r in records
                    if r["pack"] == pack and r["direction"] == direction and r["true_class"] == class_name
                ]
                pack_dir_class_rows.append({
                    "pack": pack, "direction": direction, "true_class": class_name,
                    "n_prediction_rows": len(subset),
                    "n_unique_samples": len({(r["test_date"], r["sample_id"]) for r in subset}) // len(SEEDS),
                    "M18_mean_run_recall": model_recalls["M18"],
                    "M20_mean_run_recall": model_recalls["M20"],
                    "delta_mean_run_recall": model_recalls["M20"] - model_recalls["M18"],
                    "M20_only_correct": sum(r["paired_outcome"] == "M20_only_correct" for r in subset),
                    "M18_only_correct": sum(r["paired_outcome"] == "M18_only_correct" for r in subset),
                })
    write_csv(out / "class_recall_by_pack_direction.csv", pack_dir_class_rows)

    global_class_rows = []
    for class_index, class_name in enumerate(CLASSES):
        model_stats = {}
        for model in ("M18", "M20"):
            selected = [r for r in run_metrics if r["model"] == model]
            model_stats[model] = mean([
                json.loads(r["per_class_recall"])[class_index] for r in selected
            ])
        global_class_rows.append({
            "true_class": class_name,
            "M18_mean_run_recall": model_stats["M18"],
            "M20_mean_run_recall": model_stats["M20"],
            "delta_mean_run_recall": model_stats["M20"] - model_stats["M18"],
        })
    write_csv(out / "global_class_recall_mean_run.csv", global_class_rows)

    confusion_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            dates = sorted({
                row["test_date"] for row in records
                if row["pack"] == pack and row["direction"] == direction
            })
            for date in dates:
                subset = [r for r in records if r["pack"] == pack and r["direction"] == direction and r["test_date"] == date]
                for model in ("M18", "M20"):
                    pred_field = model + "_pred"
                    matrix = Counter((r["true_class"], r[pred_field]) for r in subset)
                    for actual in CLASSES:
                        for predicted in CLASSES:
                            confusion_rows.append({
                                "pack": pack, "direction": direction, "test_date": date,
                                "model": model, "true_class": actual, "predicted_class": predicted,
                                "count": matrix[(actual, predicted)],
                            })
    write_csv(out / "confusion_by_pack_direction_date.csv", confusion_rows)

    transition_counter = Counter(
        (r["true_class"], r["M18_pred"], r["M20_pred"], r["paired_outcome"])
        for r in records
    )
    transition_rows = [
        {
            "true_class": k[0], "M18_pred": k[1], "M20_pred": k[2],
            "paired_outcome": k[3], "n_prediction_rows": count,
        }
        for k, count in sorted(transition_counter.items(), key=lambda item: (-item[1], item[0]))
    ]
    write_csv(out / "paired_prediction_transitions.csv", transition_rows)

    broad_rows = []
    broad_groups = [
        ("overall", lambda r: ("ALL", "ALL")),
        ("direction", lambda r: ("ALL", r["direction"])),
        ("pack", lambda r: (r["pack"], "ALL")),
        ("pack_direction", lambda r: (r["pack"], r["direction"])),
    ]
    for level, key_fn in broad_groups:
        keys = sorted({key_fn(r) for r in run_metrics})
        for group_key in keys:
            chosen = [r for r in run_metrics if key_fn(r) == group_key]
            values = {}
            for model in ("M18", "M20"):
                model_runs = [r for r in chosen if r["model"] == model]
                values[model] = {
                    metric: mean([r[metric] for r in model_runs])
                    for metric in ("balanced_accuracy", "accuracy", "macro_f1")
                }
            paired = [
                r for r in records
                if (group_key[0] == "ALL" or r["pack"] == group_key[0])
                and (group_key[1] == "ALL" or r["direction"] == group_key[1])
            ]
            broad_rows.append({
                "level": level, "pack_or_all": group_key[0], "direction_or_all": group_key[1],
                "n_runs_per_model": len([r for r in chosen if r["model"] == "M18"]),
                "M18_mean_bacc": values["M18"]["balanced_accuracy"],
                "M20_mean_bacc": values["M20"]["balanced_accuracy"],
                "delta_bacc": values["M20"]["balanced_accuracy"] - values["M18"]["balanced_accuracy"],
                "M18_mean_macro_f1": values["M18"]["macro_f1"],
                "M20_mean_macro_f1": values["M20"]["macro_f1"],
                "delta_macro_f1": values["M20"]["macro_f1"] - values["M18"]["macro_f1"],
                **paired_counts(paired),
            })
    write_csv(out / "source_cv_aggregate_comparison.csv", broad_rows)

    h_gate_summary = {}
    for model, payload in (("M18", m18_gate), ("M20", m20_gate)):
        h_gate_summary[model] = {
            "pass": payload.get("pass"),
            "target_used": payload.get("target_used", False),
            "h_gate_pass_folds_by_direction": payload.get("h_gate_pass_folds_by_direction"),
            "minimum_h_gate_pass_folds_per_direction": payload.get("minimum_h_gate_pass_folds_per_direction"),
        }

    overall_paired = paired_counts(records)
    overall_metrics = {}
    for model in ("M18", "M20"):
        selected = [r for r in run_metrics if r["model"] == model]
        overall_metrics[model] = {
            "n_runs": len(selected),
            "mean_bacc": mean([r["balanced_accuracy"] for r in selected]),
            "mean_accuracy": mean([r["accuracy"] for r in selected]),
            "mean_macro_f1": mean([r["macro_f1"] for r in selected]),
        }
    deltas = {
        metric: overall_metrics["M20"][metric] - overall_metrics["M18"][metric]
        for metric in ("mean_bacc", "mean_accuracy", "mean_macro_f1")
    }
    run_lookup = {(r["model"], r["direction"], r["fold_id"], r["seed"]): r for r in run_metrics}
    bacc_deltas = [
        run_lookup[("M20", key[0], key[1], key[2])]["balanced_accuracy"]
        - run_lookup[("M18", key[0], key[1], key[2])]["balanced_accuracy"]
        for key in run_groups
    ]
    positive_runs = sum(delta > 1e-12 for delta in bacc_deltas)
    negative_runs = sum(delta < -1e-12 for delta in bacc_deltas)
    tie_runs = sum(abs(delta) <= 1e-12 for delta in bacc_deltas)
    input_hashes = {
        "M18_source_predictions_sha256": sha256(m18_pred_path),
        "M20_source_predictions_sha256": sha256(m20_pred_path),
        "M18_source_metrics_sha256": sha256(m18_metric_path),
        "M20_source_metrics_sha256": sha256(m20_metric_path),
        "M18_source_audit_sha256": sha256(m18_audit_path),
        "M20_source_audit_sha256": sha256(m20_audit_path),
        "M18_source_gate_sha256": sha256(m18_gate_path),
        "M20_source_gate_sha256": sha256(m20_gate_path),
    }
    summary = {
        "stage": "M18_M20_NESTED_SOURCE_CV_POSTHOC_COMPARISON",
        "status": "COMPLETE",
        "scope": "source outer-test predictions only",
        "target_data_or_labels_used": False,
        "training_performed": False,
        "selection_or_tuning_performed": False,
        "production_go": False,
        "protocol": PROTOCOL,
        "class_order": list(CLASSES),
        "expected_and_observed_run_count_per_model": EXPECTED_RUNS,
        "expected_and_observed_prediction_rows_per_model": EXPECTED_ROWS,
        "exact_prediction_key_parity": True,
        "exact_true_class_parity": True,
        "exact_run_key_parity": True,
        "metric_reproduction": {
            "values_checked": len(checks),
            "max_absolute_difference": max_metric_diff,
            "all_within_1e_6": max_metric_diff <= 1e-6,
            "confusion_matrices_exact": True,
        },
        "overall_equal_run_metrics": overall_metrics,
        "overall_deltas_M20_minus_M18": deltas,
        "positive_BACC_run_count_out_of_72": positive_runs,
        "negative_BACC_run_count_out_of_72": negative_runs,
        "tie_BACC_run_count_out_of_72": tie_runs,
        "paired_outcomes_seed_rows": overall_paired,
        "h_gate_source_only_summary": h_gate_summary,
        "input_hashes": input_hashes,
        "limitations": [
            "Outer-test source predictions are analyzed descriptively after the frozen CV experiments; no M21 tuning or model selection is performed here.",
            "The 72 runs share samples across checkpoint seeds and are not 72 independent datasets.",
            "Date-level and class-level error patterns are hypotheses for future source-only protocol design, not causal findings.",
        ],
    }
    write_json(out / "source_cv_posthoc_summary.json", summary)

    overall = next(r for r in broad_rows if r["level"] == "overall")
    report = [
        "# M18 vs M20 nested Source-CV post-hoc error analysis",
        "",
        "**Status:** COMPLETE — descriptive source-only audit; no training, model selection, or tuning.",
        "",
        "## Protocol and integrity",
        "",
        f"- Protocol: {PROTOCOL}; 72 outer runs/model; 16,737 outer-test source prediction rows/model.",
        "- Exact M18/M20 prediction-key parity: PASS; exact true-class parity: PASS.",
        "- M18 and M20 source metric run keys match predictions and each other.",
        "- Saved per-run metrics reproduced from predictions; confusion matrices exact; maximum scalar difference "
        f"{max_metric_diff:.3g} across {len(checks)} checks.",
        "- Outer TEST selection flag is false for every run. Source gate audits show target unused.",
        "- No target evaluation IDs, target features, target labels or target metric artifacts are inputs to this script.",
        "",
        "## Overall equal-run metrics",
        "",
        "| Model | Mean BACC | Mean accuracy | Mean macro-F1 |",
        "|---|---:|---:|---:|",
        f"| M18 | {overall_metrics['M18']['mean_bacc']:.6f} | {overall_metrics['M18']['mean_accuracy']:.6f} | {overall_metrics['M18']['mean_macro_f1']:.6f} |",
        f"| M20 | {overall_metrics['M20']['mean_bacc']:.6f} | {overall_metrics['M20']['mean_accuracy']:.6f} | {overall_metrics['M20']['mean_macro_f1']:.6f} |",
        f"| Δ M20−M18 | {deltas['mean_bacc']:+.6f} | {deltas['mean_accuracy']:+.6f} | {deltas['mean_macro_f1']:+.6f} |",
        "",
        f"M20 has higher BACC in {positive_runs}/72 outer run/seed rows, lower BACC in {negative_runs}/72, and ties in {tie_runs}/72.",
        "",
        "## Per Pack × direction × held-out date",
        "",
        "| Pack | Direction | Test date | Δ BACC | Δ macro-F1 | M20-only wins | M18-only wins |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(context_rows, key=lambda x: (x["pack"], x["direction"], x["test_date"])):
        report.append(
            f"| {row['pack']} | {row['direction']} | {row['test_date']} "
            f"| {row['delta_bacc_M20_minus_M18']:+.6f} | {row['delta_macro_f1']:+.6f} "
            f"| {row['M20_only_correct']} | {row['M18_only_correct']} |"
        )
    report += [
        "",
        "## Equal-weight mean-run class recall by direction",
        "",
        "| Direction | True class | M18 recall | M20 recall | Δ recall |",
        "|---|---|---:|---:|---:|",
    ]
    for direction in DIRECTIONS:
        selected_runs = [r for r in run_metrics if r["direction"] == direction]
        for class_index, class_name in enumerate(CLASSES):
            values = {}
            for model in ("M18", "M20"):
                values[model] = mean([
                    json.loads(r["per_class_recall"])[class_index]
                    for r in selected_runs if r["model"] == model
                ])
            report.append(
                f"| {direction} | {class_name} | {values['M18']:.4f} | {values['M20']:.4f} "
                f"| {values['M20']-values['M18']:+.4f} |"
            )
    report += [
        "",
        "## Equal-weight mean-run class recall by Pack × direction",
        "",
        "See class_recall_by_pack_direction.csv for every Pack/direction/class cell; "
        "class_recall_by_pack_direction_date.csv breaks it down by held-out date.",
        "",
        "## Most frequent paired prediction transitions",
        "",
        "| True class | M18 prediction | M20 prediction | Paired outcome | Rows |",
        "|---|---|---|---|---:|",
    ]
    for row in transition_rows[:18]:
        report.append(
            f"| {row['true_class']} | {row['M18_pred']} | {row['M20_pred']} "
            f"| {row['paired_outcome']} | {row['n_prediction_rows']} |"
        )
    report += [
        "",
        "## Interpretation guard and next step",
        "",
        "These are outer-test source-CV diagnostics of already completed experiments. They are not independent "
        "new validation data and must not be used for iterative hyperparameter/class-weight selection. Use them "
        "only to identify one broad, predeclared mechanism to test in a new source-only inner-validation protocol. "
        "Any M21 choice and all fitting/selection must be driven by source TRAIN/inner validation, not outer TEST "
        "results and never target labels. No gate sweep, M21 training, or production M0 change was performed.",
        "",
        "Detailed outputs: source_cv_aggregate_comparison.csv, pack_direction_date_metrics.csv, "
        "class_recall_by_pack_direction_date.csv, class_recall_by_pack_direction.csv, "
        "global_class_recall_mean_run.csv, confusion_by_pack_direction_date.csv, "
        "paired_prediction_transitions.csv, and metric_reproduction_checks.csv.",
        "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({
        "status": "COMPLETE",
        "out": str(out),
        "overall_metrics": overall_metrics,
        "overall_deltas": deltas,
        "positive_BACC_runs": positive_runs,
        "negative_BACC_runs": negative_runs,
        "tie_BACC_runs": tie_runs,
        "paired_outcomes": overall_paired,
        "metric_checks": len(checks),
        "max_metric_difference": max_metric_diff,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
