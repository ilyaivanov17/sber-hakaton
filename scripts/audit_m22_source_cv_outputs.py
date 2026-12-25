#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent, standard-library audit of completed M22 nested Source CV outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225"
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def metric_key(row: dict) -> tuple:
    return row["direction"], row["fold_id"], int(row["seed"])


def prediction_key(row: dict) -> tuple:
    return row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"]


def score_predictions(rows: list[dict]) -> tuple[float, float]:
    recalls = []
    f1s = []
    for label in CLASSES:
        tp = sum(r["true_class"] == label and r["predicted_class"] == label for r in rows)
        support = sum(r["true_class"] == label for r in rows)
        predicted = sum(r["predicted_class"] == label for r in rows)
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)
    return mean(recalls), mean(f1s)


def main() -> int:
    metrics_path = OUT / "source_cv/m22_source_cv_metrics.csv"
    predictions_path = OUT / "source_cv/m22_source_cv_predictions.csv"
    inner_metrics_path = OUT / "source_cv/m22_nested_inner_metrics.csv"
    inner_predictions_path = OUT / "source_cv/m22_inner_validation_predictions.csv"
    weights_path = OUT / "source_cv/m22_train_weight_diagnostics.csv"
    gate_path = OUT / "source_gate/source_gate.json"

    m22 = read_csv(metrics_path)
    pred22 = read_csv(predictions_path)
    inner22 = read_csv(inner_metrics_path)
    inner_pred22 = read_csv(inner_predictions_path)
    weights = read_csv(weights_path)
    gate = read_json(gate_path)
    config = read_json(ROOT / "configs/m22_pack_class_balanced_loss.json")
    input_hashes = read_json(OUT / "inputs_hashes.json")

    m13 = read_csv(ROOT / "artifacts/m13_nested_source_cv_20261224/source_cv/m13_source_cv_metrics.csv")
    m18 = read_csv(ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv/source_cv/m18_source_cv_metrics.csv")
    m20 = read_csv(ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/m20_source_cv_metrics.csv")
    pred20 = read_csv(ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/m20_source_cv_predictions.csv")
    inner20 = read_csv(ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/m20_nested_inner_metrics.csv")

    checks: dict[str, bool] = {}
    checks["full_72_run_metric_matrix"] = len(m22) == 72 and len({metric_key(r) for r in m22}) == 72
    keys13 = {metric_key(r) for r in m13}
    keys18 = {metric_key(r) for r in m18}
    keys20 = {metric_key(r) for r in m20}
    keys22 = {metric_key(r) for r in m22}
    checks["M13_M18_M20_M22_metric_key_parity"] = len(m13) == len(m18) == len(m20) == 72 and keys13 == keys18 == keys20 == keys22

    keys_pred22 = {prediction_key(r) for r in pred22}
    keys_pred20 = {prediction_key(r) for r in pred20}
    truth22 = {prediction_key(r): r["true_class"] for r in pred22}
    truth20 = {prediction_key(r): r["true_class"] for r in pred20}
    checks["outer_prediction_coverage_and_true_class_parity"] = (
        len(pred22) == 16737 and len(keys_pred22) == len(pred22)
        and keys_pred22 == keys_pred20 and truth22 == truth20
    )
    checks["outer_test_never_used_for_selection"] = all(
        str(r.get("outer_test_used_for_selection", "")).casefold() == "false" for r in m22
    )

    inner_key = lambda r: (r["direction"], r["outer_fold_id"], int(r["seed"]), r["inner_fold_id"])
    keys_inner22 = {inner_key(r) for r in inner22}
    keys_inner20 = {inner_key(r) for r in inner20}
    groups22 = {inner_key(r): json.loads(r["validation_groups"]) for r in inner22}
    groups20 = {inner_key(r): json.loads(r["validation_groups"]) for r in inner20}
    checks["216_inner_metrics_and_split_parity"] = (
        len(inner22) == 216 and len(keys_inner22) == 216
        and keys_inner22 == keys_inner20 and groups22 == groups20
    )
    inner_pred_key = lambda r: (
        r["direction"], r["outer_fold_id"], r["inner_fold_id"], int(r["seed"]), r["sample_id"]
    )
    inner_prediction_keys = {inner_pred_key(r) for r in inner_pred22}
    expected_inner_predictions = sum(int(r["n_inner_validation"]) for r in inner22)
    checks["inner_predictions_unique_and_full"] = (
        len(inner_pred22) == 184107 and len(inner_prediction_keys) == len(inner_pred22)
        and len(inner_pred22) == expected_inner_predictions
    )

    weight_key = lambda r: (
        r["direction"], r["outer_fold_id"], int(r["seed"]), r["partition_type"], r["inner_fold_id"]
    )
    weight_keys = {weight_key(r) for r in weights}
    checks["288_train_only_weight_diagnostics_valid"] = (
        len(weights) == 288 and len(weight_keys) == 288
        and all(
            abs(float(r["mean_sample_weight"]) - 1.0) <= 1e-6
            and float(r["sample_weight_min"]) > 0
            and float(r["sample_weight_max"]) >= float(r["sample_weight_min"])
            and float(r["max_class_mass_absolute_error"]) <= 1e-6
            and abs(float(r["alpha"]) - 0.5) <= 1e-12
            for r in weights
        )
    )

    by_run: dict[tuple, list[dict]] = {}
    for row in pred22:
        by_run.setdefault(metric_key(row), []).append(row)
    max_bacc_error = 0.0
    max_f1_error = 0.0
    for row in m22:
        bacc, macro_f1 = score_predictions(by_run[metric_key(row)])
        max_bacc_error = max(max_bacc_error, abs(bacc - float(row["balanced_accuracy"])))
        max_f1_error = max(max_f1_error, abs(macro_f1 - float(row["macro_f1"])))
    checks["outer_metrics_recomputed_from_predictions"] = max_bacc_error <= 2e-6 and max_f1_error <= 2e-6

    bacc22 = mean([float(r["balanced_accuracy"]) for r in m22])
    f1_22 = mean([float(r["macro_f1"]) for r in m22])
    bacc20 = mean([float(r["balanced_accuracy"]) for r in m20])
    f1_20 = mean([float(r["macro_f1"]) for r in m20])
    bacc18 = mean([float(r["balanced_accuracy"]) for r in m18])
    f1_18 = mean([float(r["macro_f1"]) for r in m18])

    context = {}
    context_deltas = {}
    for pack in PACKS:
        for direction in DIRECTIONS:
            key = f"{pack}|{direction}"
            v22 = mean([float(r["balanced_accuracy"]) for r in m22 if r["pack"] == pack and r["direction"] == direction])
            v20 = mean([float(r["balanced_accuracy"]) for r in m20 if r["pack"] == pack and r["direction"] == direction])
            context[key] = {"M20": round(v20, 6), "M22": round(v22, 6), "delta": round(v22 - v20, 6)}
            context_deltas[key] = v22 - v20
    seeds_above = []
    for seed in (42, 43, 44):
        current = mean([float(r["balanced_accuracy"]) for r in m22 if int(r["seed"]) == seed])
        baseline = mean([float(r["balanced_accuracy"]) for r in m20 if int(r["seed"]) == seed])
        if current > baseline:
            seeds_above.append(seed)

    m18_recalls = [mean([float(json.loads(r["per_class_recall"])[i]) for r in m18]) for i in range(7)]
    m22_recalls = [mean([float(json.loads(r["per_class_recall"])[i]) for r in m22]) for i in range(7)]
    recall_drops = [a - b for a, b in zip(m18_recalls, m22_recalls)]
    max_recall_drop = max(recall_drops)

    thresholds = config["source_gate"]
    h_counts = gate.get("h_gate_pass_fold_counts", {})
    numerical_gates = {
        "BACC_at_least_M20": bacc22 >= float(thresholds["mean_bacc_min"]),
        "MacroF1_at_least_M20": f1_22 >= float(thresholds["mean_macro_f1_min"]),
        "at_least_5_of_8_contexts_above_M20": sum(v > 0 for v in context_deltas.values()) >= 5,
        "at_least_6_of_8_contexts_noninferior": sum(v >= -0.01 for v in context_deltas.values()) >= 6,
        "at_least_2_of_3_seed_means_above_M20": len(seeds_above) >= 2,
        "maximum_class_recall_drop_vs_M18_at_most_0p05": max_recall_drop <= 0.05,
        "H_signal_at_least_6_of_12_in_both_directions": all(int(h_counts.get(d, 0)) >= 6 for d in DIRECTIONS),
    }
    checks.update(numerical_gates)
    checks["runner_source_gate_pass"] = gate.get("pass") is True
    checks["runner_gate_target_not_used"] = gate.get("target_used") is False
    checks["input_manifest_target_not_used"] = input_hashes.get("target_data_used") is False

    passed = all(checks.values())
    report = {
        "audit": "M22_INDEPENDENT_SOURCE_CV_AUDIT",
        "status": "PASS" if passed else "FAIL",
        "protocol": gate.get("protocol_version"),
        "target_data_used": False,
        "counts": {
            "outer_runs": len(m22), "outer_predictions": len(pred22),
            "inner_metrics": len(inner22), "inner_validation_predictions": len(inner_pred22),
            "train_weight_diagnostics": len(weights),
        },
        "metrics": {
            "M13_source_BACC": round(mean([float(r["balanced_accuracy"]) for r in m13]), 6),
            "M18_source_BACC": round(bacc18, 6), "M18_source_MacroF1": round(f1_18, 6),
            "M20_source_BACC": round(bacc20, 6), "M20_source_MacroF1": round(f1_20, 6),
            "M22_source_BACC": round(bacc22, 6), "M22_source_MacroF1": round(f1_22, 6),
            "delta_M22_vs_M20_BACC": round(bacc22 - bacc20, 6),
            "delta_M22_vs_M20_MacroF1": round(f1_22 - f1_20, 6),
            "delta_M22_vs_M18_BACC": round(bacc22 - bacc18, 6),
            "delta_M22_vs_M18_MacroF1": round(f1_22 - f1_18, 6),
        },
        "context_metrics": context,
        "contexts_above_M20": sum(v > 0 for v in context_deltas.values()),
        "contexts_noninferior_to_M20_minus_0p01": sum(v >= -0.01 for v in context_deltas.values()),
        "seed_means_above_M20": seeds_above,
        "maximum_mean_class_recall_drop_vs_M18": round(max_recall_drop, 6),
        "maximum_metric_recompute_error": {"BACC": max_bacc_error, "MacroF1": max_f1_error},
        "checks": checks,
        "files_sha256": {
            str(p.relative_to(ROOT)): sha256(p) for p in (
                metrics_path, predictions_path, inner_metrics_path, inner_predictions_path,
                weights_path, gate_path, ROOT / "scripts/run_m22_source_cv.py",
            )
        },
        "note": "Independent post-run audit of source artifacts only. Does not read target features or labels.",
    }
    report_path = OUT / "source_cv/INDEPENDENT_AUDIT.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown = [
        "# M22 independent nested Source CV audit",
        "",
        f"**Status:** {report['status']}",
        "**Scope:** source-only; target data not used.",
        "",
        "## Results",
        "",
        "| Metric | M18 | M20 | M22 |",
        "|---|---:|---:|---:|",
        f"| Source BACC | {bacc18:.6f} | {bacc20:.6f} | {bacc22:.6f} |",
        f"| Source Macro-F1 | {f1_18:.6f} | {f1_20:.6f} | {f1_22:.6f} |",
        "",
        f"- Δ M22−M20 BACC: {bacc22-bacc20:+.6f}.",
        f"- Δ M22−M20 Macro-F1: {f1_22-f1_20:+.6f}.",
        f"- Contexts above M20: {report['contexts_above_M20']}/8; non-inferior: {report['contexts_noninferior_to_M20_minus_0p01']}/8.",
        f"- Seed means above M20: {len(seeds_above)}/3.",
        f"- Maximum mean class-recall drop vs M18: {max_recall_drop:.6f}.",
        "",
        "## Integrity checks",
        "",
    ]
    markdown.extend(f"- [{'x' if ok else ' '}] {name}" for name, ok in checks.items())
    markdown += [
        "",
        f"Maximum metric recomputation error: BACC {max_bacc_error:.3e}; Macro-F1 {max_f1_error:.3e}.",
        "",
        "The audit uses only saved source artifacts and source baselines. Target features and labels remain unopened.",
        "",
    ]
    report_md = OUT / "source_cv/INDEPENDENT_AUDIT_REPORT.md"
    report_md.write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
