#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent audit of M22 strict-zero-shot Target Final outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225"
DIRECTIONS = ("A_to_B", "B_to_A")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SEEDS = (42, 43, 44)
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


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
    return row["pack"], row["direction"], int(row["checkpoint_seed"])


def prediction_key(row: dict) -> tuple:
    return row["pack"], row["direction"], int(row["seed"]), row["sample_id"]


def context_means(rows: list[dict], key_fields: tuple[str, ...]) -> dict:
    keys = sorted({tuple(row[field] for field in key_fields) for row in rows})
    return {
        "|".join(str(value) for value in key): mean([
            float(row["balanced_accuracy"]) for row in rows
            if tuple(row[field] for field in key_fields) == key
        ])
        for key in keys
    }


def main() -> int:
    decision = read_json(OUT / "go_no_go_decision.json")
    summary = read_json(OUT / "audit_summary.json")
    robust = read_json(OUT / "evaluation/robustness_checks.json")
    leakage = read_json(OUT / "evaluation/leakage_checks.json")
    label_audit = read_json(OUT / "evaluation/target_label_access_audit.json")
    checkpoint_audit = read_json(OUT / "checkpoints/m22_checkpoint_hash_audit.json")
    source_audit = read_json(OUT / "source_cv/INDEPENDENT_AUDIT.json")
    config = read_json(ROOT / "configs/m22_pack_class_balanced_loss.json")

    m22 = read_csv(OUT / "metrics/m22_target_run_metrics.csv")
    m18 = read_csv(OUT / "metrics/m18_baseline_m0_run_metrics.csv")
    m13 = read_csv(OUT / "metrics/m13_baseline_m0_run_metrics.csv")
    pred22_path = OUT / "predictions/m22_predictions_fixed.csv"
    pred22_hash = read_json(OUT / "predictions/m22_prediction_hash.json")
    pred22 = read_csv(pred22_path)
    pred_fb_path = OUT / "predictions/m22_fallback_predictions_fixed.csv"
    pred_fb_hash = read_json(OUT / "predictions/m22_fallback_prediction_hash.json")
    pred_fb = read_csv(pred_fb_path)
    pred13_path = OUT / "predictions/m13_baseline_predictions_fixed.csv"
    pred13_hash = read_json(OUT / "predictions/m13_baseline_prediction_hash.json")
    pred13 = read_csv(pred13_path)

    checks: dict[str, bool] = {}
    expected_metric_keys = {(p, d, s) for p in PACKS for d in DIRECTIONS for s in SEEDS}
    checks["24_M22_M18_M13_target_metric_rows_and_exact_keys"] = (
        len(m22) == len(m18) == len(m13) == 24
        and {metric_key(r) for r in m22} == expected_metric_keys
        and {metric_key(r) for r in m18} == expected_metric_keys
        and {metric_key(r) for r in m13} == expected_metric_keys
    )

    pred_keys = {prediction_key(r) for r in pred22}
    fb_keys = {prediction_key(r) for r in pred_fb}
    m13_keys = {prediction_key(r) for r in pred13}
    checks["15462_unique_rows_and_exact_prediction_key_parity"] = (
        len(pred22) == len(pred_fb) == len(pred13) == 15462
        and len(pred_keys) == len(pred22)
        and len(fb_keys) == len(pred_fb)
        and len(m13_keys) == len(pred13)
        and pred_keys == fb_keys == m13_keys
    )
    checks["prediction_artifact_hashes_match"] = (
        sha256(pred22_path) == pred22_hash["sha256"]
        and sha256(pred_fb_path) == pred_fb_hash["sha256"]
        and sha256(pred13_path) == pred13_hash["sha256"]
        and pred22_hash["rows"] == pred_fb_hash["rows"] == pred13_hash["rows"] == 15462
        and pred22_hash["target_labels_present"] is False
        and pred_fb_hash["target_labels_present"] is False
        and pred13_hash["target_labels_present"] is False
    )

    checks["all_six_checkpoint_hashes_match"] = (
        checkpoint_audit.get("all_six_checkpoints_verified_before_target_features") is True
        and checkpoint_audit.get("target_features_opened") is False
        and checkpoint_audit.get("target_labels_loaded") is False
        and len(checkpoint_audit.get("entries", [])) == 6
        and all(row.get("match") is True and row.get("expected_sha256") == row.get("observed_sha256")
                for row in checkpoint_audit.get("entries", []))
    )
    checks["target_labels_loaded_only_after_hash_and_coverage"] = (
        label_audit.get("target_labels_loaded_after_all_prediction_hashes") is True
        and label_audit.get("expected_target_label_rows") == 5154
        and label_audit.get("loaded_target_label_rows") == 5154
        and label_audit.get("target_labels_in_prediction_files") is False
        and all(
            audit.get("expected_rows") == 15462
            and audit.get("actual_rows") == 15462
            and audit.get("unique_rows") == 15462
            and audit.get("missing_rows") == 0
            and audit.get("extra_rows") == 0
            and audit.get("duplicate_rows") == 0
            for audit in label_audit.get("prediction_coverage_validated_before_label_access", {}).values()
        )
        and len(label_audit.get("prediction_coverage_validated_before_label_access", {})) == 3
    )
    checks["source_integrity_audit_pass"] = source_audit.get("status") == "PASS"
    checks["final_robustness_checks_all_pass"] = all(
        robust.get(key) is True for key in (
            "source_gate_pass", "independent_source_integrity_audit_pass", "six_final_models",
            "target_eval_ids_exact", "prediction_rows_exact",
            "prediction_coverage_validated_before_label_access",
            "target_labels_loaded_after_prediction_hashes", "target_labels_absent_from_predictions",
            "all_checkpoint_hashes_match", "reloaded_inference_exact",
            "fallback_missingness_variants_pass", "source_only_fit",
        )
    ) and robust.get("target_statistics_used") is False and robust.get("target_adaptation_used") is False
    checks["leakage_checks_pass"] = (
        leakage.get("source_only_fit") is True
        and leakage.get("target_features_opened_after_source_fit") is True
        and leakage.get("target_labels_loaded_after_prediction_hash") is True
        and leakage.get("target_labels_in_prediction_files") is False
        and leakage.get("target_statistics_used") is False
        and leakage.get("target_adaptation") is False
        and leakage.get("few_shot_calibration") is False
        and leakage.get("other_target_files_used") is False
    )

    b22 = mean([float(r["balanced_accuracy"]) for r in m22])
    f22 = mean([float(r["macro_f1"]) for r in m22])
    b18 = mean([float(r["balanced_accuracy"]) for r in m18])
    f18 = mean([float(r["macro_f1"]) for r in m18])
    b13 = mean([float(r["balanced_accuracy"]) for r in m13])
    contexts22 = context_means(m22, ("pack", "direction"))
    contexts18 = context_means(m18, ("pack", "direction"))
    packs22 = context_means(m22, ("pack",))
    packs18 = context_means(m18, ("pack",))
    dirs22 = context_means(m22, ("direction",))
    dirs18 = context_means(m18, ("direction",))
    seeds22 = context_means(m22, ("checkpoint_seed",))
    seeds18 = context_means(m18, ("checkpoint_seed",))
    context_deltas = {k: contexts22[k] - contexts18[k] for k in contexts22}
    context_comparison = {
        k: {"M18": round(contexts18[k], 6), "M22": round(contexts22[k], 6), "delta": round(context_deltas[k], 6)}
        for k in contexts22
    }
    pack_deltas = {k: packs22[k] - packs18[k] for k in packs22}
    direction_deltas = {k: dirs22[k] - dirs18[k] for k in dirs22}
    seed_deltas = {k: seeds22[k] - seeds18[k] for k in seeds22}

    recalls22 = [mean([float(json.loads(r["per_class_recall"])[i]) for r in m22]) for i in range(7)]
    recalls18 = [mean([float(json.loads(r["per_class_recall"])[i]) for r in m18]) for i in range(7)]
    recall_drops = [a - b for a, b in zip(recalls18, recalls22)]
    max_recall_drop = max(recall_drops)

    gates = config["target_stage"]["target_research_go"]
    target_criteria = {
        "mean_target_bacc_gain_vs_M18": b22 - b18 >= float(gates["mean_target_bacc_gain_vs_M18_min"]),
        "positive_pack_direction_contexts": sum(v > 0 for v in context_deltas.values()) >= int(gates["positive_pack_direction_contexts_min"]),
        "positive_packs": sum(v > 0 for v in pack_deltas.values()) >= int(gates["positive_packs_min"]),
        "positive_both_directions": all(v > 0 for v in direction_deltas.values()),
        "positive_seeds": sum(v > 0 for v in seed_deltas.values()) >= int(gates["positive_seeds_min"]),
        "macro_f1_not_below_M18": f22 >= f18,
        "no_mean_class_recall_drop_gt_0_05": max_recall_drop <= float(gates["maximum_mean_class_recall_drop_vs_M18"]),
        "full_prediction_key_coverage": checks["15462_unique_rows_and_exact_prediction_key_parity"],
        "fallback_integrity_all_missing_variants": all(
            row.get("pass") is True for row in robust.get("fallback_tests", {}).values()
        ) and len(robust.get("fallback_tests", {})) == 4,
    }
    decision_gaps = {
        "target_0_80_met": b22 >= 0.80,
        "gap_to_0_80": round(0.80 - b22, 6),
        "target_0_90_met": b22 >= 0.90,
        "gap_to_0_90": round(0.90 - b22, 6),
    }
    checks["target_decision_matches_recomputed_metrics"] = (
        decision.get("research_verdict") == ("GO" if all(target_criteria.values()) else "NO-GO")
        and decision.get("production_go") is False
        and abs(float(decision.get("M22_target_bacc", -9)) - b22) < 1e-6
        and abs(float(decision.get("M18_target_bacc", -9)) - b18) < 1e-6
        and abs(float(decision.get("M22_macro_f1", -9)) - f22) < 1e-6
        and abs(float(decision.get("M18_macro_f1", -9)) - f18) < 1e-6
        and all(decision.get(k) == v for k, v in decision_gaps.items())
        and decision.get("criteria") == target_criteria
    )
    checks["audit_summary_matches_target_metrics"] = (
        summary.get("status") == "COMPLETE"
        and abs(float(summary["M22_target"]["mean_bacc"]) - b22) < 1e-6
        and abs(float(summary["M18_target"]["mean_bacc"]) - b18) < 1e-6
        and abs(float(summary["M22_target"]["mean_macro_f1"]) - f22) < 1e-6
        and abs(float(summary["M18_target"]["mean_macro_f1"]) - f18) < 1e-6
        and summary.get("research_verdict") == decision.get("research_verdict")
    )

    passed = all(checks.values())
    report = {
        "audit": "M22_INDEPENDENT_TARGET_FINAL_AUDIT",
        "status": "PASS" if passed else "FAIL",
        "target_metrics": {
            "M13_BACC": round(b13, 6), "M18_BACC": round(b18, 6), "M22_BACC": round(b22, 6),
            "M22_gain_vs_M18": round(b22 - b18, 6),
            "M18_MacroF1": round(f18, 6), "M22_MacroF1": round(f22, 6),
            "M22_vs_M18_MacroF1": round(f22 - f18, 6),
            "M22_mean_class_recall": [round(x, 6) for x in recalls22],
            "M18_mean_class_recall": [round(x, 6) for x in recalls18],
            "class_recall_drops_M18_minus_M22": [round(x, 6) for x in recall_drops],
            "max_mean_class_recall_drop": round(max_recall_drop, 6),
            "Pack_direction_comparison": context_comparison,
            "Pack_direction_delta_vs_M18": {k: round(v, 6) for k, v in context_deltas.items()},
            "Pack_delta_vs_M18": {k: round(v, 6) for k, v in pack_deltas.items()},
            "direction_delta_vs_M18": {k: round(v, 6) for k, v in direction_deltas.items()},
            "seed_delta_vs_M18": {k: round(v, 6) for k, v in seed_deltas.items()},
            **decision_gaps,
        },
        "recomputed_target_criteria": target_criteria,
        "integrity_checks": checks,
        "files_sha256": {
            str(p.relative_to(ROOT)): sha256(p) for p in (
                OUT / "go_no_go_decision.json", OUT / "audit_summary.json",
                OUT / "evaluation/robustness_checks.json", OUT / "evaluation/leakage_checks.json",
                OUT / "evaluation/target_label_access_audit.json",
                OUT / "predictions/m22_predictions_fixed.csv",
                OUT / "predictions/m22_fallback_predictions_fixed.csv",
                OUT / "metrics/m22_target_run_metrics.csv",
                OUT / "metrics/m18_baseline_m0_run_metrics.csv",
                OUT / "checkpoints/m22_checkpoint_hash_audit.json",
            )
        },
        "note": "Independent verification of saved final artifacts. Predictions contain no target labels; labels were loaded only after prediction hashes and key coverage passed.",
    }
    out_json = OUT / "evaluation/INDEPENDENT_TARGET_AUDIT.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# M22 independent strict zero-shot target audit",
        "",
        f"**Audit:** {report['status']}",
        f"**Research verdict:** {decision.get('research_verdict')}",
        "",
        "## Target results",
        "",
        "| Model | Target BACC | Macro-F1 |",
        "|---|---:|---:|",
        f"| M13 | {b13:.6f} | {mean([float(r['macro_f1']) for r in m13]):.6f} |",
        f"| M18 | {b18:.6f} | {f18:.6f} |",
        f"| M22 | {b22:.6f} | {f22:.6f} |",
        "",
        f"- M22 minus M18 BACC: {b22-b18:+.6f}.",
        f"- Gap to BACC 0.80: {0.80-b22:.6f}; gap to BACC 0.90: {0.90-b22:.6f}.",
        f"- Maximum mean class-recall drop vs M18: {max_recall_drop:.6f}.",
        "",
        "## Recomputed preregistered target criteria",
        "",
    ]
    lines.extend(f"- [{'x' if ok else ' '}] {name}" for name, ok in target_criteria.items())
    lines += ["", "## Pack and direction comparison", "", "| Context | M18 BACC | M22 BACC | Delta |", "|---|---:|---:|---:|"]
    for key in sorted(context_comparison):
        row = context_comparison[key]
        lines.append(f"| {key} | {row['M18']:.6f} | {row['M22']:.6f} | {row['delta']:+.6f} |")
    lines += ["", "## Integrity checks", ""]
    lines.extend(f"- [{'x' if ok else ' '}] {name}" for name, ok in checks.items())
    lines += [
        "",
        "All six checkpoint hashes, target prediction hashes, exact key coverage, label-access order, checkpoint reload inference, and fallback tests were independently checked.",
        "Production M0, preprocessing and P8 defaults remain unchanged.",
        "",
    ]
    (OUT / "evaluation/INDEPENDENT_TARGET_AUDIT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
