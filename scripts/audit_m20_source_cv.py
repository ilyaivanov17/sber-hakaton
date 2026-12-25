# -*- coding: utf-8 -*-
"""Independent post-run integrity audit for M20 source-only nested CV."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/m20_residual_humidity_gating_20261225"
M13 = ROOT / "artifacts/m13_nested_source_cv_20261224"
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
REPORT = OUT / "source_cv/m20_postrun_audit.json"


def rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keys_metric(items):
    return {(r["direction"], r["fold_id"], int(r["seed"])) for r in items}


def keys_prediction(items):
    return {
        (r["direction"], r["fold_id"], int(r["seed"]), r["sample_id"])
        for r in items
    }


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    run_files = sorted((OUT / "source_cv/runs").glob("*.json"))
    m13_metrics = rows(M13 / "source_cv/m13_source_cv_metrics.csv")
    m18_metrics = rows(M18 / "source_cv/m18_source_cv_metrics.csv")
    m20_metrics = rows(OUT / "source_cv/m20_source_cv_metrics.csv")
    m13_predictions = rows(M13 / "source_cv/m13_source_cv_predictions.csv")
    m18_predictions = rows(M18 / "source_cv/m18_source_cv_predictions.csv")
    m20_predictions = rows(OUT / "source_cv/m20_source_cv_predictions.csv")
    inner_metrics = rows(OUT / "source_cv/m20_nested_inner_metrics.csv")
    source_gate = json.loads((OUT / "source_gate/source_gate.json").read_text(encoding="utf-8"))
    h_gate = json.loads((OUT / "source_gate/h_signal_gate.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "configs/m20_residual_humidity_gating.json").read_text(encoding="utf-8"))
    humidity_hash = sha(M18 / "humidity/humidity_features.csv")

    checks = {
        "72_unique_run_files": len(run_files) == 72,
        "72_m13_metric_rows": len(m13_metrics) == 72,
        "72_m18_metric_rows": len(m18_metrics) == 72,
        "72_m20_metric_rows": len(m20_metrics) == 72,
        "m13_m18_m20_metric_key_parity": (
            keys_metric(m13_metrics) == keys_metric(m18_metrics) == keys_metric(m20_metrics)
            and len(keys_metric(m20_metrics)) == 72
        ),
        "m13_m18_m20_prediction_key_parity": (
            keys_prediction(m13_predictions)
            == keys_prediction(m18_predictions)
            == keys_prediction(m20_predictions)
            and len(keys_prediction(m20_predictions)) == len(m20_predictions)
        ),
        "nested_protocol_all_runs": all(
            json.loads(path.read_text(encoding="utf-8")).get("nested_cv_protocol")
            == "nested_pack_date_grouped_3fold_v1"
            for path in run_files
        ),
        "outer_test_never_used_for_selection": all(
            str(json.loads(path.read_text(encoding="utf-8"))["metrics"].get(
                "outer_test_used_for_selection"
            )).casefold() == "false"
            for path in run_files
        ),
        "inner_metric_keys_unique": len({
            (r["direction"], r["outer_fold_id"], int(r["seed"]), r["inner_fold_id"])
            for r in inner_metrics
        }) == len(inner_metrics),
        "inner_metrics_match_run_records": len(inner_metrics) == sum(
            len(json.loads(path.read_text(encoding="utf-8")).get("inner_runs", []))
            for path in run_files
        ),
        "humidity_feature_hash_matches_predeclared": (
            humidity_hash == config["feature_contract"]["humidity_features_csv_sha256"]
        ),
        "source_gate_target_unused": source_gate.get("target_used") is False,
        "all_source_h_signal_gate_target_unused": h_gate.get("target_used") is False,
        "source_gate_artifact_present_and_complete": (
            source_gate.get("expected_metric_rows") == 72
            and source_gate.get("observed_m20_metric_rows") == 72
            and source_gate.get("metric_matrix_complete") is True
        ),
    }
    report = {
        "stage": "M20_POSTRUN_SOURCE_INTEGRITY",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "run_files": len(run_files),
        "metric_rows": {
            "M13": len(m13_metrics),
            "M18": len(m18_metrics),
            "M20": len(m20_metrics),
        },
        "prediction_rows": {
            "M13": len(m13_predictions),
            "M18": len(m18_predictions),
            "M20": len(m20_predictions),
        },
        "inner_metric_rows": len(inner_metrics),
        "humidity_features_sha256": humidity_hash,
        "source_gate_pass": source_gate.get("pass"),
        "h_signal_gate_pass": h_gate.get("pass"),
        "target_used": False,
        "target_inference_performed": False,
        "production_go": False,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
