#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small real-data M20 smoke using one source sensor only; no target inference."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_m20_source_cv import m13_module, read_humidity_subset, humv
from src.torch_native.m20_residual_humidity import train_m20, predict_m20

M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
OUT = ROOT / "artifacts/m20_residual_humidity_gating_20261225_smoke"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()

    m13 = m13_module()
    batches, exclusions, protocol = m13.load_pooled_source()
    source_sensor = "A"
    source_batches = [
        batches[(pack, source_sensor)]
        for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
        if (pack, source_sensor) in batches
    ]
    data = m13.stack_batches(source_batches)
    required_keys = {(sample_id, source_sensor) for sample_id in data["sample_ids"]}
    humidity_map = read_humidity_subset(
        M18 / "humidity/humidity_features.csv", required_keys
    )
    humidity_rows = [humv(humidity_map[(sample_id, source_sensor)]) for sample_id in data["sample_ids"]]

    result = train_m20(
        data["features"],
        data["labels"],
        data["masks"],
        humidity_rows,
        seed=42,
        max_epochs=2,
        batch_size=128,
        lr=1e-3,
        wd=1e-4,
        dropout=0.2,
        patience=2,
    )
    prediction_count = min(64, len(data["sample_ids"]))
    predictions, gates = predict_m20(
        result,
        data["features"][:prediction_count],
        data["masks"][:prediction_count],
        humidity_rows[:prediction_count],
        return_gate=True,
    )
    if len(predictions) != prediction_count or len(gates) != prediction_count:
        raise RuntimeError("M20 smoke prediction coverage mismatch.")
    if not all(0 <= value < 7 for value in predictions):
        raise RuntimeError("M20 smoke produced an invalid class index.")
    if not all(torch.isfinite(torch.tensor(gates))):
        raise RuntimeError("M20 smoke produced a non-finite gate.")

    report = {
        "stage": "M20_REAL_DATA_SMOKE",
        "status": "PASS",
        "source_sensor": source_sensor,
        "source_samples": len(data["sample_ids"]),
        "source_class_counts": {
            str(class_index): int((data["labels"] == class_index).sum().item())
            for class_index in range(7)
        },
        "humidity_feature_rows_used": len(humidity_rows),
        "humidity_feature_csv_sha256": sha256(M18 / "humidity/humidity_features.csv"),
        "humidity_schema_version": "m18_humidity_feature_schema_v2_h_available_contract",
        "max_epochs": 2,
        "epochs_run": len(result.history),
        "best_epoch": result.best_epoch,
        "prediction_smoke_rows": prediction_count,
        "gate_min": round(min(gates), 6),
        "gate_mean": round(sum(gates) / len(gates), 6),
        "gate_max": round(max(gates), 6),
        "target_sensor_features_passed_to_model": False,
        "target_labels_loaded": False,
        "target_inference_performed": False,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real_data_smoke.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
