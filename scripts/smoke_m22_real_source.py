from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from scripts import run_m22_source_cv as runner
from src.torch_native.m22_pack_class_balanced_loss import train_m22, predict_m22

P5_SMOKE_SEED = 42022
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSOR = "A"
DIRECTION = "A_to_B"

m13 = runner.m13_module()
batches, exclusions, protocol = m13.load_pooled_source()
data = m13.stack_batches([batches[(pack, SENSOR)] for pack in PACKS])

by_class_pack = defaultdict(lambda: defaultdict(list))
for index, (label, (pack, _date)) in enumerate(zip(data["labels"].tolist(), data["group_keys"])):
    by_class_pack[int(label)][pack].append(index)

train_indices = []
validation_indices = []
for class_id in range(7):
    requested_train_per_pack = {"Pack_1": 1, "Pack_2": 1, "Pack_3": 3, "Pack_4": 1}
    for pack, requested in requested_train_per_pack.items():
        candidates = by_class_pack[class_id][pack]
        if len(candidates) < requested:
            raise RuntimeError(
                f"Source class {class_id} has only {len(candidates)} rows in {pack}; "
                f"need {requested} for the smoke test."
            )
        train_indices.extend(candidates[:requested])
    remaining = []
    for pack in PACKS:
        for index in by_class_pack[class_id][pack]:
            if index not in train_indices:
                remaining.append(index)
    if not remaining:
        raise RuntimeError(f"No independent source validation sample for class {class_id}.")
    validation_indices.append(remaining[0])

train_indices = torch.tensor(train_indices, dtype=torch.long)
validation_indices = torch.tensor(validation_indices, dtype=torch.long)
if len(train_indices) != 42 or len(validation_indices) != 7:
    raise RuntimeError("M22 smoke must use exactly 42 source TRAIN and 7 source validation samples.")

sample_ids = data["sample_ids"]
source_humidity_keys = {
    (sample_ids[index], SENSOR)
    for index in list(train_indices.tolist()) + list(validation_indices.tolist())
}
humidity_path = runner.M18 / "humidity/humidity_features.csv"
humidity_map = runner.read_humidity_subset(humidity_path, source_humidity_keys)

train_ids = [sample_ids[index] for index in train_indices.tolist()]
validation_ids = [sample_ids[index] for index in validation_indices.tolist()]
train_h = [runner.humv(humidity_map[(sample_id, SENSOR)]) for sample_id in train_ids]
validation_h = [runner.humv(humidity_map[(sample_id, SENSOR)]) for sample_id in validation_ids]
train_packs = [data["group_keys"][index][0] for index in train_indices.tolist()]

result = train_m22(
    data["features"].index_select(0, train_indices),
    data["labels"].index_select(0, train_indices),
    data["masks"].index_select(0, train_indices),
    train_h,
    train_packs,
    alpha=0.5,
    seed=P5_SMOKE_SEED,
    max_epochs=2,
    batch_size=7,
    lr=1e-3,
    wd=1e-4,
    dropout=0.2,
    patience=2,
    validation={
        "x": data["features"].index_select(0, validation_indices),
        "y": data["labels"].index_select(0, validation_indices),
        "mask": data["masks"].index_select(0, validation_indices),
        "humidity": validation_h,
    },
)

predictions, gates = predict_m22(
    result,
    data["features"].index_select(0, validation_indices),
    data["masks"].index_select(0, validation_indices),
    validation_h,
    return_gate=True,
)

diag = result.train_weight_diagnostics
if len(predictions) != 7 or len(gates) != 7:
    raise RuntimeError("M22 real source smoke prediction coverage mismatch.")
if result.best_validation_metrics["n"] != 7:
    raise RuntimeError("M22 real source smoke validation metrics sample count mismatch.")
if abs(diag["mean_sample_weight"] - 1.0) > 1e-6:
    raise RuntimeError("M22 real source smoke sample weight mean invariant failed.")
if diag["max_class_mass_absolute_error"] > 1e-6:
    raise RuntimeError("M22 real source smoke class mass N/7 invariant failed.")
if not torch.isfinite(torch.tensor(gates)).all():
    raise RuntimeError("M22 real source smoke produced non-finite gate values.")
if not all(0 <= value < 7 for value in predictions):
    raise RuntimeError("M22 real source smoke predictions out of class range.")

output = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic"
output.mkdir(parents=True, exist_ok=True)
summary = {
    "schema": "m22_source_only_real_data_smoke_v1",
    "status": "PASS",
    "scope": "bounded source-only one-seed/two-epoch smoke; not nested Source CV",
    "direction": DIRECTION,
    "source_sensor": SENSOR,
    "n_train": len(train_indices),
    "requested_train_samples_per_class_pack": {"Pack_1": 1, "Pack_2": 1, "Pack_3": 3, "Pack_4": 1},
    "n_validation": len(validation_indices),
    "train_class_counts": diag["class_counts"],
    "train_pack_class_counts": diag["pack_class_counts"],
    "train_active_pack_count_by_class": diag["active_pack_count_by_class"],
    "train_weight_mean": diag["mean_sample_weight"],
    "train_weight_min": diag["sample_weight_min"],
    "train_weight_max": diag["sample_weight_max"],
    "train_weight_max_to_min": diag["sample_weight_max_to_min"],
    "train_weight_class_mass_max_error": diag["max_class_mass_absolute_error"],
    "epochs_run": len(result.history),
    "best_epoch": result.best_epoch,
    "validation_bacc": result.best_validation_balanced_accuracy,
    "validation_macro_f1": result.best_validation_metrics["macro_f1"],
    "validation_accuracy": result.best_validation_metrics["accuracy"],
    "validation_prediction_count": len(predictions),
    "validation_gate_mean": sum(gates) / len(gates),
    "target_used": False,
    "target_features_or_labels_accessed": False,
    "nested_source_cv_started": False,
    "production_changed": False,
}
(summary_path := output / "real_source_smoke.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, ensure_ascii=False))
