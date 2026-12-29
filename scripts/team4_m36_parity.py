"""One-fold parity check: M36 loop with beta=1.0 vs M34 AUG_ALL predictions."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

import team4_m36_rare_class_aug as m36

torch.set_num_threads(8)
data = m36.m34.load_pack4(8)
spec = {"mode": "aug", "humidity": "vsweep", "norm": "per_sensor",
        "sampling": "sensor_balanced", "sensor_weight": "equal", "protocol": "NON_STRICT"}
labels = data["class_order"]
test_date, direction, seed = "2026-10-19", "A_to_B", 42
tr_s, te_s = "A", "B"
tr = [i for i, d in enumerate(data["dates"]) if d != test_date]
te = [i for i, d in enumerate(data["dates"]) if d == test_date]
pred, _ = m36.fit_predict(data, spec, direction, tr_s, te_s, tr, te, seed, 1.0)
ref = m36.read_csv(m36.M34_PRED / f"AUG_ALL_M22_{direction}_{test_date}_seed{seed}.csv")
matches = sum(1 for r, p in zip(ref, pred) if r["predicted_label"] == labels[p])
print({"n": len(ref), "matches": matches, "exact": matches == len(ref)})
