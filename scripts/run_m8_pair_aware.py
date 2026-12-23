#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M8 pair-aware learning on allowed synchronous source/target training pairs.

Shares one multi-view model across paired sensor views; CE on both views plus
cosine pair-consistency loss. Only training-date pairs are used; evaluation-date
labels/features are held out. No production change.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_m8_same_sensor import load_pack_sensor, metrics, read_csv, write_csv  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.m8_multiview import M8Config, M8MultiViewNet, predict_m8_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--packs", nargs="+", default=["Pack_4"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--pair-weight", type=float, default=0.3)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    config = M8Config(epochs=args.epochs, seed=42, batch_size=64)
    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])

    oof_rows, metric_rows, confusion_rows = [], [], []
    checks = []
    for pack in args.packs:
        test_dates = sorted(set(test_dates_by_pack[pack]))
        data_a = load_pack_sensor(pack, "A")
        data_b = load_pack_sensor(pack, "B")
        if data_a["sample_ids"] != data_b["sample_ids"]:
            raise ValueError("A/B sample order mismatch in M8 pair-aware data.")
        ids = data_a["sample_ids"]
        labels = data_a["labels"]
        dates = np.asarray(data_a["dates"])
        if list(dates) != list(data_b["dates"]):
            raise ValueError("A/B date order mismatch in M8 pair-aware data.")
        for test_date in test_dates:
            eval_idx = np.where(dates == test_date)[0]
            train_idx = np.where(dates != test_date)[0]
            if len(eval_idx) == 0 or len(train_idx) == 0:
                continue
            test_date_str = str(test_date)
            checks.append({
                "pack": pack, "test_date": test_date_str,
                "n_train_pairs": int(len(train_idx)), "n_eval_pairs": int(len(eval_idx)),
                "sample_id_overlap": len(set(ids[i] for i in train_idx) & set(ids[i] for i in eval_idx)),
            })
            train_t = torch.tensor(train_idx, dtype=torch.long)
            eval_t = torch.tensor(eval_idx, dtype=torch.long)
            train_a = {k: v.index_select(0, train_t) for k, v in data_a["views"].items()}
            train_b = {k: v.index_select(0, train_t) for k, v in data_b["views"].items()}
            eval_a = {k: v.index_select(0, eval_t) for k, v in data_a["views"].items()}
            eval_b = {k: v.index_select(0, eval_t) for k, v in data_b["views"].items()}
            train_y = labels.index_select(0, train_t)
            torch.manual_seed(42 + int(pack.split("_")[1]) * 100 + 77)
            model = M8MultiViewNet()
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
            generator = torch.Generator().manual_seed(42 + int(pack.split("_")[1]) * 100 + 77)
            n = int(len(train_idx))
            for _epoch in range(config.epochs):
                order = torch.randperm(n, generator=generator)
                for start in range(0, n, config.batch_size):
                    indices = order[start : start + config.batch_size]
                    if indices.numel() < 2:
                        continue
                    batch_a = {k: v.index_select(0, indices) for k, v in train_a.items()}
                    batch_b = {k: v.index_select(0, indices) for k, v in train_b.items()}
                    y = train_y.index_select(0, indices)
                    optimizer.zero_grad(set_to_none=True)
                    logits_a, emb_a = model(
                        batch_a["phase_curves"], batch_a["phase_masks"], batch_a["compensated_x"],
                        batch_a["compensated_masks"], batch_a["m7_shape_relative"], batch_a["m7_mask"],
                        return_embedding=True,
                    )
                    logits_b, emb_b = model(
                        batch_b["phase_curves"], batch_b["phase_masks"], batch_b["compensated_x"],
                        batch_b["compensated_masks"], batch_b["m7_shape_relative"], batch_b["m7_mask"],
                        return_embedding=True,
                    )
                    pair_loss = (1.0 - F.cosine_similarity(emb_a, emb_b, dim=1)).mean()
                    loss = 0.5 * (F.cross_entropy(logits_a, y) + F.cross_entropy(logits_b, y))
                    loss = loss + args.pair_weight * pair_loss
                    loss.backward()
                    optimizer.step()
            for sensor, eval_views in (("A", eval_a), ("B", eval_b)):
                predicted = predict_m8_model(model, eval_views)
                pairs = [
                    (CLASS_NAMES[int(labels[i])], CLASS_NAMES[int(p)])
                    for i, p in zip(eval_idx.tolist(), predicted.tolist())
                ]
                result = metrics(pairs)
                for (true_label, predicted_label), i in zip(pairs, eval_idx.tolist()):
                    oof_rows.append({
                        "pack": pack, "sensor": sensor, "mode": "pair_aware",
                        "test_date": test_date_str, "sample_id": ids[i],
                        "true_class": true_label, "predicted_class": predicted_label,
                    })
                metric_rows.append({
                    "pack": pack, "sensor": sensor, "mode": "pair_aware",
                    "test_date": test_date_str, "n_train": int(len(train_idx)),
                    "n_eval": int(len(eval_idx)), "balanced_accuracy": round(result["ba"], 6),
                })
            print(f"[M8 pair] {pack} {test_date} done", flush=True)
    grouped = defaultdict(list)
    for row in oof_rows:
        grouped[(row["pack"], row["sensor"], row["mode"])].append((row["true_class"], row["predicted_class"]))
    fold_ba = defaultdict(list)
    for row in metric_rows:
        fold_ba[(row["pack"], row["sensor"], row["mode"])].append(float(row["balanced_accuracy"]))
    for (pack, sensor, mode), pairs in sorted(grouped.items()):
        result = metrics(pairs)
        confusion_rows.append({
            "pack": pack, "sensor": sensor, "mode": mode, "n": len(pairs),
            "pooled_oof_BA": round(result["ba"], 6),
            "fold_mean_BA": round(float(np.mean(fold_ba[(pack, sensor, mode)])), 6),
            "fold_sd_BA": round(float(np.std(fold_ba[(pack, sensor, mode)])), 6),
            "per_class_recall": json.dumps([round(float(x), 6) for x in result["recall"]]),
            "confusion_matrix": json.dumps(result["matrix"].tolist()),
        })
    write_csv(out / "m8_pair_aware_oof_predictions.csv", oof_rows)
    write_csv(out / "m8_pair_aware_metrics.csv", metric_rows)
    write_csv(out / "m8_pair_aware_confusion_matrices.csv", confusion_rows)
    write_csv(out / "m8_pair_aware_fold_checks.csv", checks)
    (out / "m8_pair_aware_metadata.json").write_text(
        json.dumps({
            "schema": "m8_pair_aware_v1", "packs": args.packs,
            "pair_loss": "cosine distance between synchronized A/B fusion embeddings",
            "pair_weight": args.pair_weight, "epochs": args.epochs,
            "training_data": "synchronized A/B pairs from training dates only",
            "evaluation": "held-out dates; labels metrics only",
            "production_changed": False,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "metric_rows": len(metric_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
