#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M8 same-sensor date-grouped pilot for the phase-preserving multi-view model."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import load_sensor_feature_record, read_feature_manifest  # noqa: E402
from src.torch_native.m7_features import CompactConfig  # noqa: E402
from src.torch_native.m8_multiview import (  # noqa: E402
    M8Config,
    M8MultiViewNet,
    predict_m8_model,
    train_m8_model,
)

CACHE_ROOT = PROJECT_ROOT / "data" / "processed"
M7_DIR = CACHE_ROOT / "m7_engineered_20261221"
M8_DIR = CACHE_ROOT / "m8_phase_20261221"
MODES = ("ce", "supcon", "metric")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metrics(pairs: list[tuple[str, str]]) -> dict:
    matrix = np.zeros((7, 7), dtype=np.int64)
    for true_label, predicted_label in pairs:
        matrix[CLASS_NAMES.index(true_label), CLASS_NAMES.index(predicted_label)] += 1
    support = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(7), where=support > 0)
    return {"ba": float(recall.mean()), "recall": recall, "matrix": matrix, "support": support}


def load_pack_sensor(pack: str, sensor: str) -> dict:
    m7 = torch.load(M7_DIR / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
    phase = torch.load(M8_DIR / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
    feature_rows = read_feature_manifest(CACHE_ROOT / f"pt004_7class_{pack}_20261220" / "feature_manifest.csv")
    cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
    if list(m7["sample_ids"]) != list(phase["sample_ids"]):
        raise ValueError(f"M7/M8 sample order mismatch for {pack}/{sensor}.")
    by_id = {row["sample_id"]: row for row in feature_rows}
    comp_x, comp_m = [], []
    for sample_id in m7["sample_ids"]:
        x, m = load_sensor_feature_record(cache_dir, by_id[sample_id], sensor)
        comp_x.append(x)
        comp_m.append(m)
    views = {
        "phase_curves": phase["phase_curves"].float(),
        "phase_masks": phase["phase_masks"].bool(),
        "compensated_x": torch.stack(comp_x, dim=0).float(),
        "compensated_masks": torch.stack(comp_m, dim=0).bool(),
        "m7_shape_relative": torch.cat((m7["groups"]["shape"], m7["groups"]["relative"]), dim=1).float(),
        "m7_mask": m7["groups"]["mask"].float(),
    }
    return {
        "sample_ids": list(m7["sample_ids"]),
        "labels": m7["labels"].long(),
        "dates": list(m7["dates"]),
        "views": views,
        "phase_statuses": phase.get("statuses", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--packs", nargs="+", default=["Pack_4"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    config = M8Config(epochs=args.epochs, seed=42)
    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack: dict[str, list[str]] = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in args.packs:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    oof_rows = []
    metric_rows = []
    recall_rows = []
    confusion_rows = []
    fold_checks = []
    for pack in args.packs:
        for sensor in ("A", "B"):
            data = load_pack_sensor(pack, sensor)
            ids = data["sample_ids"]
            labels = data["labels"]
            dates = np.asarray(data["dates"])
            views = data["views"]
            test_dates = [date for date in test_dates_by_pack[pack] if bool((dates == date).any())]
            for test_date in test_dates:
                eval_idx = np.where(dates == test_date)[0]
                train_idx = np.where(dates != test_date)[0]
                train_ids = set(ids[i] for i in train_idx)
                eval_ids = set(ids[i] for i in eval_idx)
                if train_ids & eval_ids:
                    raise AssertionError("Sample-ID leakage in M8 date fold.")
                fold_id = f"{pack}_leave_date_{test_date}"
                fold_checks.append({
                    "pack": pack, "sensor": sensor, "fold_id": fold_id,
                    "test_date": test_date, "n_train": int(len(train_idx)),
                    "n_eval": int(len(eval_idx)), "sample_id_overlap": len(train_ids & eval_ids),
                    "train_dates": ";".join(sorted(set(dates[train_idx]))),
                })
                train_t = torch.tensor(train_idx, dtype=torch.long)
                eval_t = torch.tensor(eval_idx, dtype=torch.long)
                train_views = {key: value.index_select(0, train_t) for key, value in views.items()}
                eval_views = {key: value.index_select(0, eval_t) for key, value in views.items()}
                train_y = labels.index_select(0, train_t)
                for mode in args.modes:
                    model = train_m8_model(
                        train_views, train_y, config=config, mode=mode,
                        seed=42 + int(pack.split("_")[1]) * 100 + (0 if sensor == "A" else 10),
                    )
                    predicted = predict_m8_model(model, eval_views)
                    pairs = [
                        (CLASS_NAMES[int(labels[i])], CLASS_NAMES[int(p)])
                        for i, p in zip(eval_idx.tolist(), predicted.tolist())
                    ]
                    fold_metrics = metrics(pairs)
                    for (true_label, predicted_label), i in zip(pairs, eval_idx.tolist()):
                        oof_rows.append({
                            "pack": pack, "sensor": sensor, "mode": mode, "fold_id": fold_id,
                            "test_date": test_date, "sample_id": ids[i],
                            "true_class": true_label, "predicted_class": predicted_label,
                        })
                    metric_rows.append({
                        "pack": pack, "sensor": sensor, "mode": mode, "fold_id": fold_id,
                        "test_date": test_date, "n_train": int(len(train_idx)),
                        "n_eval": int(len(eval_idx)),
                        "balanced_accuracy": round(fold_metrics["ba"], 6),
                    })
            print(f"[M8] {pack}/{sensor} done", flush=True)

    grouped = defaultdict(list)
    for row in oof_rows:
        grouped[(row["pack"], row["sensor"], row["mode"])].append(
            (row["true_class"], row["predicted_class"])
        )
    fold_ba = defaultdict(list)
    for row in metric_rows:
        fold_ba[(row["pack"], row["sensor"], row["mode"])].append(float(row["balanced_accuracy"]))
    for (pack, sensor, mode), pairs in sorted(grouped.items()):
        result = metrics(pairs)
        confusion_rows.append({
            "pack": pack, "sensor": sensor, "mode": mode, "model": "m8_multiview",
            "n": len(pairs),
            "pooled_oof_BA": round(result["ba"], 6),
            "fold_mean_BA": round(float(np.mean(fold_ba[(pack, sensor, mode)])), 6),
            "fold_sd_BA": round(float(np.std(fold_ba[(pack, sensor, mode)])), 6),
            "per_class_recall": json.dumps([round(float(x), 6) for x in result["recall"]]),
            "confusion_matrix": json.dumps(result["matrix"].tolist()),
        })
        for class_index, class_name in enumerate(CLASS_NAMES):
            recall_rows.append({
                "pack": pack, "sensor": sensor, "mode": mode, "class": class_name,
                "recall": round(float(result["recall"][class_index]), 6),
                "support": int(result["support"][class_index]),
            })
    summary = []
    for mode in args.modes:
        rows = [r for r in confusion_rows if r["mode"] == mode]
        recalls = np.array([json.loads(r["per_class_recall"]) for r in rows], dtype=float)
        summary.append({
            "mode": mode, "n_pack_sensor": len(rows),
            "mean_pooled_oof_BA": round(float(np.mean([float(r["pooled_oof_BA"]) for r in rows])), 6),
            "pack4_A_BA": next((r["pooled_oof_BA"] for r in rows if r["pack"] == "Pack_4" and r["sensor"] == "A"), None),
            "pack4_B_BA": next((r["pooled_oof_BA"] for r in rows if r["pack"] == "Pack_4" and r["sensor"] == "B"), None),
            "analyte5_mean_recall": round(float(recalls[:, 5].mean()), 6),
            "air_mean_recall": round(float(recalls[:, 0].mean()), 6),
        })
    write_csv(out / "m8_same_sensor_metrics.csv", metric_rows)
    write_csv(out / "m8_same_sensor_oof_predictions.csv", oof_rows)
    write_csv(out / "m8_same_sensor_per_class_recall.csv", recall_rows)
    write_csv(out / "m8_same_sensor_confusion_matrices.csv", confusion_rows)
    write_csv(out / "m8_same_sensor_summary.csv", summary)
    write_csv(out / "m8_same_sensor_fold_checks.csv", fold_checks)
    (out / "m8_same_sensor_metadata.json").write_text(
        json.dumps({
            "schema": "m8_same_sensor_v1",
            "packs": args.packs, "modes": args.modes,
            "views": ["purge", "analyte", "air_post_purge", "heating", "cooling", "compensated_36x100+masks", "m7_shape_relative", "m7_mask"],
            "model": "M8MultiViewNet: 5 Conv1d branches + compensated branch + M7 feature/mask branches + fusion MLP",
            "config": config.__dict__,
            "fold_source": "existing date fold test dates; train=other dates",
            "target_labels_used_for_selection": False,
            "production_changed": False,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "summary_rows": len(summary), "metric_rows": len(metric_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
