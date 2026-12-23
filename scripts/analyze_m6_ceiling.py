#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1: same-sensor ceiling (A->A, B->B) vs cross-sensor A->B/B->A.

Uses only existing artifacts: P4/P6 seed-42/43/44 transfer predictions and the
existing source-domain leave-one-date-out OOF predictions. Same-sensor metrics
are restricted to the paired target cohort so both sides use identical sample IDs.
No training, no new sweeps, no production change.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
TRANSFER_DIRS = {
    42: REPO / "reports/competition_transfer_7class_eval_20261220",
    43: REPO / "reports/p6_allpack_transfer_seed43_20261221",
    44: REPO / "reports/p6_allpack_transfer_seed44_20261221",
}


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
        matrix[CLASSES.index(true_label), CLASSES.index(predicted_label)] += 1
    support = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(7), where=support > 0)
    return {"recall": recall, "matrix": matrix, "ba": float(recall.mean())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)

    # Paired target cohort per Pack (same sample IDs as transfer evaluation).
    paired: dict[str, set[str]] = {}
    for pack in PACKS:
        rows = read_csv(REPO / f"data/processed/pt004_7class_{pack}_20261220/feature_manifest.csv")
        paired[pack] = {row["sample_id"] for row in rows}

    # Fold-disjointness check from the existing source-CV fold assignments.
    fold_rows = read_csv(REPO / "reports/competition_transfer_7class/fold_assignments.csv")
    fold_members: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"TRAIN": set(), "TEST": set()})
    fold_dates: dict[str, set[str]] = defaultdict(set)
    for row in fold_rows:
        fold_members[row["fold_id"]][row["split"]].add(row["sample_id"])
        fold_dates[row["fold_id"]].add(row["test_date"])
    overlap_total = sum(len(item["TRAIN"] & item["TEST"]) for item in fold_members.values())
    fold_checks = {
        "fold_count": len(fold_members),
        "train_test_sample_id_overlap_total": overlap_total,
        "fold_test_dates": {fold: sorted(dates) for fold, dates in sorted(fold_dates.items())},
        "paired_cohort_sizes": {pack: len(ids) for pack, ids in paired.items()},
    }
    if overlap_total != 0:
        raise AssertionError("Sample-ID leakage detected in source-CV folds.")

    source_predictions = read_csv(
        REPO / "reports/competition_transfer_7class_eval_20261220/source_cv_predictions.csv"
    )
    # Restrict same-sensor OOF rows to the paired target cohort, compute pooled + fold metrics.
    oof: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    fold_pairs: dict[tuple[str, str, str], dict[str, list[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in source_predictions:
        pack, sensor, model = row["pack"], row["sensor"], row["model"]
        if pack not in paired or model not in MODELS or row["sample_id"] not in paired[pack]:
            continue
        pair = (row["true_class"].split("::", 1)[1], row["predicted_class"].split("::", 1)[1])
        oof[(pack, sensor, model)].append(pair)
        fold_pairs[(pack, sensor, model)][row["fold_id"]].append(pair)
    same_rows = []
    same_recall_rows = []
    same_confusion_rows = []
    same_lookup = {}
    for (pack, sensor, model), pairs in sorted(oof.items()):
        result = metrics(pairs)
        fold_ba = [metrics(items)["ba"] for items in fold_pairs[(pack, sensor, model)].values()]
        row = {
            "pack": pack,
            "sensor": sensor,
            "model": model,
            "n_eval": len(pairs),
            "n_folds": len(fold_ba),
            "pooled_oof_BA": round(result["ba"], 6),
            "fold_mean_BA": round(float(np.mean(fold_ba)), 6),
            "fold_sd_BA": round(float(np.std(fold_ba)), 6),
            "air_recall": round(float(result["recall"][0]), 6),
            "per_class_recall": json.dumps([round(float(x), 6) for x in result["recall"]]),
            "confusion_matrix": json.dumps(result["matrix"].tolist()),
        }
        same_rows.append(row)
        same_lookup[(pack, sensor, model)] = row
        for class_index, class_name in enumerate(CLASSES):
            same_recall_rows.append(
                {
                    "pack": pack,
                    "sensor": sensor,
                    "model": model,
                    "class": class_name,
                    "recall": round(float(result["recall"][class_index]), 6),
                    "support": int(result["matrix"][class_index].sum()),
                }
            )
        for true_index, true_class in enumerate(CLASSES):
            same_confusion_rows.append(
                {
                    "pack": pack,
                    "sensor": sensor,
                    "model": model,
                    "true_class": true_class,
                    **{
                        f"pred_{pred_class}": int(result["matrix"][true_index, pred_index])
                        for pred_index, pred_class in enumerate(CLASSES)
                    },
                }
            )

    # Transfer predictions: mean over seeds 42/43/44; confusion is the mean count matrix.
    transfer_pairs: dict[tuple[str, str, str], dict[int, list[tuple[str, str]]]] = defaultdict(dict)
    for seed, directory in TRANSFER_DIRS.items():
        for row in read_csv(directory / "transfer_predictions.csv"):
            if row["variant"] != "primary_paired" or row["model"] not in MODELS:
                continue
            key = (row["pack"], row["direction"], row["model"])
            transfer_pairs[key].setdefault(seed, []).append(
                (row["true_class"].split("::", 1)[1], row["predicted_class"].split("::", 1)[1])
            )
    transfer_rows = []
    transfer_recall_rows = []
    transfer_confusion_rows = []
    transfer_lookup = {}
    for (pack, direction, model), by_seed in sorted(transfer_pairs.items()):
        seeds = sorted(by_seed)
        if seeds != [42, 43, 44]:
            raise ValueError(f"Expected seeds 42/43/44 for {pack} {direction} {model}, got {seeds}.")
        results = [metrics(by_seed[seed]) for seed in seeds]
        ba_values = [result["ba"] for result in results]
        mean_recall = np.mean([result["recall"] for result in results], axis=0)
        mean_matrix = np.mean([result["matrix"] for result in results], axis=0)
        row = {
            "pack": pack,
            "direction": direction,
            "model": model,
            "n_eval": len(by_seed[42]),
            "n_seeds": 3,
            "BA_mean": round(float(np.mean(ba_values)), 6),
            "BA_sd": round(float(np.std(ba_values)), 6),
            "air_recall_mean": round(float(mean_recall[0]), 6),
            "per_class_recall_mean": json.dumps([round(float(x), 6) for x in mean_recall]),
            "confusion_matrix_mean": json.dumps(np.round(mean_matrix, 2).tolist()),
        }
        transfer_rows.append(row)
        transfer_lookup[(pack, direction, model)] = row
        for class_index, class_name in enumerate(CLASSES):
            transfer_recall_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "model": model,
                    "class": class_name,
                    "mean_recall": round(float(mean_recall[class_index]), 6),
                }
            )
        for true_index, true_class in enumerate(CLASSES):
            transfer_confusion_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "model": model,
                    "true_class": true_class,
                    **{
                        f"pred_{pred_class}": float(round(mean_matrix[true_index, pred_index], 3))
                        for pred_index, pred_class in enumerate(CLASSES)
                    },
                }
            )

    # Ceiling comparison: target-sensor same-sensor OOF vs cross-sensor transfer.
    direction_sensors = {"A_to_B": ("A", "B"), "B_to_A": ("B", "A"), "A_to_A": ("A", "A"), "B_to_B": ("B", "B")}
    comparison_rows = []
    for pack in PACKS:
        for model in MODELS:
            for direction in ("A_to_B", "B_to_A"):
                source_sensor, target_sensor = direction_sensors[direction]
                same = same_lookup[(pack, target_sensor, model)]
                transfer = transfer_lookup[(pack, direction, model)]
                comparison_rows.append(
                    {
                        "pack": pack,
                        "direction": direction,
                        "source_sensor": source_sensor,
                        "target_sensor": target_sensor,
                        "model": model,
                        "target_sensor_same_sensor_BA": same["pooled_oof_BA"],
                        "target_sensor_same_sensor_fold_mean_BA": same["fold_mean_BA"],
                        "transfer_BA_mean": transfer["BA_mean"],
                        "transfer_BA_sd": transfer["BA_sd"],
                        "domain_gap_BA": round(
                            transfer["BA_mean"] - same["pooled_oof_BA"], 6
                        ),
                        "same_sensor_air_recall": same["air_recall"],
                        "transfer_air_recall": transfer["air_recall_mean"],
                        "same_sensor_weakest_class_recall": round(
                            float(min(json.loads(same["per_class_recall"])[1:])), 6
                        ),
                        "transfer_weakest_class_recall": round(
                            float(min(json.loads(transfer["per_class_recall_mean"])[1:])), 6
                        ),
                    }
                )

    write_csv(out / "same_sensor_metrics.csv", same_rows)
    write_csv(out / "same_sensor_per_class_recall.csv", same_recall_rows)
    write_csv(out / "same_sensor_confusion_matrices.csv", same_confusion_rows)
    write_csv(out / "transfer_metrics.csv", transfer_rows)
    write_csv(out / "transfer_per_class_recall.csv", transfer_recall_rows)
    write_csv(out / "transfer_confusion_matrices.csv", transfer_confusion_rows)
    write_csv(out / "ceiling_comparison.csv", comparison_rows)
    (out / "stage1_checks.json").write_text(
        json.dumps(fold_checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"out": str(out), "same_sensor_rows": len(same_rows), "transfer_rows": len(transfer_rows), "comparison_rows": len(comparison_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
