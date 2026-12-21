#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M7 transfer check: compact engineered representation with M0 and M6 head/prototypes.

Uses the best same-sensor representation (`all`), existing paired cohorts and the
same calibration/evaluation splits as P7/M6 (5/class pool, K=3/5, 3 repeats).
Evaluation labels are used only for metrics; target statistics fit on calibration
rows only. No production/P8 change; no source checkpoint reuse is possible for the
new input dimension, so source compact models are trained from scratch on the same
paired source data (no target labels).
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_p7_adaptation_modes import _class_metrics  # noqa: E402
from src.torch_native.adaptation_protocol import (  # noqa: E402
    select_calibration_budget,
    select_calibration_pool,
)
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.m6_fewshot import (  # noqa: E402
    M6Config,
    extract_embeddings,
    predict_head,
    prototype_predict,
    select_source_indices,
    train_head,
)
from src.torch_native.m7_features import (  # noqa: E402
    CompactConfig,
    apply_feature_stats,
    fit_feature_stats,
    predict_compact_model,
    train_compact_model,
)

FEATURE_CACHE_DIR = PROJECT_ROOT / "data/processed/m7_engineered_20261221"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = {"A_to_B": ("A", "B"), "B_to_A": ("B", "A")}
SEEDS = (42, 43, 44)
KS = (3, 5)
REPEATS = 3
VARIANT = "all"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_features(pack: str, sensor: str) -> dict:
    path = FEATURE_CACHE_DIR / f"{pack}_{sensor}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing M7 feature cache {path}; run scripts/run_m7_same_sensor.py first.")
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.no_grad()
def predict_compact(model, normalized: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(normalized).argmax(dim=1).detach().cpu()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    compact_config = CompactConfig(epochs=30, seed=42)
    m6_config = M6Config()

    feature_data = {}
    for pack in PACKS:
        for sensor in ("A", "B"):
            feature_data[(pack, sensor)] = load_features(pack, sensor)

    run_rows: list[dict] = []
    prediction_rows: list[dict] = []
    split_rows: list[dict] = []
    check_rows: list[dict] = []
    source_checks: list[dict] = []

    for pack in PACKS:
        pack_id = int(pack.split("_")[1])
        for direction, (source_sensor, target_sensor) in DIRECTIONS.items():
            source = feature_data[(pack, source_sensor)]
            target = feature_data[(pack, target_sensor)]
            if list(source["sample_ids"]) != list(target["sample_ids"]):
                raise ValueError(f"Source/target paired sample order differs for {pack}/{direction}.")
            source_ids = list(source["sample_ids"])
            target_ids = list(target["sample_ids"])
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("Duplicate sample IDs in M7 feature cache.")
            target_index = {sample_id: i for i, sample_id in enumerate(target_ids)}
            labels = source["labels"].detach().cpu().long()
            labels_simple = [CLASS_NAMES[int(value)] for value in labels.tolist()]
            x_source = source["groups"][VARIANT].detach().float()
            x_target = target["groups"][VARIANT].detach().float()
            source_mean, source_std = fit_feature_stats(x_source)
            x_source_norm = apply_feature_stats(x_source, source_mean, source_std)
            source_subset_indices = select_source_indices(labels, per_class=m6_config.source_per_class)
            source_subset_norm = x_source_norm.index_select(0, source_subset_indices)
            source_subset_labels = labels.index_select(0, source_subset_indices)

            for seed in SEEDS:
                model_seed = seed + pack_id * 100 + (0 if direction == "A_to_B" else 10)
                source_model = train_compact_model(
                    x_source_norm, labels, config=compact_config, seed=model_seed
                )
                source_subset_embeddings = extract_embeddings(
                    source_model, source_subset_norm, None
                )
                source_embeddings = extract_embeddings(source_model, x_source_norm, None)
                source_checks.append({
                    "pack": pack, "direction": direction, "model": "m7_compact_mlp",
                    "checkpoint_seed": seed, "model_seed": model_seed,
                    "source_sensor": source_sensor, "target_sensor": target_sensor,
                    "n_source": len(source_ids), "n_source_subset": int(source_subset_indices.numel()),
                    "target_labels_used_for_source_training": False,
                })
                for repeat in range(REPEATS):
                    split_seed = 7000 + pack_id * 100 + (0 if direction == "A_to_B" else 10) + repeat
                    split = select_calibration_pool(
                        target_ids, labels_simple, k_max=5, seed=split_seed
                    )
                    eval_ids = list(split.evaluation_ids)
                    pool_ids = list(split.calibration_pool_ids)
                    pool_labels = [labels_simple[target_index[sample_id]] for sample_id in pool_ids]
                    eval_indices = [target_index[sample_id] for sample_id in eval_ids]
                    y_true_eval = labels.index_select(0, torch.tensor(eval_indices, dtype=torch.long))
                    x_eval_raw = x_target.index_select(0, torch.tensor(eval_indices, dtype=torch.long))
                    for sample_id in pool_ids + eval_ids:
                        split_rows.append({
                            "pack": pack, "direction": direction, "model": "m7_compact_mlp",
                            "checkpoint_seed": seed, "repeat": repeat,
                            "split": "calibration_pool" if sample_id in set(pool_ids) else "evaluation",
                            "sample_id": sample_id, "class": labels_simple[target_index[sample_id]],
                        })
                    # M0 strict: source normalizer only, no target statistics/labels.
                    x_eval_m0 = apply_feature_stats(x_eval_raw, source_mean, source_std)
                    m0_predictions = predict_compact(source_model, x_eval_m0)
                    m0_metrics = _class_metrics(y_true_eval, m0_predictions)
                    run_rows.append({
                        "pack": pack, "direction": direction, "model": "m7_compact_mlp",
                        "checkpoint_seed": seed, "repeat": repeat, "k": 0,
                        "variant": "M0_strict_zero_shot", "calibration_classes": "",
                        "n_calibration": 0, "n_eval": len(eval_ids),
                        "balanced_accuracy": m0_metrics["balanced_accuracy"],
                        "macro_f1": m0_metrics["macro_f1"],
                        "per_class_recall": m0_metrics["per_class_recall"],
                        "confusion_matrix": m0_metrics["confusion_matrix"],
                        "air_recall": round(float(json.loads(m0_metrics["per_class_recall"])[0]), 6),
                    })
                    for sample_id, true_label, pred in zip(eval_ids, [labels_simple[i] for i in eval_indices], m0_predictions.tolist()):
                        prediction_rows.append({
                            "pack": pack, "direction": direction, "model": "m7_compact_mlp",
                            "checkpoint_seed": seed, "repeat": repeat, "k": 0,
                            "variant": "M0_strict_zero_shot", "sample_id": sample_id,
                            "true_class": true_label, "predicted_class": CLASS_NAMES[pred],
                        })
                    for k in KS:
                        calibration_ids = list(select_calibration_budget(
                            pool_ids, pool_labels, classes=CLASS_NAMES, k=k
                        ))
                        if set(calibration_ids) & set(eval_ids):
                            raise AssertionError("M7 calibration/evaluation overlap.")
                        cal_indices = [target_index[sample_id] for sample_id in calibration_ids]
                        x_cal_raw = x_target.index_select(0, torch.tensor(cal_indices, dtype=torch.long))
                        y_cal = labels.index_select(0, torch.tensor(cal_indices, dtype=torch.long))
                        # Target statistics from calibration rows only; target z-score alignment.
                        cal_mean, cal_std = fit_feature_stats(x_cal_raw)
                        x_cal_norm = apply_feature_stats(x_cal_raw, cal_mean, cal_std)
                        x_eval_norm = apply_feature_stats(x_eval_raw, cal_mean, cal_std)
                        cal_embeddings = extract_embeddings(source_model, x_cal_norm, None)
                        eval_embeddings = extract_embeddings(source_model, x_eval_norm, None)
                        head = train_head(
                            source_subset_embeddings, source_subset_labels,
                            cal_embeddings, y_cal, base_model=source_model,
                            config=m6_config, seed=model_seed * 1000 + repeat * 10 + k,
                        )
                        variant_predictions = {
                            "M6_head": predict_head(head, eval_embeddings),
                            "M6_prototypes": prototype_predict(
                                source_embeddings, labels, cal_embeddings, y_cal, eval_embeddings
                            ),
                        }
                        for variant, predictions in variant_predictions.items():
                            metrics = _class_metrics(y_true_eval, predictions)
                            run_rows.append({
                                "pack": pack, "direction": direction, "model": "m7_compact_mlp",
                                "checkpoint_seed": seed, "repeat": repeat, "k": k,
                                "variant": variant, "calibration_classes": ";".join(CLASS_NAMES),
                                "n_calibration": len(calibration_ids), "n_eval": len(eval_ids),
                                "balanced_accuracy": metrics["balanced_accuracy"],
                                "macro_f1": metrics["macro_f1"],
                                "per_class_recall": metrics["per_class_recall"],
                                "confusion_matrix": metrics["confusion_matrix"],
                                "air_recall": round(float(json.loads(metrics["per_class_recall"])[0]), 6),
                            })
                            for sample_id, true_label, pred in zip(eval_ids, [labels_simple[i] for i in eval_indices], predictions.tolist()):
                                prediction_rows.append({
                                    "pack": pack, "direction": direction, "model": "m7_compact_mlp",
                                    "checkpoint_seed": seed, "repeat": repeat, "k": k,
                                    "variant": variant, "sample_id": sample_id,
                                    "true_class": true_label, "predicted_class": CLASS_NAMES[pred],
                                })
                print(f"[M7] {pack} {direction} seed={seed} done", flush=True)

    # Summary per pack/direction/K/variant across seeds+repeats; M0 baseline same repeats.
    m0_rows = [r for r in run_rows if r["variant"] == "M0_strict_zero_shot"]
    m0_by_context = defaultdict(list)
    for r in m0_rows:
        m0_by_context[(r["pack"], r["direction"], r["checkpoint_seed"])].append(r)
    grouped = defaultdict(list)
    for r in run_rows:
        if r["variant"] == "M0_strict_zero_shot":
            continue
        grouped[(r["pack"], r["direction"], r["checkpoint_seed"], r["k"], r["variant"])].append(r)
    summary = []
    for (pack, direction, seed, k, variant), rows in sorted(grouped.items()):
        m6 = np.array([float(r["balanced_accuracy"]) for r in rows])
        m0 = np.array([float(r["balanced_accuracy"]) for r in m0_by_context[(pack, direction, seed)]])
        rec6 = np.array([json.loads(r["per_class_recall"]) for r in rows], dtype=float)
        rec0 = np.array([json.loads(r["per_class_recall"]) for r in m0_by_context[(pack, direction, seed)]], dtype=float)
        summary.append({
            "pack": pack, "direction": direction, "model": "m7_compact_mlp",
            "checkpoint_seed": seed, "k": k, "variant": variant,
            "n_seed_repeats": len(rows),
            "m6_BA_mean": round(float(m6.mean()), 6),
            "m6_BA_sd": round(float(m6.std(ddof=0)), 6),
            "m0_BA_mean": round(float(m0.mean()), 6),
            "delta_BA_mean": round(float((m6.mean() - m0.mean())), 6),
            "m6_air_recall_mean": round(float(rec6[:, 0].mean()), 6),
            "m0_air_recall_mean": round(float(rec0[:, 0].mean()), 6),
            "m6_per_class_recall_mean": json.dumps([round(float(x), 6) for x in rec6.mean(axis=0)]),
            "m0_per_class_recall_mean": json.dumps([round(float(x), 6) for x in rec0.mean(axis=0)]),
        })
    write_csv(out / "m7_transfer_run_metrics.csv", run_rows)
    write_csv(out / "m7_transfer_summary_by_seed.csv", summary)
    write_csv(out / "m7_transfer_predictions.csv", prediction_rows)
    write_csv(out / "m7_transfer_calibration_eval_ids.csv", split_rows)
    write_csv(out / "m7_transfer_source_checks.csv", source_checks)
    (out / "m7_transfer_metadata.json").write_text(
        json.dumps({
            "schema": "m7_transfer_v1",
            "feature_variant": VARIANT,
            "packs": list(PACKS), "directions": list(DIRECTIONS), "checkpoint_seeds": list(SEEDS),
            "ks": list(KS), "repeats": REPEATS,
            "compact_config": compact_config.__dict__,
            "m6_config": m6_config.__dict__,
            "m0_baseline": "source normalizer only; no target statistics/labels",
            "m6_target_statistics": "fit on calibration rows only; target z-score alignment",
            "evaluation_labels": "metrics only",
            "production_changed": False,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "run_rows": len(run_rows), "summary_rows": len(summary)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
