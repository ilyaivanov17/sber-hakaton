#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7-B: leakage-safe M0–M5 comparison on a shared post-calibration cohort.

M0 strict zero-shot; M1 cross-Pack unlabeled affine; M2 target-batch z-score
(plus batch-size/composition sensitivity); M3 few-shot one analyte; M4 few-shot
multiple analytes; M5 synchronous-pair affine control. Evaluation labels are used
only after predictions; calibration labels only select/define the declared
calibration subset. All modes share the same reserved calibration pool and
evaluation cohort per Pack/direction/repeat.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.adaptation_protocol import (  # noqa: E402
    CALIBRATION_ANALYTES,
    CALIBRATION_CLASSES_ALL,
    AffineMap,
    align_target_to_source,
    apply_affine_target_to_source,
    fit_affine_target_to_source,
    sample_channel_means,
    select_calibration_budget,
    select_calibration_pool,
    select_label_free_batch_indices,
    select_other_packs,
    target_batch_statistics,
)
from src.torch_native.checkpoint import load_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import predict_classes  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.paired_transfer import (  # noqa: E402
    build_paired_transfer_plan,
    load_paired_source_train_batch,
    load_paired_target_test_batch,
)

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
VARIANTS = ("primary_paired", "source_only")
CHECKPOINT_DIRS = {
    42: PROJECT_ROOT / "data" / "processed" / "p4_transfer_checkpoints_20261221",
    43: PROJECT_ROOT / "data" / "processed" / "p6_transfer_checkpoints_seed43_20261221",
    44: PROJECT_ROOT / "data" / "processed" / "p6_transfer_checkpoints_seed44_20261221",
}
CACHE_ROOT = PROJECT_ROOT / "data" / "processed"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--budgets", nargs="+", type=int, default=[1, 2, 3, 5])
    parser.add_argument("--m3-analytes", nargs="+", default=["Analyte_1"])
    parser.add_argument("--m1-pairs-per-pack", type=int, default=10)
    parser.add_argument("--m2-batch-sizes", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--m2-support-batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _class_metrics(y_true: torch.Tensor, predictions: torch.Tensor) -> dict[str, Any]:
    metrics = compute_classification_metrics(y_true, predictions)
    precision = metrics.per_class_precision.double()
    recall = metrics.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = metrics.confusion_matrix.sum(dim=1).double()
    weights = support / support.sum()
    return {
        "balanced_accuracy": round(float(metrics.balanced_accuracy), 6),
        "macro_precision": round(float(metrics.precision_macro), 6),
        "macro_recall": round(float(metrics.recall_macro), 6),
        "macro_f1": round(float(f1.mean()), 6),
        "weighted_f1": round(float((f1 * weights).sum()), 6),
        "per_class_recall": json.dumps([round(float(value), 6) for value in recall.tolist()]),
        "per_class_precision": json.dumps([round(float(value), 6) for value in precision.tolist()]),
        "per_class_f1": json.dumps([round(float(value), 6) for value in f1.tolist()]),
        "per_class_support": json.dumps([int(value) for value in support.tolist()]),
        "confusion_matrix": json.dumps(metrics.confusion_matrix.tolist()),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_context_batches(
    cache_root: Path,
    feature_rows: list[dict[str, str]],
    pack: str,
    source_sensor: str,
    target_sensor: str,
) -> dict[str, Any]:
    version = feature_rows[0]["preprocessing_version"]
    plan = build_paired_transfer_plan(
        feature_rows,
        pack=pack,
        source_sensor=source_sensor,
        target_sensor=target_sensor,
        expected_preprocessing_version=version,
    )
    target_batch = load_paired_target_test_batch(cache_root, feature_rows, plan)
    source_batch = load_paired_source_train_batch(cache_root, feature_rows, plan)
    return {"plan": plan, "target": target_batch, "source": source_batch}


def _m1_affine(
    evaluated_pack: str,
    direction: tuple[str, str],
    batches: dict[tuple[str, tuple[str, str]], dict[str, Any]],
    pairs_per_pack: int,
) -> tuple[AffineMap, int]:
    source_means: list[torch.Tensor] = []
    target_means: list[torch.Tensor] = []
    fit_packs: list[str] = []
    for other_pack in select_other_packs(evaluated_pack):
        context = batches[(other_pack, direction)]
        plan = context["plan"]
        if len(plan.sample_ids) == 0:
            continue
        count = min(pairs_per_pack, len(plan.sample_ids))
        # Deterministic label-free pair selection; no labels are read here.
        indices = list(range(count))
        source_batch = context["source"]
        target_batch = context["target"]
        source_means.append(
            sample_channel_means(source_batch.features[indices], source_batch.feature_masks[indices])
        )
        target_means.append(
            sample_channel_means(target_batch.features[indices], target_batch.feature_masks[indices])
        )
        fit_packs.append(other_pack)
    if not source_means:
        raise ValueError("No other-Pack pairs available for M1.")
    affine = fit_affine_target_to_source(
        torch.cat(source_means, dim=0),
        torch.cat(target_means, dim=0),
        min_pairs=5,
    )
    return affine, sum(int(min(pairs_per_pack, len(batches[(pack, direction)]["plan"].sample_ids))) for pack in fit_packs)


def main() -> int:
    args = _parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing P7 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))

    # Checkpoint entries.
    checkpoint_entries: dict[tuple[int, str, str, str, str], dict[str, Any]] = {}
    for seed, directory in CHECKPOINT_DIRS.items():
        manifest_path = directory / "checkpoint_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))["checkpoints"]
        if len(entries) != 32:
            raise ValueError(f"Expected 32 checkpoints for seed {seed}, got {len(entries)}.")
        for entry in entries:
            key = (seed, entry["pack"], entry["direction"], entry["model"], entry["variant"])
            if key in checkpoint_entries:
                raise ValueError(f"Duplicate checkpoint entry {key}.")
            checkpoint_entries[key] = entry

    # Feature caches, paired plans and batches.
    batches: dict[tuple[str, tuple[str, str]], dict[str, Any]] = {}
    feature_rows_by_pack: dict[str, list[dict[str, str]]] = {}
    for pack in PACKS:
        cache_root = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        feature_rows_by_pack[pack] = feature_rows
        for direction in DIRECTIONS:
            batches[(pack, direction)] = _load_context_batches(
                cache_root, feature_rows, pack, direction[0], direction[1]
            )
            batches[(pack, direction)]["cache_root"] = cache_root

    run_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    budget_id_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    budget_values = sorted(set(int(value) for value in args.budgets))
    if max(budget_values) > args.k_max:
        raise ValueError("All budgets must be <= k_max.")

    for pack in PACKS:
        pack_id = int(pack.split("_")[1])
        for direction_index, direction in enumerate(DIRECTIONS):
            source_sensor, target_sensor = direction
            direction_name = f"{source_sensor}_to_{target_sensor}"
            context = batches[(pack, direction)]
            plan = context["plan"]
            target_batch = context["target"]
            source_batch = context["source"]
            sample_ids = list(plan.sample_ids)
            labels = list(plan.source_class_labels)
            labels_simple = [label.split("::", 1)[1] for label in labels]
            label_by_id = dict(zip(sample_ids, labels_simple))
            index_by_id = {sample_id: index for index, sample_id in enumerate(sample_ids)}
            target_mean_coverage = target_batch.feature_masks.float().mean(dim=(1, 2, 3)).numpy()
            temperature_support = (
                (target_batch.features[:, 17, :] > 0.5).float().mean(dim=1).numpy()
                + (target_batch.features[:, 35, :] > 0.5).float().mean(dim=1).numpy()
            ) / 2.0
            y_true_all = torch.tensor(
                [CLASS_NAMES.index(label.split("::", 1)[1]) for label in labels],
                dtype=torch.long,
            )

            for repeat in range(args.repeats):
                split_seed = 7000 + pack_id * 100 + direction_index * 10 + repeat
                split = select_calibration_pool(
                    sample_ids, labels_simple, k_max=args.k_max, seed=split_seed
                )
                eval_ids = list(split.evaluation_ids)
                eval_indices = [index_by_id[sample_id] for sample_id in eval_ids]
                eval_features = target_batch.features.index_select(
                    0, torch.tensor(eval_indices, dtype=torch.long)
                )
                eval_masks = target_batch.feature_masks.index_select(
                    0, torch.tensor(eval_indices, dtype=torch.long)
                )
                y_true_eval = y_true_all.index_select(
                    0, torch.tensor(eval_indices, dtype=torch.long)
                )
                eval_cohort_id = f"{pack}_{direction_name}_repeat{repeat}"
                coverage = float(target_mean_coverage[eval_indices].mean())
                temp_support = float(temperature_support[eval_indices].mean())
                eval_class_counts = Counter(labels_simple[index] for index in eval_indices)
                coverage_rows.append(
                    {
                        "pack": pack,
                        "direction": direction_name,
                        "repeat": repeat,
                        "eval_cohort_id": eval_cohort_id,
                        "n_eval": len(eval_ids),
                        "n_calibration_pool": len(split.calibration_pool_ids),
                        "target_feature_coverage_mean": round(coverage, 6),
                        "target_temperature_support_mean": round(temp_support, 6),
                        "eval_class_counts": json.dumps(eval_class_counts, ensure_ascii=False),
                    }
                )
                # Calibration/evaluation IDs (all modes share this split).
                pool_rank_by_class: Counter[str] = Counter()
                for sample_id in split.calibration_pool_ids:
                    class_name = label_by_id[sample_id]
                    pool_rank_by_class[class_name] += 1
                    split_rows.append(
                        {
                            "pack": pack,
                            "direction": direction_name,
                            "repeat": repeat,
                            "eval_cohort_id": eval_cohort_id,
                            "split": "calibration_pool",
                            "sample_id": sample_id,
                            "class": class_name,
                            "within_class_pool_rank": pool_rank_by_class[class_name],
                        }
                    )
                for sample_id in eval_ids:
                    split_rows.append(
                        {
                            "pack": pack,
                            "direction": direction_name,
                            "repeat": repeat,
                            "eval_cohort_id": eval_cohort_id,
                            "split": "evaluation",
                            "sample_id": sample_id,
                            "class": label_by_id[sample_id],
                            "within_class_pool_rank": "",
                        }
                    )
                pool_labels = [label_by_id[sample_id] for sample_id in split.calibration_pool_ids]
                # Calibration subsets and stats (labels used only here to select rows).
                m3_subsets: dict[tuple[str, int], tuple[str, ...]] = {}
                for analyte in args.m3_analytes:
                    for k in budget_values:
                        selected = select_calibration_budget(
                            split.calibration_pool_ids, pool_labels, classes=(analyte,), k=k
                        )
                        m3_subsets[(analyte, k)] = selected
                        for sample_id in selected:
                            budget_id_rows.append(
                                {
                                    "pack": pack,
                                    "direction": direction_name,
                                    "repeat": repeat,
                                    "mode": "M3_fewshot_one_analyte",
                                    "calibration_budget_k": k,
                                    "calibration_classes": analyte,
                                    "sample_id": sample_id,
                                    "class": label_by_id[sample_id],
                                }
                            )
                m4_subsets: dict[int, tuple[str, ...]] = {}
                for k in budget_values:
                    selected = select_calibration_budget(
                        split.calibration_pool_ids,
                        pool_labels,
                        classes=CALIBRATION_ANALYTES,
                        k=k,
                    )
                    m4_subsets[k] = selected
                    for sample_id in selected:
                        budget_id_rows.append(
                            {
                                "pack": pack,
                                "direction": direction_name,
                                "repeat": repeat,
                                "mode": "M4_fewshot_multi_analyte",
                                "calibration_budget_k": k,
                                "calibration_classes": ";".join(CALIBRATION_ANALYTES),
                                "sample_id": sample_id,
                                "class": label_by_id[sample_id],
                            }
                        )
                m5_subsets: dict[int, tuple[str, ...]] = {}
                m5_affines: dict[int, AffineMap] = {}
                for k in budget_values:
                    selected = select_calibration_budget(
                        split.calibration_pool_ids,
                        pool_labels,
                        classes=CALIBRATION_CLASSES_ALL,
                        k=k,
                    )
                    m5_subsets[k] = selected
                    for sample_id in selected:
                        budget_id_rows.append(
                            {
                                "pack": pack,
                                "direction": direction_name,
                                "repeat": repeat,
                                "mode": "M5_sync_pair_affine",
                                "calibration_budget_k": k,
                                "calibration_classes": ";".join(CALIBRATION_CLASSES_ALL),
                                "sample_id": sample_id,
                                "class": label_by_id[sample_id],
                            }
                        )
                    selected_indices = [index_by_id[sample_id] for sample_id in selected]
                    m5_affines[k] = fit_affine_target_to_source(
                        sample_channel_means(
                            source_batch.features.index_select(
                                0, torch.tensor(selected_indices, dtype=torch.long)
                            ),
                            source_batch.feature_masks.index_select(
                                0, torch.tensor(selected_indices, dtype=torch.long)
                            ),
                        ),
                        sample_channel_means(
                            target_batch.features.index_select(
                                0, torch.tensor(selected_indices, dtype=torch.long)
                            ),
                            target_batch.feature_masks.index_select(
                                0, torch.tensor(selected_indices, dtype=torch.long)
                            ),
                        ),
                        min_pairs=3,
                    )

                # Target-batch z-score stats (label-free features/masks only).
                m2_stats: dict[str, Any] = {}
                m2_specs: list[tuple[str, int, str]] = [
                    ("full_eval", len(eval_ids), "full_eval")
                ]
                eval_coverage = target_mean_coverage[eval_indices]
                for batch_size in args.m2_batch_sizes:
                    effective = min(int(batch_size), len(eval_ids))
                    local_indices = select_label_free_batch_indices(
                        eval_coverage,
                        batch_size=effective,
                        composition="random",
                        seed=split_seed + effective * 17,
                    )
                    label = f"random_{effective}"
                    m2_specs.append((label, effective, "random"))
                    global_indices = [eval_indices[i] for i in local_indices]
                    m2_stats[label] = target_batch_statistics(
                        target_batch.features, target_batch.feature_masks, global_indices
                    )
                support_size = min(int(args.m2_support_batch_size), len(eval_ids))
                for composition in ("support_low", "support_high"):
                    local_indices = select_label_free_batch_indices(
                        eval_coverage,
                        batch_size=support_size,
                        composition=composition,
                        seed=split_seed,
                    )
                    label = f"{composition}_{support_size}"
                    m2_specs.append((label, support_size, composition))
                    global_indices = [eval_indices[i] for i in local_indices]
                    m2_stats[label] = target_batch_statistics(
                        target_batch.features, target_batch.feature_masks, global_indices
                    )
                m2_stats["full_eval"] = target_batch_statistics(
                    target_batch.features, target_batch.feature_masks, eval_indices
                )
                m3_stats: dict[tuple[str, int], Any] = {}
                for (analyte, k), selected in m3_subsets.items():
                    global_indices = [index_by_id[sample_id] for sample_id in selected]
                    m3_stats[(analyte, k)] = target_batch_statistics(
                        target_batch.features, target_batch.feature_masks, global_indices
                    )
                m4_stats: dict[int, Any] = {}
                for k, selected in m4_subsets.items():
                    global_indices = [index_by_id[sample_id] for sample_id in selected]
                    m4_stats[k] = target_batch_statistics(
                        target_batch.features, target_batch.feature_masks, global_indices
                    )
                # M1: cross-Pack label-free affine map, excluding evaluated Pack.
                m1_affine, m1_pairs = _m1_affine(
                    pack, direction, batches, args.m1_pairs_per_pack
                )
                m1_aligned = apply_affine_target_to_source(
                    eval_features, eval_masks, m1_affine
                )
                m5_aligned: dict[int, torch.Tensor] = {
                    k: apply_affine_target_to_source(eval_features, eval_masks, affine)
                    for k, affine in m5_affines.items()
                }

                # Evaluate every checkpoint (seed/model/variant).
                for seed in (42, 43, 44):
                    for model in MODELS:
                        for variant in VARIANTS:
                            entry = checkpoint_entries.get(
                                (seed, pack, direction_name, model, variant)
                            )
                            if entry is None:
                                raise ValueError(
                                    f"Missing checkpoint entry for {(seed, pack, direction_name, model, variant)}."
                                )
                            checkpoint_path = CHECKPOINT_DIRS[seed] / entry["checkpoint_file"]
                            result = load_training_checkpoint(
                                checkpoint_path,
                                expected_pack=pack,
                                expected_class_order=tuple(
                                    f"{pack}::{name}" for name in CLASS_NAMES
                                ),
                                expected_sensor=source_sensor,
                                expected_preprocessing_version=entry["preprocessing_version"],
                                device="cpu",
                            )
                            normalizer = result.normalizer

                            def evaluate(
                                aligned_eval: torch.Tensor,
                                mode: str,
                                calibration_budget_k: int,
                                calibration_classes: str,
                                calibration_files: int,
                                fit_pairs: int,
                                batch_size: int | str,
                                batch_composition: str,
                                m1_fit_packs: str = "",
                            ) -> None:
                                normalized = apply_normalizer(
                                    aligned_eval, normalizer, feature_mask=eval_masks
                                )
                                predictions = predict_classes(
                                    result.model, normalized, feature_mask=eval_masks
                                ).cpu()
                                metrics = _class_metrics(y_true_eval, predictions)
                                air_index = CLASS_NAMES.index("air")
                                predicted_counts = torch.bincount(
                                    predictions, minlength=len(CLASS_NAMES)
                                )
                                true_counts = torch.bincount(
                                    y_true_eval, minlength=len(CLASS_NAMES)
                                )
                                run_rows.append(
                                    {
                                        "pack": pack,
                                        "direction": direction_name,
                                        "mode": mode,
                                        "architecture": model,
                                        "variant": variant,
                                        "checkpoint_seed": seed,
                                        "repeat": repeat,
                                        "eval_cohort_id": eval_cohort_id,
                                        "n_eval": len(eval_ids),
                                        "calibration_budget_k": calibration_budget_k,
                                        "calibration_classes": calibration_classes,
                                        "calibration_files": calibration_files,
                                        "fit_pairs": fit_pairs,
                                        "m1_fit_packs": m1_fit_packs,
                                        "batch_size": batch_size,
                                        "batch_composition": batch_composition,
                                        "balanced_accuracy": metrics["balanced_accuracy"],
                                        "macro_precision": metrics["macro_precision"],
                                        "macro_recall": metrics["macro_recall"],
                                        "macro_f1": metrics["macro_f1"],
                                        "weighted_f1": metrics["weighted_f1"],
                                        "air_recall": round(
                                            float(recall_air(metrics["per_class_recall"])), 6
                                        ),
                                        "air_pred_share": round(
                                            float(predicted_counts[air_index] / len(eval_ids)), 6
                                        ),
                                        "true_air_share": round(
                                            float(true_counts[air_index] / len(eval_ids)), 6
                                        ),
                                        "n_unique_predicted_classes": int(
                                            torch.count_nonzero(predicted_counts).item()
                                        ),
                                        "per_class_recall": metrics["per_class_recall"],
                                        "per_class_precision": metrics["per_class_precision"],
                                        "per_class_f1": metrics["per_class_f1"],
                                        "per_class_support": metrics["per_class_support"],
                                        "confusion_matrix": metrics["confusion_matrix"],
                                        "target_feature_coverage_mean": round(coverage, 6),
                                        "target_temperature_support_mean": round(temp_support, 6),
                                    }
                                )
                                for class_index, class_name in enumerate(CLASS_NAMES):
                                    distribution_rows.append(
                                        {
                                            "pack": pack,
                                            "direction": direction_name,
                                            "mode": mode,
                                            "architecture": model,
                                            "variant": variant,
                                            "checkpoint_seed": seed,
                                            "repeat": repeat,
                                            "calibration_budget_k": calibration_budget_k,
                                            "batch_size": batch_size,
                                            "batch_composition": batch_composition,
                                            "class": class_name,
                                            "true_count": int(true_counts[class_index]),
                                            "true_share": round(
                                                float(true_counts[class_index] / len(eval_ids)), 6
                                            ),
                                            "predicted_count": int(predicted_counts[class_index]),
                                            "predicted_share": round(
                                                float(predicted_counts[class_index] / len(eval_ids)), 6
                                            ),
                                        }
                                    )

                            # M0: strict zero-shot (no target statistics).
                            evaluate(
                                eval_features,
                                "M0_strict_zero_shot",
                                0,
                                "",
                                0,
                                0,
                                "",
                                "",
                            )
                            # M1: cross-Pack unlabeled affine map.
                            evaluate(
                                m1_aligned,
                                "M1_cross_pack_unlabeled_affine",
                                0,
                                "",
                                0,
                                m1_pairs,
                                "",
                                "",
                                m1_fit_packs=";".join(
                                    other for other in PACKS if other != pack
                                ),
                            )
                            # M2: target-batch z-score, full eval cohort + sensitivity subsets.
                            for label, batch_size, composition in m2_specs:
                                aligned = align_target_to_source(
                                    eval_features, eval_masks, m2_stats[label], normalizer
                                )
                                evaluate(
                                    aligned,
                                    "M2_target_batch_zscore",
                                    0,
                                    "",
                                    0,
                                    0,
                                    batch_size,
                                    composition,
                                )
                            # M3: one-analyte few-shot target statistics.
                            for (analyte, k), stats in sorted(m3_stats.items()):
                                aligned = align_target_to_source(
                                    eval_features, eval_masks, stats, normalizer
                                )
                                evaluate(
                                    aligned,
                                    "M3_fewshot_one_analyte",
                                    k,
                                    analyte,
                                    k,
                                    0,
                                    "",
                                    "",
                                )
                            # M4: multi-analyte few-shot target statistics.
                            for k, stats in sorted(m4_stats.items()):
                                aligned = align_target_to_source(
                                    eval_features, eval_masks, stats, normalizer
                                )
                                evaluate(
                                    aligned,
                                    "M4_fewshot_multi_analyte",
                                    k,
                                    ";".join(CALIBRATION_ANALYTES),
                                    len(m4_subsets[k]),
                                    0,
                                    "",
                                    "",
                                )
                            # M5: synchronous-pair affine control.
                            for k, aligned in sorted(m5_aligned.items()):
                                evaluate(
                                    aligned,
                                    "M5_sync_pair_affine",
                                    k,
                                    ";".join(CALIBRATION_CLASSES_ALL),
                                    len(m5_subsets[k]),
                                    len(m5_subsets[k]),
                                    "",
                                    "",
                                )

    _write_csv(out / "p7_adaptation_run_metrics.csv", run_rows)
    _write_csv(out / "p7_adaptation_prediction_distribution.csv", distribution_rows)
    _write_csv(out / "p7_calibration_eval_ids.csv", split_rows)
    _write_csv(out / "p7_calibration_budget_ids.csv", budget_id_rows)
    _write_csv(out / "p7_coverage_summary.csv", coverage_rows)

    # Aggregated summaries over checkpoint seeds × calibration repeats.
    group_keys = (
        "pack",
        "direction",
        "mode",
        "architecture",
        "variant",
        "calibration_budget_k",
        "batch_size",
        "batch_composition",
    )
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    summary_rows: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda item: tuple(str(value) for value in item)):
        group = grouped[key]
        record = dict(zip(group_keys, key))
        for metric in (
            "balanced_accuracy",
            "macro_f1",
            "air_recall",
            "air_pred_share",
            "n_unique_predicted_classes",
        ):
            values = np.array([float(row[metric]) for row in group], dtype=float)
            record[f"{metric}_mean"] = round(float(values.mean()), 6)
            record[f"{metric}_std"] = round(float(values.std(ddof=0)), 6)
            record[f"{metric}_min"] = round(float(values.min()), 6)
            record[f"{metric}_max"] = round(float(values.max()), 6)
        record["n_runs"] = len(group)
        record["n_checkpoint_seeds"] = len({row["checkpoint_seed"] for row in group})
        record["n_calibration_repeats"] = len({row["repeat"] for row in group})
        record["n_eval"] = group[0]["n_eval"]
        record["calibration_files"] = group[0]["calibration_files"]
        record["fit_pairs"] = group[0]["fit_pairs"]
        summary_rows.append(record)
    _write_csv(out / "p7_adaptation_summary.csv", summary_rows)

    # Budget-focused summary for M3/M4/M5.
    budget_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        if row["mode"] in ("M3_fewshot_one_analyte", "M4_fewshot_multi_analyte", "M5_sync_pair_affine"):
            budget_groups[(row["pack"], row["direction"], row["mode"], row["architecture"], row["variant"], row["calibration_budget_k"])].append(row)
    budget_rows: list[dict[str, Any]] = []
    for key in sorted(budget_groups, key=lambda item: tuple(str(value) for value in item)):
        group = budget_groups[key]
        record = dict(
            zip(
                ("pack", "direction", "mode", "architecture", "variant", "calibration_budget_k"),
                key,
            )
        )
        for metric in ("balanced_accuracy", "macro_f1", "air_recall", "air_pred_share"):
            values = np.array([float(row[metric]) for row in group], dtype=float)
            record[f"{metric}_mean"] = round(float(values.mean()), 6)
            record[f"{metric}_std"] = round(float(values.std(ddof=0)), 6)
        record["n_runs"] = len(group)
        record["calibration_files"] = group[0]["calibration_files"]
        budget_rows.append(record)
    _write_csv(out / "p7_calibration_budget_summary.csv", budget_rows)
    metadata = {
        "protocol": "P7 M0-M5, shared post-calibration evaluation cohort",
        "packs": list(PACKS),
        "directions": [f"{a}_to_{b}" for a, b in DIRECTIONS],
        "models": list(MODELS),
        "variants": list(VARIANTS),
        "checkpoint_seeds": [42, 43, 44],
        "calibration_repeats": args.repeats,
        "k_max": args.k_max,
        "budgets": budget_values,
        "m3_analytes": args.m3_analytes,
        "m4_classes": list(CALIBRATION_ANALYTES),
        "m5_classes": list(CALIBRATION_CLASSES_ALL),
        "m1_pairs_per_other_pack": args.m1_pairs_per_pack,
        "m2_batch_sizes": args.m2_batch_sizes,
        "m2_support_batch_size": args.m2_support_batch_size,
        "shared_pool_rows_per_class": args.k_max,
        "notes": [
            "M0 is strict zero-shot; M1-M5 are separate permitted adaptation/calibration modes.",
            "The reserved calibration pool (k_max per class) is excluded from evaluation in all modes for a given repeat.",
            "Evaluation labels are used only after prediction for metrics; calibration labels only select calibration rows.",
            "M2 batch statistics use features/masks only, never labels or metadata.",
            "M5 is an upper-bound/control mode, not the default recommendation.",
            "This is not an official competition score or organizer aggregation.",
        ],
    }
    (out / "p7_adaptation_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(out),
                "run_rows": len(run_rows),
                "summary_rows": len(summary_rows),
                "budget_rows": len(budget_rows),
            },
            ensure_ascii=False,
        )
    )
    return 0


def recall_air(per_class_recall_json: str) -> float:
    values = json.loads(per_class_recall_json)
    return float(values[CLASS_NAMES.index("air")])


if __name__ == "__main__":
    raise SystemExit(main())
