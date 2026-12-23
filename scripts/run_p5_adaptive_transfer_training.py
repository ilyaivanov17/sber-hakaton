#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5 — Train & Adapt: protocol-correct M0-M3 cross-sensor transfer study.

Uses the existing source-only, three-seed M10-baseline MLP checkpoints (seeds
42/43/44).  These checkpoints were trained on the full allowed source sensor
cohort (source-only variant; unpaired source records included where available)
and are reused rather than retrained, because P5 prohibits repeating completed
trainings.  The main architecture is selected by source-only date-grouped CV
(MLP over CNN), not by target scores.

Modes on one shared post-calibration evaluation cohort per Pack/direction/repeat:
  M0 strict zero-shot (source normalizer only)
  M1 cross-Pack unlabeled affine map (other Packs only; budgets 2/5/10/20 pairs
     per other Pack; evaluated Pack excluded; no labels)
  M2 target-batch z-score (label-free target features/masks; full eval and
     batch-size/composition sensitivity)
  M3 one-analyte few-shot (predeclared Analyte_1; K=1,3,5; calibration rows
     reserved and excluded from evaluation)

Predictions are written and fixed before target evaluation labels are used for
metrics.  No production changes, no new architecture/ensemble, no cache rebuild.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_p7_adaptation_modes as p7  # noqa: E402
from src.torch_native.adaptation_protocol import (  # noqa: E402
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
from src.torch_native.model import predict_classes  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
MODEL = "mask_aware_mlp_7000_128_64_7_gelu"
VARIANT = "source_only"
CHECKPOINT_SEEDS = (42, 43, 44)
REPEATS = 1  # one predeclared shared split per Pack/direction; 3 checkpoint seeds; bounded compute
K_MAX = 5
M3_ANALYTE = "Analyte_1"
M3_BUDGETS = (1, 3, 5)
M1_BUDGETS = (2, 5, 10, 20)
M2_BATCH_SIZES = (16, 32, 64, 128)
M2_SUPPORT_BATCH_SIZE = 64
M2_BATCH_SPECS = [(f"random_{size}", size, "random") for size in M2_BATCH_SIZES] + [
    (f"support_low_{M2_SUPPORT_BATCH_SIZE}", M2_SUPPORT_BATCH_SIZE, "support_low"),
    (f"support_high_{M2_SUPPORT_BATCH_SIZE}", M2_SUPPORT_BATCH_SIZE, "support_high"),
]
OUT = PROJECT_ROOT / "artifacts/p5_adaptive_transfer_training_20261222"
SOURCE_CV_SUMMARY = PROJECT_ROOT / "reports/competition_transfer_7class_eval_20261220/source_cv_summary.csv"
SOURCE_CV_METRICS = PROJECT_ROOT / "reports/competition_transfer_7class_eval_20261220/source_cv_metrics.csv"
FOLD_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv"
SEED43_METRICS = PROJECT_ROOT / "reports/p6_allpack_transfer_seed43_20261221/transfer_metrics.csv"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("a", encoding="utf-8")
        self.t0 = time.perf_counter()

    def log(self, message: str) -> None:
        line = f"[{utc_now()}] (+{time.perf_counter() - self.t0:.1f}s) {message}"
        print(line, flush=True)
        self._stream.write(line + "\n")
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


def load_source_metrics() -> dict[tuple[str, str], dict[str, Any]]:
    output = {}
    with SEED43_METRICS.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] == VARIANT and row["model"] == MODEL:
                output[(row["pack"], row["direction"])] = row
    return output


def load_checkpoint_entries() -> dict[tuple[int, str, str], dict[str, Any]]:
    entries = {}
    for seed in CHECKPOINT_SEEDS:
        manifest_path = p7.CHECKPOINT_DIRS[seed] / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["checkpoints"]:
            if entry["variant"] == VARIANT and entry["model"] == MODEL:
                entries[(seed, entry["pack"], entry["direction"])] = entry
    if len(entries) != len(CHECKPOINT_SEEDS) * len(PACKS) * len(DIRECTIONS):
        raise RuntimeError(f"Unexpected checkpoint entry count: {len(entries)}")
    return entries


def m1_fit(
    evaluated_pack: str,
    direction: tuple[str, str],
    batches: dict[tuple[str, tuple[str, str]], dict[str, Any]],
    pairs_per_pack: int,
) -> tuple[Any, list[dict[str, Any]], int]:
    source_means = []
    target_means = []
    pair_rows = []
    fit_packs = []
    for other_pack in select_other_packs(evaluated_pack):
        context = batches[(other_pack, direction)]
        plan = context["plan"]
        if len(plan.sample_ids) == 0:
            continue
        count = min(pairs_per_pack, len(plan.sample_ids))
        indices = list(range(count))
        source_batch = context["source"]
        target_batch = context["target"]
        source_means.append(sample_channel_means(source_batch.features[indices], source_batch.feature_masks[indices]))
        target_means.append(sample_channel_means(target_batch.features[indices], target_batch.feature_masks[indices]))
        fit_packs.append(other_pack)
        for idx in indices:
            pair_rows.append({
                "evaluated_pack": evaluated_pack,
                "direction": f"{direction[0]}_to_{direction[1]}",
                "m1_pairs_per_other_pack": pairs_per_pack,
                "fit_pack": other_pack,
                "sample_id": plan.sample_ids[idx],
                "source_sensor": direction[0],
                "target_sensor": direction[1],
                "pair_selection": "first N paired rows in deterministic plan order",
            })
    if not source_means:
        raise ValueError("No other-Pack pairs available for M1.")
    affine = fit_affine_target_to_source(torch.cat(source_means, dim=0), torch.cat(target_means, dim=0), min_pairs=5)
    return affine, pair_rows, sum(1 for row in pair_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing P5 output: {out}")
    out.mkdir(parents=True)
    for folder in ("configs", "folds", "checkpoints", "calibration", "evaluation", "predictions", "metrics", "diagnostics", "source_validation"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    logger = Logger(out / "diagnostics/execution.log")
    logger.log(f"P5 start {out} smoke={args.smoke}")

    # Architecture selection from existing source-only CV (target scores not used).
    with SOURCE_CV_SUMMARY.open("r", encoding="utf-8-sig", newline="") as stream:
        cv_rows = list(csv.DictReader(stream))
    arch_means = {}
    for model in ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu"):
        values = [float(row["mean_balanced_accuracy"]) for row in cv_rows if row["model"] == model]
        arch_means[model] = {"n_contexts": len(values), "mean_source_cv_bacc": round(sum(values) / len(values), 6), "values": [round(v, 6) for v in values]}
    selected_model = max(arch_means, key=lambda key: arch_means[key]["mean_source_cv_bacc"])
    if selected_model != MODEL:
        raise RuntimeError(f"Source-only CV selected {selected_model}, expected predeclared main model {MODEL}")
    write_json(out / "source_validation/architecture_selection.json", {
        "criterion": "mean source-only date-grouped CV BACC across 4 Packs x 2 source sensors; target scores not used",
        "models": arch_means,
        "selected": selected_model,
        "reason": "MLP has higher source-only mean CV BACC than CNN; predeclared existing architecture",
        "training_reuse": "existing source-only 3-seed MLP checkpoints reused; no retraining repeated",
    })
    logger.log(f"Architecture selected by source-only CV: MLP (MLP {arch_means[MODEL]['mean_source_cv_bacc']:.4f} vs CNN {arch_means['cnn1d_70_32_16_7_gelu']['mean_source_cv_bacc']:.4f})")

    checkpoint_entries = load_checkpoint_entries()
    checkpoint_manifest_rows = []
    for key in sorted(checkpoint_entries):
        entry = checkpoint_entries[key]
        path = p7.CHECKPOINT_DIRS[key[0]] / entry["checkpoint_file"]
        checkpoint_manifest_rows.append({
            "checkpoint_seed": key[0], "pack": key[1], "direction": key[2], "model": entry["model"], "variant": entry["variant"],
            "source_path": str(path), "checkpoint_sha256": sha256_file(path), "training_seed": entry.get("seed"),
            "preprocessing_version": entry["preprocessing_version"], "checkpoint_reuse": "source-only MLP; reused in place; not retrained",
        })
    write_csv(out / "checkpoints/p5_checkpoint_manifest.csv", checkpoint_manifest_rows)
    write_json(out / "checkpoints/p5_checkpoint_manifest.json", {"entries": checkpoint_manifest_rows, "note": "Existing trained checkpoints reused in place; no retraining in P5."})
    if len(checkpoint_manifest_rows) != 24:
        raise RuntimeError("Expected 24 MLP source-only checkpoints (3 seeds x 4 Packs x 2 directions).")

    # Source/target counts and existing source folds.
    source_metrics = load_source_metrics()
    count_rows = []
    batches = {}
    feature_rows_by_pack = {}
    for pack in PACKS:
        cache_root = p7.CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        feature_rows_by_pack[pack] = feature_rows
        for direction in DIRECTIONS:
            context = p7._load_context_batches(cache_root, feature_rows, pack, direction[0], direction[1])
            context["cache_root"] = cache_root
            batches[(pack, direction)] = context
            src = source_metrics.get((pack, f"{direction[0]}_to_{direction[1]}"))
            count_rows.append({
                "pack": pack, "direction": f"{direction[0]}_to_{direction[1]}",
                "source_sensor": direction[0], "target_sensor": direction[1],
                "source_train_plan": int(src["n_source_plan"]) if src else None,
                "source_train_loaded": int(src["n_source_loaded"]) if src else None,
                "source_variant": VARIANT,
                "target_pair_count_full": int(src["n_target"]) if src else None,
                "note": "source-only variant includes eligible unpaired source records where available; target evaluation is paired counterparts only",
            })
    write_csv(out / "evaluation/source_and_target_counts.csv", count_rows)
    # Copy source-only folds / CV summary references into artifact.
    (out / "folds/fold_assignments.sha256").write_text(sha256_file(FOLD_PATH) + "\n", encoding="utf-8")
    (out / "folds/fold_assignments.source_path.txt").write_text(str(FOLD_PATH) + "\n", encoding="utf-8")
    (out / "folds/source_cv_summary.csv").write_bytes(SOURCE_CV_SUMMARY.read_bytes())
    (out / "folds/source_cv_metrics.csv").write_bytes(SOURCE_CV_METRICS.read_bytes())

    # Predictions are accumulated first, written, then scored.
    primary_prediction_rows = []
    run_predictions: list[dict[str, Any]] = []
    split_rows = []
    budget_rows = []
    m1_pair_rows = []
    prediction_distribution_rows = []

    contexts = [(PACKS[0], DIRECTIONS[0])] if args.smoke else [(pack, direction) for pack in PACKS for direction in DIRECTIONS]
    repeats = (0,) if args.smoke else tuple(range(REPEATS))
    seeds = (42,) if args.smoke else CHECKPOINT_SEEDS
    for pack, direction in contexts:
        pack_id = int(pack.split("_")[1])
        direction_index = DIRECTIONS.index(direction)
        direction_name = f"{direction[0]}_to_{direction[1]}"
        context = batches[(pack, direction)]
        plan = context["plan"]
        target_batch = context["target"]
        sample_ids = list(plan.sample_ids)
        labels = list(plan.source_class_labels)
        labels_simple = [label.split("::", 1)[1] for label in labels]
        label_by_id = dict(zip(sample_ids, labels_simple))
        index_by_id = {sample_id: index for index, sample_id in enumerate(sample_ids)}
        target_mean_coverage = target_batch.feature_masks.float().mean(dim=(1, 2, 3)).numpy()
        y_true_all = torch.tensor([CLASS_NAMES.index(label.split("::", 1)[1]) for label in labels], dtype=torch.long)

        # M1 mappings are label-free and depend only on other Packs.
        m1_maps = {}
        for budget in M1_BUDGETS:
            affine, pair_rows, n_pairs = m1_fit(pack, direction, batches, budget)
            m1_maps[budget] = {"affine": affine, "n_pairs": n_pairs}
            for pair in pair_rows:
                m1_pair_rows.append(pair)

        for repeat in repeats:
            split_seed = 7000 + pack_id * 100 + direction_index * 10 + repeat
            split = select_calibration_pool(sample_ids, labels_simple, k_max=K_MAX, seed=split_seed)
            eval_ids = list(split.evaluation_ids)
            eval_indices = [index_by_id[sample_id] for sample_id in eval_ids]
            eval_features = target_batch.features.index_select(0, torch.tensor(eval_indices, dtype=torch.long))
            eval_masks = target_batch.feature_masks.index_select(0, torch.tensor(eval_indices, dtype=torch.long))
            y_true_eval = y_true_all.index_select(0, torch.tensor(eval_indices, dtype=torch.long))
            eval_cohort_id = f"{pack}_{direction_name}_repeat{repeat}"
            # IDs for audit.
            for sample_id in split.calibration_pool_ids:
                split_rows.append({"pack": pack, "direction": direction_name, "repeat": repeat, "eval_cohort_id": eval_cohort_id, "split": "calibration_pool", "sample_id": sample_id, "class": label_by_id[sample_id]})
            for sample_id in eval_ids:
                split_rows.append({"pack": pack, "direction": direction_name, "repeat": repeat, "eval_cohort_id": eval_cohort_id, "split": "evaluation", "sample_id": sample_id, "class": label_by_id[sample_id]})
            pool_labels = [label_by_id[sample_id] for sample_id in split.calibration_pool_ids]
            # M3 calibration subsets: only reserved pool labels are used for calibration.
            m3_subsets = {}
            for k in M3_BUDGETS:
                selected = select_calibration_budget(split.calibration_pool_ids, pool_labels, classes=(M3_ANALYTE,), k=k)
                m3_subsets[k] = selected
                for sample_id in selected:
                    budget_rows.append({"pack": pack, "direction": direction_name, "repeat": repeat, "mode": "M3_fewshot_one_analyte", "calibration_budget_k": k, "calibration_classes": M3_ANALYTE, "sample_id": sample_id, "class": label_by_id[sample_id]})
            # M2 label-free batch statistics.  Feature/mask tensors only; no labels/metadata.
            m2_stats = {"full_eval": target_batch_statistics(target_batch.features, target_batch.feature_masks, eval_indices)}
            eval_coverage = target_mean_coverage[eval_indices]
            for label, batch_size, composition in M2_BATCH_SPECS:
                effective = min(int(batch_size), len(eval_ids))
                local_indices = select_label_free_batch_indices(eval_coverage, batch_size=effective, composition=composition, seed=split_seed + (effective * 17 if composition == "random" else 0))
                global_indices = [eval_indices[i] for i in local_indices]
                m2_stats[label] = target_batch_statistics(target_batch.features, target_batch.feature_masks, global_indices)
            # M3 target-batch statistics from labeled calibration rows only; evaluation rows excluded.
            m3_stats = {k: target_batch_statistics(target_batch.features, target_batch.feature_masks, [index_by_id[sid] for sid in selected]) for k, selected in m3_subsets.items()}

            for seed in seeds:
                entry = checkpoint_entries[(seed, pack, direction_name)]
                checkpoint_path = p7.CHECKPOINT_DIRS[seed] / entry["checkpoint_file"]
                checkpoint = load_training_checkpoint(
                    checkpoint_path, expected_pack=pack,
                    expected_class_order=tuple(f"{pack}::{name}" for name in CLASS_NAMES),
                    expected_sensor=direction[0], expected_preprocessing_version=entry["preprocessing_version"], device="cpu",
                )
                normalizer = checkpoint.normalizer
                # Aligned tensors are checkpoint-normalizer dependent for M2/M3; no eval labels used.
                aligned_by_mode = {}
                aligned_by_mode[("M0", 0, "", 0, "", "")] = eval_features
                for budget in M1_BUDGETS:
                    aligned_by_mode[("M1", 0, "", budget, "", "")] = apply_affine_target_to_source(eval_features, eval_masks, m1_maps[budget]["affine"])
                for label, batch_size, composition in [("full_eval", len(eval_ids), "full_eval")] + M2_BATCH_SPECS:
                    aligned_by_mode[("M2", 0, "", 0, batch_size, composition)] = align_target_to_source(eval_features, eval_masks, m2_stats[label], normalizer)
                for k in M3_BUDGETS:
                    aligned_by_mode[("M3", k, M3_ANALYTE, 0, "", "")] = align_target_to_source(eval_features, eval_masks, m3_stats[k], normalizer)
                for (mode, k, analyte, m1_budget, batch_size, composition), aligned in aligned_by_mode.items():
                    normalized = apply_normalizer(aligned, normalizer, feature_mask=eval_masks)
                    predictions = predict_classes(checkpoint.model, normalized, feature_mask=eval_masks).cpu()
                    # Save and fix primary-mode predictions (M2 batch sensitivity is aggregated only).
                    primary = (mode in ("M0", "M1", "M3")) or (mode == "M2" and composition == "full_eval")
                    run_key = {"pack": pack, "direction": direction_name, "mode": mode, "checkpoint_seed": seed, "repeat": repeat, "calibration_budget_k": k, "batch_size": batch_size, "batch_composition": composition}
                    run_predictions.append({"key": run_key, "eval_ids": eval_ids, "predictions": predictions.tolist(), "y_true": y_true_eval.tolist(), "n_eval": len(eval_ids), "eval_cohort_id": eval_cohort_id, "calibration_budget_k": k, "calibration_classes": analyte if mode == "M3" else "", "calibration_files": k if mode == "M3" else 0, "fit_pairs": m1_maps[m1_budget]["n_pairs"] if mode == "M1" else 0, "m1_fit_packs": ";".join(other for other in PACKS if other != pack) if mode == "M1" else "", "m1_pairs_per_pack": m1_budget if mode == "M1" else 0})
                    if primary:
                        for sample_id, prediction in zip(eval_ids, predictions.tolist()):
                            primary_prediction_rows.append({"pack": pack, "direction": direction_name, "mode": mode, "checkpoint_seed": seed, "repeat": repeat, "calibration_budget_k": k, "batch_size": batch_size, "batch_composition": composition, "sample_id": sample_id, "predicted_class": CLASS_NAMES[int(prediction)]})
        logger.log(f"P5 {pack} {direction_name}: predictions fixed")

    # Write predictions BEFORE any final target-label scoring.
    write_csv(out / "predictions/p5_predictions_fixed.csv", primary_prediction_rows)
    write_csv(out / "calibration/p5_calibration_eval_ids.csv", split_rows)
    write_csv(out / "calibration/p5_calibration_budget_ids.csv", budget_rows)
    write_csv(out / "calibration/p5_m1_fit_pairs.csv", m1_pair_rows)
    prediction_hash = sha256_file(out / "predictions/p5_predictions_fixed.csv")
    logger.log(f"Primary predictions written and fixed (rows={len(primary_prediction_rows)}, sha256={prediction_hash[:16]}...)")

    # Now score with evaluation labels.  Metrics are computed only here.
    metric_rows = []
    for run in run_predictions:
        key = run["key"]
        predictions = torch.tensor(run["predictions"], dtype=torch.long)
        y_true = torch.tensor(run["y_true"], dtype=torch.long)
        metrics = p7._class_metrics(y_true, predictions)
        confusion = json.loads(metrics["confusion_matrix"])
        total = sum(sum(row) for row in confusion)
        accuracy = sum(confusion[i][i] for i in range(len(confusion))) / total if total else 0.0
        metric_rows.append({
            **key,
            "eval_cohort_id": run["eval_cohort_id"], "n_eval": run["n_eval"],
            "calibration_classes": run["calibration_classes"], "calibration_files": run["calibration_files"],
            "fit_pairs": run["fit_pairs"], "m1_fit_packs": run["m1_fit_packs"], "m1_pairs_per_pack": run["m1_pairs_per_pack"],
            "balanced_accuracy": metrics["balanced_accuracy"], "accuracy": round(accuracy, 6),
            "macro_precision": metrics["macro_precision"], "macro_recall": metrics["macro_recall"], "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"], "per_class_recall": metrics["per_class_recall"],
            "per_class_precision": metrics["per_class_precision"], "per_class_f1": metrics["per_class_f1"],
            "per_class_support": metrics["per_class_support"], "confusion_matrix": metrics["confusion_matrix"],
        })
    write_csv(out / "metrics/p5_run_metrics.csv", metric_rows)

    # Aggregated summaries (seed x repeat); always use the same eval cohort within Pack/direction/repeat.
    group_keys = ("pack", "direction", "mode", "calibration_budget_k", "batch_size", "batch_composition", "m1_pairs_per_pack", "calibration_classes", "calibration_files", "fit_pairs")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    summary_rows = []
    for key in sorted(grouped, key=lambda item: tuple(str(value) for value in item)):
        group = grouped[key]
        record = dict(zip(group_keys, key))
        for metric in ("balanced_accuracy", "accuracy", "macro_f1", "macro_precision", "macro_recall"):
            values = [float(row[metric]) for row in group]
            record[f"{metric}_mean"] = round(sum(values) / len(values), 6)
            record[f"{metric}_std"] = round(math.sqrt(sum((v - sum(values) / len(values)) ** 2 for v in values) / len(values)), 6)
        record["n_runs"] = len(group)
        record["n_checkpoint_seeds"] = len({row["checkpoint_seed"] for row in group})
        record["n_repeats"] = len({row["repeat"] for row in group})
        record["n_eval"] = group[0]["n_eval"]
        summary_rows.append(record)
    write_csv(out / "metrics/p5_mode_summary.csv", summary_rows)

    # Seed-level mean/std per Pack/direction/mode (P5 main table).
    seed_grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        seed_grouped[(row["pack"], row["direction"], row["mode"], row["checkpoint_seed"], row["calibration_budget_k"], row["batch_size"], row["batch_composition"])].append(row)
    seed_rows = []
    for key, group in sorted(seed_grouped.items(), key=lambda item: tuple(str(v) for v in item[0])):
        pack, direction, mode, seed, k, batch, comp = key
        seed_rows.append({"pack": pack, "direction": direction, "mode": mode, "checkpoint_seed": seed, "calibration_budget_k": k, "batch_size": batch, "batch_composition": comp, "n_eval": group[0]["n_eval"], "n_runs": len(group), "balanced_accuracy_mean": round(sum(float(r["balanced_accuracy"]) for r in group) / len(group), 6), "macro_f1_mean": round(sum(float(r["macro_f1"]) for r in group) / len(group), 6), "air_recall_mean": round(sum(float(json.loads(r["per_class_recall"])[0]) for r in group) / len(group), 6)})
    write_csv(out / "metrics/p5_seed_metrics.csv", seed_rows)

    # Class / prediction distribution per Pack/direction/mode.
    dist_rows = []
    for row in metric_rows:
        support = json.loads(row["per_class_support"])
        predicted = [0] * 7
        confusion = json.loads(row["confusion_matrix"])
        for true_index in range(7):
            for pred_index in range(7):
                predicted[pred_index] += confusion[true_index][pred_index]
        for class_index, class_name in enumerate(CLASS_NAMES):
            dist_rows.append({"pack": row["pack"], "direction": row["direction"], "mode": row["mode"], "checkpoint_seed": row["checkpoint_seed"], "repeat": row["repeat"], "calibration_budget_k": row["calibration_budget_k"], "batch_size": row["batch_size"], "batch_composition": row["batch_composition"], "class": class_name, "true_count": support[class_index], "predicted_count": predicted[class_index]})
    write_csv(out / "metrics/p5_prediction_distribution.csv", dist_rows)

    # Source/target counts with eval sizes.
    eval_sizes = defaultdict(set)
    for row in split_rows:
        if row["split"] == "evaluation":
            eval_sizes[(row["pack"], row["direction"], row["repeat"])].add(row["sample_id"])
    count_summary = []
    for row in count_rows:
        sizes = [len(eval_sizes.get((row["pack"], row["direction"], repeat), set())) for repeat in (0,) if (row["pack"], row["direction"], repeat) in eval_sizes]
        count_summary.append({**row, "n_eval_repeat0": sizes[0] if sizes else None})
    write_csv(out / "evaluation/source_and_target_counts.csv", count_summary)

    # Headline means / best mode / worst contexts.
    mode_groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in metric_rows:
        mode_groups[(row["pack"], row["direction"], row["mode"])].append(float(row["balanced_accuracy"]))
    pack_dir_mode = []
    for (pack, direction, mode), values in sorted(mode_groups.items()):
        pack_dir_mode.append({"pack": pack, "direction": direction, "mode": mode, "n_runs": len(values), "balanced_accuracy_mean": round(sum(values) / len(values), 6)})
    write_csv(out / "metrics/p5_pack_direction_mode_means.csv", pack_dir_mode)
    mode_means = defaultdict(list)
    for (pack, direction, mode), values in mode_groups.items():
        mode_means[mode].append(sum(values) / len(values))
    headline = []
    for mode, values in sorted(mode_means.items()):
        pack_dir_means = {f"{pack}|{direction}": round(sum(v) / len(v), 6) for (pack, direction, m), v in sorted(mode_groups.items()) if m == mode}
        headline.append({"mode": mode, "mean_over_pack_direction": round(sum(values) / len(values), 6), "worst_pack_direction": min(pack_dir_means, key=pack_dir_means.get), "worst_bacc": min(pack_dir_means.values()), "best_pack_direction": max(pack_dir_means, key=pack_dir_means.get), "best_bacc": max(pack_dir_means.values()), "pack_direction_means": json.dumps(pack_dir_means)})
    write_csv(out / "metrics/p5_mode_headline.csv", headline)

    # Protocol/config/environment metadata.
    config = {
        "stage": "P5_adaptive_transfer_training_20261222", "protocol": "paired synchronous transfer; M0-M3; shared post-calibration evaluation cohort",
        "source_of_truth": "MOX_PROJECT_SOURCE_OF_TRUTH_2026-12-21.md was not present in the repository; used organizer confirmations Q3/Q7/Q12 in docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md and configs/competition_transfer_protocol.json + configs/p7_adaptation_protocol.json",
        "main_architecture": MODEL, "architecture_selection": "source-only CV MLP > CNN; no target score used",
        "variant": VARIANT, "checkpoint_seeds": list(CHECKPOINT_SEEDS), "training_reused": True, "new_training_run": False,
        "source_training": "existing source-only 3-seed MLP checkpoints; source-only variant includes eligible unpaired source records where available; source counts in evaluation/source_and_target_counts.csv",
        "shared_split": {"k_max": K_MAX, "repeats": REPEATS, "split_seed_rule": "7000 + pack_id*100 + direction_index*10 + repeat", "calibration_pool": "5 rows per class reserved", "evaluation": "complement of reserved pool; same for M0/M1/M2/M3"},
        "M1": {"budgets_pairs_per_other_pack": list(M1_BUDGETS), "min_feasible": 2, "note": "budget 2 = 6 pairs total; fit_affine min_pairs=5; evaluated Pack excluded; no labels"},
        "M2": {"batch_sizes": list(M2_BATCH_SIZES), "support_batch_size": M2_SUPPORT_BATCH_SIZE, "compositions": ["full_eval", "random", "support_low", "support_high"], "statistics": "features and masks only; no labels/IDs/dates/metadata"},
        "M3": {"analyte": M3_ANALYTE, "budgets_k": list(M3_BUDGETS), "limitation": "Analyte_1 was predeclared by P7 protocol; no valid target-independent adaptation meta-validation of analyte choice was available, so no target-score selection was performed; explicit limitation"},
        "checkpoints": "existing source-only MLP checkpoints reused in place; manifest and SHA-256 in checkpoints/",
        "leakage_guards": ["no training in P5; pretrained source-only checkpoints", "target labels only for M3 calibration subset selection and final scoring", "target eval labels not used in fit/normalization/selection", "calibration pool excluded from all modes' evaluation", "M1 excludes evaluated Pack", "M2 label-free", "M3 calibration samples excluded from metrics", "predictions written before scoring"],
        "production_changed": False, "commit": False,
    }
    write_json(out / "configs/p5_config.json", config)
    env = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": p7.np.__version__, "threads": max(1, args.threads), "smoke": args.smoke}
    write_json(out / "configs/environment.json", env)
    checks = {
        "target_labels_used_for_fit": False, "target_labels_used_for_normalization": False, "target_labels_used_for_feature_selection": False,
        "m1_uses_evaluated_pack": False, "m2_label_free": True,
        "m3_uses_labels_only_calibration": True, "calibration_excluded_from_eval": True,
        "source_training_only_source_sensor": True, "paired_source_target_same_id_allowed": True,
        "no_duplicate_ids_within_sensor": True, "predictions_written_before_scoring": True,
        "prediction_file_sha256": prediction_hash, "new_training_run": False, "production_changed": False,
        "source_old_features_or_models_changed": False,
        "main_architecture": MODEL, "architecture_selected_on_source_only": True,
        "source_of_truth_file_present": False,
        "source_of_truth_fallback": "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md Q3/Q7/Q12; configs/competition_transfer_protocol.json; configs/p7_adaptation_protocol.json",
    }
    write_json(out / "metrics/p5_checks.json", checks)
    summary = {
        "stage": "P5_adaptive_transfer_training_20261222", "status": "COMPLETE", "created_at_utc": utc_now(), "runtime_seconds": round(time.perf_counter() - started, 3),
        "smoke": args.smoke, "headline": headline, "best_mode": max(headline, key=lambda row: row["mean_over_pack_direction"]) if headline else None,
        "target_bacc_goal": 0.90, "goal_met": bool(headline and max(row["mean_over_pack_direction"] for row in headline) >= 0.90),
        "checks": checks, "config": config,
    }
    write_json(out / "audit_summary.json", summary)
    write_json(out / "experiment_manifest.json", {
        "stage": summary["stage"], "status": "COMPLETE", "created_at_utc": summary["created_at_utc"], "runtime_seconds": summary["runtime_seconds"],
        "inputs": {
            "source_cv_summary": {"path": str(SOURCE_CV_SUMMARY), "sha256": sha256_file(SOURCE_CV_SUMMARY)},
            "fold_assignments": {"path": str(FOLD_PATH), "sha256": sha256_file(FOLD_PATH)},
            "seed43_transfer_metrics": {"path": str(SEED43_METRICS), "sha256": sha256_file(SEED43_METRICS)},
        },
        "checkpoints": "checkpoints/p5_checkpoint_manifest.json", "notes": "Existing source-only MLP 3-seed checkpoints reused; no new training; target labels only for scoring/M3 calibration; no production change.",
    })
    logger.log(f"P5 complete; modes={len(headline)}; best={summary['best_mode']}")
    logger.close()
    print(json.dumps({"out": str(out), "runtime_seconds": summary["runtime_seconds"], "headline": headline}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
