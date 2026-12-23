#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M6 supervised few-shot adaptation on target calibration rows (Pack_2/Pack_4 first).

Fixed variants (no evaluation-label tuning):
  M6_prototypes  cosine prototypes from source embeddings + target calibration embeddings
  M6_head        frozen extractor; source-initialized head fit on source + target calibration
  M6_last_block  L2-SP regularized last-block + head fit on source + target calibration

Calibration/evaluation are strictly separated: target statistics and all M6 fitting
use only the K calibration rows per class selected from the reserved 5/class pool;
evaluation rows are disjoint. Evaluation labels are used only for metrics.
No production preprocessing/model/inference change; no commit.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_p7_adaptation_modes import (  # noqa: E402
    CACHE_ROOT,
    CHECKPOINT_DIRS,
    _class_metrics,
    _load_context_batches,
)
from src.torch_native.adaptation_protocol import (  # noqa: E402
    align_target_to_source,
    select_calibration_budget,
    select_calibration_pool,
    target_batch_statistics,
)
from src.torch_native.checkpoint import load_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.m6_fewshot import (  # noqa: E402
    M6Config,
    extract_embeddings,
    predict_head,
    predict_model,
    prototype_predict,
    select_source_indices,
    train_head,
    train_last_block,
)
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.source_plan import read_measurement_manifest  # noqa: E402

MODEL_KEYS = {
    "mlp": "mask_aware_mlp_7000_128_64_7_gelu",
    "cnn": "cnn1d_70_32_16_7_gelu",
}
DIRECTIONS = {"A_to_B": ("A", "B"), "B_to_A": ("B", "A")}
VARIANT_PRIMARY = "primary_paired"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _labels_simple(plan) -> list[str]:
    return [label.split("::", 1)[1] for label in plan.source_class_labels]


def _encode(labels: list[str]) -> torch.Tensor:
    return torch.tensor([CLASS_NAMES.index(label) for label in labels], dtype=torch.long)


def _predictions_rows(
    *,
    pack: str,
    direction: str,
    model: str,
    checkpoint_seed: int,
    repeat: int,
    k: int,
    variant: str,
    eval_ids: list[str],
    true_labels: list[str],
    predictions: torch.Tensor,
) -> list[dict[str, Any]]:
    rows = []
    for sample_id, true_label, predicted_index in zip(
        eval_ids, true_labels, predictions.tolist()
    ):
        rows.append(
            {
                "pack": pack,
                "direction": direction,
                "model": model,
                "checkpoint_seed": checkpoint_seed,
                "repeat": repeat,
                "k": k,
                "variant": variant,
                "sample_id": sample_id,
                "true_class": true_label,
                "predicted_class": CLASS_NAMES[int(predicted_index)],
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory.")
    parser.add_argument("--packs", nargs="+", default=["Pack_2", "Pack_4"])
    parser.add_argument("--directions", nargs="+", choices=tuple(DIRECTIONS), default=list(DIRECTIONS))
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_KEYS), default=["mlp"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("head", "last_block", "prototypes"),
        default=["head", "last_block", "prototypes"],
    )
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--source-per-class", type=int, default=20)
    args = parser.parse_args()
    if max(args.ks) > args.k_max:
        raise ValueError("All K values must be <= --k-max.")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M6 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    config = M6Config(source_per_class=args.source_per_class)

    # Load checkpoint entries for the requested seeds only.
    checkpoint_entries: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    for seed in args.seeds:
        manifest_path = CHECKPOINT_DIRS[seed] / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["checkpoints"]:
            if entry["variant"] != VARIANT_PRIMARY or entry["model"] not in MODEL_KEYS.values():
                continue
            key = (seed, entry["pack"], entry["direction"], entry["model"])
            checkpoint_entries[key] = entry

    feature_rows_by_pack = {
        pack: read_feature_manifest(CACHE_ROOT / f"pt004_7class_{pack}_20261220" / "feature_manifest.csv")
        for pack in args.packs
    }
    run_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    source_selection_rows: list[dict[str, Any]] = []

    for pack in args.packs:
        pack_id = int(pack.split("_")[1])
        cache_root = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        for direction in args.directions:
            source_sensor, target_sensor = DIRECTIONS[direction]
            context = _load_context_batches(
                cache_root, feature_rows_by_pack[pack], pack, source_sensor, target_sensor
            )
            plan = context["plan"]
            source_batch = context["source"]
            target_batch = context["target"]
            sample_ids = list(plan.sample_ids)
            labels_simple = _labels_simple(plan)
            label_by_id = dict(zip(sample_ids, labels_simple))
            index_by_id = {sample_id: index for index, sample_id in enumerate(sample_ids)}
            y_true_all = _encode(labels_simple)
            source_labels = source_batch.labels.detach().cpu().long()
            source_features = source_batch.features.detach().cpu()
            source_masks = source_batch.feature_masks.detach().cpu()

            for seed in args.seeds:
                for model_key in args.models:
                    model_name = MODEL_KEYS[model_key]
                    entry = checkpoint_entries.get((seed, pack, direction, model_name))
                    if entry is None:
                        raise ValueError(
                            f"Missing primary checkpoint for seed={seed} pack={pack} direction={direction} model={model_name}"
                        )
                    checkpoint_path = CHECKPOINT_DIRS[seed] / entry["checkpoint_file"]
                    result = load_training_checkpoint(
                        checkpoint_path,
                        expected_pack=pack,
                        expected_class_order=tuple(f"{pack}::{name}" for name in CLASS_NAMES),
                        expected_sensor=source_sensor,
                        expected_preprocessing_version=entry["preprocessing_version"],
                        device="cpu",
                    )
                    model = result.model
                    normalizer = result.normalizer
                    model.eval()
                    source_norm = apply_normalizer(
                        source_features, normalizer, feature_mask=source_masks
                    )
                    source_embeddings = extract_embeddings(model, source_norm, source_masks)
                    source_subset_indices = select_source_indices(
                        source_labels, per_class=config.source_per_class
                    )
                    source_subset_norm = source_norm.index_select(0, source_subset_indices)
                    source_subset_masks = source_masks.index_select(0, source_subset_indices)
                    source_subset_embeddings = source_embeddings.index_select(0, source_subset_indices)
                    source_subset_labels = source_labels.index_select(0, source_subset_indices)
                    for row_index, class_label in zip(
                        source_subset_indices.tolist(),
                        [source_batch.class_labels[i] for i in source_subset_indices.tolist()],
                    ):
                        source_selection_rows.append(
                            {
                                "pack": pack,
                                "direction": direction,
                                "model": model_key,
                                "checkpoint_seed": seed,
                                "source_index": row_index,
                                "sample_id": source_batch.sample_ids[row_index],
                                "class": class_label.split("::", 1)[1],
                            }
                        )

                    for repeat in range(args.repeats):
                        split_seed = 7000 + pack_id * 100 + DIRECTIONS_INDEX[direction] * 10 + repeat
                        split = select_calibration_pool(
                            sample_ids, labels_simple, k_max=args.k_max, seed=split_seed
                        )
                        eval_ids = list(split.evaluation_ids)
                        pool_ids = list(split.calibration_pool_ids)
                        pool_labels = [label_by_id[sample_id] for sample_id in pool_ids]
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
                        true_eval_labels = [labels_simple[index] for index in eval_indices]
                        for sample_id in pool_ids:
                            split_rows.append(
                                {
                                    "pack": pack,
                                    "direction": direction,
                                    "model": model_key,
                                    "checkpoint_seed": seed,
                                    "repeat": repeat,
                                    "split": "calibration_pool",
                                    "sample_id": sample_id,
                                    "class": label_by_id[sample_id],
                                }
                            )
                        for sample_id in eval_ids:
                            split_rows.append(
                                {
                                    "pack": pack,
                                    "direction": direction,
                                    "model": model_key,
                                    "checkpoint_seed": seed,
                                    "repeat": repeat,
                                    "split": "evaluation",
                                    "sample_id": sample_id,
                                    "class": label_by_id[sample_id],
                                }
                            )
                        # M0 strict baseline: source normalizer only, no target statistics/labels.
                        eval_norm_m0 = apply_normalizer(
                            eval_features, normalizer, feature_mask=eval_masks
                        )
                        m0_predictions = predict_model(model, eval_norm_m0, eval_masks)
                        m0_metrics = _class_metrics(y_true_eval, m0_predictions)
                        run_rows.append(
                            {
                                "pack": pack,
                                "direction": direction,
                                "model": model_key,
                                "checkpoint_seed": seed,
                                "repeat": repeat,
                                "k": 0,
                                "variant": "M0_strict_zero_shot",
                                "calibration_classes": "",
                                "n_calibration": 0,
                                "n_eval": len(eval_ids),
                                "n_source_train_examples": 0,
                                "calibration_id_sha256": "",
                                "balanced_accuracy": m0_metrics["balanced_accuracy"],
                                "macro_precision": m0_metrics["macro_precision"],
                                "macro_recall": m0_metrics["macro_recall"],
                                "macro_f1": m0_metrics["macro_f1"],
                                "weighted_f1": m0_metrics["weighted_f1"],
                                "per_class_recall": m0_metrics["per_class_recall"],
                                "per_class_precision": m0_metrics["per_class_precision"],
                                "per_class_f1": m0_metrics["per_class_f1"],
                                "per_class_support": m0_metrics["per_class_support"],
                                "confusion_matrix": m0_metrics["confusion_matrix"],
                                "air_recall": round(
                                    float(json.loads(m0_metrics["per_class_recall"])[CLASS_NAMES.index("air")]), 6
                                ),
                            }
                        )
                        prediction_rows.extend(
                            _predictions_rows(
                                pack=pack,
                                direction=direction,
                                model=model_key,
                                checkpoint_seed=seed,
                                repeat=repeat,
                                k=0,
                                variant="M0_strict_zero_shot",
                                eval_ids=eval_ids,
                                true_labels=true_eval_labels,
                                predictions=m0_predictions,
                            )
                        )

                        for k in args.ks:
                            calibration_ids = list(
                                select_calibration_budget(
                                    pool_ids,
                                    pool_labels,
                                    classes=CLASS_NAMES,
                                    k=k,
                                )
                            )
                            calibration_set = set(calibration_ids)
                            if calibration_set & set(eval_ids):
                                raise AssertionError("M6 calibration/evaluation overlap.")
                            cal_indices = [index_by_id[sample_id] for sample_id in calibration_ids]
                            cal_features = target_batch.features.index_select(
                                0, torch.tensor(cal_indices, dtype=torch.long)
                            )
                            cal_masks = target_batch.feature_masks.index_select(
                                0, torch.tensor(cal_indices, dtype=torch.long)
                            )
                            cal_labels = _encode([label_by_id[sample_id] for sample_id in calibration_ids])
                            # Target statistics use calibration rows only; evaluation labels are never passed.
                            stats = target_batch_statistics(
                                target_batch.features,
                                target_batch.feature_masks,
                                cal_indices,
                            )
                            aligned_cal = align_target_to_source(
                                cal_features, cal_masks, stats, normalizer
                            )
                            aligned_eval = align_target_to_source(
                                eval_features, eval_masks, stats, normalizer
                            )
                            cal_norm = apply_normalizer(
                                aligned_cal, normalizer, feature_mask=cal_masks
                            )
                            eval_norm = apply_normalizer(
                                aligned_eval, normalizer, feature_mask=eval_masks
                            )
                            cal_embeddings = extract_embeddings(model, cal_norm, cal_masks)
                            eval_embeddings = extract_embeddings(model, eval_norm, eval_masks)
                            calibration_hash = __import__("hashlib").sha256(
                                ("|".join(calibration_ids)).encode("utf-8")
                            ).hexdigest()

                            variant_predictions: dict[str, torch.Tensor] = {}
                            if "prototypes" in args.variants:
                                variant_predictions["M6_prototypes"] = prototype_predict(
                                    source_embeddings,
                                    source_labels,
                                    cal_embeddings,
                                    cal_labels,
                                    eval_embeddings,
                                )
                            if "head" in args.variants:
                                head = train_head(
                                    source_subset_embeddings,
                                    source_subset_labels,
                                    cal_embeddings,
                                    cal_labels,
                                    base_model=model,
                                    config=config,
                                    seed=seed * 1000 + repeat * 10 + k,
                                )
                                variant_predictions["M6_head"] = predict_head(head, eval_embeddings)
                            if "last_block" in args.variants:
                                last_block_model = train_last_block(
                                    source_subset_norm,
                                    source_subset_masks,
                                    source_subset_labels,
                                    cal_norm,
                                    cal_masks,
                                    cal_labels,
                                    base_model=model,
                                    config=config,
                                    seed=seed * 1000 + repeat * 10 + k,
                                )
                                variant_predictions["M6_last_block"] = predict_model(
                                    last_block_model, eval_norm, eval_masks
                                )
                            for variant, predictions in variant_predictions.items():
                                metrics = _class_metrics(y_true_eval, predictions)
                                run_rows.append(
                                    {
                                        "pack": pack,
                                        "direction": direction,
                                        "model": model_key,
                                        "checkpoint_seed": seed,
                                        "repeat": repeat,
                                        "k": k,
                                        "variant": variant,
                                        "calibration_classes": ";".join(CLASS_NAMES),
                                        "n_calibration": len(calibration_ids),
                                        "n_eval": len(eval_ids),
                                        "n_source_train_examples": int(source_subset_indices.numel()),
                                        "calibration_id_sha256": calibration_hash,
                                        "balanced_accuracy": metrics["balanced_accuracy"],
                                        "macro_precision": metrics["macro_precision"],
                                        "macro_recall": metrics["macro_recall"],
                                        "macro_f1": metrics["macro_f1"],
                                        "weighted_f1": metrics["weighted_f1"],
                                        "per_class_recall": metrics["per_class_recall"],
                                        "per_class_precision": metrics["per_class_precision"],
                                        "per_class_f1": metrics["per_class_f1"],
                                        "per_class_support": metrics["per_class_support"],
                                        "confusion_matrix": metrics["confusion_matrix"],
                                        "air_recall": round(
                                            float(json.loads(metrics["per_class_recall"])[CLASS_NAMES.index("air")]), 6
                                        ),
                                    }
                                )
                                prediction_rows.extend(
                                    _predictions_rows(
                                        pack=pack,
                                        direction=direction,
                                        model=model_key,
                                        checkpoint_seed=seed,
                                        repeat=repeat,
                                        k=k,
                                        variant=variant,
                                        eval_ids=eval_ids,
                                        true_labels=true_eval_labels,
                                        predictions=predictions,
                                    )
                                )
                        print(
                            f"[M6] {pack} {direction} seed={seed} model={model_key} repeat={repeat} done",
                            flush=True,
                        )
                    print(
                        f"[M6] {pack} {direction} seed={seed} model={model_key} all repeats done",
                        flush=True,
                    )

    # Aggregate over repeats per pack/direction/model/seed/K/variant; M0 mean per context/repeat.
    baselines: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    baselines_all: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        if row["variant"] == "M0_strict_zero_shot":
            key = (row["pack"], row["direction"], row["model"], row["checkpoint_seed"])
            baselines[key].append(float(row["balanced_accuracy"]))
            baselines_all[key].append(row)
    summary_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str, int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        if row["variant"] == "M0_strict_zero_shot":
            continue
        grouped[(row["pack"], row["direction"], row["model"], row["checkpoint_seed"], row["k"], row["variant"])].append(row)
    for (pack, direction, model, seed, k, variant), rows in sorted(grouped.items()):
        ba = np.array([float(row["balanced_accuracy"]) for row in rows])
        recalls = np.array([json.loads(row["per_class_recall"]) for row in rows], dtype=float)
        baseline_rows = baselines_all[(pack, direction, model, seed)]
        baseline_ba = np.array([float(row["balanced_accuracy"]) for row in baseline_rows])
        baseline_recalls = np.array([json.loads(row["per_class_recall"]) for row in baseline_rows], dtype=float)
        summary_rows.append(
            {
                "pack": pack,
                "direction": direction,
                "model": model,
                "checkpoint_seed": seed,
                "k": k,
                "variant": variant,
                "n_repeats": len(rows),
                "m6_BA_mean": round(float(ba.mean()), 6),
                "m6_BA_sd": round(float(ba.std(ddof=0)), 6),
                "m0_BA_mean": round(float(baseline_ba.mean()), 6),
                "m0_BA_sd": round(float(baseline_ba.std(ddof=0)), 6),
                "delta_BA_mean": round(float(ba.mean() - baseline_ba.mean()), 6),
                "repeats_improved": int((ba - baseline_ba > 1e-9).sum()),
                "repeats_worsened": int((ba - baseline_ba < -1e-9).sum()),
                "m6_air_recall_mean": round(float(recalls[:, CLASS_NAMES.index("air")].mean()), 6),
                "m0_air_recall_mean": round(float(baseline_recalls[:, CLASS_NAMES.index("air")].mean()), 6),
                "m6_per_class_recall_mean": json.dumps(
                    [round(float(value), 6) for value in recalls.mean(axis=0)]
                ),
                "m0_per_class_recall_mean": json.dumps(
                    [round(float(value), 6) for value in baseline_recalls.mean(axis=0)]
                ),
                "m6_per_class_recall_sd": json.dumps(
                    [round(float(value), 6) for value in recalls.std(axis=0, ddof=0)]
                ),
                "m6_confusion_matrix_mean": json.dumps(
                    np.mean(
                        [json.loads(row["confusion_matrix"]) for row in rows], axis=0
                    ).round(2).tolist()
                ),
                "m0_confusion_matrix_mean": json.dumps(
                    np.mean(
                        [json.loads(row["confusion_matrix"]) for row in baseline_rows], axis=0
                    ).round(2).tolist()
                ),
            }
        )

    _write_csv(out / "m6_run_metrics.csv", run_rows)
    _write_csv(out / "m6_summary.csv", summary_rows)
    _write_csv(out / "m6_predictions.csv", prediction_rows)
    _write_csv(out / "m6_calibration_eval_ids.csv", split_rows)
    _write_csv(out / "m6_source_examples.csv", source_selection_rows)
    (out / "m6_metadata.json").write_text(
        json.dumps(
            {
                "schema": "m6_supervised_fewshot_v1",
                "packs": args.packs,
                "directions": args.directions,
                "models": args.models,
                "seeds": args.seeds,
                "variants": args.variants,
                "ks": args.ks,
                "repeats": args.repeats,
                "k_max": args.k_max,
                "calibration_classes": list(CLASS_NAMES),
                "calibration_split_seed_formula": "7000 + pack_id*100 + direction_index*10 + repeat",
                "source_examples": "first --source-per-class per class from paired source train",
                "m6_config": config.__dict__,
                "m0_baseline": "strict zero-shot, source normalizer only, same evaluation cohort per repeat",
                "target_statistics": "fit on calibration rows only; aligned with source normalizer",
                "evaluation_labels_used": "metrics only; never passed to fitting",
                "no_production_change": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "run_rows": len(run_rows), "summary_rows": len(summary_rows), "prediction_rows": len(prediction_rows)}, ensure_ascii=False))
    return 0


DIRECTIONS_INDEX = {"A_to_B": 0, "B_to_A": 1}


if __name__ == "__main__":
    raise SystemExit(main())
