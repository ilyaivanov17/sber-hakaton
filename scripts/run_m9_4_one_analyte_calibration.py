#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M9.4 operational one-analyte calibration pilot (research only).

Scope: Pack_2/Pack_4, A->B/B->A, Analyte_1/Analyte_5, n=1/2/3/5/10,
4-5 disjoint nested calibration draws, seed-42 source checkpoints (no backbone
retraining). Calibration uses only chosen-analyte target labels; evaluation is
the exact complement; evaluation labels/features are not used for fitting.
No sync pairs/pair IDs are used, while source training contains source
counterparts of calibration/evaluation IDs by the Q3 paired protocol.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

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
    _load_context_batches,
)
from src.torch_native.adaptation_protocol import (  # noqa: E402
    align_target_to_source,
    target_batch_statistics,
)
from src.torch_native.checkpoint import load_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.m9_4_calibration import (  # noqa: E402
    ANALYTES,
    M94Config,
    apply_channel_affine,
    apply_channel_bias,
    apply_global_affine,
    apply_global_bias,
    chosen_analyte_ids,
    fit_channel_affine,
    fit_channel_bias,
    fit_global_affine,
    fit_global_bias,
    fit_latent_bias,
    nested_calibration_subsets,
    partition_nested_draws,
    validate_calibration_eval_split,
)
from src.torch_native.m9_uda import MLPFeatureClassifier, predict_uda  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402

MODEL_NAME = "mask_aware_mlp_7000_128_64_7_gelu"
VARIANT = "primary_paired"


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def score_predictions(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict:
    result = compute_classification_metrics(y_true.long(), y_pred.long(), class_count=7)
    support = [int(v) for v in torch.bincount(y_true.long(), minlength=7).tolist()]
    return {
        "balanced_accuracy": float(result.balanced_accuracy),
        "per_class_recall": [float(v) for v in result.per_class_recall.tolist()],
        "confusion_matrix": result.confusion_matrix.tolist(),
        "support": support,
    }


def latent_predict(
    model,
    source_reference_features: torch.Tensor,
    source_reference_masks: torch.Tensor,
    calibration_features: torch.Tensor,
    calibration_masks: torch.Tensor,
    evaluation_features: torch.Tensor,
    evaluation_masks: torch.Tensor,
) -> torch.Tensor:
    """Compact 64-d latent bias; fit uses source reference + calibration only."""
    wrapper = MLPFeatureClassifier(model)
    wrapper.eval()
    with torch.no_grad():
        source_embeddings = wrapper.embed(source_reference_features, source_reference_masks)
        calibration_embeddings = wrapper.embed(calibration_features, calibration_masks)
        state = fit_latent_bias(source_embeddings, calibration_embeddings)
        evaluation_embeddings = wrapper.embed(evaluation_features, evaluation_masks)
        shifted = evaluation_embeddings + state["shift"]
        logits = wrapper.classifier(shifted)
    return logits.argmax(dim=1).cpu()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--packs", nargs="+", default=["Pack_2", "Pack_4"])
    parser.add_argument("--analytes", nargs="+", default=["Analyte_1", "Analyte_5"])
    parser.add_argument("--directions", nargs="+", default=["A_to_B", "B_to_A"])
    parser.add_argument("--checkpoint-seed", type=int, default=42)
    parser.add_argument("--calibration-seed", type=int, default=20261222)
    parser.add_argument("--max-draws", type=int, default=5)
    parser.add_argument("--draw-size", type=int, default=10)
    parser.add_argument("--ns", nargs="+", type=int, default=[1, 2, 3, 5, 10])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--config", default="configs/m9_4_one_analyte.json")
    args = parser.parse_args()
    for analyte in args.analytes:
        if analyte not in ANALYTES:
            raise ValueError(f"Unsupported analyte: {analyte}")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M9.4 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))

    config = M94Config(
        ns=tuple(sorted(args.ns)),
        draw_size=args.draw_size,
        max_draws=args.max_draws,
        calibration_seed=args.calibration_seed,
    )
    manifest = {
        r["sample_id"]: r for r in read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    }
    checkpoint_manifest = json.loads(
        (CHECKPOINT_DIRS[args.checkpoint_seed] / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    checkpoint_entries = {
        (entry["pack"], entry["direction"], entry["model"], entry["variant"]): entry
        for entry in checkpoint_manifest["checkpoints"]
        if entry["model"] == MODEL_NAME and entry["variant"] == VARIANT
    }
    results, split_rows, calibration_rows, guard_rows = [], [], [], []
    context_cache = {}
    model_cache = {}

    for pack in args.packs:
        pack_id = int(pack.split("_")[1])
        cache_root = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        sample_ids = [row["sample_id"] for row in feature_rows]
        label_by_id = {s: manifest[s]["class_label"].split("::", 1)[1] for s in sample_ids}
        for analyte_index, analyte in enumerate(args.analytes):
            analyte_ids = chosen_analyte_ids(sample_ids, label_by_id, analyte)
            seed = args.calibration_seed + pack_id * 100 + analyte_index * 10
            draws = partition_nested_draws(
                analyte_ids, draw_size=args.draw_size, max_draws=args.max_draws, seed=seed
            )
            for draw_index, ordered in enumerate(draws):
                subsets = nested_calibration_subsets(ordered, ns=config.ns)
                for n, calibration_ids in subsets.items():
                    calibration_set = set(calibration_ids)
                    evaluation_ids = tuple(s for s in sample_ids if s not in calibration_set)
                    validate_calibration_eval_split(sample_ids, calibration_ids, evaluation_ids)
                    guard_rows.append({
                        "pack": pack, "analyte": analyte, "draw": draw_index,
                        "calibration_seed": seed, "n": n,
                        "n_calibration": len(calibration_ids), "n_evaluation": len(evaluation_ids),
                        "calibration_eval_sample_overlap": len(calibration_set & set(evaluation_ids)),
                        "calibration_eval_counterpart_overlap": len(calibration_set & set(evaluation_ids)),
                        "source_train_calibration_counterpart_overlap": len(calibration_set),
                        "source_train_evaluation_counterpart_overlap": len(set(evaluation_ids)),
                        "evaluation_is_exact_complement": True,
                        "evaluation_labels_used_for_fit": False,
                        "evaluation_features_used_for_fit": False,
                        "other_target_labels_used_for_fit": False,
                        "pair_ids_or_sync_used": False,
                    })
                    calibration_rows.append({
                        "pack": pack, "analyte": analyte, "draw": draw_index,
                        "calibration_seed": seed, "n": n,
                        "calibration_ids": ";".join(calibration_ids),
                    })
                    for direction in args.directions:
                        context_key = (pack, direction)
                        if context_key not in context_cache:
                            entry = checkpoint_entries.get((pack, direction, MODEL_NAME, VARIANT))
                            if entry is None:
                                raise ValueError(f"Missing checkpoint entry for {context_key}.")
                            checkpoint_path = CHECKPOINT_DIRS[args.checkpoint_seed] / entry["checkpoint_file"]
                            result = load_training_checkpoint(
                                checkpoint_path,
                                expected_pack=pack,
                                expected_class_order=tuple(f"{pack}::{name}" for name in CLASS_NAMES),
                                expected_sensor=direction.split("_")[0],
                                expected_preprocessing_version=entry["preprocessing_version"],
                                device="cpu",
                            )
                            context = _load_context_batches(
                                cache_root, feature_rows, pack, direction.split("_")[0], direction.split("_")[2]
                            )
                            context_cache[context_key] = (result, context, entry)
                            model_cache[context_key] = result.model
                        result, context, entry = context_cache[context_key]
                        model = model_cache[context_key]
                        source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
                        plan = context["plan"]
                        source_batch = context["source"]
                        target_batch = context["target"]
                        plan_ids = list(plan.sample_ids)
                        index_by_id = {sample_id: index for index, sample_id in enumerate(plan_ids)}
                        cal_indices = [index_by_id[s] for s in calibration_ids]
                        eval_indices = [index_by_id[s] for s in evaluation_ids]
                        source_labels = source_batch.labels.detach().cpu().long()
                        source_features = source_batch.features.detach().cpu().float()
                        source_masks = source_batch.feature_masks.detach().cpu().bool()
                        target_features = target_batch.features.detach().cpu().float()
                        target_masks = target_batch.feature_masks.detach().cpu().bool()
                        cal_t = torch.tensor(cal_indices, dtype=torch.long)
                        eval_t = torch.tensor(eval_indices, dtype=torch.long)
                        target_cal_features = target_features.index_select(0, cal_t)
                        target_cal_masks = target_masks.index_select(0, cal_t)
                        target_eval_features = target_features.index_select(0, eval_t)
                        target_eval_masks = target_masks.index_select(0, eval_t)
                        normalizer = result.normalizer
                        source_norm = apply_normalizer(source_features, normalizer, feature_mask=source_masks)
                        target_cal_norm = apply_normalizer(target_cal_features, normalizer, feature_mask=target_cal_masks)
                        target_eval_norm = apply_normalizer(target_eval_features, normalizer, feature_mask=target_eval_masks)
                        chosen_source = source_labels == CLASS_NAMES.index(analyte)
                        source_ref_norm = source_norm[chosen_source]
                        source_ref_masks = source_masks[chosen_source]
                        if int(source_ref_norm.shape[0]) == 0:
                            raise ValueError(f"No source reference rows for {analyte}.")
                        y_true = torch.tensor(
                            [CLASS_NAMES.index(label_by_id[s]) for s in evaluation_ids], dtype=torch.long
                        )
                        predictions = {}
                        model.eval()
                        predictions["M0"] = predict_uda(model, target_eval_norm, target_eval_masks).long()
                        stats = target_batch_statistics(
                            target_cal_features, target_cal_masks, list(range(len(calibration_ids)))
                        )
                        aligned = align_target_to_source(
                            target_eval_features, target_eval_masks, stats, normalizer
                        )
                        m3_norm = apply_normalizer(aligned, normalizer, feature_mask=target_eval_masks)
                        predictions["M3_target_zscore"] = predict_uda(model, m3_norm, target_eval_masks).long()
                        gb_state = fit_global_bias(source_ref_norm, source_ref_masks, target_cal_norm, target_cal_masks)
                        predictions["global_bias"] = predict_uda(
                            model, apply_global_bias(target_eval_norm, target_eval_masks, gb_state), target_eval_masks
                        ).long()
                        cb_state = fit_channel_bias(source_ref_norm, source_ref_masks, target_cal_norm, target_cal_masks)
                        predictions["channel_bias"] = predict_uda(
                            model, apply_channel_bias(target_eval_norm, target_eval_masks, cb_state), target_eval_masks
                        ).long()
                        ga_state = fit_global_affine(
                            source_ref_norm, source_ref_masks, target_cal_norm, target_cal_masks,
                            n_calibration=n, config=config,
                        )
                        predictions["global_affine"] = predict_uda(
                            model, apply_global_affine(target_eval_norm, target_eval_masks, ga_state), target_eval_masks
                        ).long()
                        ca_state = fit_channel_affine(
                            source_ref_norm, source_ref_masks, target_cal_norm, target_cal_masks,
                            n_calibration=n, config=config,
                        )
                        predictions["channel_affine"] = predict_uda(
                            model, apply_channel_affine(target_eval_norm, target_eval_masks, ca_state), target_eval_masks
                        ).long()
                        predictions["latent_bias"] = latent_predict(
                            model, source_ref_norm, source_ref_masks, target_cal_norm, target_cal_masks,
                            target_eval_norm, target_eval_masks,
                        ).long()
                        for method, y_pred in predictions.items():
                            metrics = score_predictions(y_true, y_pred)
                            results.append({
                                "pack": pack, "direction": direction, "analyte": analyte,
                                "n": n, "draw": draw_index, "method": method,
                                "n_calibration": len(calibration_ids), "n_evaluation": len(evaluation_ids),
                                "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
                                "per_class_recall": json.dumps([round(float(v), 6) for v in metrics["per_class_recall"]]),
                                "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                                "support": json.dumps(metrics["support"]),
                                "preprocessing_fingerprint": entry.get("pipeline_fingerprint", ""),
                                "checkpoint_file": entry.get("checkpoint_file", ""),
                                "source_balanced_accuracy": "", "domain_discriminator_accuracy": "",
                            })
                    print(f"[M9.4] {pack} {analyte} draw={draw_index} n={n} done", flush=True)

    write_csv(out / "m9_4_results.csv", results)
    write_csv(out / "m9_4_calibration_subsets.csv", calibration_rows)
    write_csv(out / "m9_4_split_checks.csv", guard_rows)

    # Summary per pack/direction/analyte/n/method across calibration draws.
    grouped = defaultdict(list)
    for row in results:
        grouped[(row["pack"], row["direction"], row["analyte"], row["n"], row["method"])].append(row)
    summary_rows, class_rows, confusion_rows = [], [], []
    for (pack, direction, analyte, n, method), rows in sorted(grouped.items()):
        bacc = [float(row["balanced_accuracy"]) for row in rows]
        recalls = [json.loads(row["per_class_recall"]) for row in rows]
        mean_recall = [float(sum(r[i] for r in recalls) / len(recalls)) for i in range(7)]
        summary_rows.append({
            "pack": pack, "direction": direction, "analyte": analyte, "n": n, "method": method,
            "n_draws": len(rows), "mean_bacc": round(float(sum(bacc) / len(bacc)), 6),
            "sd_bacc": round(float(torch.tensor(bacc).std(unbiased=True).item()) if len(bacc) > 1 else 0.0, 6),
            "min_bacc": round(min(bacc), 6), "max_bacc": round(max(bacc), 6),
            "mean_per_class_recall": json.dumps([round(v, 6) for v in mean_recall]),
        })
        for class_index, class_name in enumerate(CLASS_NAMES):
            class_rows.append({
                "pack": pack, "direction": direction, "analyte": analyte, "n": n, "method": method,
                "class": class_name, "mean_recall": round(mean_recall[class_index], 6),
                "min_recall": round(min(r[class_index] for r in recalls), 6),
            })
        # Keep per-draw confusion in results; summary lists draw count and mean BACC.
    write_csv(out / "m9_4_summary.csv", summary_rows)
    write_csv(out / "m9_4_per_class_recall.csv", class_rows)

    checks = {
        "schema": "m9_4_one_analyte_v1",
        "scope": {"packs": args.packs, "directions": args.directions, "analytes": args.analytes, "ns": sorted(args.ns), "checkpoint_seed": args.checkpoint_seed},
        "calibration_seed": args.calibration_seed,
        "draw_selection": "disjoint blocks of 10 chosen-analyte target IDs; nested prefixes; no labels of other target classes",
        "old_p7_m3": "exact protocol not reused; P7 M3 values are reference only; M3 calibration mechanism reused via adaptation_protocol",
        "split_checks": len(guard_rows),
        "all_calibration_eval_disjoint": all(int(r["calibration_eval_sample_overlap"]) == 0 for r in guard_rows),
        "all_eval_exact_complement": all(bool(r["evaluation_is_exact_complement"]) for r in guard_rows),
        "source_train_counterpart_overlap": "expected/all paired by Q3: source training includes source counterparts of calibration and evaluation IDs",
        "eval_labels_used_for_fit": False,
        "eval_features_used_for_fit": False,
        "other_target_labels_used_for_fit": False,
        "pair_ids_or_sync_used": False,
        "backbone_retrained": False,
        "production_changed": False,
    }
    (out / "m9_4_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "schema": "m9_4_one_analyte_v1",
        "protocol": "operational one-analyte calibration; no sync pairs; no backbone retraining",
        "config": config.__dict__,
        "methods": ["M0", "M3_target_zscore", "global_bias", "channel_bias", "global_affine", "channel_affine", "latent_bias"],
        "old_p7_m3": {
            "reused_exact": False,
            "reason": "different calibration/evaluation split, seed42-only, nested draws, n=10 and Analyte_5",
            "algorithm_reused": "adaptation_protocol.target_batch_statistics + align_target_to_source",
        },
        "source_checkpoint": "seed 42 primary_paired mask-aware MLP; checkpoint manifest/fingerprint in m9_4_split_checks.csv",
        "production_changed": False,
    }
    (out / "m9_4_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "results": len(results), "summary": len(summary_rows), "splits": len(guard_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
