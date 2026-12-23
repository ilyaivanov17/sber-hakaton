#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Separate unsupervised target-batch alignment diagnostic (NOT strict zero-shot).

Evaluates saved seed-42/43/44 MLP/CNN checkpoints on paired target TEST with:
  baseline : source-normalizer only (strict zero-shot inference);
  mean     : remove per-channel target-batch mean using unlabeled target features;
  zscore   : target-batch per-channel mean/std alignment + source normalizer;
  std_only : diagnostic scale-only variant.
Target labels are used only after prediction to compute metrics. Target features
are used only to compute unlabeled batch statistics; no model is refitted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.checkpoint import load_training_checkpoint, read_training_checkpoint_metadata  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES, SIGNAL_ROWS  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import predict_classes  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.paired_transfer import build_paired_transfer_plan, load_paired_target_test_batch  # noqa: E402

CACHE_ROOT = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIRS = {
    42: CACHE_ROOT / "p4_transfer_checkpoints_20261221",
    43: CACHE_ROOT / "p6_transfer_checkpoints_seed43_20261221",
    44: CACHE_ROOT / "p6_transfer_checkpoints_seed44_20261221",
}
SEED_REPORTS = {
    42: PROJECT_ROOT / "reports" / "competition_transfer_7class_eval_20261220",
    43: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed43_20261221",
    44: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed44_20261221",
}
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
MODES = ("baseline", "mean", "zscore", "std_only")


def _align_target_batch(
    features: torch.Tensor,
    masks: torch.Tensor,
    normalizer,
    mode: str,
) -> torch.Tensor:
    if mode == "baseline":
        return features
    aligned = features.clone()
    for row in SIGNAL_ROWS:
        direction = 0 if row < 17 else 1
        channel = row if row < 17 else row - 18
        valid = masks[:, direction, channel, :]
        values = features[:, row, :]
        selected = values[valid]
        if selected.numel() == 0 or int(normalizer.valid_counts[row].item()) == 0:
            continue
        target_mean = float(selected.mean())
        target_std = float(selected.std(unbiased=False))
        source_mean = float(normalizer.means[row])
        source_std = float(normalizer.scales[row])
        if mode == "mean":
            transformed = values - target_mean + source_mean
        elif mode == "zscore":
            if target_std > 1e-15:
                transformed = (values - target_mean) / target_std * source_std + source_mean
            else:
                transformed = torch.full_like(values, source_mean)
        elif mode == "std_only":
            if target_std > 1e-15:
                transformed = (values - source_mean) / target_std * source_std + source_mean
            else:
                transformed = torch.full_like(values, source_mean)
        else:
            raise ValueError(mode)
        aligned[:, row, :] = torch.where(valid, transformed, torch.zeros_like(transformed))
    return aligned


def _metrics_and_recall(y_true: torch.Tensor, predictions: torch.Tensor) -> dict[str, Any]:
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
        "per_class_recall": [round(float(value), 6) for value in recall.tolist()],
        "per_class_precision": [round(float(value), 6) for value in precision.tolist()],
        "confusion_matrix": metrics.confusion_matrix.tolist(),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_reference_predictions(seed: int) -> dict[str, dict[str, str]]:
    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    path = SEED_REPORTS[seed] / "transfer_predictions.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["run_id"]][row["sample_id"]] = row["predicted_class"]
    return grouped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory for alignment diagnostic.")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)

    references = {seed: _load_reference_predictions(seed) for seed in (42, 43, 44)}
    manifests: dict[int, list[dict[str, Any]]] = {}
    for seed, checkpoint_dir in CHECKPOINT_DIRS.items():
        path = checkpoint_dir / "checkpoint_manifest.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        manifests[seed] = json.loads(path.read_text(encoding="utf-8"))["checkpoints"]
        if len(manifests[seed]) != 32:
            raise ValueError(f"Expected 32 checkpoints for seed {seed}, got {len(manifests[seed])}.")

    result_rows: list[dict[str, Any]] = []
    change_rows: list[dict[str, Any]] = []
    context_mode_keys: set[tuple[str, str, str, str, str, int]] = set()
    for pack in PACKS:
        cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        for source_sensor, target_sensor in DIRECTIONS:
            direction = f"{source_sensor}_to_{target_sensor}"
            target_plan = None
            target_batch = None
            for seed in (42, 43, 44):
                entries = [
                    entry for entry in manifests[seed]
                    if entry["pack"] == pack and entry["direction"] == direction
                ]
                for entry in sorted(entries, key=lambda item: (item["model"], item["variant"])):
                    checkpoint_path = CHECKPOINT_DIRS[seed] / entry["checkpoint_file"]
                    metadata = read_training_checkpoint_metadata(checkpoint_path)
                    if target_plan is None:
                        target_plan = build_paired_transfer_plan(
                            feature_rows,
                            pack=pack,
                            source_sensor=source_sensor,
                            target_sensor=target_sensor,
                            expected_preprocessing_version=metadata["preprocessing_version"],
                        )
                        target_batch = load_paired_target_test_batch(cache_dir, feature_rows, target_plan)
                    result = load_training_checkpoint(
                        checkpoint_path,
                        expected_pack=metadata["pack"],
                        expected_class_order=tuple(metadata["class_order"]),
                        expected_sensor=metadata["sensor"],
                        expected_preprocessing_version=metadata["preprocessing_version"],
                        device="cpu",
                    )
                    y_true = torch.tensor(
                        [metadata["class_order"].index(label) for label in target_plan.source_class_labels],
                        dtype=torch.long,
                    )
                    reference = references[seed][entry["run_id"]]
                    baseline_predictions = None
                    for mode in MODES:
                        aligned = _align_target_batch(
                            target_batch.features,
                            target_batch.feature_masks,
                            result.normalizer,
                            mode,
                        )
                        normalized = apply_normalizer(
                            aligned,
                            result.normalizer,
                            feature_mask=target_batch.feature_masks,
                        )
                        predictions = predict_classes(
                            result.model,
                            normalized,
                            feature_mask=target_batch.feature_masks,
                        ).cpu()
                        if mode == "baseline":
                            baseline_predictions = predictions.clone()
                            predicted_names = [
                                result.class_order[index] for index in predictions.tolist()
                            ]
                            for sample_id, predicted_name in zip(target_plan.sample_ids, predicted_names):
                                if reference.get(sample_id) != predicted_name:
                                    raise ValueError(
                                        f"Baseline checkpoint prediction mismatch for seed {seed} "
                                        f"{entry['run_id']} sample {sample_id}."
                                    )
                        metrics = _metrics_and_recall(y_true, predictions)
                        result_rows.append(
                            {
                                "seed": seed,
                                "pack": pack,
                                "direction": direction,
                                "model": entry["model"],
                                "variant": entry["variant"],
                                "run_id": entry["run_id"],
                                "mode": mode,
                                "n_target": len(target_plan.sample_ids),
                                **metrics,
                            }
                        )
                    assert baseline_predictions is not None
                    for mode in MODES[1:]:
                        aligned = _align_target_batch(
                            target_batch.features,
                            target_batch.feature_masks,
                            result.normalizer,
                            mode,
                        )
                        normalized = apply_normalizer(
                            aligned,
                            result.normalizer,
                            feature_mask=target_batch.feature_masks,
                        )
                        predictions = predict_classes(
                            result.model,
                            normalized,
                            feature_mask=target_batch.feature_masks,
                        ).cpu()
                        changed = predictions != baseline_predictions
                        changed_true = y_true[changed]
                        changed_pred = predictions[changed]
                        changed_base = baseline_predictions[changed]
                        fixed = int((changed_pred == changed_true).sum().item())
                        hurt = int((changed_base == changed_true).sum().item())
                        change_rows.append(
                            {
                                "seed": seed,
                                "pack": pack,
                                "direction": direction,
                                "model": entry["model"],
                                "variant": entry["variant"],
                                "mode": mode,
                                "n_changed": int(changed.sum().item()),
                                "n_fixed": fixed,
                                "n_hurt": hurt,
                                "delta_correct": fixed - hurt,
                            }
                        )
    # Sort deterministically for easier inspection.
    result_rows.sort(key=lambda row: (row["pack"], row["direction"], row["model"], row["variant"], row["seed"], MODES.index(row["mode"])))
    change_rows.sort(key=lambda row: (row["pack"], row["direction"], row["model"], row["variant"], row["seed"], MODES.index(row["mode"])))
    _write_csv(out / "target_alignment_results.csv", result_rows)
    _write_csv(out / "target_alignment_prediction_changes.csv", change_rows)

    # Seed summary per context/mode.
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in result_rows:
        grouped[(row["pack"], row["direction"], row["model"], row["variant"], row["mode"])].append(row)
    baseline_ba = {
        key: float(np.mean([row["balanced_accuracy"] for row in values]))
        for key, values in grouped.items() if key[4] == "baseline"
    }
    baseline_by_seed = {
        (row["pack"], row["direction"], row["model"], row["variant"], int(row["seed"])): float(row["balanced_accuracy"])
        for row in result_rows if row["mode"] == "baseline"
    }
    baseline_f1 = {
        key: float(np.mean([row["macro_f1"] for row in values]))
        for key, values in grouped.items() if key[4] == "baseline"
    }
    summary_rows: list[dict[str, Any]] = []
    recall_summary_rows: list[dict[str, Any]] = []
    for (pack, direction, model, variant, mode), values in sorted(grouped.items()):
        bas_f1 = baseline_f1[(pack, direction, model, variant, "baseline")]
        ba_values = np.array([row["balanced_accuracy"] for row in values], dtype=float)
        f1_values = np.array([row["macro_f1"] for row in values], dtype=float)
        if mode == "baseline":
            deltas = np.zeros_like(ba_values)
        else:
            baseline_seed_values = np.array(
                [
                    baseline_by_seed[(pack, direction, model, variant, int(row["seed"]))]
                    for row in values
                ],
                dtype=float,
            )
            deltas = ba_values - baseline_seed_values
        summary_rows.append(
            {
                "pack": pack,
                "direction": direction,
                "model": model,
                "variant": variant,
                "mode": mode,
                "n_seeds": len(values),
                "balanced_accuracy_mean": round(float(ba_values.mean()), 6),
                "balanced_accuracy_std": round(float(ba_values.std(ddof=0)), 6),
                "balanced_accuracy_min": round(float(ba_values.min()), 6),
                "balanced_accuracy_max": round(float(ba_values.max()), 6),
                "macro_f1_mean": round(float(f1_values.mean()), 6),
                "macro_f1_std": round(float(f1_values.std(ddof=0)), 6),
                "delta_ba_vs_baseline_mean": round(float(deltas.mean()), 6),
                "delta_ba_std": round(float(deltas.std(ddof=0)), 6),
                "seeds_improved": int((deltas > 1e-9).sum()),
                "seeds_tied": int((np.abs(deltas) <= 1e-9).sum()),
                "seeds_worsened": int((deltas < -1e-9).sum()),
                "delta_macro_f1_mean": round(float(f1_values.mean() - bas_f1), 6),
            }
        )
        recall_matrix = np.array([row["per_class_recall"] for row in values], dtype=float)
        for class_index, class_name in enumerate(CLASS_NAMES):
            recall_summary_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "model": model,
                    "variant": variant,
                    "mode": mode,
                    "class": class_name,
                    "n_seeds": len(values),
                    "recall_mean": round(float(recall_matrix[:, class_index].mean()), 6),
                    "recall_std": round(float(recall_matrix[:, class_index].std(ddof=0)), 6),
                }
            )
    _write_csv(out / "target_alignment_seed_summary.csv", summary_rows)
    _write_csv(out / "target_alignment_class_recall_summary.csv", recall_summary_rows)

    # Report.
    lines: list[str] = []
    lines.append("# Unsupervised target-batch alignment diagnostic (separate mode, NOT strict zero-shot)\n")
    lines.append("## Protocol\n")
    lines.append(
        "- Saved source-only-trained checkpoints (MLP/CNN, primary paired/source-only, 3 seeds, both directions, all 4 Packs) are applied to paired target TEST without refitting.\n"
        "- `baseline` = source normalizer + checkpoint (strict zero-shot inference).\n"
        "- `mean` = subtract per-channel target-batch mean, add source normalizer mean, then source normalizer (uses unlabeled target batch features).\n"
        "- `zscore` = standardize each channel by target-batch mean/std and map to source normalizer mean/std; equivalent to target-batch per-channel standardization (uses unlabeled target batch features).\n"
        "- `std_only` = diagnostic variant replacing target variation around source mean by target std; reported for completeness, not recommended.\n"
        "- Target labels are used only after predictions for metrics. No target label, pseudo-label, optimizer step or model fit is used in alignment.\n"
        "- **This is transductive unsupervised target adaptation, not strict zero-shot, and requires organizer permission and an unlabeled target batch at inference.** It must not be mixed into strict-zero-shot claims.\n"
    )
    lines.append("## Results\n")
    primary_mode_summary = [
        row for row in summary_rows
        if row["variant"] == "primary_paired" and row["mode"] in ("baseline", "mean", "zscore")
    ]
    lines.append(
        "The table below aggregates the mean over all 8 Pack×direction contexts (MLP and CNN separately) for primary paired; "
        "per-context results and seed variability are in `target_alignment_seed_summary.csv`.\n\n"
    )
    lines.append("| Model | Mode | Mean BA | Mean macro F1 | Mean delta BA vs baseline | Contexts improved (of 8) |\n")
    lines.append("|---|---|---:|---:|---:|---:|\n")
    for model in sorted({row["model"] for row in primary_mode_summary}):
        baseline_rows = [
            row for row in primary_mode_summary if row["model"] == model and row["mode"] == "baseline"
        ]
        baseline_map = {(row["pack"], row["direction"]): row for row in baseline_rows}
        for mode in ("baseline", "mean", "zscore"):
            rows = [
                row for row in primary_mode_summary if row["model"] == model and row["mode"] == mode
            ]
            if not rows:
                continue
            mean_ba = float(np.mean([row["balanced_accuracy_mean"] for row in rows]))
            mean_f1 = float(np.mean([row["macro_f1_mean"] for row in rows]))
            deltas = []
            improved = 0
            for row in rows:
                base = baseline_map[(row["pack"], row["direction"])]
                delta = row["balanced_accuracy_mean"] - base["balanced_accuracy_mean"]
                deltas.append(delta)
                if delta > 1e-9:
                    improved += 1
            lines.append(
                f"| {model} | {mode} | {mean_ba:.4f} | {mean_f1:.4f} | {np.mean(deltas):+.4f} | {improved}/8 |\n"
            )
    lines.append("\n### Per-context primary paired BA (mean over seeds; baseline → zscore)\n\n")
    lines.append("| Pack | Direction | MLP baseline | MLP zscore | CNN baseline | CNN zscore |\n")
    lines.append("|---|---|---:|---:|---:|---:|\n")
    lookup = {
        (row["pack"], row["direction"], row["model"], row["mode"]): row["balanced_accuracy_mean"]
        for row in summary_rows if row["variant"] == "primary_paired"
    }
    for pack in PACKS:
        for source_sensor, target_sensor in DIRECTIONS:
            direction = f"{source_sensor}_to_{target_sensor}"
            mlp = "mask_aware_mlp_7000_128_64_7_gelu"
            cnn = "cnn1d_70_32_16_7_gelu"
            lines.append(
                f"| {pack} | {direction} | {lookup[(pack,direction,mlp,'baseline')]:.4f} | "
                f"{lookup[(pack,direction,mlp,'zscore')]:.4f} | {lookup[(pack,direction,cnn,'baseline')]:.4f} | "
                f"{lookup[(pack,direction,cnn,'zscore')]:.4f} |\n"
            )
    lines.append("\n### Prediction-change decomposition (all seeds, primary paired)\n\n")
    lines.append(
        "`target_alignment_prediction_changes.csv` reports how many predictions changed and how many changed to correct (`n_fixed`) vs away from correct (`n_hurt`). "
        "A positive `delta_correct` means the alignment repaired more samples than it broke.\n\n"
    )
    lines.append("## Interpretation and limits\n")
    lines.append(
        "- Target-batch mean/std alignment is effective where target class structure exists but sensor gain/offset differs (e.g. several Pack_1/Pack_3 contexts and the Pack_2 B→A collapse); "
        "it can hurt when target class separability is already weak (for example Pack_2 A→B MLP/CNN) because statistical matching cannot create class information.\n"
        "- The method uses the unlabeled target TEST batch as a batch. For single new measurements the batch statistics are unavailable; a target-side calibration set or organizer-approved unlabeled data would be required.\n"
        "- Because this is transductive adaptation, its metrics must be reported separately from strict zero-shot; no strict-zero-shot claim is changed by these numbers.\n"
    )
    (out / "target_alignment_report.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(out), "rows": len(result_rows), "summary_rows": len(summary_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
