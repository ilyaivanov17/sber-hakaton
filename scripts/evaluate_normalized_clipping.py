#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict label-free screen: clip source-normalized signal inputs to +/-k sigma.

Inference-only transform with fixed k from source normalization; no target fit.
Evaluated on saved seed-42 checkpoints; target labels used only post-hoc for BA.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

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

CHECKPOINT_DIR = PROJECT_ROOT / "data" / "processed" / "p4_transfer_checkpoints_20261221"
CACHE_ROOT = PROJECT_ROOT / "data" / "processed"
CLIPS = (1.0, 2.0, 3.0, 5.0, 10.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory.")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    entries = json.loads((CHECKPOINT_DIR / "checkpoint_manifest.json").read_text(encoding="utf-8"))["checkpoints"]
    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in entries:
        pack = entry["pack"]
        metadata = read_training_checkpoint_metadata(CHECKPOINT_DIR / entry["checkpoint_file"])
        result = load_training_checkpoint(
            CHECKPOINT_DIR / entry["checkpoint_file"],
            expected_pack=metadata["pack"],
            expected_class_order=tuple(metadata["class_order"]),
            expected_sensor=metadata["sensor"],
            expected_preprocessing_version=metadata["preprocessing_version"],
            device="cpu",
        )
        if pack not in cache:
            cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
            feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
            batch_cache: dict[str, Any] = {}
            for source_sensor, target_sensor in (("A", "B"), ("B", "A")):
                plan = build_paired_transfer_plan(
                    feature_rows,
                    pack=pack,
                    source_sensor=source_sensor,
                    target_sensor=target_sensor,
                    expected_preprocessing_version=metadata["preprocessing_version"],
                )
                batch_cache[f"{source_sensor}_{target_sensor}"] = (
                    plan,
                    load_paired_target_test_batch(cache_dir, feature_rows, plan),
                )
            cache[pack] = batch_cache
        plan, batch = cache[pack][f"{entry['source_sensor']}_{entry['target_sensor']}"]
        y_true = torch.tensor(
            [metadata["class_order"].index(label) for label in plan.source_class_labels],
            dtype=torch.long,
        )
        normalized = apply_normalizer(batch.features, result.normalizer, feature_mask=batch.feature_masks)
        for mode in ("baseline",) + tuple(f"clip_{int(clip)}" for clip in CLIPS):
            if mode == "baseline":
                clipped = normalized
            else:
                limit = float(mode.split("_")[1])
                clipped = normalized.clone()
                for row in SIGNAL_ROWS:
                    clipped[:, row, :] = torch.clamp(clipped[:, row, :], -limit, limit)
            predictions = predict_classes(result.model, clipped, feature_mask=batch.feature_masks).cpu()
            metrics = compute_classification_metrics(y_true, predictions)
            precision = metrics.per_class_precision.double()
            recall = metrics.per_class_recall.double()
            f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
            support = metrics.confusion_matrix.sum(dim=1).double()
            weights = support / support.sum()
            rows.append(
                {
                    "pack": pack,
                    "direction": entry["direction"],
                    "model": entry["model"],
                    "variant": entry["variant"],
                    "mode": mode,
                    "n_target": len(plan.sample_ids),
                    "balanced_accuracy": round(float(metrics.balanced_accuracy), 6),
                    "macro_f1": round(float(f1.mean()), 6),
                    "weighted_f1": round(float((f1 * weights).sum()), 6),
                    "per_class_recall": json.dumps([round(float(value), 6) for value in recall.tolist()]),
                }
            )
    with (out / "normalized_clipping_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"out": str(out), "rows": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
