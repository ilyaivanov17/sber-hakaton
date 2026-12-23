#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 follow-up ADC ablation: exclude_points vs clip on Pack_2 / Pack_4.

Compares the existing clip caches/transfer reports with the diagnostic
exclude_points caches/transfer runs on identical eligible cohorts, seeds and
models. Reports cache support/temperature coverage, class separability,
BA/per-class metrics and confusion matrices; no production change.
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

from src.torch_native.contracts import CLASS_NAMES, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS  # noqa: E402
from src.torch_native.io import load_sensor_feature_record, read_feature_manifest  # noqa: E402

PACKS = ("Pack_2", "Pack_4")
SENSORS = ("A", "B")
MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
CLIP_SEED_REPORTS = {
    42: PROJECT_ROOT / "reports" / "competition_transfer_7class_eval_20261220",
    43: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed43_20261221",
    44: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed44_20261221",
}


def _metrics(entries: list[tuple[str, str]]) -> dict[str, Any]:
    index = {name: i for i, name in enumerate(CLASS_NAMES)}
    matrix = np.zeros((7, 7), dtype=np.int64)
    for true_label, predicted_label in entries:
        matrix[index[true_label], index[predicted_label]] += 1
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(7), where=support > 0)
    precision = np.divide(np.diag(matrix), predicted, out=np.zeros(7), where=predicted > 0)
    f1 = np.array([0.0 if p + r == 0 else 2 * p * r / (p + r) for p, r in zip(precision, recall)])
    weights = support / max(1, support.sum())
    return {
        "balanced_accuracy": round(float(recall.mean()), 6),
        "macro_f1": round(float(f1.mean()), 6),
        "weighted_f1": round(float((f1 * weights).sum()), 6),
        "per_class_recall": [round(float(value), 6) for value in recall],
        "per_class_precision": [round(float(value), 6) for value in precision],
        "per_class_f1": [round(float(value), 6) for value in f1],
        "per_class_support": [int(value) for value in support],
        "confusion_matrix": matrix.tolist(),
    }


def _load_cache(cache_dir: Path, feature_rows: list[dict[str, str]], sensor: str) -> tuple[torch.Tensor, torch.Tensor]:
    features = []
    masks = []
    for row in feature_rows:
        x, m = load_sensor_feature_record(cache_dir, row, sensor)
        features.append(x)
        masks.append(m)
    return torch.stack(features), torch.stack(masks)


def _separability(
    features: torch.Tensor,
    masks: torch.Tensor,
    labels: list[str],
    pack: str,
    sensor: str,
    cache_kind: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    x = features.numpy()
    m = masks.numpy()
    signal = np.stack(
        (x[:, list(COOLING_SIGNAL_ROWS)], x[:, list(HEATING_SIGNAL_ROWS)]), axis=1
    )  # [N,2,17,100]
    class_groups = {name: np.where(np.asarray(labels) == name)[0] for name in CLASS_NAMES}
    separability_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    for direction, direction_name in enumerate(("cooling", "heating")):
        for channel in range(17):
            valid = m[:, direction, channel, :]
            counts = valid.sum(axis=1)
            sums = (signal[:, direction, channel, :] * valid).sum(axis=1)
            means = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)
            groups = [means[class_groups[name]] for name in CLASS_NAMES]
            groups = [group[np.isfinite(group)] for group in groups]
            if all(group.size == 0 for group in groups):
                continue
            all_values = np.concatenate([group for group in groups if group.size]) if any(group.size for group in groups) else np.array([])
            if all_values.size:
                grand = float(all_values.mean())
                ss_total = float(((all_values - grand) ** 2).sum())
                ss_between = float(sum(group.size * (group.mean() - grand) ** 2 for group in groups if group.size))
                eta = round(ss_between / ss_total, 6) if ss_total > 0 else 0.0
            else:
                eta = None
            separability_rows.append(
                {
                    "pack": pack,
                    "sensor": sensor,
                    "cache_kind": cache_kind,
                    "direction": direction_name,
                    "channel": f"R{channel + 1}",
                    "n_samples_with_support": int((counts > 0).sum()),
                    "support_fraction_mean": round(float(valid.mean()), 6),
                    "eta_squared": eta,
                }
            )
    # class/sensor support fractions (all channels/directions)
    for class_name in CLASS_NAMES:
        indices = class_groups[class_name]
        support_rows.append(
            {
                "pack": pack,
                "sensor": sensor,
                "cache_kind": cache_kind,
                "class": class_name,
                "n_samples": int(len(indices)),
                "m_feature_coverage_mean": round(float(m[indices].mean()), 6),
                "temperature_support_mean": round(
                    float(
                        (
                            (x[indices, 17, :] > 0.5).mean()
                            + (x[indices, 35, :] > 0.5).mean()
                        )
                        / 2.0
                    ),
                    6,
                ),
            }
        )
    return separability_rows, support_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-cache-template", default="data/processed/pt004_7class_{pack}_20261220")
    parser.add_argument("--exclude-cache", default="data/processed/p7_adc_exclude_Pack2_Pack4_20261221")
    parser.add_argument(
        "--exclude-report-template",
        default="reports/p7_followup_adc_inference_20261221/adc_exclude_eval_seed{seed}",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)

    # 1. Cache support and separability comparison on identical cohorts.
    separability_rows: list[dict[str, Any]] = []
    support_class_rows: list[dict[str, Any]] = []
    support_summary_rows: list[dict[str, Any]] = []
    cache_rows_by_kind: dict[tuple[str, str], list[dict[str, str]]] = {}
    for pack in args.packs:
        clip_cache = Path(args.clip_cache_template.format(pack=pack))
        exclude_cache = Path(args.exclude_cache)
        clip_feature_rows = read_feature_manifest(clip_cache / "feature_manifest.csv")
        exclude_feature_rows = read_feature_manifest(exclude_cache / "feature_manifest.csv")
        clip_by_id = {row["sample_id"]: row for row in clip_feature_rows}
        exclude_by_id = {
            row["sample_id"]: row for row in exclude_feature_rows if row["pack"] == pack
        }
        if set(clip_by_id) != set(exclude_by_id):
            raise ValueError(f"clip/exclude cohort mismatch for {pack}.")
        feature_rows = [clip_by_id[sample_id] for sample_id in sorted(clip_by_id)]
        labels = [row["class_label"].split("::", 1)[1] for row in feature_rows]
        cache_rows_by_kind[(pack, "clip")] = feature_rows
        cache_rows_by_kind[(pack, "exclude")] = [exclude_by_id[row["sample_id"]] for row in feature_rows]
        for sensor in SENSORS:
            loaded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for cache_kind, cache_dir, rows in (
                ("clip", clip_cache, cache_rows_by_kind[(pack, "clip")]),
                ("exclude", exclude_cache, cache_rows_by_kind[(pack, "exclude")]),
            ):
                features, masks = _load_cache(cache_dir, rows, sensor)
                loaded[cache_kind] = (features, masks)
                sep, support = _separability(features, masks, labels, pack, sensor, cache_kind)
                separability_rows.extend(sep)
                support_class_rows.extend(support)
                x = features.numpy()
                m = masks.numpy()
                active = sorted(
                    {
                        f"R{channel + 1}"
                        for direction in range(2)
                        for channel in range(17)
                        if bool((m[:, direction, channel, :].sum() > 0))
                    }
                )
                summary = {
                    "pack": pack,
                    "sensor": sensor,
                    "cache_kind": cache_kind,
                    "n_samples": len(rows),
                    "m_feature_coverage_mean": round(float(m.mean()), 6),
                    "m_feature_coverage_median": round(float(np.median(m.mean(axis=(1, 2, 3)))), 6),
                    "cooling_temperature_support_mean": round(float((x[:, 17, :] > 0.5).mean()), 6),
                    "heating_temperature_support_mean": round(float((x[:, 35, :] > 0.5).mean()), 6),
                    "active_channels": ";".join(active),
                    "n_active_channels": len(active),
                }
                if len(loaded) == 2:
                    other = loaded["exclude" if cache_kind == "clip" else "clip"]
                    common_temp = (
                        (x[:, 17, :] > 0.5) & (other[0].numpy()[:, 17, :] > 0.5)
                    ).mean() + (
                        (x[:, 35, :] > 0.5) & (other[0].numpy()[:, 35, :] > 0.5)
                    ).mean()
                    summary["paired_common_temperature_support_vs_other"] = round(float(common_temp / 2.0), 6)
                support_summary_rows.append(summary)

    # 2. Transfer metrics: clip reports vs exclude reports on the same cohorts.
    clip_predictions: dict[tuple[int, str], dict[str, tuple[str, str]]] = {}
    exclude_predictions: dict[tuple[int, str], dict[str, tuple[str, str]]] = {}
    for seed in args.seeds:
        clip_dir = CLIP_SEED_REPORTS[seed]
        exclude_dir = Path(args.exclude_report_template.format(seed=seed))
        for cache_kind, report_dir, storage in (
            ("clip", clip_dir, clip_predictions),
            ("exclude", exclude_dir, exclude_predictions),
        ):
            prediction_path = report_dir / "transfer_predictions.csv"
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            for row in csv.DictReader(prediction_path.open("r", encoding="utf-8-sig", newline="")):
                if row["pack"] not in args.packs or row["variant"] != "primary_paired":
                    continue
                storage.setdefault((seed, row["run_id"]), {})[row["sample_id"]] = (
                    row["true_class"].split("::", 1)[1],
                    row["predicted_class"].split("::", 1)[1],
                )
    clip_contexts = {
        (run_id.split("_A_to_")[0] if "_A_to_" in run_id else run_id.split("_B_to_")[0], run_id)
        for (seed, run_id) in clip_predictions
    }
    run_rows: list[dict[str, Any]] = []
    context_summary: dict[tuple[int, str, str, str, str], dict[str, Any]] = {}
    class_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        for (stored_seed, run_id), clip_map in sorted(clip_predictions.items()):
            if stored_seed != seed:
                continue
            exclude_map = exclude_predictions.get((seed, run_id))
            if exclude_map is None:
                raise ValueError(f"Missing exclude predictions for seed {seed} {run_id}.")
            if set(clip_map) != set(exclude_map):
                raise ValueError(f"clip/exclude sample-ID mismatch for seed {seed} {run_id}.")
            for sample_id in clip_map:
                if clip_map[sample_id][0] != exclude_map[sample_id][0]:
                    raise ValueError("clip/exclude true-label mismatch.")
            rows = list(csv.DictReader(
                (CLIP_SEED_REPORTS[seed] / "transfer_predictions.csv").open(
                    "r", encoding="utf-8-sig", newline=""
                )
            ))
            run_row = next(row for row in rows if row["run_id"] == run_id)
            pack, direction, model = run_row["pack"], run_row["direction"], run_row["model"]
            if pack not in args.packs or model not in MODELS:
                continue
            for cache_kind, mapping in (("clip", clip_map), ("exclude", exclude_map)):
                entries = [mapping[sample_id] for sample_id in sorted(mapping)]
                metrics = _metrics(entries)
                run_rows.append(
                    {
                        "seed": seed,
                        "pack": pack,
                        "direction": direction,
                        "model": model,
                        "variant": "primary_paired",
                        "cache_kind": cache_kind,
                        "n_eval": len(entries),
                        "balanced_accuracy": metrics["balanced_accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "weighted_f1": metrics["weighted_f1"],
                        "air_recall": metrics["per_class_recall"][CLASS_NAMES.index("air")],
                        "air_pred_share": round(
                            sum(1 for _, predicted in entries if predicted == "air") / len(entries), 6
                        ),
                        "per_class_recall": json.dumps(metrics["per_class_recall"]),
                        "per_class_precision": json.dumps(metrics["per_class_precision"]),
                        "per_class_f1": json.dumps(metrics["per_class_f1"]),
                        "per_class_support": json.dumps(metrics["per_class_support"]),
                        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                    }
                )
                key = (seed, run_id)
            # Paired context summary over seeds.
    # Aggregate clip/exclude per seed/context and per-context means.
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["pack"], row["direction"], row["model"], row["cache_kind"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for (pack, direction, model), _ in []:
        pass
    contexts = sorted({(row["pack"], row["direction"], row["model"]) for row in run_rows})
    for pack, direction, model in contexts:
        clip_values = [row for row in run_rows if (row["pack"], row["direction"], row["model"], row["cache_kind"]) == (pack, direction, model, "clip")]
        ex_values = [row for row in run_rows if (row["pack"], row["direction"], row["model"], row["cache_kind"]) == (pack, direction, model, "exclude")]
        if not clip_values or not ex_values:
            continue
        clip_ba = np.array([row["balanced_accuracy"] for row in clip_values])
        ex_ba = np.array([row["balanced_accuracy"] for row in ex_values])
        deltas = ex_ba - clip_ba
        summary_rows.append(
            {
                "pack": pack,
                "direction": direction,
                "model": model,
                "n_seeds": len(clip_values),
                "clip_BA_mean": round(float(clip_ba.mean()), 6),
                "exclude_BA_mean": round(float(ex_ba.mean()), 6),
                "delta_BA_mean": round(float(deltas.mean()), 6),
                "delta_BA_std": round(float(deltas.std(ddof=0)), 6),
                "seeds_improved": int((deltas > 1e-9).sum()),
                "seeds_worsened": int((deltas < -1e-9).sum()),
                "clip_macroF1_mean": round(float(np.mean([row["macro_f1"] for row in clip_values])), 6),
                "exclude_macroF1_mean": round(float(np.mean([row["macro_f1"] for row in ex_values])), 6),
                "clip_air_recall_mean": round(float(np.mean([row["air_recall"] for row in clip_values])), 6),
                "exclude_air_recall_mean": round(float(np.mean([row["air_recall"] for row in ex_values])), 6),
            }
        )
        for class_index, class_name in enumerate(CLASS_NAMES):
            clip_recall = np.mean([json.loads(row["per_class_recall"])[class_index] for row in clip_values])
            ex_recall = np.mean([json.loads(row["per_class_recall"])[class_index] for row in ex_values])
            class_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "model": model,
                    "class": class_name,
                    "clip_recall_mean": round(float(clip_recall), 6),
                    "exclude_recall_mean": round(float(ex_recall), 6),
                    "delta_recall_mean": round(float(ex_recall - clip_recall), 6),
                }
            )

    def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write_csv("cache_separability_clip_vs_exclude.csv", separability_rows)
    write_csv("cache_support_by_class.csv", support_class_rows)
    write_csv("cache_support_summary.csv", support_summary_rows)
    write_csv("adc_ablation_run_metrics.csv", run_rows)
    write_csv("adc_ablation_summary.csv", summary_rows)
    write_csv("adc_ablation_class_recall.csv", class_rows)
    (out / "adc_ablation_metadata.json").write_text(
        json.dumps(
            {
                "packs": args.packs,
                "seeds": args.seeds,
                "models": MODELS,
                "clip_cache_template": args.clip_cache_template,
                "exclude_cache": args.exclude_cache,
                "exclude_report_template": args.exclude_report_template,
                "note": "Diagnostic ablation only; production cache/config unchanged.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "run_rows": len(run_rows), "summary_rows": len(summary_rows), "separability_rows": len(separability_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
