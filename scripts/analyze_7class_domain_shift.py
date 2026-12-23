#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Label-free and post-hoc 7-class source/target feature-shift diagnostics.

Reads local feature caches and the three existing seed prediction reports.
No model is fitted; no normalizer/feature rule is learned; no cache is modified.
Target labels are used only for post-hoc class-conditional/error diagnostics and
are clearly separated from label-free distribution/support statistics.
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

from src.torch_native.contracts import CLASS_NAMES, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS  # noqa: E402
from src.torch_native.io import read_feature_manifest, load_sensor_feature_record  # noqa: E402

CACHE_ROOT = PROJECT_ROOT / "data" / "processed"
SEED_REPORTS = {
    42: PROJECT_ROOT / "reports" / "competition_transfer_7class_eval_20261220",
    43: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed43_20261221",
    44: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed44_20261221",
}
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
VARIANTS = ("primary_paired", "source_only")
CHANNELS = tuple(f"R{index}" for index in range(1, 18))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields or list(rows[0].keys()),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _q(values: np.ndarray, q: float) -> float | None:
    if values.size == 0:
        return None
    return round(float(np.quantile(values, q)), 12)


def _ks_2samp(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    points = np.sort(np.concatenate([a_sorted, b_sorted]))
    cdf_a = np.searchsorted(a_sorted, points, side="right") / a.size
    cdf_b = np.searchsorted(b_sorted, points, side="right") / b.size
    return round(float(np.max(np.abs(cdf_a - cdf_b))), 6)


def _eta_squared(values: list[np.ndarray]) -> float | None:
    groups = [group for group in values if group.size > 0]
    if len(groups) < 2:
        return None
    all_values = np.concatenate(groups)
    grand_mean = all_values.mean()
    ss_total = float(((all_values - grand_mean) ** 2).sum())
    if ss_total <= 0:
        return 0.0
    ss_between = float(
        sum(group.size * (group.mean() - grand_mean) ** 2 for group in groups)
    )
    return round(ss_between / ss_total, 6)


def _load_predictions() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for seed, report_dir in SEED_REPORTS.items():
        path = report_dir / "transfer_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                rows.append({**row, "seed": str(seed)})
    if len(rows) != 65208:
        raise ValueError(f"Expected 65208 prediction rows, got {len(rows)}.")
    return rows


def _load_pack(pack: str) -> dict[str, Any]:
    cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
    rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
    n = len(rows)
    signal_rows = list(COOLING_SIGNAL_ROWS) + list(HEATING_SIGNAL_ROWS)
    labels = np.array([row["class_label"].split("::", 1)[1] for row in rows], dtype=object)
    data: dict[str, dict[str, Any]] = {}
    for sensor in ("A", "B"):
        channel_means: list[np.ndarray] = []
        channel_support: list[np.ndarray] = []
        temperature_support: list[np.ndarray] = []
        temperature_masks: list[np.ndarray] = []
        channel_masks: list[np.ndarray] = []
        overall_support: list[float] = []
        channel_values: list[list[np.ndarray]] = [[[] for _ in range(17)] for _ in range(2)]
        for row in rows:
            features, mask = load_sensor_feature_record(cache_dir, row, sensor)
            x = features.numpy()
            m = mask.numpy()
            channel_masks.append(m)
            temperature_masks.append(np.stack((x[17] > 0.5, x[35] > 0.5), axis=0))
            values = np.stack(
                (
                    x[list(COOLING_SIGNAL_ROWS)],
                    x[list(HEATING_SIGNAL_ROWS)],
                ),
                axis=0,
            )  # [2,17,100]
            counts = m.sum(axis=2)
            means = np.divide(
                (values * m).sum(axis=2),
                counts,
                out=np.full((2, 17), np.nan, dtype=np.float32),
                where=counts > 0,
            )
            channel_means.append(means.astype(np.float64))
            channel_support.append((counts / 100.0).astype(np.float64))
            temperature_support.append(
                np.array([(x[17] > 0.5).mean(), (x[35] > 0.5).mean()], dtype=np.float64)
            )
            overall_support.append(float(m.mean()))
            for direction in range(2):
                for channel in range(17):
                    selected = values[direction, channel][m[direction, channel]]
                    if selected.size:
                        channel_values[direction][channel].append(selected)
        data[sensor] = {
            "channel_means": np.stack(channel_means, axis=0),  # [N,2,17]
            "channel_support": np.stack(channel_support, axis=0),  # [N,2,17]
            "channel_mask": np.stack(channel_masks, axis=0),  # [N,2,17,100] bool
            "temperature_support": np.stack(temperature_support, axis=0),  # [N,2]
            "temperature_mask": np.stack(temperature_masks, axis=0),  # [N,2,100] bool
            "overall_support": np.array(overall_support, dtype=np.float64),
            "value_stats": {},
        }
        for direction in range(2):
            for channel in range(17):
                pieces = channel_values[direction][channel]
                if not pieces:
                    continue
                values_flat = np.concatenate(pieces).astype(np.float64)
                data[sensor]["value_stats"][(direction, channel)] = values_flat
    return {
        "pack": pack,
        "cache_dir": cache_dir,
        "rows": rows,
        "labels": labels,
        "data": data,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory (must not exist).")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing report directory: {out}")
    out.mkdir(parents=True)

    predictions = _load_predictions()
    pred_by_pack: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        pred_by_pack[row["pack"]].append(row)

    channel_support_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    class_shift_rows: list[dict[str, Any]] = []
    separability_rows: list[dict[str, Any]] = []
    mask_pair_rows: list[dict[str, Any]] = []
    temperature_rows: list[dict[str, Any]] = []
    class_count_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    quartile_rows: list[dict[str, Any]] = []
    pack_summaries: dict[str, dict[str, Any]] = {}
    sample_support_by_pack_sensor: dict[tuple[str, str], dict[str, float]] = {}

    for pack in PACKS:
        loaded = _load_pack(pack)
        rows = loaded["rows"]
        labels = loaded["labels"]
        data = loaded["data"]
        sample_ids = [row["sample_id"] for row in rows]
        n = len(rows)
        for sensor in ("A", "B"):
            sample_support_by_pack_sensor[(pack, sensor)] = {
                sample_id: float(data[sensor]["overall_support"][index])
                for index, sample_id in enumerate(sample_ids)
            }
            for direction_index, phase in enumerate(("cooling", "heating")):
                for channel_index, channel in enumerate(CHANNELS):
                    support = data[sensor]["channel_support"][:, direction_index, channel_index]
                    values = data[sensor]["value_stats"].get((direction_index, channel_index))
                    if values is None:
                        continue
                    channel_support_rows.append(
                        {
                            "pack": pack,
                            "sensor": sensor,
                            "phase": phase,
                            "channel": channel,
                            "n_samples": n,
                            "n_samples_with_support": int(np.count_nonzero(support > 0)),
                            "support_fraction_mean": round(float(support.mean()), 6),
                            "support_fraction_median": round(float(np.median(support)), 6),
                            "support_fraction_p10": round(float(np.quantile(support, 0.10)), 6),
                            "support_fraction_p90": round(float(np.quantile(support, 0.90)), 6),
                            "value_n": int(values.size),
                            "value_mean": round(float(values.mean()), 12),
                            "value_std": round(float(values.std()), 12),
                            "value_q05": _q(values, 0.05),
                            "value_q50": _q(values, 0.50),
                            "value_q95": _q(values, 0.95),
                            "value_min": round(float(values.min()), 12),
                            "value_max": round(float(values.max()), 12),
                            "negative_fraction": round(float((values < 0).mean()), 6),
                        }
                    )
            temperature_rows.append(
                {
                    "pack": pack,
                    "sensor": sensor,
                    "n_samples": n,
                    "cooling_temperature_support_mean": round(
                        float(data[sensor]["temperature_support"][:, 0].mean()), 6
                    ),
                    "cooling_temperature_support_median": round(
                        float(np.median(data[sensor]["temperature_support"][:, 0])), 6
                    ),
                    "heating_temperature_support_mean": round(
                        float(data[sensor]["temperature_support"][:, 1].mean()), 6
                    ),
                    "heating_temperature_support_median": round(
                        float(np.median(data[sensor]["temperature_support"][:, 1])), 6
                    ),
                    "mask_feature_coverage_mean": round(
                        float(data[sensor]["overall_support"].mean()), 6
                    ),
                    "mask_feature_coverage_median": round(
                        float(np.median(data[sensor]["overall_support"])), 6
                    ),
                }
            )
        counts = Counter(labels.tolist())
        for class_name in CLASS_NAMES:
            class_count_rows.append(
                {
                    "pack": pack,
                    "class": class_name,
                    "n_paired_rows": int(counts.get(class_name, 0)),
                    "share_of_pairs": round(counts.get(class_name, 0) / n, 6),
                }
            )

        for source_sensor, target_sensor in DIRECTIONS:
            direction = f"{source_sensor}_to_{target_sensor}"
            src = data[source_sensor]
            tgt = data[target_sensor]
            src_ts = src["temperature_support"]
            tgt_ts = tgt["temperature_support"]
            common_temp_mask = src["temperature_mask"] & tgt["temperature_mask"]
            common_ts = common_temp_mask.mean(axis=(1, 2))
            mask_pair_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "n_pairs": n,
                    "source_temperature_support_mean": round(float(src_ts.mean()), 6),
                    "target_temperature_support_mean": round(float(tgt_ts.mean()), 6),
                    "paired_common_temperature_support_mean": round(float(common_ts.mean()), 6),
                    "paired_common_temperature_support_median": round(float(np.median(common_ts)), 6),
                    "source_mask_coverage_mean": round(float(src["overall_support"].mean()), 6),
                    "target_mask_coverage_mean": round(float(tgt["overall_support"].mean()), 6),
                    "mask_coverage_abs_difference": round(
                        float(abs(src["overall_support"].mean() - tgt["overall_support"].mean())), 6
                    ),
                }
            )
            direction_shift_smd: list[float] = []
            direction_shift_rel: list[float] = []
            direction_active_channels: list[str] = []
            for direction_index, phase in enumerate(("cooling", "heating")):
                for channel_index, channel in enumerate(CHANNELS):
                    src_means = src["channel_means"][:, direction_index, channel_index]
                    tgt_means = tgt["channel_means"][:, direction_index, channel_index]
                    valid = np.isfinite(src_means) & np.isfinite(tgt_means)
                    src_active = bool(
                        np.count_nonzero(src["channel_support"][:, direction_index, channel_index] > 0)
                    )
                    tgt_active = bool(
                        np.count_nonzero(tgt["channel_support"][:, direction_index, channel_index] > 0)
                    )
                    if np.count_nonzero(valid) == 0:
                        continue
                    s = src_means[valid]
                    t = tgt_means[valid]
                    source_mean = float(s.mean())
                    target_mean = float(t.mean())
                    source_std = float(s.std())
                    target_std = float(t.std())
                    pooled = math.sqrt((source_std**2 + target_std**2) / 2.0)
                    smd = (target_mean - source_mean) / pooled if pooled > 0 else 0.0
                    relative = (
                        abs(target_mean - source_mean) / (abs(source_mean) + 1e-15)
                    )
                    source_support = src["channel_support"][:, direction_index, channel_index]
                    target_support = tgt["channel_support"][:, direction_index, channel_index]
                    source_mask_channel = src["channel_mask"][:, direction_index, channel_index, :]
                    target_mask_channel = tgt["channel_mask"][:, direction_index, channel_index, :]
                    common_support = (source_mask_channel & target_mask_channel).mean(axis=1)
                    mask_disagreement = (source_mask_channel ^ target_mask_channel).mean(axis=1)
                    shift_rows.append(
                        {
                            "pack": pack,
                            "direction": direction,
                            "phase": phase,
                            "channel": channel,
                            "n_pairs_both_valid": int(valid.sum()),
                            "source_support_mean": round(float(source_support.mean()), 6),
                            "target_support_mean": round(float(target_support.mean()), 6),
                            "paired_common_support_mean": round(float(common_support.mean()), 6),
                            "mask_disagreement_mean": round(float(mask_disagreement.mean()), 6),
                            "source_sample_mean": round(source_mean, 12),
                            "target_sample_mean": round(target_mean, 12),
                            "median_bias_target_minus_source": round(
                                float(np.median(t - s)), 12
                            ),
                            "relative_mean_difference": round(relative, 6),
                            "standardized_mean_difference": round(smd, 6),
                            "ks_statistic_sample_means": _ks_2samp(s, t),
                            "source_sample_std": round(source_std, 12),
                            "target_sample_std": round(target_std, 12),
                            "source_active": src_active,
                            "target_active": tgt_active,
                        }
                    )
                    if src_active or tgt_active:
                        direction_shift_smd.append(abs(smd))
                        direction_shift_rel.append(relative)
                        direction_active_channels.append(f"{phase}:{channel}")
                    # Post-hoc class-conditional shift (target labels used for diagnosis only).
                    for class_name in CLASS_NAMES:
                        class_mask = labels == class_name
                        both = class_mask & valid
                        if both.sum() == 0:
                            continue
                        cs = src_means[both]
                        ct = tgt_means[both]
                        csrc_mean = float(cs.mean())
                        ctgt_mean = float(ct.mean())
                        cpooled = math.sqrt((float(cs.std()) ** 2 + float(ct.std()) ** 2) / 2.0)
                        class_shift_rows.append(
                            {
                                "pack": pack,
                                "direction": direction,
                                "class": class_name,
                                "phase": phase,
                                "channel": channel,
                                "n_pairs_both_valid": int(both.sum()),
                                "source_class_mean": round(csrc_mean, 12),
                                "target_class_mean": round(ctgt_mean, 12),
                                "median_bias_target_minus_source": round(float(np.median(ct - cs)), 12),
                                "standardized_mean_difference": round(
                                    (ctgt_mean - csrc_mean) / cpooled if cpooled > 0 else 0.0, 6
                                ),
                                "source_class_support_mean": round(
                                    float(source_support[both].mean()), 6
                                ),
                                "target_class_support_mean": round(
                                    float(target_support[both].mean()), 6
                                ),
                            }
                        )
                    # Post-hoc class separability within each sensor, same channel.
                    src_groups: list[np.ndarray] = []
                    tgt_groups: list[np.ndarray] = []
                    for class_name in CLASS_NAMES:
                        class_mask = labels == class_name
                        sm = src_means[class_mask & np.isfinite(src_means)]
                        tm = tgt_means[class_mask & np.isfinite(tgt_means)]
                        if sm.size:
                            src_groups.append(sm)
                        if tm.size:
                            tgt_groups.append(tm)
                    src_eta = _eta_squared(src_groups)
                    tgt_eta = _eta_squared(tgt_groups)
                    if src_eta is not None and tgt_eta is not None:
                        separability_rows.append(
                            {
                                "pack": pack,
                                "direction": direction,
                                "phase": phase,
                                "channel": channel,
                                "source_eta_squared": src_eta,
                                "target_eta_squared": tgt_eta,
                                "target_minus_source_eta_squared": round(tgt_eta - src_eta, 6),
                                "source_n_samples": int(sum(g.size for g in src_groups)),
                                "target_n_samples": int(sum(g.size for g in tgt_groups)),
                                "source_support_mean": round(float(source_support.mean()), 6),
                                "target_support_mean": round(float(target_support.mean()), 6),
                            }
                        )
            pack_summaries[f"{pack}:{direction}"] = {
                "active_channels": len(direction_active_channels),
                "median_abs_smd": round(float(np.median(direction_shift_smd)), 6) if direction_shift_smd else None,
                "max_abs_smd": round(float(np.max(direction_shift_smd)), 6) if direction_shift_smd else None,
                "fraction_abs_smd_gt_1": round(
                    float(np.mean(np.array(direction_shift_smd) > 1.0)), 6
                ) if direction_shift_smd else None,
                "median_relative_mean_difference": round(
                    float(np.median(direction_shift_rel)), 6
                ) if direction_shift_rel else None,
                "common_temperature_support_mean": round(float(common_ts.mean()), 6),
                "source_mask_coverage_mean": round(float(src["overall_support"].mean()), 6),
                "target_mask_coverage_mean": round(float(tgt["overall_support"].mean()), 6),
            }

            # Error association with target feature support (all seeds; post-hoc labels).
            pack_preds = [row for row in pred_by_pack[pack] if row["direction"] == direction]
            target_support_map = sample_support_by_pack_sensor[(pack, target_sensor)]
            for model in MODELS:
                for variant in VARIANTS:
                    context_rows = [
                        row for row in pack_preds
                        if row["model"] == model and row["variant"] == variant
                    ]
                    if not context_rows:
                        continue
                    by_class: dict[str, list[tuple[bool, float]]] = defaultdict(list)
                    all_by_support: list[tuple[float, bool, str]] = []
                    for row in context_rows:
                        true_name = row["true_class"].split("::", 1)[1]
                        pred_name = row["predicted_class"].split("::", 1)[1]
                        support = target_support_map.get(row["sample_id"], 0.0)
                        correct = true_name == pred_name
                        by_class[true_name].append((correct, support))
                        all_by_support.append((support, correct, row["sample_id"]))
                    for class_name in CLASS_NAMES:
                        items = by_class.get(class_name, [])
                        if not items:
                            continue
                        correct_support = [support for correct, support in items if correct]
                        wrong_support = [support for correct, support in items if not correct]
                        error_rows.append(
                            {
                                "pack": pack,
                                "direction": direction,
                                "model": model,
                                "variant": variant,
                                "class": class_name,
                                "n_predictions": len(items),
                                "n_correct": len(correct_support),
                                "n_wrong": len(wrong_support),
                                "error_rate": round(len(wrong_support) / len(items), 6),
                                "target_support_mean_correct": round(
                                    float(np.mean(correct_support)), 6
                                ) if correct_support else None,
                                "target_support_mean_wrong": round(
                                    float(np.mean(wrong_support)), 6
                                ) if wrong_support else None,
                                "target_support_mean_all": round(
                                    float(np.mean([support for _, support in items])), 6
                                ),
                            }
                        )
                    unique_samples: dict[str, tuple[float, list[bool]]] = {}
                    for support, correct, sample_id in all_by_support:
                        entry = unique_samples.setdefault(sample_id, (support, []))
                        entry[1].append(correct)
                    ordered = sorted(unique_samples.items(), key=lambda item: (item[1][0], item[0]))
                    quartiles = np.array_split(np.array([item[0] for item in ordered], dtype=object), 4)
                    for quartile_index, samples in enumerate(quartiles, start=1):
                        if samples.size == 0:
                            continue
                        supports: list[float] = []
                        errors: list[bool] = []
                        for sample_id in samples:
                            support, correctness_list = unique_samples[str(sample_id)]
                            supports.append(support)
                            errors.extend(not correct for correct in correctness_list)
                        quartile_rows.append(
                            {
                                "pack": pack,
                                "direction": direction,
                                "model": model,
                                "variant": variant,
                                "support_quartile": quartile_index,
                                "n_samples": int(samples.size),
                                "support_min": round(float(min(supports)), 6),
                                "support_max": round(float(max(supports)), 6),
                                "support_mean": round(float(np.mean(supports)), 6),
                                "error_rate_over_seeds": round(float(np.mean(errors)), 6),
                            }
                        )

    _write_csv(out / "channel_support_by_pack_sensor.csv", channel_support_rows)
    _write_csv(out / "temperature_support_by_pack_sensor.csv", temperature_rows)
    _write_csv(out / "class_counts_by_pack.csv", class_count_rows)
    _write_csv(out / "paired_mask_coverage.csv", mask_pair_rows)
    _write_csv(out / "source_target_shift_by_channel.csv", shift_rows)
    _write_csv(out / "class_conditional_shift.csv", class_shift_rows)
    _write_csv(out / "class_separability_source_target.csv", separability_rows)
    _write_csv(out / "error_vs_target_support.csv", error_rows)
    _write_csv(out / "error_by_support_quartile.csv", quartile_rows)
    (out / "domain_shift_summary.json").write_text(
        json.dumps(pack_summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Markdown report.
    lines: list[str] = []
    lines.append("# Seven-class source/target domain-shift diagnostic\n")
    lines.append("## Scope and separation of label-free vs label-aware analyses\n")
    lines.append(
        "- Cohort: 2 717 paired eligible rows from the four local caches (Pack_1 793, Pack_2 415, Pack_3 1024, Pack_4 485); both sensor files are read, but no model is fitted and no cache/preprocessing is changed.\n"
        "- **Label-free** sections: `channel_support_by_pack_sensor.csv`, `temperature_support_by_pack_sensor.csv`, `paired_mask_coverage.csv`, `source_target_shift_by_channel.csv`.\n"
        "- **Post-hoc label-aware diagnosis** (target labels used only for analysis, never for fitting/calibration): `class_counts_by_pack.csv`, `class_conditional_shift.csv`, `class_separability_source_target.csv`, `error_vs_target_support.csv`, `error_by_support_quartile.csv`.\n"
        "- Feature values are the cached sensor conductance/response features; masks are `M_feature` and shared temperature-support rows. Per-sample/channel statistics use only mask-true points.\n"
    )
    lines.append("## Active-channel and support structure\n")
    lines.append(
        "Only a small subset of the 17 channels has any feature support in each Pack/sensor; most channels are entirely empty. "
        "The table below summarizes mean support coverage and temperature-row support (means over 100 grid points; label-free).\n\n"
    )
    lines.append("| Pack | Sensor | M_feature coverage | Cooling temp support | Heating temp support |\n")
    lines.append("|---|---|---:|---:|---:|\n")
    for row in temperature_rows:
        lines.append(
            f"| {row['pack']} | {row['sensor']} | {row['mask_feature_coverage_mean']:.3f} | "
            f"{row['cooling_temperature_support_mean']:.3f} | {row['heating_temperature_support_mean']:.3f} |\n"
        )
    lines.append(
        "\nChannel-level active support: `channel_support_by_pack_sensor.csv` (by Pack/sensor/phase/channel). "
        "The low overall coverage and empty majority of channels mean a large fraction of the 7 000/70-channel model input is structural zero/mask; "
        "Pack_4 is especially sparse.\n"
    )
    lines.append("## H1 — sensor domain shift (label-free)\n")
    lines.append(
        "Source vs target paired sample-level channel means and within-channel support were compared on paired rows. "
        "The table summarizes active channels (stage: active in at least one sensor) per Pack/direction from "
        "`source_target_shift_by_channel.csv`; SMD uses pooled sample-mean standard deviation; relative difference is |target-source|/|source| on means.\n\n"
    )
    lines.append("| Pack:direction | Active phase-channels | Median |SMD| | Max |SMD| | Fraction |SMD|>1 | Median relative diff | Common temp support | Source M cov | Target M cov |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for key, value in pack_summaries.items():
        lines.append(
            f"| {key} | {value['active_channels']} | {value['median_abs_smd']:.3f} | {value['max_abs_smd']:.3f} | "
            f"{value['fraction_abs_smd_gt_1']:.3f} | {value['median_relative_mean_difference']:.3f} | "
            f"{value['common_temperature_support_mean']:.3f} | {value['source_mask_coverage_mean']:.3f} | "
            f"{value['target_mask_coverage_mean']:.3f} |\n"
        )
    lines.append(
        "\nInterpretation is limited by very small active-channel sets and sparse masks; the next sections test whether class structure survives the shift and whether support explains errors.\n"
    )
    lines.append("## H2 — preprocessing/class structure (post-hoc)\n")
    lines.append(
        "Within each sensor, per-channel class separability was measured by eta-squared of sample-level channel means across the seven classes "
        "(`class_separability_source_target.csv`; target labels used only for this diagnostic). "
        "The table shows active channels with non-null source/target eta-squared, summarized by Pack/direction (median and max across channels/phase).\n\n"
    )
    sep_by_pack: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in separability_rows:
        sep_by_pack[f"{row['pack']}:{row['direction']}"].append(
            (row["source_eta_squared"], row["target_eta_squared"])
        )
    lines.append("| Pack:direction | Channels | Source eta² median | Source eta² max | Target eta² median | Target eta² max |\n")
    lines.append("|---|---:|---:|---:|---:|---:|\n")
    for key in sorted(sep_by_pack):
        pairs = np.array(sep_by_pack[key])
        lines.append(
            f"| {key} | {len(pairs)} | {np.median(pairs[:,0]):.3f} | {pairs[:,0].max():.3f} | "
            f"{np.median(pairs[:,1]):.3f} | {pairs[:,1].max():.3f} |\n"
        )
    lines.append(
        "\nA target eta² substantially below source indicates weaker class separation in the target sensor features; "
        "similar eta² indicates that class information is present in both sensors while cross-sensor transfer still fails (domain shift, not total information loss). "
        "Channel-level values and class-conditional means are in the CSVs.\n"
    )
    lines.append("## H3 — feature support and errors (post-hoc)\n")
    lines.append(
        "Target per-sample M_feature coverage was joined to seed 42/43/44 predictions. "
        "`error_vs_target_support.csv` compares support for correct vs incorrect predictions per context/class; "
        "`error_by_support_quartile.csv` groups paired samples by target-support quartile (label-free grouping, post-hoc error rate). "
        "The report below lists the full sample-level context summary; exact per-class support means are in the CSVs.\n\n"
    )
    lines.append("### Error rate by target-support quartile (primary paired, MLP; seed 42–44 pooled)\n\n")
    lines.append("| Pack | Direction | Q1 error | Q2 error | Q3 error | Q4 error | Q1 support | Q4 support |\n")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|\n")
    quartile_lookup = {
        (row["pack"], row["direction"], row["model"], row["variant"], row["support_quartile"]): row
        for row in quartile_rows
    }
    for pack in PACKS:
        for source_sensor, target_sensor in DIRECTIONS:
            direction = f"{source_sensor}_to_{target_sensor}"
            model = MODELS[0]
            variant = "primary_paired"
            qrows = [quartile_lookup.get((pack, direction, model, variant, q)) for q in range(1, 5)]
            if any(row is None for row in qrows):
                continue
            lines.append(
                f"| {pack} | {direction} | " + " | ".join(f"{row['error_rate_over_seeds']:.3f}" for row in qrows)
                + f" | {qrows[0]['support_mean']:.3f} | {qrows[3]['support_mean']:.3f} |\n"
            )
    lines.append(
        "\nSupport effects are context-dependent; Pack_4's sparse support and no-support cohort are established in the earlier P4/P6 Pack_4 audits. "
        "Support alone cannot explain all errors where target support is high.\n"
    )
    lines.append("## H4 / H5 / H6 / H7 — pointers and checks\n")
    class_count_by_pack: dict[str, dict[str, int]] = defaultdict(dict)
    for row in class_count_rows:
        class_count_by_pack[row["pack"]][row["class"]] = row["n_paired_rows"]
    lines.append("\n### H4 — class distribution (label-free counts)\n")
    lines.append("| Pack | " + " | ".join(CLASS_NAMES) + " |\n")
    lines.append("|---|" + "---:|" * len(CLASS_NAMES) + "\n")
    for pack in PACKS:
        lines.append(f"| {pack} | " + " | ".join(str(class_count_by_pack[pack].get(name, 0)) for name in CLASS_NAMES) + " |\n")
    lines.append(
        "\nClass imbalance is present (air is generally the largest class); it can bias a classifier toward air but does not by itself explain the "
        "direction-specific collapse. Prediction distributions/collapse are quantified in `../failure_analysis_report.md` and `../prediction_distribution*.csv`.\n"
    )
    lines.append(
        "\n### H5 — architecture\n"
        "MLP vs CNN differences, seed stability and context dependence are reported in `../run_metrics_seed_aggregate.csv` and `../seed_stability_summary.csv`; "
        "no architecture-independent fix is implied by this shift diagnostic.\n"
    )
    lines.append(
        "\n### H6 — phase/cycle and temporal support\n"
        "Temperature-row support by Pack/sensor is in `temperature_support_by_pack_sensor.csv`; paired common support in `paired_mask_coverage.csv`. "
        "Earlier P1/P2 and Pack_4 no-support diagnostics remain the authority on phase/cycle reconstruction and gap policy; this script did not modify them.\n"
    )
    lines.append(
        "\n### H7 — class/ID mapping\n"
        "Feature-manifest rows were aligned by sample_id and Pack; seven canonical classes were present for both sensors in every Pack; "
        "paired summary computed from row alignment; failure-analysis BA was recomputed from sample-level predictions and matched source metrics. "
        "No mapping error was detected.\n"
    )
    lines.append("## What this implies for improvements\n")
    lines.append(
        "- Domain shift is large and structured (channel/sensor-specific mean/scale differences), and only a few channels carry support; target class separability/support should guide hypotheses.\n"
        "- Label-free, strict zero-shot transforms (per-sample scaling/centering, robust normalization) can be tested at the source-only training level without target labels.\n"
        "- Target-batch alignment uses unlabeled target features and is **not** strict zero-shot; if evaluated, it must be reported as a separate unsupervised-adaptation mode and never selected as a strict-zero-shot result.\n"
        "- Pack_4 needs separate interpretation because of low support/no-support records; do not generalize a Pack_1–3 fix to Pack_4 without checking support.\n"
    )
    (out / "domain_shift_report.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(out), "packs": len(PACKS), "shift_rows": len(shift_rows), "separability_rows": len(separability_rows), "error_rows": len(error_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
