#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Describe paired feature-space shifts between MOX sensors A and B.

Read-only diagnostic: loads the existing (36, 100) NPZ feature cache. It does
not fit a model, read class labels, learn a calibration, or modify the cache.
All comparisons are paired within the same measurement.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    required = {"sample_id", "pack", "feature_file", "status"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    frame = frame[frame["status"].isin(["ok", "cached"])].copy()
    if frame.empty:
        raise ValueError("Manifest has no rows with status 'ok' or 'cached'.")
    if frame["sample_id"].duplicated().any():
        examples = frame.loc[frame["sample_id"].duplicated(), "sample_id"].head(5).tolist()
        raise ValueError(f"Duplicate sample_id in manifest, examples: {examples}")
    return frame


def load_tensor(feature_dir: Path, relative_file: str, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    path = feature_dir / Path(relative_file)
    if not path.is_file():
        raise FileNotFoundError(f"{sample_id}: feature cache file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "X_A" not in archive or "X_B" not in archive:
            raise ValueError(f"{sample_id}: NPZ must contain X_A and X_B")
        x_a = np.asarray(archive["X_A"], dtype=np.float32)
        x_b = np.asarray(archive["X_B"], dtype=np.float32)
    if x_a.shape != (36, 100) or x_b.shape != (36, 100):
        raise ValueError(f"{sample_id}: expected (36,100), got A={x_a.shape}, B={x_b.shape}")
    if not np.isfinite(x_a).all() or not np.isfinite(x_b).all():
        raise ValueError(f"{sample_id}: non-finite value in cache")
    return x_a, x_b


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return float("nan")
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def summarize_channels(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for phase, value_start, mask_index in (("cooling", 0, 17), ("heating", 18, 35)):
        for channel in range(17):
            per_sample = []
            for sample in samples:
                xa, xb = sample["A"], sample["B"]
                common = (xa[mask_index] > 0.5) & (xb[mask_index] > 0.5)
                if int(common.sum()) < 3:
                    continue
                a = xa[value_start + channel, common].astype(np.float64)
                b = xb[value_start + channel, common].astype(np.float64)
                diff = a - b
                scale = float(np.median(np.abs(np.concatenate([a, b]))))
                per_sample.append({
                    "mae": float(np.mean(np.abs(diff))),
                    "p90_abs_error": float(np.quantile(np.abs(diff), 0.90)),
                    "bias": float(np.median(diff)),
                    "relative_mae_pct": float(np.mean(np.abs(diff)) / max(scale, 1e-12) * 100.0),
                    "corr": safe_corr(a, b),
                    "a_median": float(np.median(a)),
                    "b_median": float(np.median(b)),
                    "common_points": int(common.sum()),
                })
            if not per_sample:
                rows.append({"pack": samples[0]["pack"], "phase": phase,
                             "channel": f"R{channel + 1}", "n_samples": 0})
                continue
            df = pd.DataFrame(per_sample)
            rows.append({
                "pack": samples[0]["pack"], "phase": phase, "channel": f"R{channel + 1}",
                "n_samples": int(len(df)),
                "median_sample_mae": float(df["mae"].median()),
                "p90_sample_mae": float(df["mae"].quantile(0.90)),
                "median_sample_p90_abs_error": float(df["p90_abs_error"].median()),
                "median_sample_bias_A_minus_B": float(df["bias"].median()),
                "median_relative_mae_pct": float(df["relative_mae_pct"].median()),
                "median_within_sample_pearson_r": float(df["corr"].median()),
                "median_A_signal": float(df["a_median"].median()),
                "median_B_signal": float(df["b_median"].median()),
                "median_common_grid_points": float(df["common_points"].median()),
            })
    return rows


def summarize_masks(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for phase, mask_index in (("cooling", 17), ("heating", 35)):
        cover_a, cover_b, overlap, xor = [], [], [], []
        for sample in samples:
            ma = sample["A"][mask_index] > 0.5
            mb = sample["B"][mask_index] > 0.5
            cover_a.append(float(ma.mean() * 100.0))
            cover_b.append(float(mb.mean() * 100.0))
            overlap.append(float((ma & mb).mean() * 100.0))
            xor.append(float((ma ^ mb).mean() * 100.0))
        rows.append({
            "pack": samples[0]["pack"], "phase": phase, "n_samples": len(samples),
            "median_mask_coverage_A_pct": float(np.median(cover_a)),
            "median_mask_coverage_B_pct": float(np.median(cover_b)),
            "median_common_coverage_pct": float(np.median(overlap)),
            "median_mask_disagreement_pct": float(np.median(xor)),
            "p90_mask_disagreement_pct": float(np.quantile(xor, 0.90)),
            "samples_with_any_mask_difference": int(sum(v > 0 for v in xor)),
        })
    return rows


def summarize_temperature_profiles(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    grid = np.linspace(168.0, 395.0, 100)
    for phase, value_start, mask_index in (("cooling", 0, 17), ("heating", 18, 35)):
        a_stack = np.stack([s["A"][value_start:value_start + 17] for s in samples], axis=0)
        b_stack = np.stack([s["B"][value_start:value_start + 17] for s in samples], axis=0)
        ma_stack = np.stack([s["A"][mask_index] > 0.5 for s in samples], axis=0)
        mb_stack = np.stack([s["B"][mask_index] > 0.5 for s in samples], axis=0)
        common = ma_stack & mb_stack
        for channel in range(17):
            for point in range(100):
                valid = common[:, point]
                n = int(valid.sum())
                if n:
                    a = a_stack[valid, channel, point].astype(np.float64)
                    b = b_stack[valid, channel, point].astype(np.float64)
                    med_a, med_b = float(np.median(a)), float(np.median(b))
                    med_delta = float(np.median(a - b))
                    med_abs_delta = float(np.median(np.abs(a - b)))
                else:
                    med_a = med_b = med_delta = med_abs_delta = float("nan")
                rows.append({
                    "pack": samples[0]["pack"], "phase": phase,
                    "channel": f"R{channel + 1}", "grid_index": point,
                    "temperature_C": float(grid[point]), "n_paired_samples": n,
                    "median_A": med_a, "median_B": med_b,
                    "median_delta_A_minus_B": med_delta,
                    "median_abs_paired_delta": med_abs_delta,
                })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose paired feature shifts between MOX sensors A and B.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features",
                        help="Directory containing feature_manifest.csv and cache/.")
    parser.add_argument("--out", default="reports/feature_shift",
                        help="Output directory for diagnostic CSV files and report.")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Optional smoke test limit; 0 processes all manifest rows.")
    args = parser.parse_args()

    feature_dir = Path(args.feature_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    try:
        manifest = load_manifest(feature_dir / "feature_manifest.csv")
        if args.max_samples > 0:
            manifest = manifest.head(args.max_samples).copy()

        grouped: dict[str, list[dict[str, Any]]] = {}
        errors = []
        for i, row in enumerate(manifest.itertuples(index=False), start=1):
            sample_id, pack = str(row.sample_id), str(row.pack)
            try:
                xa, xb = load_tensor(feature_dir, str(row.feature_file), sample_id)
                grouped.setdefault(pack, []).append({"sample_id": sample_id, "pack": pack, "A": xa, "B": xb})
            except Exception as exc:
                errors.append({"sample_id": sample_id, "pack": pack,
                               "error": f"{type(exc).__name__}: {exc}"})
            if i % 100 == 0 or i == len(manifest):
                print(f"Loaded {i}/{len(manifest)} feature pairs")

        if not grouped:
            raise RuntimeError("No valid feature pairs could be loaded.")

        channel_rows, mask_rows, temperature_rows = [], [], []
        for pack in sorted(grouped):
            samples = grouped[pack]
            channel_rows.extend(summarize_channels(samples))
            mask_rows.extend(summarize_masks(samples))
            temperature_rows.extend(summarize_temperature_profiles(samples))

        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(channel_rows).to_csv(out_dir / "feature_shift_by_channel.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(temperature_rows).to_csv(out_dir / "feature_shift_by_temperature.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(mask_rows).to_csv(out_dir / "feature_shift_masks.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(errors, columns=["sample_id", "pack", "error"]).to_csv(
            out_dir / "feature_shift_errors.csv", index=False, encoding="utf-8-sig"
        )

        lines = [
            "# Paired feature-shift diagnostic", "",
            f"- Manifest rows selected: **{len(manifest)}**",
            f"- Feature pairs loaded successfully: **{sum(len(v) for v in grouped.values())}**",
            f"- Cache read errors: **{len(errors)}**",
            "- Compared tensors: **(36, 100)** per sensor; R1–R17, cooling/heating blocks.",
            "- Comparisons use only temperature points where both sensors' validity masks are true.",
            "- This script does not read class labels, fit models, learn calibration, or modify the cache.",
            "", "## Validity masks", "",
            "| Pack | Phase | Pairs | Median A coverage | Median B coverage | Median common coverage | Median mask disagreement |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in mask_rows:
            lines.append(
                f"| {row['pack']} | {row['phase']} | {row['n_samples']} | "
                f"{row['median_mask_coverage_A_pct']:.2f}% | {row['median_mask_coverage_B_pct']:.2f}% | "
                f"{row['median_common_coverage_pct']:.2f}% | {row['median_mask_disagreement_pct']:.2f}% |"
            )
        lines += ["", "## Largest relative channel differences", "",
                  "Top five channels are ranked by median relative MAE independently for each Pack and phase.",
                  "Each measurement contributes one MAE per channel, regardless of its raw row count.", ""]
        channel_df = pd.DataFrame(channel_rows)
        for pack in sorted(grouped):
            for phase in ("cooling", "heating"):
                part = channel_df[(channel_df["pack"] == pack) & (channel_df["phase"] == phase)]
                part = part.dropna(subset=["median_relative_mae_pct"]).sort_values(
                    "median_relative_mae_pct", ascending=False
                ).head(5)
                lines += [f"### {pack} — {phase}", "",
                          "| Channel | Samples | Median sample MAE | Median relative MAE | Median A−B bias | Median within-sample r |",
                          "|---|---:|---:|---:|---:|---:|"]
                for row in part.itertuples(index=False):
                    corr = "n/a" if pd.isna(row.median_within_sample_pearson_r) else f"{row.median_within_sample_pearson_r:.3f}"
                    lines.append(
                        f"| {row.channel} | {int(row.n_samples)} | {row.median_sample_mae:.6g} | "
                        f"{row.median_relative_mae_pct:.1f}% | {row.median_sample_bias_A_minus_B:.6g} | {corr} |"
                    )
                lines.append("")
        lines += [
            "## How to read the results", "",
            "- median_sample_mae: median across measurements of the average absolute A−B difference over jointly valid temperature points for one channel.",
            "- median_relative_mae_pct: each measurement's MAE divided by the median absolute signal magnitude of A and B together; a scale indicator, not a model score.",
            "- median_sample_bias_A_minus_B: direction of the paired offset.",
            "- median_within_sample_pearson_r: curve-shape similarity over temperature points within a measurement; it may be high because both curves follow temperature and is not class-transfer performance.",
            "- The temperature-profile CSV shows how the paired median difference changes over the canonical temperature grid.",
            "- Descriptive diagnostics only: do not use these differences to calibrate or tune held-out TEST samples. Fit any calibration on each fold's TRAIN portion only and respect organizer rules for paired target data.",
            "", "Raw CSV data and NPZ feature tensors were not copied into this output directory.",
        ]
        (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Finished: pairs={sum(len(v) for v in grouped.values())}, errors={len(errors)}")
        print(f"Reports: {out_dir}")
        return 0 if not errors else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
