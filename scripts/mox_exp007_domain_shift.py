#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-007: mask-aware, class-conditional sensor-domain shift diagnostics.

Read-only analysis of the existing paired (36, 100) feature cache. No model is
fitted, no preprocessing is changed, and no cache file is written. Classes are
always scoped within Pack. Paired curve metrics use common valid grid points;
per-sensor signal summaries use each sensor's own validity mask.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PHASES = (("cooling", 0, 17), ("heating", 18, 35))
CHANNELS = tuple(f"R{i}" for i in range(1, 18))
MIN_VALID_POINTS = 3
EPS = 1e-12


def read_csv(path: Path, required: set[str], description: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{description} is missing columns: {sorted(missing)}")
    return frame


def load_inputs(feature_dir: Path, folds_path: Path) -> pd.DataFrame:
    manifest = read_csv(
        feature_dir / "feature_manifest.csv",
        {"sample_id", "pack", "class_label", "feature_file", "status"},
        "Feature manifest",
    )
    manifest = manifest[manifest["status"].isin(["ok", "cached"])].copy()
    if manifest.empty:
        raise ValueError("Feature manifest has no successful/cached rows.")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Feature manifest contains duplicate sample_id values.")

    folds = read_csv(
        folds_path,
        {"sample_id", "pack", "class_label", "fold_id", "test_date", "split"},
        "Fold assignments",
    )
    test_meta = folds[folds["split"].str.upper().eq("TEST")][
        ["sample_id", "pack", "class_label", "fold_id", "test_date"]
    ].copy()
    if test_meta.empty:
        raise ValueError("Fold assignments contain no TEST rows.")
    if test_meta["sample_id"].duplicated().any():
        raise ValueError("A sample_id occurs in more than one TEST fold.")
    if test_meta["fold_id"].isna().any() or test_meta["test_date"].isna().any():
        raise ValueError("TEST fold metadata has missing fold_id/test_date values.")

    required_ids = set(test_meta["sample_id"])
    available_ids = set(manifest["sample_id"])
    missing_ids = sorted(required_ids - available_ids)
    if missing_ids:
        raise ValueError(
            f"Incomplete feature cache: {len(missing_ids)}/{len(required_ids)} "
            f"TEST-fold samples are missing; examples={missing_ids[:5]}"
        )

    selected = manifest[manifest["sample_id"].isin(required_ids)].copy()
    merged = selected.merge(
        test_meta, on="sample_id", how="inner", suffixes=("_manifest", "_fold"),
        validate="one_to_one",
    )
    for field in ("pack", "class_label"):
        if not merged[f"{field}_manifest"].astype(str).equals(merged[f"{field}_fold"].astype(str)):
            raise ValueError(f"Feature manifest and TEST folds disagree on {field}.")
    merged["pack"] = merged["pack_fold"].astype(str)
    merged["class_label"] = merged["class_label_fold"].astype(str)
    return merged.sort_values(["pack", "test_date", "sample_id"]).reset_index(drop=True)


def load_tensor(feature_dir: Path, relative_file: str, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    path = feature_dir / Path(relative_file)
    if not path.is_file():
        raise FileNotFoundError(f"{sample_id}: feature file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "X_A" not in archive or "X_B" not in archive:
            raise ValueError(f"{sample_id}: NPZ must contain X_A and X_B.")
        x_a = np.asarray(archive["X_A"], dtype=np.float32)
        x_b = np.asarray(archive["X_B"], dtype=np.float32)
    if x_a.shape != (36, 100) or x_b.shape != (36, 100):
        raise ValueError(f"{sample_id}: expected A/B shape (36,100), got {x_a.shape}/{x_b.shape}.")
    if not np.isfinite(x_a).all() or not np.isfinite(x_b).all():
        raise ValueError(f"{sample_id}: non-finite value in feature cache.")
    return x_a, x_b


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < MIN_VALID_POINTS or b.size < MIN_VALID_POINTS:
        return float("nan")
    if float(np.std(a)) < EPS or float(np.std(b)) < EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def median_and_iqr(values: np.ndarray) -> tuple[float, float]:
    if values.size < MIN_VALID_POINTS:
        return float("nan"), float("nan")
    q25, median, q75 = np.quantile(values.astype(np.float64), [0.25, 0.5, 0.75])
    return float(median), float(q75 - q25)


def compute_measurement_metrics(meta: dict[str, str], x_a: np.ndarray, x_b: np.ndarray
                                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    channel_rows: list[dict[str, Any]] = []
    mask_rows: list[dict[str, Any]] = []
    for phase, value_start, mask_index in PHASES:
        mask_a = x_a[mask_index] > 0.5
        mask_b = x_b[mask_index] > 0.5
        common = mask_a & mask_b
        disagreement_pct = float(np.mean(mask_a ^ mask_b) * 100.0)
        mask_rows.append({
            **meta, "phase": phase,
            "valid_points_A": int(mask_a.sum()), "valid_points_B": int(mask_b.sum()),
            "common_points": int(common.sum()),
            "coverage_A_pct": float(mask_a.mean() * 100.0),
            "coverage_B_pct": float(mask_b.mean() * 100.0),
            "common_coverage_pct": float(common.mean() * 100.0),
            "mask_disagreement_pct": disagreement_pct,
        })
        for channel_index, channel in enumerate(CHANNELS):
            values_a = x_a[value_start + channel_index, mask_a].astype(np.float64)
            values_b = x_b[value_start + channel_index, mask_b].astype(np.float64)
            median_a, iqr_a = median_and_iqr(values_a)
            median_b, iqr_b = median_and_iqr(values_b)
            common_a = x_a[value_start + channel_index, common].astype(np.float64)
            common_b = x_b[value_start + channel_index, common].astype(np.float64)
            if int(common.sum()) >= MIN_VALID_POINTS:
                common_mae = float(np.mean(np.abs(common_a - common_b)))
                common_p90 = float(np.quantile(np.abs(common_a - common_b), 0.90))
                correlation = safe_corr(common_a, common_b)
            else:
                common_mae = common_p90 = correlation = float("nan")
            delta = median_a - median_b if np.isfinite(median_a) and np.isfinite(median_b) else float("nan")
            channel_rows.append({
                **meta, "phase": phase, "channel": channel,
                "median_A_own_mask": median_a, "median_B_own_mask": median_b,
                "iqr_A_own_mask": iqr_a, "iqr_B_own_mask": iqr_b,
                "median_delta_A_minus_B": float(delta),
                "abs_median_delta": float(abs(delta)) if np.isfinite(delta) else float("nan"),
                "common_mae": common_mae, "common_p90_abs_error": common_p90,
                "common_curve_pearson_r": correlation,
                "valid_points_A": int(mask_a.sum()), "valid_points_B": int(mask_b.sum()),
                "common_points": int(common.sum()),
                "common_coverage_pct": float(common.mean() * 100.0),
                "mask_disagreement_pct": disagreement_pct,
            })
    return channel_rows, mask_rows


def add_robust_shift_scores(channel_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale paired median gaps by pooled cross-sample IQR per Pack/phase/channel."""
    frame = channel_df.copy()
    scale_rows = []
    keys = ["pack", "phase", "channel"]
    for key, part in frame.groupby(keys, sort=True, dropna=False):
        values = np.concatenate([
            part["median_A_own_mask"].dropna().to_numpy(dtype=float),
            part["median_B_own_mask"].dropna().to_numpy(dtype=float),
        ])
        scale = float(np.quantile(values, 0.75) - np.quantile(values, 0.25)) if values.size >= 4 else float("nan")
        scale_rows.append({
            "pack": key[0], "phase": key[1], "channel": key[2],
            "pooled_sensor_median_iqr": scale, "n_sensor_medians": int(values.size),
        })
    scale_df = pd.DataFrame(scale_rows)
    frame = frame.merge(scale_df, on=keys, how="left", validate="many_to_one")
    valid_scale = frame["pooled_sensor_median_iqr"] > EPS
    frame["robust_abs_median_shift"] = np.where(
        valid_scale, frame["abs_median_delta"] / frame["pooled_sensor_median_iqr"], np.nan,
    )
    sample_rows = []
    for sample_id, part in frame.groupby("sample_id", sort=False):
        sample_rows.append({
            "sample_id": sample_id, "pack": str(part.iloc[0]["pack"]),
            "fold_id": str(part.iloc[0]["fold_id"]), "test_date": str(part.iloc[0]["test_date"]),
            "class_label": str(part.iloc[0]["class_label"]),
            "sample_shift_score": float(part["robust_abs_median_shift"].median()),
            "scored_channel_phase_pairs": int(part["robust_abs_median_shift"].notna().sum()),
            "median_common_coverage_pct": float(part.groupby("phase")["common_coverage_pct"].first().median()),
            "median_mask_disagreement_pct": float(part.groupby("phase")["mask_disagreement_pct"].first().median()),
            "median_common_mae": float(part["common_mae"].median()),
            "supported_curve_channel_pairs": int(part["common_mae"].notna().sum()),
        })
    return frame, pd.DataFrame(sample_rows)


def summarize_channel_shift(channel_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["pack", "fold_id", "test_date", "class_label", "phase", "channel"]
    return channel_df.groupby(keys, as_index=False, dropna=False).agg(
        n_measurements=("sample_id", "nunique"),
        median_A=("median_A_own_mask", "median"),
        median_B=("median_B_own_mask", "median"),
        median_delta_A_minus_B=("median_delta_A_minus_B", "median"),
        median_abs_median_delta=("abs_median_delta", "median"),
        median_robust_abs_median_shift=("robust_abs_median_shift", "median"),
        median_common_mae=("common_mae", "median"),
        median_curve_correlation=("common_curve_pearson_r", "median"),
        median_common_coverage_pct=("common_coverage_pct", "median"),
        median_mask_disagreement_pct=("mask_disagreement_pct", "median"),
        n_supported_curve_pairs=("common_mae", "count"),
    )


def summarize_mask_shift(mask_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["pack", "fold_id", "test_date", "class_label", "phase"]
    return mask_df.groupby(keys, as_index=False, dropna=False).agg(
        n_measurements=("sample_id", "nunique"),
        median_coverage_A_pct=("coverage_A_pct", "median"),
        median_coverage_B_pct=("coverage_B_pct", "median"),
        median_common_coverage_pct=("common_coverage_pct", "median"),
        median_mask_disagreement_pct=("mask_disagreement_pct", "median"),
        p90_mask_disagreement_pct=("mask_disagreement_pct", lambda s: float(s.quantile(0.90))),
    )


def summarize_class_separability(channel_df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive class spread at each sensor; analyte IDs are never pooled across Packs."""
    rows: list[dict[str, Any]] = []
    for key, part in channel_df.groupby(["pack", "phase", "channel"], sort=True):
        for sensor, column in (("A", "median_A_own_mask"), ("B", "median_B_own_mask")):
            valid = part[["class_label", column]].dropna()
            if valid.empty:
                continue
            class_medians = valid.groupby("class_label")[column].median()
            class_iqrs = valid.groupby("class_label")[column].quantile(0.75) - valid.groupby("class_label")[column].quantile(0.25)
            between_range = float(class_medians.max() - class_medians.min()) if len(class_medians) >= 2 else float("nan")
            within_iqr = float(class_iqrs.median()) if len(class_iqrs) else float("nan")
            ratio = between_range / within_iqr if np.isfinite(between_range) and within_iqr > EPS else float("nan")
            rows.append({
                "pack": key[0], "phase": key[1], "channel": key[2], "sensor": sensor,
                "n_measurements": int(len(valid)), "n_classes": int(valid["class_label"].nunique()),
                "between_class_median_range": between_range, "median_within_class_iqr": within_iqr,
                "between_within_ratio": ratio,
            })
    return pd.DataFrame(rows)


def summarize_oof_errors(sample_df: pd.DataFrame, predictions_path: Path
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = read_csv(
        predictions_path,
        {"sample_id", "pack", "direction", "model", "true_label", "predicted_label"},
        "OOF predictions",
    )
    predictions = predictions[predictions["model"].eq("SVC_RBF")].copy()
    if predictions.empty:
        raise ValueError("OOF predictions contain no SVC_RBF rows.")
    duplicate_key = ["sample_id", "pack", "direction", "model"]
    if predictions.duplicated(duplicate_key).any():
        examples = predictions.loc[
            predictions.duplicated(duplicate_key, keep=False), duplicate_key
        ].head(5)
        raise ValueError(f"Duplicate SVC_RBF OOF prediction keys: {examples.to_dict(orient='records')}")

    sample_metrics = sample_df[[
        "sample_id", "sample_shift_score", "median_common_coverage_pct",
        "median_mask_disagreement_pct",
    ]].copy()
    if sample_metrics["sample_id"].duplicated().any():
        raise ValueError("EXP-007 sample-shift table contains duplicate sample_id values.")
    for column in (
        "sample_shift_score",
        "median_common_coverage_pct",
        "median_mask_disagreement_pct",
    ):
        sample_metrics[column] = pd.to_numeric(sample_metrics[column], errors="coerce")
    sample_metrics["_has_sample_metric_row"] = True

    # Keep every OOF prediction in the all-predictions denominator. The scored
    # subset is only the subset with a matched, non-missing sample_shift_score.
    merged = predictions.merge(
        sample_metrics,
        on="sample_id", how="left", validate="many_to_one",
    )
    matched = merged["_has_sample_metric_row"].fillna(False).astype(bool)
    if not matched.any():
        raise ValueError("No SVC_RBF prediction rows matched diagnostic sample IDs.")
    merged["is_error"] = (
        merged["true_label"].astype(str).ne(merged["predicted_label"].astype(str)).astype(int)
    )

    association_rows = []
    bin_rows = []
    for keys, part in merged.groupby(["pack", "direction", "model"], sort=True):
        usable = part.dropna(subset=["sample_shift_score"])
        rho = (
            usable["sample_shift_score"].corr(usable["is_error"], method="spearman")
            if len(usable) >= 3 else float("nan")
        )
        association_rows.append({
            "pack": keys[0], "direction": keys[1], "model": keys[2],
            "n_predictions": int(len(part)),
            "n_matched_sample_metrics": int(matched.loc[part.index].sum()),
            "n_with_shift_score": int(len(usable)),
            "n_missing_sample_metrics": int((~matched.loc[part.index]).sum()),
            "n_missing_shift_score": int(len(part) - len(usable)),
            "error_rate_all_predictions": float(part["is_error"].mean()),
            "error_rate_with_shift_score": (
                float(usable["is_error"].mean()) if not usable.empty else float("nan")
            ),
            "error_rate": float(usable["is_error"].mean()) if not usable.empty else float("nan"),
            "median_common_coverage_pct": (
                float(usable["median_common_coverage_pct"].median()) if not usable.empty else float("nan")
            ),
            "median_mask_disagreement_pct": (
                float(usable["median_mask_disagreement_pct"].median()) if not usable.empty else float("nan")
            ),
            "spearman_shift_vs_error": float(rho),
            "association_uses_scored_subset_only": True,
        })
        if usable.empty:
            continue
        percentile = usable["sample_shift_score"].rank(method="average", pct=True)
        usable = usable.assign(
            shift_quartile=np.minimum(np.ceil(percentile * 4).astype(int), 4)
        )
        for quartile, group in usable.groupby("shift_quartile", sort=True):
            bin_rows.append({
                "pack": keys[0], "direction": keys[1], "model": keys[2],
                "shift_quartile_low_to_high": int(quartile),
                "n_predictions": int(len(group)),
                "observed_classes": int(group["true_label"].nunique()),
                "median_shift_score": float(group["sample_shift_score"].median()),
                "median_common_coverage_pct": float(group["median_common_coverage_pct"].median()),
                "median_mask_disagreement_pct": float(group["median_mask_disagreement_pct"].median()),
                "errors": int(group["is_error"].sum()),
                "error_rate": float(group["is_error"].mean()),
            })
    return pd.DataFrame(association_rows), pd.DataFrame(bin_rows)

def write_report(out_dir: Path, sample_df: pd.DataFrame, channel_summary: pd.DataFrame,
                 mask_summary: pd.DataFrame, sep_df: pd.DataFrame, errors: list[dict[str, str]],
                 prediction_path: Path | None) -> None:
    lines = [
        "# EXP-007 — mask-aware sensor-domain shift diagnostic", "",
        f"- Paired measurements processed: **{len(sample_df)}**",
        f"- Cache read errors: **{len(errors)}**",
        f"- Packs: **{sample_df['pack'].nunique()}**",
        "- Feature comparisons: 17 channels × cooling/heating.",
        "- Signal summaries use each sensor's own validity mask; paired curve errors/correlations use only common valid grid points.",
        "- Class statistics are grouped within Pack. Analyte_1 in different Packs is never treated as the same class.",
        "- Descriptive audit only: no model is fitted and no feature transformation is learned.",
        "", "## Validity support by Pack and phase", "",
        "| Pack | Phase | Measurements | Median common coverage | Median mask disagreement |",
        "|---|---|---:|---:|---:|",
    ]
    if not mask_summary.empty:
        compact = mask_summary.groupby(["pack", "phase"], as_index=False).agg(
            n=("n_measurements", "sum"),
            common=("median_common_coverage_pct", "median"),
            disagreement=("median_mask_disagreement_pct", "median"),
        )
        for row in compact.itertuples(index=False):
            lines.append(f"| {row.pack} | {row.phase} | {int(row.n)} | {row.common:.2f}% | {row.disagreement:.2f}% |")
    lines += [
        "", "## Largest class-conditional robust signal shifts", "",
        "Robust shift = absolute paired difference between per-sensor measurement medians divided by pooled cross-sample IQR for that Pack/phase/channel. This is a scale-normalized diagnostic, not a model score.",
        "", "| Pack | Class | Phase | Channel | Median robust shift | Measurements | Supported curve pairs |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    if not channel_summary.empty:
        top = channel_summary.sort_values("median_robust_abs_median_shift", ascending=False, na_position="last").head(20)
        for row in top.itertuples(index=False):
            val = "n/a" if pd.isna(row.median_robust_abs_median_shift) else f"{row.median_robust_abs_median_shift:.3f}"
            lines.append(
                f"| {row.pack} | {row.class_label} | {row.phase} | {row.channel} | {val} | "
                f"{int(row.n_measurements)} | {int(row.n_supported_curve_pairs)} |"
            )
    lines += [
        "", "## Descriptive class separation at each sensor", "",
        "Between/within ratio = range of class medians / median within-class IQR for one channel. It is not cross-validated classification performance and must not be used to select features from held-out TEST results.",
        "", "| Pack | Phase | Channel | Sensor | Classes | Between/within ratio |",
        "|---|---|---|---|---:|---:|",
    ]
    if not sep_df.empty:
        top_sep = sep_df.sort_values("between_within_ratio", ascending=False, na_position="last").head(20)
        for row in top_sep.itertuples(index=False):
            val = "n/a" if pd.isna(row.between_within_ratio) else f"{row.between_within_ratio:.3f}"
            lines.append(f"| {row.pack} | {row.phase} | {row.channel} | {row.sensor} | {int(row.n_classes)} | {val} |")
    lines += [
        "", "## Interpretation limits", "",
        "- Large class-conditional signal shift with good common coverage supports a feature-domain mismatch hypothesis, but does not prove its physical cause.",
        "- Low common coverage means paired curve errors/correlations are based on few measurements or unavailable. Do not rank such channels as having small shift.",
        "- Per-sensor medians use different supports when masks differ; interpret together with mask coverage and inspect temperature ranges.",
        "- The class-separation ratio can be unstable when class counts are small or within-class IQR is near zero; inspect underlying rows and date-fold breakdown.",
        "- A/B pairs and class semantics remain provisional pending organizer confirmation.",
        "- Do not derive a calibration, transform, threshold, or final-model choice from this all-fold descriptive output. Any candidate transformation must be fitted on TRAIN only and evaluated on untouched TEST folds under confirmed inference rules.",
        "- No raw CSV or NPZ tensors are written into the report directory.",
    ]
    if prediction_path is not None:
        lines += [
            "", "## Optional OOF prediction join", "",
            f"Joined with SVC_RBF predictions from: {prediction_path}",
            "Error-by-shift tables show descriptive association only; quartile error rates can be affected by class composition and are not causal evidence.",
        ]
    else:
        lines += [
            "", "## OOF prediction join", "",
            "Not run. Re-run with --predictions pointing to an out-of-fold predictions.csv to examine whether larger paired shifts co-occur with classification errors.",
        ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the EXP-007 MOX sensor-domain shift audit.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--out", default="reports/exp007_domain_shift")
    parser.add_argument("--predictions", default="", help="Optional OOF predictions.csv; only SVC_RBF rows are analyzed.")
    parser.add_argument("--sample-shift", default="",
                        help="Existing exp007_sample_shift.csv; used with --oof-only to avoid rereading NPZ cache.")
    parser.add_argument("--oof-only", action="store_true",
                        help="Run only the OOF error join using --sample-shift and --predictions.")
    parser.add_argument("--max-samples", type=int, default=0, help="Smoke-test limit; 0 processes all TEST-fold samples.")
    args = parser.parse_args()
    if args.max_samples < 0:
        print("ERROR: --max-samples must be >= 0.", file=sys.stderr)
        return 2

    out_dir = Path(args.out).expanduser().resolve()
    prediction_path = Path(args.predictions).expanduser().resolve() if args.predictions else None

    try:
        if args.oof_only:
            if prediction_path is None or not args.sample_shift:
                raise ValueError("--oof-only requires both --predictions and --sample-shift.")
            sample_shift_path = Path(args.sample_shift).expanduser().resolve()
            sample_df = read_csv(
                sample_shift_path,
                {"sample_id", "sample_shift_score", "median_common_coverage_pct",
                 "median_mask_disagreement_pct"},
                "EXP-007 sample-shift table",
            )
            association, bins = summarize_oof_errors(sample_df, prediction_path)
            out_dir.mkdir(parents=True, exist_ok=True)
            association.to_csv(out_dir / "exp007_oof_error_association.csv", index=False, encoding="utf-8-sig")
            bins.to_csv(out_dir / "exp007_oof_error_by_shift_quartile.csv", index=False, encoding="utf-8-sig")
            report_lines = [
                "# EXP-007 OOF error join",
                "",
                f"- Sample-shift rows: **{len(sample_df)}**",
                f"- OOF predictions source: {prediction_path}",
                f"- Sample-shift source: {sample_shift_path}",
                "- Association statistics use only SVC_RBF rows with a non-missing sample_shift_score.",
                "- error_rate_all_predictions uses every SVC_RBF prediction, including rows without sample metrics; scored-subset metrics use matched rows with a finite shift score.",
                "- Spearman and quartile error rates are descriptive post-hoc diagnostics, not causal estimates.",
                "- Interpret results only alongside common temperature coverage and mask disagreement.",
            ]
            (out_dir / "oof_join_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
            print(f"OOF association rows: {len(association)}")
            print(f"OOF quartile rows: {len(bins)}")
            print(f"OOF join reports: {out_dir}")
            return 0

        if args.sample_shift:
            raise ValueError("--sample-shift is only valid together with --oof-only.")

        feature_dir = Path(args.feature_dir).expanduser().resolve()
        folds_path = Path(args.folds).expanduser().resolve()
        inputs = load_inputs(feature_dir, folds_path)
        if args.max_samples:
            inputs = inputs.head(args.max_samples).copy()
        channel_rows: list[dict[str, Any]] = []
        mask_rows: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for index, row in enumerate(inputs.itertuples(index=False), start=1):
            meta = {
                "sample_id": str(row.sample_id), "pack": str(row.pack),
                "class_label": str(row.class_label), "fold_id": str(row.fold_id),
                "test_date": str(row.test_date),
            }
            try:
                x_a, x_b = load_tensor(feature_dir, str(row.feature_file), meta["sample_id"])
                pair, masks = compute_measurement_metrics(meta, x_a, x_b)
                channel_rows.extend(pair)
                mask_rows.extend(masks)
            except Exception as exc:
                errors.append({
                    "sample_id": meta["sample_id"], "pack": meta["pack"],
                    "error": f"{type(exc).__name__}: {exc}",
                })
            if index % 100 == 0 or index == len(inputs):
                print(f"Processed {index}/{len(inputs)} measurements")

        if not channel_rows:
            raise RuntimeError("No valid feature pairs were processed.")
        out_dir.mkdir(parents=True, exist_ok=True)
        channel_df = pd.DataFrame(channel_rows)
        mask_df = pd.DataFrame(mask_rows)
        channel_df, sample_df = add_robust_shift_scores(channel_df)
        channel_summary = summarize_channel_shift(channel_df)
        mask_summary = summarize_mask_shift(mask_df)
        sep_df = summarize_class_separability(channel_df)

        channel_df.to_csv(out_dir / "exp007_pair_channel_metrics.csv", index=False, encoding="utf-8-sig")
        sample_df.to_csv(out_dir / "exp007_sample_shift.csv", index=False, encoding="utf-8-sig")
        channel_summary.to_csv(out_dir / "exp007_shift_by_class_date.csv", index=False, encoding="utf-8-sig")
        mask_summary.to_csv(out_dir / "exp007_masks_by_class_date.csv", index=False, encoding="utf-8-sig")
        sep_df.to_csv(out_dir / "exp007_class_separability.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(errors, columns=["sample_id", "pack", "error"]).to_csv(
            out_dir / "exp007_errors.csv", index=False, encoding="utf-8-sig"
        )
        if prediction_path is not None:
            association, bins = summarize_oof_errors(sample_df, prediction_path)
            association.to_csv(out_dir / "exp007_oof_error_association.csv", index=False, encoding="utf-8-sig")
            bins.to_csv(out_dir / "exp007_oof_error_by_shift_quartile.csv", index=False, encoding="utf-8-sig")

        write_report(out_dir, sample_df, channel_summary, mask_summary, sep_df, errors, prediction_path)
        print(f"Finished: measurements={len(sample_df)}, channel_rows={len(channel_df)}, errors={len(errors)}")
        print(f"Reports: {out_dir}")
        return 0 if not errors else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
