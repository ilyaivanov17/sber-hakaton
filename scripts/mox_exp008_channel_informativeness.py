#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-008: mask-aware channel informativeness and OOF error diagnostics.

Reads the existing local (36, 100) baseline feature cache. No model is fitted,
no feature transformation is learned, and no cache or source data is modified.
All class statistics remain scoped within Pack. Fold TRAIN and TEST statistics
are computed independently; TEST values are explicitly diagnostic only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PHASES = (("cooling", 0, 17), ("heating", 18, 35))
CHANNELS = tuple(f"R{i}" for i in range(1, 18))
SENSORS = ("A", "B")
MIN_VALID_POINTS = 3
DEFAULT_MIN_CLASS_SAMPLES = 5
EPS = 1e-12


def read_csv(path: Path, required: set[str], description: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{description} is missing columns: {sorted(missing)}")
    return frame


def load_inputs(feature_dir: Path, folds_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    folds["split"] = folds["split"].astype(str).str.upper()
    if not folds["split"].isin(["TRAIN", "TEST"]).all():
        raise ValueError("Fold assignments contain an unknown split value.")
    test_meta = folds[folds["split"].eq("TEST")][
        ["sample_id", "pack", "class_label", "fold_id", "test_date"]
    ].copy()
    if test_meta.empty:
        raise ValueError("Fold assignments contain no TEST rows.")
    if test_meta["sample_id"].duplicated().any():
        raise ValueError("A sample_id occurs in more than one TEST fold.")
    if test_meta[["fold_id", "test_date"]].isna().any().any():
        raise ValueError("TEST fold metadata has missing fold_id/test_date values.")
    if folds.duplicated(["fold_id", "sample_id"]).any():
        raise ValueError("Duplicate sample_id within a fold assignment.")

    required_ids = set(test_meta["sample_id"])
    available_ids = set(manifest["sample_id"])
    missing_ids = sorted(required_ids - available_ids)
    if missing_ids:
        raise ValueError(
            f"Incomplete feature cache: {len(missing_ids)}/{len(required_ids)} "
            f"CV samples are missing; examples={missing_ids[:5]}"
        )

    selected = manifest[manifest["sample_id"].isin(required_ids)].copy()
    meta = selected.merge(
        test_meta, on="sample_id", how="inner", suffixes=("_manifest", "_fold"),
        validate="one_to_one",
    )
    for field in ("pack", "class_label"):
        left = meta[f"{field}_manifest"].astype(str).reset_index(drop=True)
        right = meta[f"{field}_fold"].astype(str).reset_index(drop=True)
        if not left.equals(right):
            raise ValueError(f"Feature manifest and TEST folds disagree on {field}.")
    meta["pack"] = meta["pack_fold"].astype(str)
    meta["class_label"] = meta["class_label_fold"].astype(str)
    meta = meta[["sample_id", "pack", "class_label", "fold_id", "test_date", "feature_file"]]
    meta = meta.sort_values(["pack", "test_date", "sample_id"]).reset_index(drop=True)

    missing_files = [
        str(feature_dir / Path(relative_file))
        for relative_file in meta["feature_file"].astype(str)
        if not (feature_dir / Path(relative_file)).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Incomplete feature cache: {len(missing_files)} files are missing; "
            f"examples={missing_files[:5]}"
        )
    return meta, folds


def load_tensor(feature_dir: Path, relative_file: str, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    path = feature_dir / Path(relative_file)
    with np.load(path, allow_pickle=False) as archive:
        if "X_A" not in archive or "X_B" not in archive:
            raise ValueError(f"{sample_id}: NPZ must contain X_A and X_B.")
        x_a = np.asarray(archive["X_A"], dtype=np.float32)
        x_b = np.asarray(archive["X_B"], dtype=np.float32)
    if x_a.shape != (36, 100) or x_b.shape != (36, 100):
        raise ValueError(f"{sample_id}: expected A/B shape (36,100), got {x_a.shape}/{x_b.shape}.")
    if not np.isfinite(x_a).all() or not np.isfinite(x_b).all():
        raise ValueError(f"{sample_id}: non-finite value in feature cache.")
    for tensor in (x_a, x_b):
        for mask_index in (17, 35):
            mask = tensor[mask_index]
            if np.any((mask < -EPS) | (mask > 1.0 + EPS)):
                raise ValueError(f"{sample_id}: validity mask contains values outside [0,1].")
    return x_a, x_b


def quantile_iqr(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return float("nan")
    q25, q75 = np.quantile(values, [0.25, 0.75])
    return float(q75 - q25)


def extract_measurement_features(
    meta: dict[str, str],
    x_a: np.ndarray,
    x_b: np.ndarray,
    temperature_min_c: float = 168.0,
    temperature_max_c: float = 395.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    feature_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    grid = np.linspace(temperature_min_c, temperature_max_c, 100, dtype=np.float64)
    for phase, value_start, mask_index in PHASES:
        masks: dict[str, np.ndarray] = {}
        for sensor, tensor in (("A", x_a), ("B", x_b)):
            mask = tensor[mask_index] > 0.5
            masks[sensor] = mask
            valid_indices = np.flatnonzero(mask)
            support_min = float(grid[valid_indices[0]]) if valid_indices.size else float("nan")
            support_max = float(grid[valid_indices[-1]]) if valid_indices.size else float("nan")
            support_rows.append({
                **meta, "sensor": sensor, "phase": phase,
                "n_valid_points": int(valid_indices.size),
                "coverage_pct": float(mask.mean() * 100.0),
                "support_min_c": support_min,
                "support_max_c": support_max,
                "support_span_c": (
                    float(support_max - support_min) if valid_indices.size else float("nan")
                ),
                "has_support": bool(valid_indices.size),
            })
            for channel_index, channel in enumerate(CHANNELS):
                values = tensor[value_start + channel_index, mask].astype(np.float64)
                n_valid = int(values.size)
                feature_rows.append({
                    **meta, "sensor": sensor, "phase": phase, "channel": channel,
                    "n_valid_points": n_valid,
                    "coverage_pct": float(mask.mean() * 100.0),
                    "measurement_median": float(np.median(values)) if n_valid else float("nan"),
                    "measurement_iqr": quantile_iqr(values),
                    "measurement_min": float(np.min(values)) if n_valid else float("nan"),
                    "measurement_max": float(np.max(values)) if n_valid else float("nan"),
                    "valid_for_stats": bool(n_valid >= MIN_VALID_POINTS),
                })

        common = masks["A"] & masks["B"]
        common_indices = np.flatnonzero(common)
        common_min = float(grid[common_indices[0]]) if common_indices.size else float("nan")
        common_max = float(grid[common_indices[-1]]) if common_indices.size else float("nan")
        support_rows.append({
            **meta, "sensor": "A_vs_B", "phase": phase,
            "n_valid_points": int(common_indices.size),
            "coverage_pct": float(common.mean() * 100.0),
            "support_min_c": common_min,
            "support_max_c": common_max,
            "support_span_c": (
                float(common_max - common_min) if common_indices.size else float("nan")
            ),
            "has_support": bool(common_indices.size),
        })
    return feature_rows, support_rows


def summarize_channel_summary(
    feature_df: pd.DataFrame,
    min_class_samples: int = DEFAULT_MIN_CLASS_SAMPLES,
) -> pd.DataFrame:
    rows = []
    keys = ["pack", "phase", "sensor", "channel"]
    for key, part in feature_df.groupby(keys, sort=True, dropna=False):
        valid = part[part["valid_for_stats"].astype(bool)].copy()
        medians = valid["measurement_median"].dropna().to_numpy(dtype=np.float64)
        center = float(np.median(medians)) if medians.size else float("nan")
        spread = quantile_iqr(medians)
        within = valid["measurement_iqr"].dropna().to_numpy(dtype=np.float64)
        median_within_iqr = float(np.median(within)) if within.size else float("nan")
        class_counts = valid.groupby("class_label")["sample_id"].nunique()
        n_measurements = int(part["sample_id"].nunique())
        n_valid = int(valid["sample_id"].nunique())
        threshold = max(EPS, abs(center) * 1e-6) if np.isfinite(center) else EPS
        rows.append({
            "pack": key[0], "phase": key[1], "sensor": key[2], "channel": key[3],
            "n_measurements": n_measurements, "n_valid_measurements": n_valid,
            "valid_measurements_pct": float(100 * n_valid / n_measurements) if n_measurements else float("nan"),
            "missing_measurements_pct": float(100 * (n_measurements - n_valid) / n_measurements) if n_measurements else float("nan"),
            "median_valid_points": float(part["n_valid_points"].median()) if n_measurements else float("nan"),
            "median_coverage_pct": float(part["coverage_pct"].median()) if n_measurements else float("nan"),
            "median_measurement_value": center, "measurement_median_iqr": spread,
            "median_within_measurement_iqr": median_within_iqr,
            "n_classes_observed": int(class_counts.size),
            "n_classes_sufficient": int((class_counts >= min_class_samples).sum()),
            "near_zero_variability": bool(np.isfinite(spread) and spread <= threshold),
            "near_zero_signal": bool(np.isfinite(center) and abs(center) <= EPS),
            "variability_threshold": threshold,
            "scope": "all_measurements_descriptive_not_for_feature_selection",
        })
    return pd.DataFrame(rows)


def empirical_overlap(values_a: np.ndarray, values_b: np.ndarray, bins: int = 20) -> float:
    """Shared-bin histogram overlap coefficient; descriptive, not a significance test."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not a.size or not b.size:
        return float("nan")
    low, high = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    if high - low <= EPS:
        return 1.0
    bin_count = max(5, min(int(bins), int(np.sqrt(a.size + b.size)) + 1))
    edges = np.linspace(low, high, bin_count + 1)
    hist_a, _ = np.histogram(a, bins=edges, density=True)
    hist_b, _ = np.histogram(b, bins=edges, density=True)
    score = float(np.minimum(hist_a, hist_b).sum() * (edges[1] - edges[0]))
    return float(np.clip(score, 0.0, 1.0))


def separability_metrics(
    part: pd.DataFrame,
    min_class_samples: int = DEFAULT_MIN_CLASS_SAMPLES,
) -> dict[str, Any]:
    eligible = part["measurement_median"].notna()
    if "valid_for_stats" in part.columns:
        eligible &= part["valid_for_stats"].astype(bool)
    valid = part.loc[eligible].copy()
    counts = valid.groupby("class_label")["sample_id"].nunique()
    eligible_classes = counts[counts >= min_class_samples].index.tolist()
    class_values = {
        str(label): valid.loc[valid["class_label"].eq(label), "measurement_median"].to_numpy(dtype=np.float64)
        for label in eligible_classes
    }
    class_medians = {label: float(np.median(values)) for label, values in class_values.items() if values.size}
    if len(class_medians) >= 2:
        medians = np.asarray(list(class_medians.values()), dtype=np.float64)
        between_range = float(medians.max() - medians.min())
        within = [quantile_iqr(values) for values in class_values.values()]
        within = [value for value in within if np.isfinite(value)]
        within_iqr = float(np.median(within)) if within else float("nan")
        ratio = float(between_range / within_iqr) if np.isfinite(within_iqr) and within_iqr > EPS else float("nan")
        labels = sorted(class_values)
        overlaps = [
            empirical_overlap(class_values[left], class_values[right])
            for i, left in enumerate(labels) for right in labels[i + 1:]
        ]
        overlaps = [value for value in overlaps if np.isfinite(value)]
        distances = [
            abs(class_medians[left] - class_medians[right])
            for i, left in enumerate(labels) for right in labels[i + 1:]
        ]
        mean_overlap = float(np.mean(overlaps)) if overlaps else float("nan")
        max_overlap = float(np.max(overlaps)) if overlaps else float("nan")
        mean_distance = float(np.mean(distances)) if distances else float("nan")
        n_pairs = len(overlaps)
    else:
        between_range = within_iqr = ratio = float("nan")
        mean_overlap = max_overlap = mean_distance = float("nan")
        n_pairs = 0
    class_counts = ";".join(
        f"{label}:{int(counts[label])}" for label in sorted(counts.index.astype(str))
    )
    return {
        "n_measurements": int(valid["sample_id"].nunique()),
        "n_classes_observed": int(counts.size),
        "n_classes_sufficient": int(len(eligible_classes)),
        "class_sample_counts": class_counts,
        "between_class_median_range": between_range,
        "mean_pairwise_class_median_distance": mean_distance,
        "median_within_class_iqr": within_iqr,
        "between_within_ratio": ratio,
        "mean_pairwise_distribution_overlap": mean_overlap,
        "max_pairwise_distribution_overlap": max_overlap,
        "n_class_pairs": int(n_pairs),
        "min_class_samples": int(min_class_samples),
    }


def summarize_class_separability(
    feature_df: pd.DataFrame,
    min_class_samples: int = DEFAULT_MIN_CLASS_SAMPLES,
) -> pd.DataFrame:
    rows = []
    for key, part in feature_df.groupby(["pack", "phase", "sensor", "channel"], sort=True):
        rows.append({
            "pack": key[0], "phase": key[1], "sensor": key[2], "channel": key[3],
            **separability_metrics(part, min_class_samples),
            "scope": "all_measurements_descriptive_not_for_feature_selection",
        })
    return pd.DataFrame(rows)


def build_fold_stability(
    feature_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    min_class_samples: int = DEFAULT_MIN_CLASS_SAMPLES,
) -> pd.DataFrame:
    """Compute train and diagnostic test separability independently per date fold."""
    rows = []
    for fold_id in sorted(folds_df["fold_id"].unique()):
        fold = folds_df[folds_df["fold_id"].eq(fold_id)]
        packs = fold["pack"].unique().tolist()
        if len(packs) != 1:
            raise ValueError(f"{fold_id}: expected one Pack per fold, got {packs}.")
        pack = str(packs[0])
        train_ids = set(fold.loc[fold["split"].eq("TRAIN"), "sample_id"])
        test_ids = set(fold.loc[fold["split"].eq("TEST"), "sample_id"])
        if not train_ids or not test_ids:
            raise ValueError(f"{fold_id}: TRAIN and TEST must both be non-empty.")
        pack_features = feature_df[feature_df["pack"].eq(pack)]
        train = pack_features[pack_features["sample_id"].isin(train_ids)]
        test = pack_features[pack_features["sample_id"].isin(test_ids)]
        if train["sample_id"].nunique() != len(train_ids) or test["sample_id"].nunique() != len(test_ids):
            raise ValueError(f"{fold_id}: incomplete TRAIN or TEST feature coverage.")
        group_keys = sorted(set(zip(pack_features["phase"], pack_features["sensor"], pack_features["channel"])))
        fold_rows = []
        for phase, sensor, channel in group_keys:
            tr = train[train["phase"].eq(phase) & train["sensor"].eq(sensor) & train["channel"].eq(channel)]
            te = test[test["phase"].eq(phase) & test["sensor"].eq(sensor) & test["channel"].eq(channel)]
            tr_stats = separability_metrics(tr, min_class_samples)
            te_stats = separability_metrics(te, min_class_samples)
            fold_rows.append({
                "pack": pack, "fold_id": str(fold_id), "test_date": str(fold.iloc[0]["test_date"]),
                "phase": phase, "sensor": sensor, "channel": channel,
                "n_train_measurements": tr_stats["n_measurements"],
                "n_test_measurements": te_stats["n_measurements"],
                "train_n_classes_sufficient": tr_stats["n_classes_sufficient"],
                "test_n_classes_sufficient": te_stats["n_classes_sufficient"],
                "train_between_within_ratio": tr_stats["between_within_ratio"],
                "test_between_within_ratio_diagnostic": te_stats["between_within_ratio"],
                "train_mean_pairwise_overlap": tr_stats["mean_pairwise_distribution_overlap"],
                "test_mean_pairwise_overlap_diagnostic": te_stats["mean_pairwise_distribution_overlap"],
                "train_median_within_class_iqr": tr_stats["median_within_class_iqr"],
                "test_median_within_class_iqr_diagnostic": te_stats["median_within_class_iqr"],
                "test_statistics_are_diagnostic_only": True,
                "test_used_for_channel_selection": False,
            })
        frame = pd.DataFrame(fold_rows)
        ranks = ["pack", "phase", "sensor"]
        frame["train_rank"] = frame.groupby(ranks)["train_between_within_ratio"].rank(
            method="min", ascending=False
        )
        frame["test_rank_diagnostic_only"] = frame.groupby(ranks)[
            "test_between_within_ratio_diagnostic"
        ].rank(method="min", ascending=False)
        rows.extend(frame.to_dict(orient="records"))

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    rank_summary = result.groupby(
        ["pack", "phase", "sensor", "channel"], as_index=False
    ).agg(
        mean_train_rank_across_folds=("train_rank", "mean"),
        std_train_rank_across_folds=("train_rank", "std"),
        top3_train_rank_folds=("train_rank", lambda values: int((values <= 3).sum())),
        n_folds_ranked=("train_rank", "count"),
    )
    result = result.merge(
        rank_summary,
        on=["pack", "phase", "sensor", "channel"],
        how="left",
        validate="many_to_one",
    )
    agreement_rows = []
    for key, part in result.groupby(["pack", "fold_id", "phase"], sort=True):
        pivot = part.pivot(index="channel", columns="sensor", values="train_rank")
        rho = pivot["A"].corr(pivot["B"], method="spearman") if {"A", "B"}.issubset(pivot.columns) else float("nan")
        agreement_rows.append({
            "pack": key[0], "fold_id": key[1], "phase": key[2],
            "train_rank_spearman_A_vs_B": float(rho),
        })
    agreement_df = pd.DataFrame(agreement_rows)
    result = result.merge(agreement_df, on=["pack", "fold_id", "phase"], how="left", validate="many_to_one")
    result["rank_stability_scope"] = "TRAIN_only; TEST metrics are diagnostic only"
    return result.sort_values(["pack", "fold_id", "phase", "sensor", "train_rank", "channel"])


def summarize_pack4_support(mask_df: pd.DataFrame) -> pd.DataFrame:
    pack4 = mask_df[mask_df["pack"].eq("Pack_4")].copy()
    rows = []
    for key, part in pack4.groupby(["sensor", "phase"], sort=True):
        rows.append({
            "pack": "Pack_4", "sensor": key[0], "phase": key[1],
            "n_measurements": int(part["sample_id"].nunique()),
            "median_coverage_pct": float(part["coverage_pct"].median()),
            "p10_coverage_pct": float(part["coverage_pct"].quantile(0.10)),
            "p90_coverage_pct": float(part["coverage_pct"].quantile(0.90)),
            "median_valid_points": float(part["n_valid_points"].median()),
            "median_support_min_c": float(part["support_min_c"].median()),
            "median_support_max_c": float(part["support_max_c"].median()),
            "median_support_span_c": float(part["support_span_c"].median()),
            "n_zero_support": int((part["n_valid_points"] == 0).sum()),
        })
    return pd.DataFrame(rows)


def build_oof_tables(
    predictions_path: Path,
    mask_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
        raise ValueError("Duplicate SVC_RBF OOF prediction keys.")

    support = mask_df[mask_df["sensor"].isin(SENSORS)].pivot(
        index=["sample_id", "pack"], columns=["sensor", "phase"],
        values=["coverage_pct", "n_valid_points"],
    )
    support.columns = [f"{sensor}_{phase}_{metric}" for metric, sensor, phase in support.columns]
    merged = predictions.merge(
        support.reset_index(), on=["sample_id", "pack"], how="left", validate="many_to_one"
    )
    merged["target_sensor"] = merged["direction"].map({
        "A_to_B": "B", "B_to_A": "A", "A_to_A": "A", "B_to_B": "B"
    })
    if merged["target_sensor"].isna().any():
        bad = sorted(merged.loc[merged["target_sensor"].isna(), "direction"].unique())
        raise ValueError(f"Unknown OOF directions: {bad}")
    for sensor in SENSORS:
        selection = merged["target_sensor"].eq(sensor)
        for phase in ("cooling", "heating"):
            merged.loc[selection, f"target_{phase}_coverage_pct"] = merged.loc[
                selection, f"{sensor}_{phase}_coverage_pct"
            ]
            merged.loc[selection, f"target_{phase}_valid_points"] = merged.loc[
                selection, f"{sensor}_{phase}_n_valid_points"
            ]
    merged["target_min_phase_coverage_pct"] = merged[
        ["target_cooling_coverage_pct", "target_heating_coverage_pct"]
    ].min(axis=1, skipna=False)
    merged["is_error"] = merged["true_label"].astype(str).ne(
        merged["predicted_label"].astype(str)
    ).astype(int)
    merged["coverage_bin"] = pd.cut(
        merged["target_min_phase_coverage_pct"],
        bins=[-0.001, 25.0, 50.0, 75.0, 100.001],
        labels=["0-<25", "25-<50", "50-<75", "75-100"],
        right=False,
    ).astype("string").fillna("missing_support")

    confusion_rows, pair_rows, support_rows = [], [], []
    for keys, part in merged.groupby(["pack", "direction", "model"], sort=True):
        labels = sorted(set(part["true_label"].astype(str)) | set(part["predicted_label"].astype(str)))
        true_counts = part.groupby("true_label").size().to_dict()
        for true_label in labels:
            n_true = int(true_counts.get(true_label, 0))
            for predicted_label in labels:
                count = int((
                    part["true_label"].astype(str).eq(true_label)
                    & part["predicted_label"].astype(str).eq(predicted_label)
                ).sum())
                confusion_rows.append({
                    "pack": keys[0], "direction": keys[1], "model": keys[2],
                    "true_label": true_label, "predicted_label": predicted_label,
                    "n_true_class": n_true, "confusion_count": count,
                    "is_diagonal": bool(true_label == predicted_label),
                    "cell_fraction_of_true_class": float(count / n_true) if n_true else float("nan"),
                    "n_predictions_in_direction": int(len(part)),
                    "direction_error_rate": float(part["is_error"].mean()),
                })
                if true_label != predicted_label and count:
                    pair_rows.append({
                        "pack": keys[0], "direction": keys[1], "model": keys[2],
                        "true_label": true_label, "predicted_label": predicted_label,
                        "confusion_count": count, "n_true_class": n_true,
                        "pair_error_rate_of_true_class": float(count / n_true) if n_true else float("nan"),
                        "direction_error_rate": float(part["is_error"].mean()),
                    })
    for keys, part in merged.groupby(
        ["pack", "direction", "model", "target_sensor", "coverage_bin"],
        sort=True, dropna=False, observed=True,
    ):
        support_rows.append({
            "pack": keys[0], "direction": keys[1], "model": keys[2],
            "target_sensor": keys[3], "target_min_phase_coverage_bin": str(keys[4]),
            "n_predictions": int(len(part)), "n_errors": int(part["is_error"].sum()),
            "error_rate": float(part["is_error"].mean()),
            "median_target_cooling_coverage_pct": float(part["target_cooling_coverage_pct"].median()),
            "median_target_heating_coverage_pct": float(part["target_heating_coverage_pct"].median()),
            "observed_classes": int(part["true_label"].nunique()),
            "support_rows_missing": bool(part["target_min_phase_coverage_pct"].isna().all()),
        })
    confusion_df = pd.DataFrame(confusion_rows)
    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df = pair_df.sort_values(
            ["pack", "direction", "confusion_count", "true_label", "predicted_label"],
            ascending=[True, True, False, True, True],
        )
    return confusion_df, pair_df, pd.DataFrame(support_rows)


def build_oof_channel_error_diagnostics(
    feature_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    predictions_path: Path,
    min_class_samples: int = DEFAULT_MIN_CLASS_SAMPLES,
) -> pd.DataFrame:
    """Compare OOF target values to source-TRAIN class medians, one channel at a time.

    This is a fold-aware univariate diagnostic, not an attribution of the fitted
    RBF SVC. Source class centres are estimated only from each fold's TRAIN set.
    """
    predictions = read_csv(
        predictions_path,
        {"fold_id", "sample_id", "pack", "direction", "model", "true_label", "predicted_label"},
        "OOF predictions for channel diagnostics",
    )
    predictions = predictions[predictions["model"].eq("SVC_RBF")].copy()
    if predictions.empty:
        raise ValueError("OOF predictions contain no SVC_RBF rows for channel diagnostics.")
    duplicate_key = ["sample_id", "pack", "direction", "model"]
    if predictions.duplicated(duplicate_key).any():
        raise ValueError("Duplicate SVC_RBF OOF prediction keys in channel diagnostics.")

    sensor_map = {
        "A_to_B": ("A", "B"), "B_to_A": ("B", "A"),
        "A_to_A": ("A", "A"), "B_to_B": ("B", "B"),
    }
    records: list[dict[str, Any]] = []
    for fold_id, fold_predictions in predictions.groupby("fold_id", sort=True):
        fold = folds_df[folds_df["fold_id"].eq(fold_id)]
        if fold.empty:
            raise ValueError(f"Predictions refer to unknown fold_id: {fold_id}")
        pack_values = fold["pack"].unique().tolist()
        if len(pack_values) != 1:
            raise ValueError(f"{fold_id}: expected one Pack for channel diagnostics.")
        pack = str(pack_values[0])
        if not fold_predictions["pack"].astype(str).eq(pack).all():
            raise ValueError(f"{fold_id}: OOF prediction Pack disagrees with fold metadata.")
        train_ids = set(fold.loc[fold["split"].eq("TRAIN"), "sample_id"])
        test_ids = set(fold.loc[fold["split"].eq("TEST"), "sample_id"])
        for direction, prediction_part in fold_predictions.groupby("direction", sort=True):
            predicted_ids = set(prediction_part["sample_id"].astype(str))
            if not predicted_ids.issubset(test_ids):
                bad_ids = sorted(predicted_ids - test_ids)
                raise ValueError(
                    f"{fold_id}/{direction}: OOF predictions contain samples not assigned to TEST: {bad_ids[:5]}"
                )
            if direction not in sensor_map:
                raise ValueError(f"Unknown OOF direction: {direction}")
            source_sensor, target_sensor = sensor_map[direction]
            source_rows = feature_df[
                feature_df["pack"].eq(pack)
                & feature_df["sensor"].eq(source_sensor)
                & feature_df["sample_id"].isin(train_ids)
                & feature_df["valid_for_stats"].astype(bool)
            ]
            target_rows = feature_df[
                feature_df["pack"].eq(pack)
                & feature_df["sensor"].eq(target_sensor)
                & feature_df["sample_id"].isin(predicted_ids)
                & feature_df["valid_for_stats"].astype(bool)
            ]
            target_labels = target_rows.groupby("sample_id")["class_label"].first().to_dict()
            for prediction in prediction_part.itertuples(index=False):
                observed_label = target_labels.get(str(prediction.sample_id))
                if observed_label is not None and str(observed_label) != str(prediction.true_label):
                    raise ValueError(
                        f"{prediction.sample_id}: OOF true_label disagrees with feature manifest "
                        f"({prediction.true_label!r} vs {observed_label!r})."
                    )
            for phase in ("cooling", "heating"):
                for channel in CHANNELS:
                    train_channel = source_rows[
                        source_rows["phase"].eq(phase) & source_rows["channel"].eq(channel)
                    ]
                    counts = train_channel.groupby("class_label")["sample_id"].nunique()
                    centers = train_channel.groupby("class_label")["measurement_median"].median()
                    centers = centers[counts >= min_class_samples]
                    if len(centers) < 2:
                        continue
                    target_channel = target_rows[
                        target_rows["phase"].eq(phase) & target_rows["channel"].eq(channel)
                    ].set_index("sample_id")
                    for prediction in prediction_part.itertuples(index=False):
                        if prediction.sample_id not in target_channel.index:
                            continue
                        target_value = target_channel.loc[prediction.sample_id, "measurement_median"]
                        if isinstance(target_value, pd.Series) or pd.isna(target_value):
                            continue
                        true_label = str(prediction.true_label)
                        if true_label not in centers.index:
                            continue
                        true_distance = abs(float(target_value) - float(centers.loc[true_label]))
                        other_centers = centers.drop(index=true_label)
                        nearest_other_distance = float(
                            np.min(np.abs(other_centers.to_numpy(dtype=np.float64) - float(target_value)))
                        )
                        records.append({
                            "pack": pack, "fold_id": str(fold_id),
                            "direction": direction, "source_sensor": source_sensor,
                            "target_sensor": target_sensor, "phase": phase, "channel": channel,
                            "sample_id": str(prediction.sample_id), "true_label": true_label,
                            "predicted_label": str(prediction.predicted_label),
                            "is_error": int(true_label != str(prediction.predicted_label)),
                            "n_source_train_class_centers": int(len(centers)),
                            "distance_to_true_source_class_median": float(true_distance),
                            "distance_to_nearest_other_source_class_median": nearest_other_distance,
                            "true_vs_other_margin": float(nearest_other_distance - true_distance),
                            "test_diagnostic_only": True,
                        })
    if not records:
        return pd.DataFrame(columns=[
            "pack", "direction", "source_sensor", "target_sensor", "phase", "channel",
            "n_scored_measurements", "n_errors", "error_rate_channel_subset",
            "median_margin_all", "median_margin_correct", "median_margin_errors",
            "correct_minus_error_margin_gap", "test_diagnostic_only",
        ])
    raw = pd.DataFrame(records)
    rows = []
    keys = ["pack", "direction", "source_sensor", "target_sensor", "phase", "channel"]
    for key, part in raw.groupby(keys, sort=True):
        correct = part.loc[part["is_error"].eq(0), "true_vs_other_margin"]
        errors = part.loc[part["is_error"].eq(1), "true_vs_other_margin"]
        median_correct = float(correct.median()) if not correct.empty else float("nan")
        median_errors = float(errors.median()) if not errors.empty else float("nan")
        rows.append({
            **dict(zip(keys, key)),
            "n_scored_measurements": int(len(part)),
            "n_errors": int(part["is_error"].sum()),
            "error_rate_channel_subset": float(part["is_error"].mean()),
            "median_margin_all": float(part["true_vs_other_margin"].median()),
            "median_margin_correct": median_correct,
            "median_margin_errors": median_errors,
            "correct_minus_error_margin_gap": (
                median_correct - median_errors
                if np.isfinite(median_correct) and np.isfinite(median_errors) else float("nan")
            ),
            "test_diagnostic_only": True,
            "diagnostic_method": "distance margin to source-TRAIN class medians; not SVC feature attribution",
        })
    return pd.DataFrame(rows)


def write_report(
    out_dir: Path, meta: pd.DataFrame, feature_df: pd.DataFrame,
    channel_df: pd.DataFrame, separability_df: pd.DataFrame,
    stability_df: pd.DataFrame, pack4_df: pd.DataFrame,
    confusion_df: pd.DataFrame, pair_errors_df: pd.DataFrame,
    support_error_df: pd.DataFrame, channel_error_df: pd.DataFrame,
    limited: bool, predictions_path: Path | None,
) -> None:
    lines = [
        "# EXP-008 — информативность каналов и диагностика OOF-ошибок",
        "",
        f"- Processed measurements: **{len(meta)}**",
        f"- Feature rows: **{len(feature_df)}**",
        "- Feature-cache read errors: **0** (the run aborts on an invalid/missing cache item)",
        f"- Packs: **{meta['pack'].nunique()}**",
        "- Production preprocessing and baseline feature cache were not modified.",
        "- No classifier, scaler, feature selector or domain adaptation was fitted.",
        "- Classes remain scoped within Pack.",
    ]
    if limited:
        lines += [
            "",
            "**SMOKE RUN:** limited sample only; fold-stability and OOF joins were intentionally skipped.",
        ]
    else:
        lines += [
            "",
            "- Fold TRAIN metrics and ranks use TRAIN rows within each fold only.",
            "- Fold TEST metrics are separately emitted as diagnostic-only information.",
            "- All-measurement summaries are descriptive and must not be used to select features.",
        ]

    zero = channel_df.groupby(["pack", "phase", "sensor"], as_index=False).agg(
        channels=("channel", "nunique"),
        near_zero_variability_channels=("near_zero_variability", "sum"),
        near_zero_signal_channels=("near_zero_signal", "sum"),
    )
    zero["near_zero_variability_pct"] = 100.0 * zero["near_zero_variability_channels"] / zero["channels"]
    zero["near_zero_signal_pct"] = 100.0 * zero["near_zero_signal_channels"] / zero["channels"]
    lines += [
        "", "## Каналы с нулевой или почти нулевой вариативностью", "",
        "| Pack | Phase | Sensor | Channels | Near-zero variability | Share | Near-zero signal | Share |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in zero.itertuples(index=False):
        lines.append(
            f"| {row.pack} | {row.phase} | {row.sensor} | {int(row.channels)} | "
            f"{int(row.near_zero_variability_channels)} | {row.near_zero_variability_pct:.1f}% | "
            f"{int(row.near_zero_signal_channels)} | {row.near_zero_signal_pct:.1f}% |"
        )

    if not stability_df.empty:
        stable = stability_df.drop_duplicates(["pack", "phase", "sensor", "channel"])
        lines += [
            "", "## Наиболее устойчивые каналы по TRAIN-fold рангу", "",
            "Средний ранг и top-3 частота рассчитаны только по TRAIN внутри соответствующего fold. TEST rank не участвует в выборе.",
            "", "| Pack | Phase | Sensor | Channel | Mean TRAIN rank | SD rank | Top-3 folds |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for (pack, phase, sensor), part in stable.groupby(["pack", "phase", "sensor"], sort=True):
            for row in part.sort_values(["mean_train_rank_across_folds", "channel"]).head(3).itertuples(index=False):
                sd = row.std_train_rank_across_folds
                lines.append(
                    f"| {pack} | {phase} | {sensor} | {row.channel} | "
                    f"{row.mean_train_rank_across_folds:.2f} | "
                    f"{sd if pd.notna(sd) else float('nan'):.2f} | "
                    f"{int(row.top3_train_rank_folds)}/{int(row.n_folds_ranked)} |"
                )
        agreement = stability_df.groupby(["pack", "phase"], as_index=False).agg(
            train_rank_agreement_A_vs_B_mean=("train_rank_spearman_A_vs_B", "mean"),
            train_rank_agreement_A_vs_B_std=("train_rank_spearman_A_vs_B", "std"),
        ).drop_duplicates(["pack", "phase"])
        lines += [
            "", "TRAIN rank agreement between sensors (Spearman across 17 channels; fold-level):",
            "", "| Pack | Phase | Mean A/B rank rho | SD |", "|---|---|---:|---:|",
        ]
        for row in agreement.itertuples(index=False):
            sd = row.train_rank_agreement_A_vs_B_std
            lines.append(
                f"| {row.pack} | {row.phase} | {row.train_rank_agreement_A_vs_B_mean:.3f} | "
                f"{sd if pd.notna(sd) else float('nan'):.3f} |"
            )

    if not separability_df.empty:
        lines += [
            "", "## Описательная разделимость классов", "",
            "Between/within = range of class medians / median within-class IQR. Pairwise overlap is a shared-bin histogram overlap coefficient; it depends on binning and sample count.",
            "", "| Pack | Phase | Sensor | Channel | Classes sufficient | Between/within | Mean pair overlap |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for (pack, phase, sensor), part in separability_df.groupby(["pack", "phase", "sensor"], sort=True):
            top = part.sort_values("between_within_ratio", ascending=False, na_position="last").head(3)
            for row in top.itertuples(index=False):
                ratio = f"{row.between_within_ratio:.3f}" if pd.notna(row.between_within_ratio) else "n/a"
                overlap = f"{row.mean_pairwise_distribution_overlap:.3f}" if pd.notna(row.mean_pairwise_distribution_overlap) else "n/a"
                lines.append(
                    f"| {pack} | {phase} | {sensor} | {row.channel} | "
                    f"{int(row.n_classes_sufficient)} | {ratio} | {overlap} |"
                )

    lines += [
        "", "## Pack 4 — температурная поддержка", "",
        "Поддержка каждого сенсора показана отдельно. A_vs_B — пересечение validity masks. Нулевое пересечение — отсутствие общих поддержанных точек, а не нулевой сдвиг.",
        "", "| Sensor | Phase | Measurements | Median coverage | P10–P90 coverage | Median support min–max (°C) | Zero support |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in pack4_df.itertuples(index=False):
        lo = row.median_support_min_c if pd.notna(row.median_support_min_c) else float("nan")
        hi = row.median_support_max_c if pd.notna(row.median_support_max_c) else float("nan")
        lines.append(
            f"| {row.sensor} | {row.phase} | {int(row.n_measurements)} | "
            f"{row.median_coverage_pct:.2f}% | {row.p10_coverage_pct:.2f}–{row.p90_coverage_pct:.2f}% | "
            f"{lo:.1f}–{hi:.1f} | {int(row.n_zero_support)} |"
        )

    if predictions_path is not None and not confusion_df.empty:
        lines += [
            "", "## OOF ошибки и покрытие target-side", "",
            f"Источник predictions: {predictions_path}. Использованы только SVC_RBF. Для A→B/B→B оценивается поддержка B; для B→A/A→A — A.",
            "", "### Самые частые ошибки между классами", "",
            "| Pack | Direction | True class | Predicted class | Count | Pair error / true class |",
            "|---|---|---|---|---:|---:|",
        ]
        for row in pair_errors_df.head(30).itertuples(index=False):
            lines.append(
                f"| {row.pack} | {row.direction} | {row.true_label} | {row.predicted_label} | "
                f"{int(row.confusion_count)} | {row.pair_error_rate_of_true_class:.3f} |"
            )
        lines += [
            "", "### Ошибки по минимальному покрытию фаз целевого сенсора", "",
            "| Pack | Direction | Target | Coverage bin | Predictions | Errors | Error rate |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for row in support_error_df.itertuples(index=False):
            lines.append(
                f"| {row.pack} | {row.direction} | {row.target_sensor} | "
                f"{row.target_min_phase_coverage_bin} | {int(row.n_predictions)} | "
                f"{int(row.n_errors)} | {row.error_rate:.3f} |"
            )
    else:
        lines += [
            "", "## OOF анализ", "",
            "Не запускался. Для confusion matrix и ошибки по target-side coverage передайте --predictions reports/exp006_embargo_00/predictions.csv.",
        ]

    if not channel_error_df.empty:
        lines += [
            "", "## Fold-aware channel margin vs OOF errors", "",
            "For each OOF sample, each channel is compared with class medians estimated only on source-side TRAIN. The margin is nearest-other-class distance minus true-class distance. This is a univariate diagnostic, not attribution of the fitted RBF SVC and not a feature-selection criterion.",
            "", "| Pack | Direction | Phase | Channel | N | Errors | Median margin correct | Median margin errors |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        ranked = channel_error_df.sort_values(
            ["pack", "direction", "correct_minus_error_margin_gap"],
            ascending=[True, True, False], na_position="last"
        )
        for (pack, direction), part in ranked.groupby(["pack", "direction"], sort=True):
            for row in part.head(4).itertuples(index=False):
                mc = row.median_margin_correct if pd.notna(row.median_margin_correct) else float("nan")
                me = row.median_margin_errors if pd.notna(row.median_margin_errors) else float("nan")
                lines.append(
                    f"| {pack} | {direction} | {row.phase} | {row.channel} | "
                    f"{int(row.n_scored_measurements)} | {int(row.n_errors)} | {mc:.4g} | {me:.4g} |"
                )

    lines += [
        "", "## Ограничения интерпретации", "",
        "- All-measurement summaries include held-out samples and are descriptive only; they cannot select features or transformations.",
        "- Only TRAIN-side fold statistics determine mean training ranks. TEST statistics are diagnostic-only.",
        "- A high between/within ratio is univariate description, not cross-validated classification performance.",
        "- Histogram overlap depends on binning; it is not a significance test.",
        "- Near-zero within-class IQR makes the ratio undefined; NaN is retained rather than replaced by zero or infinity.",
        "- The current tensor has one shared validity mask per phase and sensor; it does not represent independent channel dropout.",
        "- Pack 4 support is summarized separately for A and B. Paired curve comparison is unsupported where the common mask is empty.",
        "- OOF error-by-coverage is an association, not proof that missing temperature coverage caused an error.",
        "- Physical A/B pairing, class semantics and inference-time sensor availability remain unconfirmed.",
        "- No raw CSV, NPZ tensor, full feature matrix or prediction dump is written to the report directory.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the EXP-008 channel informativeness audit.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--predictions", default="", help="Optional EXP-006 OOF predictions.csv; SVC_RBF rows are used.")
    parser.add_argument("--out", default="reports/exp008_channel_informativeness")
    parser.add_argument("--max-samples", type=int, default=0, help="Smoke-test limit; skips fold-stability and OOF joins.")
    args = parser.parse_args()
    if args.max_samples < 0:
        print("ERROR: --max-samples must be >= 0.", file=sys.stderr)
        return 2
    if args.max_samples and args.predictions:
        print("ERROR: --predictions cannot be combined with --max-samples; use the full dataset for OOF analysis.", file=sys.stderr)
        return 2

    feature_dir = Path(args.feature_dir).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    predictions_path = Path(args.predictions).expanduser().resolve() if args.predictions else None

    try:
        if not config_path.is_file():
            raise FileNotFoundError(f"Baseline config not found: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        reference = config.get("official_preprocessing_reference", {})
        temperature_min = float(reference.get("temperature_min_c", 168.0))
        temperature_max = float(reference.get("temperature_max_c", 395.0))
        min_class_samples = int(config.get("exp008_min_class_samples", DEFAULT_MIN_CLASS_SAMPLES))
        if min_class_samples < 2:
            raise ValueError("Minimum samples per class must be at least 2.")

        meta, folds = load_inputs(feature_dir, folds_path)
        limited = args.max_samples > 0
        if limited:
            meta = meta.head(args.max_samples).copy()
            selected_ids = set(meta["sample_id"])
            folds = folds[folds["sample_id"].isin(selected_ids)].copy()
        if meta.empty:
            raise ValueError("No measurements selected for analysis.")

        feature_rows: list[dict[str, Any]] = []
        mask_rows: list[dict[str, Any]] = []
        for index, row in enumerate(meta.itertuples(index=False), start=1):
            sample_meta = {
                "sample_id": str(row.sample_id), "pack": str(row.pack),
                "class_label": str(row.class_label), "fold_id": str(row.fold_id),
                "test_date": str(row.test_date),
            }
            x_a, x_b = load_tensor(feature_dir, str(row.feature_file), str(row.sample_id))
            sample_features, sample_masks = extract_measurement_features(
                sample_meta, x_a, x_b, temperature_min, temperature_max
            )
            feature_rows.extend(sample_features)
            mask_rows.extend(sample_masks)
            if index % 250 == 0 or index == len(meta):
                print(f"Processed {index}/{len(meta)} measurements")

        feature_df = pd.DataFrame(feature_rows)
        mask_df = pd.DataFrame(mask_rows)
        expected_rows = len(meta) * 2 * 2 * len(CHANNELS)
        if len(feature_df) != expected_rows:
            raise ValueError(f"Incomplete feature audit: expected {expected_rows} channel rows, got {len(feature_df)}.")

        channel_df = summarize_channel_summary(feature_df, min_class_samples)
        separability_df = summarize_class_separability(feature_df, min_class_samples)
        if limited:
            stability_df = confusion_df = pair_errors_df = support_error_df = channel_error_df = pd.DataFrame()
        else:
            stability_df = build_fold_stability(feature_df, folds, min_class_samples)
            if predictions_path is not None:
                confusion_df, pair_errors_df, support_error_df = build_oof_tables(predictions_path, mask_df)
                channel_error_df = build_oof_channel_error_diagnostics(
                    feature_df, folds, predictions_path, min_class_samples
                )
            else:
                confusion_df = pair_errors_df = support_error_df = channel_error_df = pd.DataFrame()

        pack4_df = summarize_pack4_support(mask_df)
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs = {
            "exp008_channel_summary.csv": channel_df,
            "exp008_class_separability.csv": separability_df,
            "exp008_fold_stability.csv": stability_df,
            "exp008_oof_confusion_summary.csv": confusion_df,
            "exp008_class_pair_errors.csv": pair_errors_df,
            "exp008_pack4_support.csv": pack4_df,
            "exp008_oof_support_error.csv": support_error_df,
            "exp008_oof_channel_error_diagnostic.csv": channel_error_df,
        }
        for filename, frame in outputs.items():
            frame.to_csv(out_dir / filename, index=False, encoding="utf-8-sig")
        write_report(
            out_dir, meta, feature_df, channel_df, separability_df, stability_df,
            pack4_df, confusion_df, pair_errors_df, support_error_df, channel_error_df,
            limited, predictions_path,
        )
        print(
            f"Finished: measurements={len(meta)}, channel_rows={len(feature_df)}, "
            f"fold_stability_rows={len(stability_df)}, oof_confusion_rows={len(confusion_df)}, errors=0"
        )
        print(f"Reports: {out_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
