#!/usr/bin/env python
"""Run the preregistered EXP-027 Source-only paired feature-shift diagnostic.

The script loads only the audited PT-005 v2 Source cache. Labels and acquisition
dates come from the Source measurement manifest/fold assignments. No raw CSV,
Target data, model training, predictions, calibration or cache rebuild occurs.
Sample-level output is written locally and must not be published.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.pt005_cache_reader import load_pt005_source_train_batch
from src.torch_native.source_plan import build_source_train_plan_from_measurements, read_measurement_manifest


EXPERIMENT_ID = "exp027_source_paired_shift_robust_diagnostic_v1"
CACHE_FINGERPRINT = "50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743"
EXPECTED_SOURCE_IDS = {
    "Pack_1": 793,
    "Pack_2": 415,
    "Pack_3": 1025,
    "Pack_4": 635,
}
EXPECTED_COMMON_READY_IDS = {
    "Pack_1": 793,
    "Pack_2": 411,
    "Pack_3": 1025,
    "Pack_4": 634,
}
EXPECTED_PAIR_ROSTER_IDS = {
    "Pack_1": 793,
    "Pack_2": 415,
    "Pack_3": 1025,
    "Pack_4": 635,
}
EXPECTED_DATE_COUNTS = {"Pack_1": 3, "Pack_2": 2, "Pack_3": 4, "Pack_4": 3}
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
CHANNELS = (("R1", 0), ("R2", 1))
LEGS = (("cooling", 0, 0), ("heating", 1, 18))
REGIONS = ("primary_ge_200c", "low_lt_200c")
MIN_COMMON_FRACTION = 0.50
MIN_DATE_PAIRS = 5
MIN_CELL_PAIRS = 20
MIN_EVALUABLE_DATES = 2
MIN_ROBUST_EFFECT = 0.50
MIN_DATE_SIGN_CONSISTENCY = 0.75
OUTLIER_THRESHOLD = 1e-5


class EXP027Error(RuntimeError):
    """Raised when an EXP-027 input or analysis contract fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EXP027Error(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise EXP027Error(f"{label} must contain a JSON object.")
    return value


def read_csv(path: Path, label: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise EXP027Error(f"{label} has no header.")
        rows = list(reader)
    if not rows:
        raise EXP027Error(f"{label} has no rows.")
    return rows


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise EXP027Error(f"Refusing to write an empty CSV: {path}")
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def finite_float(value: Any) -> float | None:
    result = float(value)
    return result if math.isfinite(result) else None


def median_or_none(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def mad_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    centre = statistics.median(values)
    return float(statistics.median([abs(value - centre) for value in values]))


def quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    if not 0 <= probability <= 1:
        raise ValueError("probability must be within [0,1].")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    weight = position - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        average = ((i + 1) + j) / 2.0
        for position in range(i, j):
            ranks[indexed[position][0]] = average
        i = j
    return ranks


def pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 3:
        return None
    left_mean = statistics.mean(left)
    right_mean = statistics.mean(right)
    left_centred = [value - left_mean for value in left]
    right_centred = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in left_centred)
        * sum(value * value for value in right_centred)
    )
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    return float(sum(a * b for a, b in zip(left_centred, right_centred)) / denominator)


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 3:
        return None
    return pearson_correlation(average_ranks(left), average_ranks(right))


def theil_sen(left: Sequence[float], right: Sequence[float]) -> tuple[float | None, float | None, int]:
    """Descriptive median pairwise slope on one A/B summary per measurement."""
    if len(left) != len(right) or len(left) < 3:
        return None, None, 0
    slopes: list[float] = []
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            denominator = left[j] - left[i]
            if denominator == 0:
                continue
            slope = (right[j] - right[i]) / denominator
            if math.isfinite(slope):
                slopes.append(float(slope))
    if not slopes:
        return None, None, 0
    slope = float(statistics.median(slopes))
    intercept = float(statistics.median([y - slope * x for x, y in zip(left, right)]))
    return slope, intercept, len(slopes)


def file_digest_map(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for key, path in paths.items():
        result[key] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    return result


def make_masked_pair_summary(
    *,
    x_a: torch.Tensor,
    m_a: torch.Tensor,
    x_b: torch.Tensor,
    m_b: torch.Tensor,
    leg_index: int,
    channel_index: int,
    feature_row: int,
    grid_indices: Sequence[int],
    excluded_indices: set[int] | None = None,
) -> dict[str, Any]:
    common = [
        index
        for index in grid_indices
        if bool(m_a[leg_index, channel_index, index].item())
        and bool(m_b[leg_index, channel_index, index].item())
        and (excluded_indices is None or index not in excluded_indices)
    ]
    total_positions = len(grid_indices)
    required = math.ceil(MIN_COMMON_FRACTION * total_positions)
    if len(common) < required:
        return {
            "eligible": False,
            "n_common": len(common),
            "n_region": total_positions,
            "required_common": required,
            "common_fraction": len(common) / total_positions if total_positions else 0.0,
            "median_a": None,
            "median_b": None,
            "median_delta": None,
            "median_abs_delta": None,
        }

    values_a = [float(x_a[feature_row, index].item()) for index in common]
    values_b = [float(x_b[feature_row, index].item()) for index in common]
    if not all(math.isfinite(value) for value in values_a + values_b):
        raise EXP027Error("Non-finite value found in a cache feature marked common-valid.")
    differences = [left - right for left, right in zip(values_a, values_b)]
    return {
        "eligible": True,
        "n_common": len(common),
        "n_region": total_positions,
        "required_common": required,
        "common_fraction": len(common) / total_positions,
        "median_a": float(statistics.median(values_a)),
        "median_b": float(statistics.median(values_b)),
        "median_delta": float(statistics.median(differences)),
        "median_abs_delta": float(statistics.median([abs(value) for value in differences])),
    }


def aggregate_group(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_count: int,
) -> dict[str, Any]:
    ready = len(records)
    eligible = [row for row in records if bool(row["eligible"])]
    deltas = [float(row["median_delta"]) for row in eligible]
    abs_deltas = [float(row["median_abs_delta"]) for row in eligible]
    med_a = [float(row["median_a"]) for row in eligible]
    med_b = [float(row["median_b"]) for row in eligible]
    median_delta = median_or_none(deltas)
    mad_delta = mad_or_none(deltas)
    robust_scale = 1.4826 * mad_delta if mad_delta is not None else None
    robust_effect = (
        median_delta / robust_scale
        if median_delta is not None and robust_scale is not None and robust_scale > 0
        else None
    )
    slope, intercept, slope_pairs = theil_sen(med_a, med_b)
    common_fractions = [float(row["common_fraction"]) for row in eligible]
    return {
        "expected_pairs": expected_count,
        "feature_ready_pairs": ready,
        "eligible_pairs": len(eligible),
        "coverage_pct_of_expected": 100.0 * len(eligible) / expected_count if expected_count else None,
        "eligible_pct_of_feature_ready": 100.0 * len(eligible) / ready if ready else None,
        "median_common_fraction": median_or_none(common_fractions),
        "mean_common_fraction": statistics.mean(common_fractions) if common_fractions else None,
        "median_delta_A_minus_B": median_delta,
        "median_absolute_pair_delta": median_or_none(abs_deltas),
        "MAD_pair_delta": mad_delta,
        "IQR_pair_delta": (
            quantile(deltas, 0.75) - quantile(deltas, 0.25)
            if deltas else None
        ),
        "robust_standardized_effect": robust_effect,
        "spearman_A_B_measurement_medians": spearman_correlation(med_a, med_b),
        "theil_sen_B_on_A_slope": slope,
        "theil_sen_B_on_A_intercept": intercept,
        "theil_sen_valid_pairwise_slopes": slope_pairs,
        "date_sign_consistency": None,
        "evaluable_dates": 0,
        "repeatable_shift_supported": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--pair-roster", type=Path, default=ROOT / "reports/strict_sync/row_alignment_1to1.csv")
    parser.add_argument("--fold-assignments", type=Path, default=ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    parser.add_argument("--pt005-config", type=Path, default=ROOT / "configs/pt005_paired_vcycle_pipeline.json")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/pt004_provisional_pipeline.json")
    parser.add_argument("--cache-audit", type=Path, default=ROOT / "reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json")
    parser.add_argument("--domain-summary", type=Path, default=ROOT / "reports/exp026_registered_20261225/paired_feature_domain_shift_summary.json")
    parser.add_argument("--outlier-census", type=Path, default=ROOT / "reports/exp026_registered_20261225/heating_r1_r2_outlier_census.json")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports/exp027_source_paired_shift_robust_20261227",
    )
    args = parser.parse_args()

    local_app_data = os.environ.get("LOCALAPPDATA")
    if args.cache_dir is not None:
        cache_dir = args.cache_dir.expanduser().resolve()
    elif local_app_data:
        cache_dir = Path(local_app_data) / "mox_pt005_source_cache_v2" / CACHE_FINGERPRINT[:16]
    else:
        raise EXP027Error("LOCALAPPDATA is not defined; specify --cache-dir explicitly.")

    paths = {
        "measurement_manifest": args.manifest.expanduser().resolve(),
        "pair_roster": args.pair_roster.expanduser().resolve(),
        "fold_assignments": args.fold_assignments.expanduser().resolve(),
        "pt005_config": args.pt005_config.expanduser().resolve(),
        "base_config": args.base_config.expanduser().resolve(),
        "cache_audit": args.cache_audit.expanduser().resolve(),
        "domain_summary": args.domain_summary.expanduser().resolve(),
        "outlier_census": args.outlier_census.expanduser().resolve(),
        "cache_run_manifest": cache_dir / "run_manifest.json",
        "cache_records": cache_dir / "records.jsonl",
    }
    for key, path in paths.items():
        if not path.is_file():
            raise EXP027Error(f"Required input is missing: {key}: {path}")

    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise EXP027Error(f"Output directory is not empty; refusing to overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    input_hashes = file_digest_map(paths)
    cache_audit = json.loads(paths["cache_audit"].read_text(encoding="utf-8-sig"))
    if cache_audit.get("success") is not True or cache_audit.get("run_fingerprint") != CACHE_FINGERPRINT:
        raise EXP027Error("PT-005 cache audit is stale, unsuccessful or has the wrong fingerprint.")

    manifest_rows = read_measurement_manifest(paths["measurement_manifest"])
    manifest_by_id: dict[str, dict[str, str]] = {}
    for row in manifest_rows:
        sample_id = row["sample_id"]
        if sample_id in manifest_by_id:
            raise EXP027Error(f"Duplicate measurement ID in Source manifest: {sample_id}")
        pack = row["pack"]
        run_type = row["run_type"]
        expected_label = f"{pack}::{run_type}"
        if row.get("class_label") and row["class_label"] != expected_label:
            raise EXP027Error(f"Source manifest class label mismatch for {sample_id}.")
        manifest_by_id[sample_id] = {
            "pack": pack,
            "run_type": run_type,
            "class_label": expected_label,
            "measurement_date": row["measurement_date"],
        }

    # Freeze the official SourceTrainPlan cohort first. The strict-sync roster
    # contains additional records outside the Source cohort; they must not be
    # counted as eligible Source pairs.
    plans = {}
    source_ids_by_pack: dict[str, set[str]] = {}
    for pack in PACKS:
        plan = build_source_train_plan_from_measurements(
            manifest_rows,
            pack=pack,
            plan_id=f"EXP027_{pack}_source_paired_diagnostic",
        )
        if len(plan.train_sample_ids) != EXPECTED_SOURCE_IDS[pack]:
            raise EXP027Error(
                f"Source plan count for {pack} is {len(plan.train_sample_ids)}, "
                f"expected {EXPECTED_SOURCE_IDS[pack]}."
            )
        plans[pack] = plan
        source_ids_by_pack[pack] = set(plan.train_sample_ids)

    pair_rows = read_csv(paths["pair_roster"], "strict-sync pair roster")
    pair_by_id: dict[str, dict[str, str]] = {}
    expected_pair_counts: Counter[str] = Counter()
    expected_by_group: Counter[tuple[str, str, str]] = Counter()
    for row in pair_rows:
        sample_id = row.get("pair_id", "").strip()
        pack = row.get("pack", "").strip()
        if not sample_id or pack not in PACKS:
            raise EXP027Error("Pair roster contains an invalid pair_id or Pack.")
        meta = manifest_by_id.get(sample_id)
        if meta is None or meta["pack"] != pack:
            raise EXP027Error(f"Pair roster/measurement manifest mismatch for {sample_id}.")
        # Only the SourceTrainPlan cohort is eligible in this experiment.
        if sample_id not in source_ids_by_pack[pack]:
            continue
        if sample_id in pair_by_id:
            raise EXP027Error(f"Duplicate ID in strict-sync pair roster: {sample_id}")
        pair_by_id[sample_id] = row
        expected_pair_counts[pack] += 1
        expected_by_group[(pack, meta["class_label"], meta["measurement_date"])] += 1

    fold_rows = read_csv(paths["fold_assignments"], "fold assignments")
    test_date_by_id: dict[str, str] = {}
    fold_dates: dict[str, set[str]] = defaultdict(set)
    for row in fold_rows:
        if row["split"].strip().upper() != "TEST":
            continue
        sample_id = row["sample_id"].strip()
        if sample_id not in pair_by_id:
            continue
        pack = row["pack"].strip()
        test_date = row["test_date"].strip()
        previous = test_date_by_id.get(sample_id)
        if previous is not None and previous != test_date:
            raise EXP027Error(f"Source ID has more than one TEST date: {sample_id}")
        test_date_by_id[sample_id] = test_date
        fold_dates[pack].add(test_date)
        if manifest_by_id[sample_id]["measurement_date"] != test_date:
            raise EXP027Error(f"Fold date differs from Source manifest for {sample_id}.")

    for pack in PACKS:
        if expected_pair_counts[pack] != EXPECTED_PAIR_ROSTER_IDS[pack]:
            raise EXP027Error(
                f"Pair roster count for {pack} is {expected_pair_counts[pack]}, "
                f"expected {EXPECTED_PAIR_ROSTER_IDS[pack]}."
            )
        if len(fold_dates[pack]) != EXPECTED_DATE_COUNTS[pack]:
            raise EXP027Error(f"Unexpected date-group count for {pack}: {sorted(fold_dates[pack])}")

    outlier_payload = read_json(paths["outlier_census"], "EXP-026 outlier census")
    flagged_positions: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    flagged_count = 0
    grid_metadata_mismatches = 0
    base_payload = read_json(paths["base_config"], "PT-005 base preprocessing config")
    spec = base_payload.get("preprocessing_spec")
    if not isinstance(spec, dict):
        raise EXP027Error("Base preprocessing config has no preprocessing_spec.")
    grid_min = float(spec["grid_min_c"])
    grid_max = float(spec["grid_max_c"])
    grid_points = int(spec["grid_points"])
    if grid_points != 100:
        raise EXP027Error(f"Unexpected PT-005 grid size: {grid_points}")
    grid = [grid_min + index * (grid_max - grid_min) / (grid_points - 1) for index in range(grid_points)]
    primary_indices = [index for index, temperature in enumerate(grid) if temperature >= 200.0]
    low_indices = [index for index, temperature in enumerate(grid) if temperature < 200.0]
    if primary_indices != list(range(14, 100)) or low_indices != list(range(0, 14)):
        raise EXP027Error("Unexpected primary/low-temperature grid split; review preregistration.")
    for pack, values in outlier_payload.get("top_outliers", {}).items():
        for item in values:
            if float(item["abs_value"]) <= OUTLIER_THRESHOLD:
                continue
            flagged_count += 1
            if item.get("sensor") != "B":
                raise EXP027Error("Outlier census includes a non-B-side flag.")
            sample_id = str(item["sample_id"])
            channel = str(item["channel"])
            index = int(item["grid_index"])
            if sample_id not in pair_by_id or pair_by_id[sample_id]["pack"] != pack:
                raise EXP027Error("Outlier census ID is not in the paired Source roster.")
            if channel not in {"R1", "R2"} or not 0 <= index < grid_points:
                raise EXP027Error("Outlier census channel/index is outside the registered scope.")
            expected_label = manifest_by_id[sample_id]["class_label"].split("::", 1)[1]
            if item.get("label") != expected_label:
                raise EXP027Error("Outlier census label differs from Source manifest.")
            flagged_positions[(pack, sample_id, channel)].add(index)
            if abs(float(item.get("grid_temp_c", float("nan"))) - grid[index]) > 1e-3:
                grid_metadata_mismatches += 1
    total_outlier_count = sum(int(value["gt_1e-5"]) for value in outlier_payload["counts"].values())
    if flagged_count != total_outlier_count or flagged_count != 13:
        raise EXP027Error(
            f"Outlier flag count {flagged_count} does not match census total {total_outlier_count}."
        )

    paired_domain_summary = read_json(paths["domain_summary"], "EXP-026 paired feature-domain summary")
    if paired_domain_summary.get("cache_run_fingerprint") != CACHE_FINGERPRINT:
        raise EXP027Error("EXP-026 domain summary uses a different PT-005 cache fingerprint.")
    reported_ids = paired_domain_summary.get("paired_ids_by_pack", {})
    for pack in PACKS:
        pack_counts = reported_ids.get(pack, {})
        if not isinstance(pack_counts, dict) or int(pack_counts.get("paired_feature_ready_ids", -1)) != EXPECTED_COMMON_READY_IDS[pack]:
            raise EXP027Error(f"EXP-026 paired count does not match the preregistered common cohort for {pack}.")

    batches = {}
    ready_ids_by_sensor: dict[tuple[str, str], set[str]] = {}
    for pack in PACKS:
        plan = plans[pack]
        for sensor in ("A", "B"):
            loaded = load_pt005_source_train_batch(
                cache_dir,
                plan,
                sensor=sensor,
                expected_run_fingerprint=CACHE_FINGERPRINT,
                audit_report_path=paths["cache_audit"],
            )
            batches[(pack, sensor)] = loaded.batch
            ready_ids_by_sensor[(pack, sensor)] = set(loaded.batch.sample_ids)

    feature_index: dict[tuple[str, str, str], int] = {}
    for pack in PACKS:
        for sensor in ("A", "B"):
            batch = batches[(pack, sensor)]
            for index, sample_id in enumerate(batch.sample_ids):
                feature_index[(pack, sensor, sample_id)] = index

    ready_pair_ids_by_pack: dict[str, set[str]] = {}
    for pack in PACKS:
        ready = (
            ready_ids_by_sensor[(pack, "A")]
            & ready_ids_by_sensor[(pack, "B")]
            & {sample_id for sample_id, row in pair_by_id.items() if row["pack"] == pack}
        )
        ready_pair_ids_by_pack[pack] = ready
        if len(ready) != EXPECTED_COMMON_READY_IDS[pack]:
            raise EXP027Error(
                f"Common feature-ready pairs for {pack}={len(ready)}, "
                f"expected {EXPECTED_COMMON_READY_IDS[pack]}."
            )

    # Confirm that every common ready ID has exactly one date-fold assignment.
    for pack, ids in ready_pair_ids_by_pack.items():
        missing = sorted(sample_id for sample_id in ids if sample_id not in test_date_by_id)
        if missing:
            raise EXP027Error(f"{pack} has {len(missing)} common-ready IDs without a date assignment.")

    date_rows: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    pooled_rows: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    low_date_rows: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    low_pooled_rows: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    sensitivity_date_rows: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    sensitivity_pooled_rows: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    pair_level_output: list[dict[str, Any]] = []

    for pack in PACKS:
        class_labels = sorted({manifest_by_id[sample_id]["class_label"] for sample_id in ready_pair_ids_by_pack[pack]})
        batch_a = batches[(pack, "A")]
        batch_b = batches[(pack, "B")]
        for sample_id in sorted(ready_pair_ids_by_pack[pack]):
            meta = manifest_by_id[sample_id]
            run_type = meta["run_type"]
            class_label = meta["class_label"]
            acquisition_date = meta["measurement_date"]
            if test_date_by_id[sample_id] != acquisition_date:
                raise EXP027Error(f"Date metadata mismatch for paired Source ID {sample_id}.")
            index_a = feature_index[(pack, "A", sample_id)]
            index_b = feature_index[(pack, "B", sample_id)]
            x_a = batch_a.features[index_a]
            m_a = batch_a.feature_masks[index_a]
            x_b = batch_b.features[index_b]
            m_b = batch_b.feature_masks[index_b]
            if tuple(x_a.shape) != (36, 100) or tuple(m_a.shape) != (2, 17, 100):
                raise EXP027Error(f"Unexpected A-side PT-005 tensor contract for {sample_id}.")
            if tuple(x_b.shape) != (36, 100) or tuple(m_b.shape) != (2, 17, 100):
                raise EXP027Error(f"Unexpected B-side PT-005 tensor contract for {sample_id}.")

            for leg_name, leg_index, row_offset in LEGS:
                for channel_name, channel_index in CHANNELS:
                    feature_row = row_offset + channel_index
                    flagged = flagged_positions.get((pack, sample_id, channel_name), set()) if leg_name == "heating" else set()
                    # Primary >=200 C domain. All points retained in the main estimate.
                    primary = make_masked_pair_summary(
                        x_a=x_a, m_a=m_a, x_b=x_b, m_b=m_b,
                        leg_index=leg_index, channel_index=channel_index,
                        feature_row=feature_row, grid_indices=primary_indices,
                    )
                    primary_row = {
                        "pack": pack, "class_label": class_label, "measurement_date": acquisition_date,
                        "sample_id": sample_id, "leg": leg_name, "channel": channel_name,
                        "region": "primary_ge_200c", **primary,
                        "flagged_outlier_positions_in_cell": len(flagged.intersection(primary_indices)),
                    }
                    pair_level_output.append(primary_row)
                    key_date = (pack, class_label, acquisition_date, leg_name, channel_name)
                    key_pooled = (pack, class_label, leg_name, channel_name)
                    date_rows[key_date].append(primary_row)
                    pooled_rows[key_pooled].append(primary_row)

                    # Outlier sensitivity removes only flagged B-side grid positions,
                    # and removes the paired index from A and B together.
                    primary_sensitivity = make_masked_pair_summary(
                        x_a=x_a, m_a=m_a, x_b=x_b, m_b=m_b,
                        leg_index=leg_index, channel_index=channel_index,
                        feature_row=feature_row, grid_indices=primary_indices,
                        excluded_indices=flagged,
                    )
                    sensitivity_row = {
                        "pack": pack, "class_label": class_label, "measurement_date": acquisition_date,
                        "sample_id": sample_id, "leg": leg_name, "channel": channel_name,
                        "region": "primary_ge_200c", **primary_sensitivity,
                        "excluded_outlier_positions": len(flagged.intersection(primary_indices)),
                    }
                    sensitivity_date_rows[key_date].append(sensitivity_row)
                    sensitivity_pooled_rows[key_pooled].append(sensitivity_row)

                    low = make_masked_pair_summary(
                        x_a=x_a, m_a=m_a, x_b=x_b, m_b=m_b,
                        leg_index=leg_index, channel_index=channel_index,
                        feature_row=feature_row, grid_indices=low_indices,
                    )
                    low_row = {
                        "pack": pack, "class_label": class_label, "measurement_date": acquisition_date,
                        "sample_id": sample_id, "leg": leg_name, "channel": channel_name,
                        "region": "low_lt_200c", **low,
                        "flagged_outlier_positions_in_cell": len(flagged.intersection(low_indices)),
                    }
                    pair_level_output.append(low_row)
                    low_date_rows[key_date].append(low_row)
                    low_pooled_rows[key_pooled].append(low_row)

    def build_aggregate_rows(
        grouped_date: Mapping[tuple[str, str, str, str, str], Sequence[Mapping[str, Any]]],
        grouped_pooled: Mapping[tuple[str, str, str, str], Sequence[Mapping[str, Any]]],
        *,
        region_name: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        date_aggregates: list[dict[str, Any]] = []
        date_index: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
        for key in sorted(grouped_date):
            pack, class_label, acquisition_date, leg, channel = key
            expected = expected_by_group.get((pack, class_label, acquisition_date), 0)
            summary = aggregate_group(grouped_date[key], expected_count=expected)
            row = {
                "pack": pack, "class_label": class_label, "measurement_date": acquisition_date,
                "leg": leg, "channel": channel, "region": region_name, **summary,
            }
            date_aggregates.append(row)
            date_index[key] = row

        pooled_aggregates: list[dict[str, Any]] = []
        pack_class_counts: dict[str, Counter[str]] = {pack: Counter() for pack in PACKS}
        for key in sorted(grouped_pooled):
            pack, class_label, leg, channel = key
            records = grouped_pooled[key]
            expected = sum(
                count
                for (p, label, _day), count in expected_by_group.items()
                if p == pack and label == class_label
            )
            summary = aggregate_group(records, expected_count=expected)
            relevant_dates = [
                date_index[(pack, class_label, day, leg, channel)]
                for day in sorted(fold_dates[pack])
                if (pack, class_label, day, leg, channel) in date_index
            ]
            evaluable_dates = [
                row for row in relevant_dates if int(row["eligible_pairs"]) >= MIN_DATE_PAIRS
            ]
            pooled_sign = (
                1 if summary["median_delta_A_minus_B"] is not None and summary["median_delta_A_minus_B"] > 0
                else -1 if summary["median_delta_A_minus_B"] is not None and summary["median_delta_A_minus_B"] < 0
                else 0
            )
            agreeing_dates = sum(
                1 for row in evaluable_dates
                if row["median_delta_A_minus_B"] is not None
                and (1 if row["median_delta_A_minus_B"] > 0 else -1 if row["median_delta_A_minus_B"] < 0 else 0) == pooled_sign
                and pooled_sign != 0
            )
            consistency = agreeing_dates / len(evaluable_dates) if evaluable_dates and pooled_sign else None
            repeatable = (
                summary["eligible_pairs"] >= MIN_CELL_PAIRS
                and len(evaluable_dates) >= MIN_EVALUABLE_DATES
                and summary["robust_standardized_effect"] is not None
                and abs(summary["robust_standardized_effect"]) >= MIN_ROBUST_EFFECT
                and consistency is not None
                and consistency >= MIN_DATE_SIGN_CONSISTENCY
            )
            summary.update({
                "date_sign_consistency": consistency,
                "evaluable_dates": len(evaluable_dates),
                "date_medians_agreeing_with_pooled_sign": agreeing_dates,
                "repeatable_shift_supported": bool(repeatable),
            })
            row = {
                "pack": pack, "class_label": class_label, "leg": leg,
                "channel": channel, "region": region_name, **summary,
            }
            pooled_aggregates.append(row)
            if repeatable:
                pack_class_counts[pack][class_label] += 1

        # A class is supported when >=3/4 leg-channel cells repeat; a Pack needs >=4/7 classes.
        per_pack = {}
        for pack in PACKS:
            classes = sorted({row["class_label"] for row in pooled_aggregates if row["pack"] == pack})
            supported_classes = [
                class_label for class_label in classes if pack_class_counts[pack][class_label] >= 3
            ]
            per_pack[pack] = {
                "supported_local_classes": len(supported_classes),
                "total_local_classes": len(classes),
                "pack_level_supported": len(supported_classes) >= 4,
            }
        packs_supported = sum(value["pack_level_supported"] for value in per_pack.values())
        pack_level_medians: dict[str, float] = {}
        for pack in PACKS:
            supported_medians = [
                float(row["median_delta_A_minus_B"])
                for row in pooled_aggregates
                if row["pack"] == pack
                and row["repeatable_shift_supported"]
                and row["median_delta_A_minus_B"] is not None
            ]
            if supported_medians:
                pack_level_medians[pack] = float(statistics.median(supported_medians))
        has_positive = any(value > 0 for value in pack_level_medians.values())
        has_negative = any(value < 0 for value in pack_level_medians.values())
        overall_go = packs_supported >= 3 and has_positive and has_negative
        decision = {
            "region": region_name,
            "packs_supported": packs_supported,
            "pack_level": per_pack,
            "pack_median_signed_delta_A_minus_B": pack_level_medians,
            "repeatable_cells": sum(bool(row["repeatable_shift_supported"]) for row in pooled_aggregates),
            "total_cells": len(pooled_aggregates),
            "observed_supported_positive_and_negative_pack_medians": bool(has_positive and has_negative),
            "heterogeneous_source_shift_hypothesis": "GO" if overall_go else "NO-GO_OR_INCONCLUSIVE",
        }
        return date_aggregates, pooled_aggregates, decision

    primary_date, primary_pooled, primary_decision = build_aggregate_rows(
        date_rows, pooled_rows, region_name="primary_ge_200c"
    )
    sensitivity_date, sensitivity_pooled, _ = build_aggregate_rows(
        sensitivity_date_rows, sensitivity_pooled_rows, region_name="primary_ge_200c_outlier_sensitivity"
    )
    low_date, low_pooled, low_decision = build_aggregate_rows(
        low_date_rows, low_pooled_rows, region_name="low_lt_200c_sensitivity"
    )

    write_csv(out_dir / "paired_measurement_summaries_local.csv", pair_level_output)
    write_csv(out_dir / "aggregate_by_date_primary.csv", primary_date)
    write_csv(out_dir / "aggregate_pooled_primary.csv", primary_pooled)
    write_csv(out_dir / "aggregate_by_date_outlier_sensitivity.csv", sensitivity_date)
    write_csv(out_dir / "aggregate_pooled_outlier_sensitivity.csv", sensitivity_pooled)
    write_csv(out_dir / "aggregate_by_date_low_temperature_sensitivity.csv", low_date)
    write_csv(out_dir / "aggregate_pooled_low_temperature_sensitivity.csv", low_pooled)

    cohort_by_pack = {
        pack: {
            "source_plan_ids": len(plans[pack].train_sample_ids),
            "pair_roster_ids": expected_pair_counts[pack],
            "common_feature_ready_pairs": len(ready_pair_ids_by_pack[pack]),
            "date_groups": sorted(fold_dates[pack]),
        }
        for pack in PACKS
    }
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "status": "COMPLETED_READ_ONLY_SOURCE_DIAGNOSTIC",
        "preregistration": "experiments/exp027_source_paired_shift_robust_diagnostic_preregistration.md",
        "cache_run_fingerprint": CACHE_FINGERPRINT,
        "feature_grid": {
            "grid_min_c": grid_min,
            "grid_max_c": grid_max,
            "grid_points": grid_points,
            "first_primary_index": primary_indices[0],
            "first_primary_temperature_c": grid[primary_indices[0]],
            "primary_index_count": len(primary_indices),
            "low_temperature_index_count": len(low_indices),
        },
        "cohort_by_pack": cohort_by_pack,
        "outlier_census": {
            "flagged_points_gt_1e-5": flagged_count,
            "grid_temp_metadata_mismatches": grid_metadata_mismatches,
            "grid_temp_column_used": False,
            "grid_index_and_config_used": True,
        },
        "primary_decision": primary_decision,
        "outlier_sensitivity": {
            "flags_removed_from_both_sensor_sides_at_same_grid_index": flagged_count,
            "interpretation": "sensitivity only; primary analysis retains all valid points",
        },
        "low_temperature_sensitivity_decision": low_decision,
        "target_access": "none",
        "model_training": "none",
        "inference_or_prediction": "none",
        "calibration_or_transform_fit_applied": False,
        "cache_rebuilt": False,
        "raw_csv_read": False,
        "sample_level_outputs_are_local_only": True,
        "input_hashes": input_hashes,
    }
    write_json(out_dir / "diagnostic_summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "cohort_by_pack": cohort_by_pack,
        "primary_decision": primary_decision,
        "outlier_census": summary["outlier_census"],
        "low_temperature_sensitivity": low_decision,
        "output_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EXP027Error, OSError, ValueError, KeyError) as exc:
        print(f"EXP-027 ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
