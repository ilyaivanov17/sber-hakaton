#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the local PT-004 PyTorch feature cache from paired measurement files.

This command is intentionally explicit: a versioned pipeline config and a
max Timestamp gap value are required. It writes local .pt files only; raw CSVs,
caches and predictions are never uploaded to Git.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.preprocessing.cache_builder import (  # noqa: E402
    FeatureCacheBuildError,
    build_feature_cache,
)
from src.torch_native.preprocessing.pipeline import (  # noqa: E402
    FeaturePipelineConfigError,
    load_feature_pipeline_config,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build PT-004 .pt feature cache (X + M_feature sidecar)."
    )
    parser.add_argument("--data-root", required=True, help="Local dataset root with Pack_1..Pack_4.")
    parser.add_argument(
        "--manifest",
        default="reports/baseline/measurement_manifest.csv",
        help="Paired measurement manifest (sample_id + file_A/file_B + metadata).",
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Explicit versioned PT-004 pipeline config JSON; may contain a "
            "Pack-keyed max_timestamp_gap_ms_by_pack cutoff map."
        ),
    )
    parser.add_argument(
        "--out",
        default="data/processed/pt004_features",
        help="Local output directory for .pt cache, manifests and metadata.",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="+",
        default=None,
        help="Optional explicit sample_id list for a bounded smoke run.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional first-N limit; 0 means all selected manifest rows.",
    )
    parser.add_argument(
        "--eligible-only",
        action="store_true",
        help="Restrict to manifest rows with primary_cv_eligible=true.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing named cache artifacts in a non-empty output directory.",
    )
    parser.add_argument(
        "--max-timestamp-gap-ms",
        type=float,
        default=None,
        help=(
            "Optional explicit all-Pack scalar override; overrides Pack-specific "
            "cutoffs in the config for diagnostic/manual runs."
        ),
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Progress interval in selected rows; 0 disables progress prints.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        config = load_feature_pipeline_config(args.config)
        if args.max_timestamp_gap_ms is not None:
            config = config.with_max_timestamp_gap_ms(args.max_timestamp_gap_ms)
        metadata = build_feature_cache(
            data_root=args.data_root,
            manifest_path=args.manifest,
            out_dir=args.out,
            config=config,
            sample_ids=args.sample_ids,
            max_samples=args.max_samples,
            eligible_only=args.eligible_only,
            overwrite=args.overwrite,
            progress_every=args.progress_every,
        )
    except (FeatureCacheBuildError, FeaturePipelineConfigError, FileExistsError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    counts = metadata["counts"]
    print(
        "PT-004 cache: "
        f"selected={metadata['selected_rows']}, cached_pairs={counts['pairs_cached']}, "
        f"eligible={counts['pairs_cached_eligible']}, "
        f"no_feature_support_pairs={counts['pairs_no_feature_support']}, "
        f"skipped_pairs={counts['pairs_skipped']}, "
        f"sensor_records={counts['sensor_feature_records']}, "
        f"eligible_sensor_records={counts['sensor_feature_records_eligible']}, "
        f"sensor_attempts={counts['sensor_attempts']}"
    )
    print(f"preprocessing_version: {metadata['preprocessing_version']}")
    print(f"fingerprint: {metadata['preprocessing_fingerprint']}")
    if metadata.get("resolved_gap_cutoffs_ms"):
        print(f"gap_cutoffs_ms: {metadata['resolved_gap_cutoffs_ms']}")
    print(f"cache_metadata: {Path(args.out) / 'cache_metadata.json'}")
    print(f"feature_manifest: {Path(args.out) / 'feature_manifest.csv'}")
    if metadata.get("sensor_feature_manifest_path"):
        print(f"sensor_feature_manifest: {metadata['sensor_feature_manifest_path']}")
    if metadata.get("feature_ineligible_manifest_path"):
        print(f"ineligible_manifest: {metadata['feature_ineligible_manifest_path']}")
    print(f"diagnostics: {Path(args.out) / 'build_diagnostics.jsonl'}")
    has_eligible_pairs = counts["pairs_cached_eligible"] > 0
    has_eligible_sensor_records = counts["sensor_feature_records_eligible"] > 0
    return 0 if has_eligible_pairs or has_eligible_sensor_records else 1


if __name__ == "__main__":
    raise SystemExit(main())
