#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build per-measurement paired MOX feature tensors locally.

Raw CSV files and NPZ tensors remain on the user's machine. Only small
metadata/error CSV summaries are written beside the local feature cache.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import preprocess_csv  # noqa: E402


def resolve_relative(root: Path, relative_path: str) -> Path:
    parts = PurePosixPath(str(relative_path).replace("\\", "/")).parts
    return root.joinpath(*parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build paired MOX feature cache from local raw CSVs.")
    parser.add_argument("--data-root", required=True, help="Local root containing Pack_1, Pack_2, Pack_3, Pack_4.")
    parser.add_argument("--manifest", default="reports/baseline/measurement_manifest.csv")
    parser.add_argument("--out", default="data/processed/baseline_features")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Process only first N samples for smoke test; 0 means all eligible samples.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing NPZ feature files.")
    parser.add_argument(
        "--direction-selector",
        choices=["baseline", "med11_t005_longest"],
        default="baseline",
        help="Per-sensor heating/cooling run selector. Experimental selector must use a separate output directory.",
    )
    parser.add_argument(
        "--temperature-coordinate",
        choices=["absolute", "relative"],
        default="absolute",
        help="Keep absolute temperature or normalize each selected run to the canonical range.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    cache_dir = out_dir / "cache"
    baseline_out = (PROJECT_ROOT / "data" / "processed" / "baseline_features").resolve()
    if (
        out_dir == baseline_out
        and (args.direction_selector != "baseline" or args.temperature_coordinate != "absolute")
    ):
        print(
            "ERROR: experimental preprocessing cannot write into baseline_features; "
            "choose a separate --out directory.",
            file=sys.stderr,
        )
        return 2

    if not data_root.is_dir():
        print(f"ERROR: data root not found: {data_root}", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig", low_memory=False)
    if "primary_cv_eligible" not in manifest or "sample_id" not in manifest:
        print("ERROR: manifest is missing primary_cv_eligible/sample_id.", file=sys.stderr)
        return 2
    eligible = manifest[
        manifest["primary_cv_eligible"].astype(str).str.lower().eq("true")
    ].copy()
    eligible = eligible.sort_values(["pack", "measurement_date", "measurement_time", "run_type"])
    if args.max_samples > 0:
        eligible = eligible.head(args.max_samples)
    if eligible.empty:
        print("ERROR: no eligible samples to process.", file=sys.stderr)
        return 2

    cache_dir.mkdir(parents=True, exist_ok=True)
    successes: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for index, row in enumerate(eligible.itertuples(index=False), start=1):
        sample_id = str(row.sample_id)
        key = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()
        cache_name = f"{key}.npz"
        cache_path = cache_dir / cache_name
        print(f"[{index}/{len(eligible)}] {row.pack} {row.run_type} {row.measurement_date} {sample_id}")

        if cache_path.is_file() and not args.overwrite:
            successes.append({
                "sample_id": sample_id, "pack": row.pack, "class_label": row.class_label,
                "measurement_date": row.measurement_date, "feature_file": f"cache/{cache_name}",
                "status": "cached", "shape_A": "36x100", "shape_B": "36x100",
                "segment_order_A": "", "segment_order_B": "",
            })
            continue

        file_a = resolve_relative(data_root, row.file_A)
        file_b = resolve_relative(data_root, row.file_B)
        try:
            if not file_a.is_file():
                raise FileNotFoundError(f"Sensor A file not found: {file_a}")
            if not file_b.is_file():
                raise FileNotFoundError(f"Sensor B file not found: {file_b}")

            features_a, meta_a = preprocess_csv(
                file_a,
                direction_selector=args.direction_selector,
                temperature_coordinate=args.temperature_coordinate,
            )
            features_b, meta_b = preprocess_csv(
                file_b,
                direction_selector=args.direction_selector,
                temperature_coordinate=args.temperature_coordinate,
            )
            if features_a.shape != (36, 100) or features_b.shape != (36, 100):
                raise ValueError(f"Unexpected shapes: A={features_a.shape}, B={features_b.shape}")
            if not np.isfinite(features_a).all() or not np.isfinite(features_b).all():
                raise ValueError("Non-finite feature values.")

            np.savez_compressed(
                cache_path,
                X_A=features_a.astype(np.float32, copy=False),
                X_B=features_b.astype(np.float32, copy=False),
                sample_id=np.asarray(sample_id),
                class_label=np.asarray(str(row.class_label)),
                pack=np.asarray(str(row.pack)),
                measurement_date=np.asarray(str(row.measurement_date)),
            )
            successes.append({
                "sample_id": sample_id, "pack": row.pack, "class_label": row.class_label,
                "measurement_date": row.measurement_date, "feature_file": f"cache/{cache_name}",
                "status": "ok", "shape_A": "36x100", "shape_B": "36x100",
                "segment_order_A": ";".join(meta_a["segment_order"]),
                "segment_order_B": ";".join(meta_b["segment_order"]),
                "direction_selector": args.direction_selector,
                "temperature_coordinate": args.temperature_coordinate,
                "cooling_mask_points_A": meta_a["cooling_valid_grid_points"],
                "heating_mask_points_A": meta_a["heating_valid_grid_points"],
                "cooling_mask_points_B": meta_b["cooling_valid_grid_points"],
                "heating_mask_points_B": meta_b["heating_valid_grid_points"],
            })
        except Exception as exc:
            errors.append({
                "sample_id": sample_id, "pack": row.pack, "run_type": row.run_type,
                "file_A": row.file_A, "file_B": row.file_B,
                "error": f"{type(exc).__name__}: {exc}",
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(successes).to_csv(out_dir / "feature_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(errors, columns=[
        "sample_id", "pack", "run_type", "file_A", "file_B", "error"
    ]).to_csv(out_dir / "feature_errors.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Local MOX feature extraction report",
        "",
        f"- Eligible samples attempted: **{len(eligible)}**",
        f"- Feature pairs processed/cached: **{len(successes)}**",
        f"- Errors: **{len(errors)}**",
        "- Tensor shape per sensor: **(36, 100)**",
        f"- Direction selector: **{args.direction_selector}**",
        f"- Temperature coordinate: **{args.temperature_coordinate}**",
        f"- Local feature cache: {cache_dir}",
        "",
        "Raw readings and feature tensors are not uploaded to GitHub.",
        "The preprocessing implementation is reconstructed from the tracked pipeline description "
        "and must be compared with the organizers' example_run.ipynb before official interpretation.",
    ]
    (out_dir / "feature_report.md").write_text("\\n".join(lines), encoding="utf-8")
    print(f"Finished: success/cache={len(successes)}, errors={len(errors)}")
    print(f"Feature cache: {cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
