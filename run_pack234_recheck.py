#!/usr/bin/env python3
"""Re-run Pack_2..Pack_4 checkpoint inference and compare with saved outputs.

Run from the repository root with the project's Python interpreter:
    python run_pack234_recheck.py

The script is intentionally non-destructive: it never overwrites existing
recheck CSVs or modifies original predictions, checkpoints, caches, or IDs.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "reports" / "p6_pack234_checkpoints_smoke_20261221" / "checkpoint_manifest.json"
CONFIG = ROOT / "configs" / "pt004_provisional_pipeline.json"
CLI = ROOT / "scripts" / "predict_7class_checkpoint.py"
PACK_SIZES = {2: 415, 3: 1024, 4: 485}
DIRECTIONS = {
    "ab": ("A_to_B", "a_to_b"),
    "ba": ("B_to_A", "b_to_a"),
}
ARCHITECTURES = {
    "mlp": "mlp_7000_128_64_7_gelu",
    "cnn": "cnn1d_70_32_16_7_gelu",
}
COMPARE_FIELDS = ("status", "predicted_class", "predicted_index")


def fail(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return 2


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
        return rows, list(reader.fieldnames)


def read_ids(path: Path) -> list[str]:
    values: list[str] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = raw.strip()
        if not value or value.startswith("#"):
            continue
        if "\t" in value or "," in value:
            raise ValueError(f"Invalid sample ID line {line_no} in {path}")
        values.append(value)
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return values


def compare_pair(label: str, original_path: Path, recheck_path: Path) -> bool:
    original, original_fields = read_csv(original_path)
    recheck, recheck_fields = read_csv(recheck_path)
    required = {"sample_id", *COMPARE_FIELDS}
    for path, fields in ((original_path, original_fields), (recheck_path, recheck_fields)):
        missing = required - set(fields)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    original_ids = [row["sample_id"] for row in original]
    recheck_ids = [row["sample_id"] for row in recheck]
    original_set, recheck_set = set(original_ids), set(recheck_ids)
    duplicates_original = len(original_ids) - len(original_set)
    duplicates_recheck = len(recheck_ids) - len(recheck_set)
    missing_ids = sorted(original_set - recheck_set)
    extra_ids = sorted(recheck_set - original_set)

    original_by_id = {row["sample_id"]: row for row in original}
    recheck_by_id = {row["sample_id"]: row for row in recheck}
    mismatches: list[tuple[str, str, str, str]] = []
    for sample_id in sorted(original_set & recheck_set):
        left, right = original_by_id[sample_id], recheck_by_id[sample_id]
        for field in COMPARE_FIELDS:
            if left[field] != right[field]:
                mismatches.append((sample_id, field, left[field], right[field]))

    predicted_original = sum(row["status"] == "predicted" for row in original)
    predicted_recheck = sum(row["status"] == "predicted" for row in recheck)
    order_identical = original_ids == recheck_ids
    passed = (
        len(original) == len(recheck)
        and duplicates_original == 0
        and duplicates_recheck == 0
        and not missing_ids
        and not extra_ids
        and not mismatches
        and order_identical
        and predicted_original == predicted_recheck == len(recheck)
    )

    print(f"[{ 'PASS' if passed else 'FAIL' }] {label}")
    print(
        f"  rows: original={len(original)}, recheck={len(recheck)}; "
        f"predicted: original={predicted_original}, recheck={predicted_recheck}"
    )
    print(
        f"  unique IDs: original={len(original_set)}, recheck={len(recheck_set)}; "
        f"duplicate IDs: original={duplicates_original}, recheck={duplicates_recheck}"
    )
    print(
        f"  missing IDs={len(missing_ids)}, extra IDs={len(extra_ids)}, "
        f"prediction/status mismatches={len(mismatches)}, "
        f"row order identical={order_identical}"
    )
    for sample_id, field, old, new in mismatches[:5]:
        print(f"  mismatch: sample_id={sample_id!r}, {field}: {old!r} != {new!r}")
    if missing_ids:
        print(f"  first missing IDs: {missing_ids[:5]}")
    if extra_ids:
        print(f"  first extra IDs: {extra_ids[:5]}")
    return passed


def main() -> int:
    # Preflight everything before launching any inference process.
    required_paths = [MANIFEST, CONFIG, CLI]
    if not all(path.is_file() for path in required_paths):
        missing = [str(path.relative_to(ROOT)) for path in required_paths if not path.is_file()]
        return fail("Required project files are missing: " + ", ".join(missing))

    try:
        manifest_data: dict[str, Any] = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except Exception as exc:
        return fail(f"Cannot read checkpoint manifest: {type(exc).__name__}: {exc}")
    if manifest_data.get("schema") != "p6_checkpoint_manifest_v1":
        return fail(f"Unexpected checkpoint manifest schema: {manifest_data.get('schema')!r}")
    entries = manifest_data.get("checkpoints")
    if not isinstance(entries, list):
        return fail("Checkpoint manifest 'checkpoints' is not a list")

    jobs: list[dict[str, Any]] = []
    for pack, expected_count in PACK_SIZES.items():
        cache_dir = ROOT / "data" / "processed" / f"pt004_7class_Pack_{pack}_20261220"
        sensor_manifest = cache_dir / "sensor_feature_manifest.csv"
        ids_by_direction: dict[str, Path] = {}
        if not sensor_manifest.is_file():
            return fail(f"Sensor feature manifest is missing: {sensor_manifest.relative_to(ROOT)}")
        for short_direction, (_, ids_direction) in DIRECTIONS.items():
            ids_path = ROOT / "reports" / f"p6_pack_{pack}_{ids_direction}_ids_smoke_20261221.txt"
            if not ids_path.is_file():
                return fail(f"Sample ID file is missing: {ids_path.relative_to(ROOT)}")
            ids = read_ids(ids_path)
            if len(ids) != expected_count:
                return fail(
                    f"Unexpected ID count in {ids_path.relative_to(ROOT)}: "
                    f"expected {expected_count}, found {len(ids)}"
                )
            ids_by_direction[short_direction] = ids_path

        for short_direction, (manifest_direction, _) in DIRECTIONS.items():
            for short_arch, architecture in ARCHITECTURES.items():
                matches = [
                    item for item in entries
                    if isinstance(item, dict)
                    and item.get("pack") == f"Pack_{pack}"
                    and item.get("direction") == manifest_direction
                    and item.get("model_architecture") == architecture
                    and item.get("variant") == "primary_paired"
                ]
                if len(matches) != 1:
                    return fail(
                        f"Expected one manifest entry for Pack_{pack} {manifest_direction} "
                        f"{architecture}; found {len(matches)}"
                    )
                entry = matches[0]
                run_id = entry.get("run_id")
                if not isinstance(run_id, str) or not run_id:
                    return fail(f"Invalid run_id in manifest for Pack_{pack} {manifest_direction} {architecture}")

                original = ROOT / "reports" / f"p6_pack_{pack}_inference_{short_direction}_{short_arch}_20261221.csv"
                output = ROOT / "reports" / f"p6_pack_{pack}_recheck_{short_direction}_{short_arch}_20261221.csv"
                if not original.is_file():
                    return fail(f"Original prediction file is missing: {original.relative_to(ROOT)}")
                if output.exists():
                    return fail(
                        f"Refusing to overwrite existing recheck output: {output.relative_to(ROOT)}. "
                        "Move it aside or choose a fresh output name before rerunning."
                    )
                jobs.append({
                    "pack": pack,
                    "count": expected_count,
                    "direction": short_direction,
                    "manifest_direction": manifest_direction,
                    "architecture_short": short_arch,
                    "architecture": architecture,
                    "run_id": run_id,
                    "cache_dir": cache_dir,
                    "ids_path": ids_by_direction[short_direction],
                    "original": original,
                    "output": output,
                })

    if len(jobs) != 12:
        return fail(f"Internal job count error: expected 12, found {len(jobs)}")

    print("Preflight PASS: all 12 run IDs, cache manifests, sample-ID lists, and original CSVs found.")
    print("Preflight PASS: all 12 recheck output paths are unused; no existing files will be overwritten.")
    print(f"Running with interpreter: {sys.executable}")

    for index, job in enumerate(jobs, start=1):
        label = (
            f"Pack_{job['pack']} {job['direction'].upper()} "
            f"{job['architecture_short'].upper()} ({job['count']} samples)"
        )
        command = [
            sys.executable,
            str(CLI),
            "--checkpoint-manifest", str(MANIFEST),
            "--run-id", job["run_id"],
            "--config", str(CONFIG),
            "--cache-dir", str(job["cache_dir"]),
            "--sample-ids-file", str(job["ids_path"]),
            "--out", str(job["output"]),
        ]
        print(f"\n[{index}/12] {label}", flush=True)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            return fail(
                f"Inference failed for {label} with exit code {completed.returncode}. "
                "Successful outputs already produced were left intact; rerun only after resolving the error."
            )

    print("\nAll 12 inference jobs completed. Comparing with saved original predictions...\n")
    results: list[bool] = []
    for job in jobs:
        label = f"Pack_{job['pack']}_{job['direction'].upper()}_{job['architecture_short'].upper()}"
        try:
            results.append(compare_pair(label, job["original"], job["output"]))
        except Exception as exc:
            print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")
            results.append(False)

    passed = sum(results)
    print(f"\nSUMMARY: {'PASS' if passed == 12 else 'FAIL'} — {passed}/12 prediction files match.")
    return 0 if passed == 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
