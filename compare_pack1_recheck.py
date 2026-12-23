#!/usr/bin/env python3
"""Read-only comparison of original and rechecked Pack_1 predictions."""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

PAIRS = (
    (
        "A_to_B_MLP",
        Path("reports/p6_pack1_inference_ab_mlp_20261221.csv"),
        Path("reports/p6_pack1_recheck_ab_mlp_20261221.csv"),
    ),
    (
        "A_to_B_CNN",
        Path("reports/p6_pack1_inference_ab_cnn_20261221.csv"),
        Path("reports/p6_pack1_recheck_ab_cnn_20261221.csv"),
    ),
    (
        "B_to_A_MLP",
        Path("reports/p6_pack1_inference_ba_mlp_20261221.csv"),
        Path("reports/p6_pack1_recheck_ba_mlp_20261221.csv"),
    ),
    (
        "B_to_A_CNN",
        Path("reports/p6_pack1_inference_ba_cnn_20261221.csv"),
        Path("reports/p6_pack1_recheck_ba_cnn_20261221.csv"),
    ),
)
COMPARE_FIELDS = ("status", "predicted_class", "predicted_index")
REQUIRED_FIELDS = {"sample_id", *COMPARE_FIELDS}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required prediction CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = sorted(REQUIRED_FIELDS - fields)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return list(reader)


def audit_pair(name: str, original_path: Path, recheck_path: Path) -> bool:
    original = read_csv(original_path)
    recheck = read_csv(recheck_path)

    original_ids = [row["sample_id"] for row in original]
    recheck_ids = [row["sample_id"] for row in recheck]
    original_counts = Counter(original_ids)
    recheck_counts = Counter(recheck_ids)
    original_duplicates = sorted(key for key, count in original_counts.items() if count > 1)
    recheck_duplicates = sorted(key for key, count in recheck_counts.items() if count > 1)

    original_by_id = {row["sample_id"]: row for row in original}
    recheck_by_id = {row["sample_id"]: row for row in recheck}
    original_set = set(original_by_id)
    recheck_set = set(recheck_by_id)
    missing = sorted(original_set - recheck_set)
    extra = sorted(recheck_set - original_set)
    common = sorted(original_set & recheck_set)
    mismatches = [
        sample_id
        for sample_id in common
        if any(
            original_by_id[sample_id][field] != recheck_by_id[sample_id][field]
            for field in COMPARE_FIELDS
        )
    ]
    order_match = original_ids == recheck_ids
    original_predicted = sum(row["status"] == "predicted" for row in original)
    recheck_predicted = sum(row["status"] == "predicted" for row in recheck)

    passed = (
        len(original) == len(recheck)
        and not original_duplicates
        and not recheck_duplicates
        and not missing
        and not extra
        and not mismatches
    )
    print(f"[{ 'PASS' if passed else 'FAIL' }] {name}")
    print(
        f"  rows: original={len(original)}, recheck={len(recheck)}; "
        f"predicted: original={original_predicted}, recheck={recheck_predicted}"
    )
    print(
        f"  unique IDs: original={len(original_set)}, recheck={len(recheck_set)}; "
        f"duplicate IDs: original={len(original_duplicates)}, recheck={len(recheck_duplicates)}"
    )
    print(
        f"  missing IDs={len(missing)}, extra IDs={len(extra)}, "
        f"prediction/status mismatches={len(mismatches)}, row order identical={order_match}"
    )
    if original_duplicates:
        print(f"  original duplicate examples: {original_duplicates[:5]}")
    if recheck_duplicates:
        print(f"  recheck duplicate examples: {recheck_duplicates[:5]}")
    if missing:
        print(f"  missing examples: {missing[:5]}")
    if extra:
        print(f"  extra examples: {extra[:5]}")
    if mismatches:
        print(f"  mismatch examples: {mismatches[:5]}")
    return passed


def main() -> int:
    outcomes: list[bool] = []
    try:
        for name, original_path, recheck_path in PAIRS:
            outcomes.append(audit_pair(name, original_path, recheck_path))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print("\nSUMMARY: " + ("PASS — all four prediction files match." if all(outcomes)
                            else "FAIL — one or more comparisons differ."))
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
