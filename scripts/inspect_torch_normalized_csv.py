#!/usr/bin/env python3
"""Metadata-only smoke inspection of normalized raw MOX CSV files.

The command selects accepted measurement paths from the bounded inventory,
normalizes a small number of complete files, and prints aggregate diagnostics.
It never prints or writes raw sensor measurements or sample-level records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.torch_native.preprocessing.normalization import (
    CHANNEL_NAMES,
    normalize_raw_measurement_csv,
)


def inspect_normalized_files(
    data_root: Path,
    inventory_path: Path,
    *,
    start_index: int = 0,
    limit: int = 1,
    encoding: str | None = None,
) -> dict[str, Any]:
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    if not isinstance(start_index, int) or start_index < 0:
        raise ValueError("start_index must be a non-negative integer.")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")

    inventory_file = inventory_path.expanduser().resolve()
    if not inventory_file.is_file():
        raise FileNotFoundError(f"Inventory report not found: {inventory_file}")
    inventory = json.loads(inventory_file.read_text(encoding="utf-8"))
    if inventory.get("inspection_mode") != "header_plus_bounded_sample":
        raise ValueError("Input JSON is not a bounded raw CSV inventory report.")

    accepted = [
        item for item in inventory.get("files", [])
        if item.get("status") == "header_and_sample_valid"
    ]
    selected = accepted[start_index : start_index + limit]
    if not selected:
        raise ValueError(
            f"No accepted inventory files in range [{start_index}, {start_index + limit})."
        )

    selected_encoding = encoding or inventory.get("encoding", "utf-8-sig")
    results: list[dict[str, Any]] = []

    for item in selected:
        relative = Path(str(item["relative_path"]))
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Inventory path escapes the data root: {item['relative_path']!r}."
            ) from exc

        try:
            normalized = normalize_raw_measurement_csv(
                path,
                encoding=selected_encoding,
                repair_policy="reject_malformed",
            )
            summary = normalized.summary
            label_counts = Counter(row.label for row in normalized.rows)
            label_cycle_counts = Counter(
                (row.label, row.cycle) for row in normalized.rows
            )
            rejected_by_reason = Counter(
                issue.reason_code for issue in normalized.rejected
            )
            results.append({
                "relative_path": relative.as_posix(),
                "status": "normalized",
                "input_rows": summary.input_rows,
                "valid_timestamp_rows": summary.valid_timestamp_rows,
                "duplicate_timestamp_rows": summary.duplicate_timestamp_rows,
                "accepted_rows": summary.accepted_rows,
                "rejected_rows": summary.rejected_rows,
                "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
                "temperature_source": summary.temperature_source,
                "label_counts": dict(sorted(label_counts.items())),
                "label_cycle_counts": [
                    {"label": label, "cycle": cycle, "count": count}
                    for (label, cycle), count in sorted(label_cycle_counts.items())
                ],
                "missing_resistance_columns": list(summary.missing_resistance_columns),
                "missing_resistance_values": {
                    channel: count
                    for channel, count in zip(
                        CHANNEL_NAMES, summary.missing_resistance_values
                    )
                },
                "invalid_resistance_values": {
                    channel: count
                    for channel, count in zip(
                        CHANNEL_NAMES, summary.invalid_resistance_values
                    )
                },
                "timestamp_order_policy": summary.timestamp_order_policy,
                "duplicate_timestamp_policy": summary.duplicate_timestamp_policy,
                "raw_measurement_values_included": False,
            })
        except Exception as exc:
            message = str(exc).replace(str(path), relative.as_posix())
            results.append({
                "relative_path": relative.as_posix(),
                "status": "normalization_error",
                "error_type": type(exc).__name__,
                "error": message,
                "raw_measurement_values_included": False,
            })

    return {
        "schema_version": 1,
        "inspection_mode": "full_file_row_normalization_metadata_only",
        "source_inventory": str(inventory_file),
        "data_root": str(root),
        "encoding": selected_encoding,
        "accepted_inventory_files": len(accepted),
        "start_index": start_index,
        "requested_limit": limit,
        "files_inspected": len(results),
        "files_normalized": sum(item["status"] == "normalized" for item in results),
        "files_with_errors": sum(item["status"] != "normalized" for item in results),
        "raw_measurement_values_included": False,
        "files": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize one or more full raw CSV files and print metadata only."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Zero-based index among accepted files in the inventory (default: 0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of complete files to normalize (default: 1).",
    )
    parser.add_argument("--encoding", default=None)
    args = parser.parse_args()

    try:
        report = inspect_normalized_files(
            args.data_root,
            args.inventory,
            start_index=args.start_index,
            limit=args.limit,
            encoding=args.encoding,
        )
    except Exception as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["files_with_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
