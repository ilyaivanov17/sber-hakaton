#!/usr/bin/env python3
"""Inventory raw MOX CSV structure through the new strict torch-native reader.

The report contains file-level metadata only. It never writes raw measurement
values, feature arrays, or model predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv


def build_inventory(
    data_root: Path,
    *,
    pattern: str,
    encoding: str,
) -> dict[str, Any]:
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")

    files = sorted(
        (path for path in root.rglob(pattern) if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix().casefold(),
    )
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} were found under {root}."
        )

    records: list[dict[str, Any]] = []
    total_rows = 0
    accepted = 0

    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            result = read_raw_measurement_csv(path, encoding=encoding)
            accepted += 1
            total_rows += result.row_count
            records.append({
                "relative_path": relative,
                "status": "accepted",
                "row_count": result.row_count,
                "column_count": len(result.columns),
                "columns": list(result.columns),
                "blank_rows_skipped": result.blank_rows_skipped,
                "first_record_line": result.source_line_numbers[0],
                "last_record_line": result.source_line_numbers[-1],
            })
        except Exception as exc:
            message = str(exc).replace(str(path), relative)
            records.append({
                "relative_path": relative,
                "status": "rejected",
                "error_type": type(exc).__name__,
                "error": message,
            })

    rejected = len(files) - accepted
    return {
        "schema_version": 1,
        "encoding": encoding,
        "pattern": pattern,
        "files_found": len(files),
        "files_accepted": accepted,
        "files_rejected": rejected,
        "accepted_data_rows": total_rows,
        "files": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect raw CSV structure without exporting measurement values."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--pattern", default="*.csv")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    root = args.data_root.expanduser().resolve()
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        parser.error("--output must be outside --data-root to avoid scanning the report.")

    if output.exists():
        parser.error(f"Refusing to overwrite existing report: {output}")

    inventory = build_inventory(
        args.data_root,
        pattern=args.pattern,
        encoding=args.encoding,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"CSV files found: {inventory['files_found']}")
    print(f"Accepted: {inventory['files_accepted']}")
    print(f"Rejected: {inventory['files_rejected']}")
    print(f"Accepted data rows: {inventory['accepted_data_rows']}")
    print(f"Metadata-only report: {output}")
    return 0 if inventory["files_rejected"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
