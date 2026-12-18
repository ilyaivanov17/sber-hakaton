#!/usr/bin/env python3
"""Fast metadata-only inventory of raw MOX CSV files.

The utility reads each file's header and a bounded prefix of logical CSV
records. It does not scan multi-million-row files end-to-end or export sensor
measurement values.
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

from src.torch_native.preprocessing.csv_reader import inspect_raw_measurement_csv


def build_inventory(
    data_root: Path,
    *,
    pattern: str,
    encoding: str,
    sample_records: int,
    progress_every: int = 250,
) -> dict[str, Any]:
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")
    if sample_records < 0:
        raise ValueError("sample_records must be non-negative.")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative.")

    files = sorted(
        (path for path in root.rglob(pattern) if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix().casefold(),
    )
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} were found under {root}."
        )

    records: list[dict[str, Any]] = []
    accepted = 0
    total_bytes = 0

    for index, path in enumerate(files, start=1):
        relative = path.relative_to(root).as_posix()
        try:
            result = inspect_raw_measurement_csv(
                path,
                encoding=encoding,
                sample_records=sample_records,
            )
            accepted += 1
            total_bytes += result.file_size_bytes
            records.append({
                "relative_path": relative,
                "status": "header_and_sample_valid",
                "file_size_bytes": result.file_size_bytes,
                "column_count": len(result.columns),
                "columns": list(result.columns),
                "sample_records_limit": result.sample_records_limit,
                "sample_records_scanned": result.sample_records_scanned,
                "sample_data_rows": result.sample_data_rows,
                "sample_blank_rows": result.sample_blank_rows,
                "sample_reached_eof": result.sample_complete,
            })
        except Exception as exc:
            try:
                file_size_bytes = path.stat().st_size
            except OSError:
                file_size_bytes = None
            if file_size_bytes is not None:
                total_bytes += file_size_bytes
            message = str(exc).replace(str(path), relative)
            records.append({
                "relative_path": relative,
                "status": "rejected",
                "file_size_bytes": file_size_bytes,
                "error_type": type(exc).__name__,
                "error": message,
            })

        if progress_every and (
            index % progress_every == 0 or index == len(files)
        ):
            print(
                f"Inspected {index}/{len(files)} files "
                f"(accepted={accepted}, rejected={index - accepted})",
                flush=True,
            )

    rejected = len(files) - accepted
    return {
        "schema_version": 2,
        "inspection_mode": "header_plus_bounded_sample",
        "encoding": encoding,
        "pattern": pattern,
        "sample_records_per_file": sample_records,
        "full_file_validation": False,
        "files_found": len(files),
        "files_accepted": accepted,
        "files_rejected": rejected,
        "total_file_size_bytes": total_bytes,
        "files": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quickly inspect raw CSV headers and a bounded row sample."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument(
        "--sample-records",
        type=int,
        default=25,
        help="Maximum logical CSV records to inspect per file (default: 25; use 0 for headers only).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=250,
        help="Print progress after this many files; 0 disables progress.",
    )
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
        sample_records=args.sample_records,
        progress_every=args.progress_every,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"CSV files found: {inventory['files_found']}")
    print(f"Header/sample accepted: {inventory['files_accepted']}")
    print(f"Rejected: {inventory['files_rejected']}")
    print("Full-file row count: not scanned")
    print(f"Metadata-only report: {output}")
    return 0 if inventory["files_rejected"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
