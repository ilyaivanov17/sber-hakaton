#!/usr/bin/env python3
"""Read-only, streaming quality audit for raw MOX CSV files.

The command never edits source files, builds caches, or imports ML libraries.
It emits aggregate diagnostics only; raw sensor values are never copied to the
report. Timestamp duplicate detection is deliberately adjacent-row only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.file_error_taxonomy import (
    classify_file_error,
    diagnostic_to_dict,
    quality_diagnostics,
)

MISSING = {"", "na", "n/a", "nan", "none", "null"}
R_COLUMNS = tuple(f"R{i}" for i in range(1, 18))
TEMP_GROUPS = (
    ("T_mean",),
    ("Chip_T0_C", "Chip_T1_C"),
    ("Chip_T(R1)", "Chip_T(R2)"),
)


def _number(value: str | None) -> float | None:
    if value is None or value.strip().casefold() in MISSING:
        return None
    try:
        result = float(value.strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_file(path: Path, root: Path, *, encoding: str, adc_cap: float) -> dict[str, Any]:
    digest = _sha256(path)
    with path.open("r", encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = [cell.strip().removeprefix("\ufeff") for cell in next(reader)]
        except StopIteration as exc:
            raise ValueError("empty CSV: no header") from exc
        if not header or any(not name for name in header):
            raise ValueError("header contains an empty column name")
        duplicates = sorted({name for name in header if header.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate header columns: {duplicates}")
        missing_required = [name for name in ("Timestamp", "UserLabel") if name not in header]
        if missing_required:
            raise ValueError(f"missing required columns: {missing_required}")
        temp_columns = next((group for group in TEMP_GROUPS if set(group).issubset(header)), None)
        if temp_columns is None:
            raise ValueError("no complete supported temperature source found")

        r_columns = [name for name in R_COLUMNS if name in header]
        bme_columns = [name for name in header if name.casefold().startswith("bme")]
        numeric_columns = list(dict.fromkeys(["Timestamp", *r_columns, *temp_columns, *bme_columns]))
        stats = {name: {"missing": 0, "invalid": 0, "finite": 0, "min": None, "max": None} for name in numeric_columns}
        rows = blank_rows = malformed_rows = invalid_timestamp = non_monotonic = adjacent_duplicates = 0
        adc_censored = Counter()
        previous_valid_timestamp = None

        for record in reader:
            if not record:
                blank_rows += 1
                continue
            rows += 1
            if len(record) != len(header):
                malformed_rows += 1
                continue
            row = dict(zip(header, record))
            for name in numeric_columns:
                raw = row.get(name, "")
                value = _number(raw)
                if raw.strip().casefold() in MISSING:
                    stats[name]["missing"] += 1
                elif value is None:
                    stats[name]["invalid"] += 1
                else:
                    item = stats[name]
                    item["finite"] += 1
                    item["min"] = value if item["min"] is None else min(item["min"], value)
                    item["max"] = value if item["max"] is None else max(item["max"], value)
                    if name in r_columns and value >= adc_cap:
                        adc_censored[name] += 1
            timestamp = _number(row.get("Timestamp"))
            if timestamp is None:
                invalid_timestamp += 1
            else:
                if previous_valid_timestamp is not None:
                    if timestamp < previous_valid_timestamp:
                        non_monotonic += 1
                    if timestamp == previous_valid_timestamp:
                        adjacent_duplicates += 1
                previous_valid_timestamp = timestamp

    result = {
        "relative_path": path.relative_to(root).as_posix(),
        "status": "audited" if malformed_rows == 0 else "malformed_rows",
        "file_size_bytes": path.stat().st_size,
        "sha256": digest,
        "rows": rows,
        "blank_rows": blank_rows,
        "malformed_rows": malformed_rows,
        "invalid_timestamp_rows": invalid_timestamp,
        "non_monotonic_timestamp_transitions": non_monotonic,
        "adjacent_duplicate_timestamp_transitions": adjacent_duplicates,
        "temperature_columns_used": list(temp_columns),
        "mox_resistance_columns_found": r_columns,
        "bme_columns_found": bme_columns,
        "adc_cap_ohm": adc_cap,
        "adc_censored_counts_by_mox_channel": dict(adc_censored),
        "numeric_columns": stats,
    }
    result["diagnostics"] = [diagnostic_to_dict(item) for item in quality_diagnostics(result)]
    return result


def build_report(root: Path, *, pattern: str, encoding: str, adc_cap: float) -> dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"data root is not a directory: {root}")
    files = sorted((p for p in root.rglob(pattern) if p.is_file()),
                   key=lambda p: p.relative_to(root).as_posix().casefold())
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} under {root}")
    results = []
    rejected = []
    for path in files:
        try:
            results.append(audit_file(path, root, encoding=encoding, adc_cap=adc_cap))
        except Exception as exc:
            diagnostic = classify_file_error(type(exc).__name__, str(exc))
            rejected.append({
                "relative_path": path.relative_to(root).as_posix(),
                "status": "rejected",
                "error_type": type(exc).__name__,
                "error": str(exc).replace(str(path), path.relative_to(root).as_posix()),
                "diagnostic": diagnostic_to_dict(diagnostic),
            })
    return {
        "schema_version": 2,
        "audit": "read_only_streaming_raw_csv_quality",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root_name": root.name,
        "pattern": pattern,
        "encoding": encoding,
        "adc_cap_ohm": adc_cap,
        "source_files_found": len(files),
        "files_audited": len(results),
        "files_rejected": len(rejected),
        "rows_scanned": sum(item["rows"] for item in results),
        "malformed_rows": sum(item["malformed_rows"] for item in results),
        "invalid_timestamp_rows": sum(item["invalid_timestamp_rows"] for item in results),
        "non_monotonic_timestamp_transitions": sum(item["non_monotonic_timestamp_transitions"] for item in results),
        "adjacent_duplicate_timestamp_transitions": sum(item["adjacent_duplicate_timestamp_transitions"] for item in results),
        "diagnostic_counts": {
            code: sum(1 for item in results for diagnostic in item["diagnostics"] if diagnostic["code"] == code)
                  + sum(1 for item in rejected if item["diagnostic"]["code"] == code)
            for code in sorted({d["code"] for item in results for d in item["diagnostics"]} | {item["diagnostic"]["code"] for item in rejected})
        },
        "files": results,
        "rejected_files": rejected,
        "limitations": [
            "Read-only diagnostics; no repair, filtering, interpolation, cache build, or model operation.",
            "Timestamp duplicate detection is adjacent-row only; use the dedicated global duplicate audit for non-adjacent duplicates.",
            "ADC censoring is counted only in columns named R1..R17 using the explicitly reported cap.",
            "Temperature extrema and Q40/service-zone eligibility are not inferred by this audit.",
            "A successful CSV audit is not certification of feature eligibility or official evaluation readiness.",
            "Diagnostic dispositions are advisory; no row repair, file dropping, or feature masking is executed.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--adc-cap", type=float, default=10_400_000.0)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    root = args.data_root.expanduser().resolve()
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        parser.error("--output must be outside --data-root")
    if output.exists():
        parser.error(f"refusing to overwrite existing report: {output}")
    if not math.isfinite(args.adc_cap) or args.adc_cap <= 0:
        parser.error("--adc-cap must be finite and positive")
    try:
        report = build_report(root, pattern=args.pattern, encoding=args.encoding, adc_cap=args.adc_cap)
    except Exception as exc:
        print(f"AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Files audited: {report['files_audited']}/{report['source_files_found']}")
    print(f"Rows scanned: {report['rows_scanned']}")
    print(f"Rejected files: {report['files_rejected']}")
    print(f"Malformed rows: {report['malformed_rows']}")
    print(f"Report: {output}")
    return 0 if report["files_rejected"] == 0 and report["malformed_rows"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
