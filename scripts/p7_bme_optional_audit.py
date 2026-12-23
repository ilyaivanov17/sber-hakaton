#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 optional BME688 availability audit (representative raw files).

BME is optional; production feature caches do not use it. This read-only audit
reports BME column presence/nonzero rates for a deterministic representative
sample (first two rows per class, Pack_2/Pack_4, both sensors) so fallback
requirements are explicit.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.io import read_feature_manifest  # noqa: E402

PACKS = ("Pack_2", "Pack_4")
SENSORS = ("A", "B")
BME_FIELDS = ("BME688_T", "BME688_P", "BME688_H", "BME688_GasRes", "BME688_heaterTemp", "BME688_heaterControl")


def _value(row: list[str], index: dict[str, int], name: str) -> float | None:
    if name not in index or index[name] >= len(row):
        return None
    raw = row[index[name]].strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default="reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples-per-class", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    measurements = {}
    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pack"] in PACKS:
                measurements[row["sample_id"]] = row
    data_root = Path(args.data_root)
    records = []
    summaries = defaultdict(list)
    for pack in PACKS:
        cache_dir = PROJECT_ROOT / "data" / "processed" / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        by_class = defaultdict(list)
        for row in feature_rows:
            by_class[row["class_label"].split("::", 1)[1]].append(row)
        for class_name, rows in sorted(by_class.items()):
            for row in rows[: args.samples_per_class]:
                sample_id = row["sample_id"]
                measurement = measurements.get(sample_id)
                if measurement is None:
                    continue
                for sensor in SENSORS:
                    raw_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
                    record = {
                        "pack": pack,
                        "sensor": sensor,
                        "sample_id": sample_id,
                        "class": class_name,
                        "rows": 0,
                        "error": "",
                    }
                    for field in BME_FIELDS:
                        record[f"{field}_present"] = 0
                        record[f"{field}_nonzero"] = 0
                    if not raw_path.is_file():
                        record["error"] = "missing_file"
                        records.append(record)
                        continue
                    try:
                        with raw_path.open("r", encoding="utf-8-sig", newline="") as stream:
                            reader = csv.reader(stream)
                            header = [name.strip() for name in next(reader)]
                            index = {name: i for i, name in enumerate(header)}
                            for raw in reader:
                                if not raw:
                                    continue
                                record["rows"] += 1
                                for field in BME_FIELDS:
                                    value = _value(raw, index, field)
                                    if value is not None:
                                        record[f"{field}_present"] += 1
                                        if value != 0.0:
                                            record[f"{field}_nonzero"] += 1
                    except Exception as exc:
                        record["error"] = f"{type(exc).__name__}: {exc}"
                    records.append(record)
                    summaries[(pack, sensor)].append(record)
    with (out / "bme_optional_by_file.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    summary_rows = []
    for (pack, sensor), rows in sorted(summaries.items()):
        total_rows = sum(row["rows"] for row in rows)
        entry = {"pack": pack, "sensor": sensor, "n_files": len(rows), "rows": total_rows}
        for field in BME_FIELDS:
            entry[f"{field}_nonzero_row_fraction"] = round(
                sum(row[f"{field}_nonzero"] for row in rows) / max(1, total_rows), 6
            )
        summary_rows.append(entry)
    with (out / "bme_optional_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (out / "bme_optional_params.json").write_text(
        json.dumps(
            {
                "packs": list(PACKS),
                "samples_per_class": args.samples_per_class,
                "fields": list(BME_FIELDS),
                "note": "Representative availability only; BME is optional and is not used by production caches/models.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "files": len(records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
