#!/usr/bin/env python3
"""
Локальная инвентаризация датасетов MOX для хакатона Сколтех × Сбер.

Скрипт НЕ отправляет данные в интернет и НЕ копирует исходные CSV в отчёт.
Он создаёт только агрегированные сводки:
  - files.csv             — список файлов, строки, время, колонки;
  - labels.csv            — частоты UserLabel/Cycle;
  - channel_stats.csv     — статистики R1..R17 и температурных каналов;
  - column_quality.csv    — пропуски по колонкам;
  - report.md             — общий отчёт.

Python 3.10+; зависимости: pandas, numpy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CHANNELS = [f"R{i}" for i in range(1, 18)]
TEMP_CANDIDATES = [
    "T_mean", "Chip_T0_C", "Chip_T1_C", "Chip_T", "Temperature",
    "Temperature_C", "T"
]
TIME_CANDIDATES = ["Timestamp", "Time", "timestamp", "time"]


def sniff_csv(path: Path) -> tuple[str, str]:
    """Return encoding and delimiter based on a small sample."""
    with path.open("rb") as handle:
        raw = handle.read(256_000)
    if not raw:
        return "utf-8-sig", ","

    encoding = "utf-8-sig"
    for candidate in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            raw.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue

    sample = raw.decode(encoding, errors="replace")
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    return encoding, delimiter


def find_column(columns: list[str], candidates: list[str]) -> str | None:
    lookup = {str(c).strip().lower(): str(c) for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Сделать локальный агрегированный отчёт по MOX CSV."
    )
    parser.add_argument(
        "data_dir",
        help="Папка с распакованными файлами CSV (включая вложенные папки)."
    )
    parser.add_argument(
        "--out",
        default="mox_eda_report",
        help="Папка для отчёта (по умолчанию mox_eda_report)."
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=100_000,
        help="Число строк за один блок чтения (по умолчанию 100000)."
    )
    args = parser.parse_args()

    data_root = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not data_root.exists() or not data_root.is_dir():
        print(f"ОШИБКА: папка не найдена: {data_root}", file=sys.stderr)
        return 2

    csv_files = sorted(p for p in data_root.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
    if not csv_files:
        print(f"CSV-файлы не найдены в {data_root}", file=sys.stderr)
        print("Проверьте, что Data.rar распакован, например через 7-Zip.", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    file_rows: list[dict[str, Any]] = []
    label_counter: Counter[tuple[str, str, str]] = Counter()
    quality: dict[tuple[str, str], dict[str, int]] = {}
    stats: dict[tuple[str, str], dict[str, float]] = {}
    errors: list[dict[str, str]] = []

    for file_index, path in enumerate(csv_files, start=1):
        rel = str(path.relative_to(data_root))
        print(f"[{file_index}/{len(csv_files)}] Анализ: {rel}")

        enc, sep = sniff_csv(path)
        row_count = 0
        parse_mode = "strict"
        timestamp_col: str | None = None
        timestamp_min: float | None = None
        timestamp_max: float | None = None
        duplicated_timestamp_count = 0
        columns: list[str] = []
        first_chunk = True

        # Сводные статистики каналов накапливаются без хранения всего массива.
        local_stats: dict[str, dict[str, float]] = {}
        local_quality: dict[str, dict[str, int]] = {}

        try:
            try:
                reader = pd.read_csv(
                    path, sep=sep, encoding=enc, chunksize=args.chunksize,
                    low_memory=False, on_bad_lines="error"
                )
                chunks = iter(reader)
            except Exception:
                raise
            for chunk in chunks:
                chunk.columns = [str(c).strip() for c in chunk.columns]
                if first_chunk:
                    columns = list(chunk.columns)
                    timestamp_col = find_column(columns, TIME_CANDIDATES)
                    first_chunk = False

                row_count += len(chunk)

                for col in chunk.columns:
                    missing = int(chunk[col].isna().sum())
                    key = (rel, col)
                    item = quality.setdefault(key, {"rows": 0, "missing": 0})
                    item["rows"] += len(chunk)
                    item["missing"] += missing

                # Временные метки: сохраняем числовые границы и количество дублей внутри блоков.
                if timestamp_col and timestamp_col in chunk.columns:
                    ts = pd.to_numeric(chunk[timestamp_col], errors="coerce")
                    valid_ts = ts.dropna()
                    if not valid_ts.empty:
                        lo, hi = float(valid_ts.min()), float(valid_ts.max())
                        timestamp_min = lo if timestamp_min is None else min(timestamp_min, lo)
                        timestamp_max = hi if timestamp_max is None else max(timestamp_max, hi)
                        duplicated_timestamp_count += int(valid_ts.duplicated().sum())

                # Метки. Исходный UserLabel сохраняется целиком; цикл выделяется по первой запятой.
                user_label_col = find_column(list(chunk.columns), ["UserLabel"])
                cycle_col = find_column(list(chunk.columns), ["Cycle"])
                if user_label_col:
                    vals = chunk[user_label_col].dropna().astype(str).str.strip()
                    for value, count in vals.value_counts().items():
                        label_counter[(rel, "UserLabel", value)] += int(count)
                if cycle_col:
                    vals = chunk[cycle_col].dropna().astype(str).str.strip()
                    for value, count in vals.value_counts().items():
                        label_counter[(rel, "Cycle", value)] += int(count)

                # Каналы сопротивления и известные температурные поля.
                wanted = [c for c in CHANNELS + TEMP_CANDIDATES if c in chunk.columns]
                for col in wanted:
                    numeric = pd.to_numeric(chunk[col], errors="coerce").dropna()
                    if numeric.empty:
                        continue
                    s = local_stats.setdefault(
                        col, {"count": 0, "sum": 0.0, "sum_sq": 0.0,
                              "min": float("inf"), "max": float("-inf")}
                    )
                    arr = numeric.to_numpy(dtype=np.float64, copy=False)
                    s["count"] += int(arr.size)
                    s["sum"] += float(arr.sum())
                    s["sum_sq"] += float(np.square(arr).sum())
                    s["min"] = min(s["min"], float(arr.min()))
                    s["max"] = max(s["max"], float(arr.max()))

        except Exception as first_error:
            # Сбрасываем частичные результаты строгого чтения, чтобы при повторном
            # проходе не посчитать уже прочитанные чанки дважды.
            row_count = 0
            timestamp_min = None
            timestamp_max = None
            duplicated_timestamp_count = 0
            timestamp_col = None
            columns = []
            local_stats.clear()
            for key in [k for k in quality if k[0] == rel]:
                del quality[key]
            for key in [k for k in label_counter if k[0] == rel]:
                del label_counter[key]

            # Попытка повторного чтения с python-engine и предупреждением о плохих строках.
            # Если и она не проходит, фиксируем ошибку, а не скрываем её.
            try:
                parse_mode = "fallback_python_on_bad_lines_warn"
                warnings.warn(
                    f"{rel}: строгий разбор не прошёл ({first_error}); "
                    "повторяю через python-engine, некорректные строки могут пропускаться."
                )
                reader = pd.read_csv(
                    path, sep=sep, encoding=enc, chunksize=args.chunksize,
                    engine="python", on_bad_lines="warn"
                )
                # При fallback обрабатываем тем же способом, рекурсивно отдельным блоком логики.
                for chunk in reader:
                    chunk.columns = [str(c).strip() for c in chunk.columns]
                    if not columns:
                        columns = list(chunk.columns)
                        timestamp_col = find_column(columns, TIME_CANDIDATES)
                    row_count += len(chunk)
                    for col in chunk.columns:
                        key = (rel, col)
                        item = quality.setdefault(key, {"rows": 0, "missing": 0})
                        item["rows"] += len(chunk)
                        item["missing"] += int(chunk[col].isna().sum())
                    if timestamp_col and timestamp_col in chunk.columns:
                        ts = pd.to_numeric(chunk[timestamp_col], errors="coerce").dropna()
                        if not ts.empty:
                            lo, hi = float(ts.min()), float(ts.max())
                            timestamp_min = lo if timestamp_min is None else min(timestamp_min, lo)
                            timestamp_max = hi if timestamp_max is None else max(timestamp_max, hi)
                            duplicated_timestamp_count += int(ts.duplicated().sum())
                    user_label_col = find_column(list(chunk.columns), ["UserLabel"])
                    cycle_col = find_column(list(chunk.columns), ["Cycle"])
                    if user_label_col:
                        for value, count in chunk[user_label_col].dropna().astype(str).str.strip().value_counts().items():
                            label_counter[(rel, "UserLabel", value)] += int(count)
                    if cycle_col:
                        for value, count in chunk[cycle_col].dropna().astype(str).str.strip().value_counts().items():
                            label_counter[(rel, "Cycle", value)] += int(count)
                    for col in [c for c in CHANNELS + TEMP_CANDIDATES if c in chunk.columns]:
                        numeric = pd.to_numeric(chunk[col], errors="coerce").dropna()
                        if numeric.empty:
                            continue
                        s = local_stats.setdefault(
                            col, {"count": 0, "sum": 0.0, "sum_sq": 0.0,
                                  "min": float("inf"), "max": float("-inf")}
                        )
                        arr = numeric.to_numpy(dtype=np.float64, copy=False)
                        s["count"] += int(arr.size)
                        s["sum"] += float(arr.sum())
                        s["sum_sq"] += float(np.square(arr).sum())
                        s["min"] = min(s["min"], float(arr.min()))
                        s["max"] = max(s["max"], float(arr.max()))
            except Exception as second_error:
                errors.append({"file": rel, "error": f"{type(second_error).__name__}: {second_error}"})

        for col, s in local_stats.items():
            count = s["count"]
            mean = s["sum"] / count if count else None
            variance = max(0.0, s["sum_sq"] / count - mean * mean) if count and mean is not None else None
            stats[(rel, col)] = {
                "count": count,
                "mean": mean,
                "std": math.sqrt(variance) if variance is not None else None,
                "min": s["min"],
                "max": s["max"],
            }

        file_rows.append({
            "file": rel,
            "folder": str(Path(rel).parent),
            "filename": path.name,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
            "rows_read": row_count,
            "timestamp_column": timestamp_col or "",
            "timestamp_min_raw": timestamp_min,
            "timestamp_max_raw": timestamp_max,
            "timestamp_duplicates_within_chunks": duplicated_timestamp_count,
            "n_columns": len(columns),
            "columns": ";".join(columns),
            "encoding": enc,
            "delimiter": repr(sep),
            "parse_mode": parse_mode,
        })

    files_df = pd.DataFrame(file_rows)
    labels_df = pd.DataFrame(
        [{"file": k[0], "field": k[1], "value": k[2], "count": v}
         for k, v in sorted(label_counter.items())]
    )
    stats_df = pd.DataFrame(
        [{"file": k[0], "channel": k[1], **v} for k, v in sorted(stats.items())]
    )
    quality_rows = []
    for (file_name, col), v in sorted(quality.items()):
        total = v["rows"]
        quality_rows.append({
            "file": file_name, "column": col, "rows": total,
            "missing": v["missing"],
            "missing_pct": round(100 * v["missing"] / total, 4) if total else None,
        })
    quality_df = pd.DataFrame(quality_rows)

    files_df.to_csv(out_dir / "files.csv", index=False, encoding="utf-8-sig")
    labels_df.to_csv(out_dir / "labels.csv", index=False, encoding="utf-8-sig")
    stats_df.to_csv(out_dir / "channel_stats.csv", index=False, encoding="utf-8-sig")
    quality_df.to_csv(out_dir / "column_quality.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "data_root_name": data_root.name,
        "csv_files_found": len(csv_files),
        "files_read": len(file_rows),
        "total_rows_read": int(files_df["rows_read"].sum()) if not files_df.empty else 0,
        "errors": errors,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Локальный EDA-отчёт по датасетам MOX",
        "",
        f"- Папка данных: `{data_root.name}`",
        f"- Найдено CSV: **{len(csv_files)}**",
        f"- Успешно обработано файлов: **{len(file_rows) - len(errors)}**",
        f"- Прочитано строк: **{metadata['total_rows_read']:,}**",
        f"- Ошибок разбора: **{len(errors)}**",
        "",
        "## Файлы",
        "",
        "| Файл | Размер, MB | Строк | Колонок | Timestamp min | Timestamp max | Режим |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in file_rows:
        lines.append(
            f"| {row['file']} | {row['size_mb']} | {row['rows_read']} | "
            f"{row['n_columns']} | {row['timestamp_min_raw']} | "
            f"{row['timestamp_max_raw']} | {row['parse_mode']} |"
        )

    lines += [
        "",
        "## Важные замечания",
        "",
        "- В отчёт не включаются исходные строки CSV.",
        "- Временные границы показаны в исходных числовых единицах `Timestamp`.",
        "- Счётчик дублей временных меток считается внутри каждого блока чтения, "
        "поэтому это предварительная диагностика, а не точное глобальное число дублей.",
        "- При `fallback_python_on_bad_lines_warn` часть некорректных строк могла быть пропущена; "
        "такие файлы нужно отдельно проверить по официальному `csv_repair=\"strict\"`.",
        "- Метки в разных папках не следует считать одинаковыми классами без подтверждения "
        "организаторов: условные имена могут обозначать разные вещества.",
        "",
        "## Созданные таблицы",
        "",
        "- `files.csv` — состав и временные диапазоны файлов.",
        "- `labels.csv` — частоты значений `UserLabel` и `Cycle`.",
        "- `channel_stats.csv` — статистики сопротивлений и температурных каналов.",
        "- `column_quality.csv` — доли пропусков в колонках.",
        "- `summary.json` — машинно-читаемая сводка.",
    ]
    if errors:
        lines += ["", "## Ошибки чтения", ""]
        for e in errors:
            lines.append(f"- `{e['file']}`: {e['error']}")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # Архивируем только сводные таблицы и отчёт, без исходных CSV.
    import zipfile
    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(out_dir.iterdir()):
            if item.is_file():
                zf.write(item, arcname=item.name)

    print("\nГотово.")
    print(f"Отчёт: {out_dir}")
    print(f"Архив отчёта: {zip_path}")
    print("Пришлите сюда ZIP отчёта, а не исходные датасеты.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
