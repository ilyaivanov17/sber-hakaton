#!/usr/bin/env python3
"""
Второй этап диагностики датасета MOX:
сопоставление кандидатов-сенсоров и проверка синхронизации строк на небольшом
репрезентативном наборе файлов.

Скрипт работает локально, не отправляет исходные данные в сеть и не сохраняет
сырые строки в отчёт. На выходе — только агрегированные CSV/Markdown.

Зависимости:
    py -m pip install pandas numpy

Запуск:
    py mox_pair_diagnostics.py "C:\\Users\\User\\Desktop\\Датасеты для хакатона"

Кандидатные пары exp ID взяты из предварительной инвентаризации и должны быть
подтверждены организаторами:
    Pack_1: exp150 <-> exp151
    Pack_2: exp161 <-> exp165
    Pack_3: exp167 <-> exp168
    Pack_4: exp171 <-> exp172
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PAIR_MAP = {
    "Pack_1": ("exp150", "exp151"),
    "Pack_2": ("exp161", "exp165"),
    "Pack_3": ("exp167", "exp168"),
    "Pack_4": ("exp171", "exp172"),
}
CHANNELS = [f"R{i}" for i in range(1, 18)]
FILENAME_RE = re.compile(
    r"^(exp\d+)_(air|Analyte_\d+)_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})\.csv$",
    re.IGNORECASE,
)


def parse_filename(path: Path, root: Path) -> dict[str, Any] | None:
    match = FILENAME_RE.match(path.name)
    if not match:
        return None
    exp_id, run_type, day, clock = match.groups()
    stamp = pd.to_datetime(
        f"{day} {clock}", format="%Y-%m-%d %H-%M-%S", errors="coerce"
    )
    if pd.isna(stamp):
        return None
    try:
        relative = str(path.relative_to(root))
    except ValueError:
        relative = path.name
    pack = path.relative_to(root).parts[0] if path.relative_to(root).parts else ""
    return {
        "path": path,
        "relative_path": relative,
        "pack": pack,
        "exp": exp_id,
        "run_type": run_type,
        "filename_start": stamp,
    }


def greedy_match(
    group_a: list[dict[str, Any]],
    group_b: list[dict[str, Any]],
    max_delta_seconds: float,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], float]], int, int]:
    """Monotonic one-to-one matching of sorted file start times."""
    a = sorted(group_a, key=lambda x: x["filename_start"])
    b = sorted(group_b, key=lambda x: x["filename_start"])
    i = j = 0
    pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    used_a, used_b = set(), set()

    while i < len(a) and j < len(b):
        delta = (a[i]["filename_start"] - b[j]["filename_start"]).total_seconds()
        if abs(delta) <= max_delta_seconds:
            pairs.append((a[i], b[j], delta))
            used_a.add(i)
            used_b.add(j)
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1

    return pairs, len(a) - len(used_a), len(b) - len(used_b)


def read_sensor_file(path: Path) -> pd.DataFrame:
    """Read only Timestamp, UserLabel and available resistance channels."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            header = pd.read_csv(path, nrows=0, encoding=encoding)
            available = set(header.columns)
            required = ["Timestamp"]
            usecols = [c for c in required if c in available]
            if not usecols:
                raise ValueError(f"В файле нет колонки Timestamp: {path.name}")
            if "UserLabel" in available:
                usecols.append("UserLabel")
            usecols += [c for c in CHANNELS if c in available]

            frame = pd.read_csv(
                path,
                usecols=usecols,
                encoding=encoding,
                low_memory=False,
                on_bad_lines="error",
            )
            frame["Timestamp"] = pd.to_numeric(frame["Timestamp"], errors="coerce")
            frame = frame.dropna(subset=["Timestamp"]).copy()
            frame["Timestamp"] = frame["Timestamp"].astype("float64")

            if "UserLabel" in frame.columns:
                frame["phase"] = frame["UserLabel"].map(normalize_phase)
            else:
                frame["phase"] = "unknown"

            for channel in CHANNELS:
                if channel in frame.columns:
                    frame[channel] = pd.to_numeric(frame[channel], errors="coerce")
            frame = frame.sort_values("Timestamp").drop_duplicates(
                subset=["Timestamp"], keep="first"
            )
            return frame.reset_index(drop=True)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Не удалось прочитать {path}: {last_error}")


def normalize_phase(value: Any) -> str:
    """Normalize Russian UserLabel, including common UTF-8/CP1251 mojibake."""
    if pd.isna(value):
        return "unknown"
    raw_text = str(value).strip()
    text = raw_text.lower()

    # Some files contain UTF-8 text that was decoded as CP1251 and saved again.
    # Reverse that transformation BEFORE lowercasing: lowercasing the mojibake
    # changes byte values and can make the reverse conversion impossible.
    try:
        repaired = raw_text.encode("cp1251").decode("utf-8").lower()
        if any(k in repaired for k in ("воздух", "аналит", "продувка")):
            text = repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    if "воздух" in text:
        return "air"
    if "аналит" in text:
        return "analyte"
    if "продувка" in text:
        return "purge"
    return "unknown"


def choose_evenly_spaced(
    pairs: list[tuple[dict[str, Any], dict[str, Any], float]],
    n: int,
) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    if not pairs:
        return []
    count = min(n, len(pairs))
    indices = np.linspace(0, len(pairs) - 1, count).round().astype(int)
    return [pairs[int(i)] for i in sorted(set(indices))]


def analyze_pair(
    file_a: dict[str, Any],
    file_b: dict[str, Any],
    file_delta: float,
    row_tolerance_seconds: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frame_a = read_sensor_file(file_a["path"])
    frame_b = read_sensor_file(file_b["path"])

    channels_a = [c for c in CHANNELS if c in frame_a.columns]
    channels_b = [c for c in CHANNELS if c in frame_b.columns]
    common_channels = [c for c in CHANNELS if c in channels_a and c in channels_b]

    left_cols = ["Timestamp", "phase"] + common_channels
    right_cols = ["Timestamp", "phase"] + common_channels
    left = frame_a[left_cols].copy()
    right = frame_b[right_cols].copy()

    left = left.rename(columns={c: f"{c}_A" for c in common_channels})
    right = right.rename(columns={c: f"{c}_B" for c in common_channels})
    right["Timestamp_B"] = right["Timestamp"]

    # Timestamp is milliseconds since Unix epoch in these CSVs.
    joined = pd.merge_asof(
        left.sort_values("Timestamp"),
        right.sort_values("Timestamp"),
        on="Timestamp",
        by="phase",
        direction="nearest",
        tolerance=row_tolerance_seconds * 1000.0,
    )
    matched = joined["Timestamp_B"].notna()
    matched_rows = joined.loc[matched].copy()

    if not matched_rows.empty:
        delta_sec = (
            matched_rows["Timestamp_B"] - matched_rows["Timestamp"]
        ).abs() / 1000.0
        dt_p50 = float(delta_sec.median())
        dt_p95 = float(delta_sec.quantile(0.95))
        dt_max = float(delta_sec.max())
    else:
        dt_p50 = dt_p95 = dt_max = None

    pair_id = (
        f"{file_a['pack']}__{file_a['run_type']}__"
        f"{file_a['filename_start'].strftime('%Y%m%d_%H%M%S')}"
    )
    row_summary = {
        "pair_id": pair_id,
        "pack": file_a["pack"],
        "exp_A": file_a["exp"],
        "exp_B": file_b["exp"],
        "run_type": file_a["run_type"],
        "file_A": file_a["relative_path"],
        "file_B": file_b["relative_path"],
        "file_start_delta_sec_A_minus_B": round(file_delta, 4),
        "rows_A": len(frame_a),
        "rows_B": len(frame_b),
        "matched_rows": int(matched.sum()),
        "matched_pct_of_A": round(100.0 * float(matched.mean()), 3)
        if len(frame_a) else None,
        "row_delta_p50_sec": dt_p50,
        "row_delta_p95_sec": dt_p95,
        "row_delta_max_sec": dt_max,
        "phase_A": ";".join(sorted(frame_a["phase"].unique())),
        "phase_B": ";".join(sorted(frame_b["phase"].unique())),
        "common_channels_with_column": ";".join(common_channels),
    }

    channel_rows: list[dict[str, Any]] = []
    for channel in common_channels:
        a = pd.to_numeric(matched_rows[f"{channel}_A"], errors="coerce")
        b = pd.to_numeric(matched_rows[f"{channel}_B"], errors="coerce")
        valid = a.notna() & b.notna() & (a > 0) & (b > 0)
        av = a[valid].to_numpy(dtype=float)
        bv = b[valid].to_numpy(dtype=float)
        n_valid = int(len(av))

        corr = None
        if n_valid >= 20 and np.std(av) > 0 and np.std(bv) > 0:
            corr = float(np.corrcoef(av, bv)[0, 1])

        ratio = bv / av if n_valid else np.array([])
        abs_log_ratio = np.abs(np.log(bv) - np.log(av)) if n_valid else np.array([])

        channel_rows.append({
            "pair_id": pair_id,
            "pack": file_a["pack"],
            "run_type": file_a["run_type"],
            "channel": channel,
            "n_valid_rows": n_valid,
            "pearson_corr": corr,
            "mean_A": float(np.mean(av)) if n_valid else None,
            "mean_B": float(np.mean(bv)) if n_valid else None,
            "median_ratio_B_over_A": float(np.median(ratio)) if n_valid else None,
            "median_abs_log_ratio": float(np.median(abs_log_ratio)) if n_valid else None,
        })

    return row_summary, channel_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Сопоставить парные файлы двух MOX-сенсоров и проверить синхронизацию."
    )
    parser.add_argument("data_dir", help="Корневая папка с Pack_1, Pack_2, Pack_3, Pack_4.")
    parser.add_argument("--out", default="mox_pair_report", help="Папка для отчёта.")
    parser.add_argument("--pairs-per-group", type=int, default=3,
                        help="Сколько пар файлов проверить для каждого Pack/run_type (по умолчанию 3).")
    parser.add_argument("--max-start-delta-sec", type=float, default=5.0,
                        help="Максимальное расхождение времени начала файлов для пары.")
    parser.add_argument("--row-tolerance-sec", type=float, default=5.0,
                        help="Допуск при сопоставлении строк Timestamp.")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if not root.is_dir():
        print(f"ОШИБКА: папка не найдена: {root}", file=sys.stderr)
        return 2

    file_infos = []
    for path in root.rglob("*.csv"):
        info = parse_filename(path, root)
        if info and info["pack"] in PAIR_MAP:
            file_infos.append(info)

    if not file_infos:
        print("Не найдены CSV с именами вида exp150_Analyte_1_YYYY-MM-DD_HH-MM-SS.csv")
        return 2

    pairing_rows = []
    selected_pairs = []
    for pack, (exp_a, exp_b) in PAIR_MAP.items():
        pack_files = [x for x in file_infos if x["pack"] == pack]
        run_types = sorted({x["run_type"] for x in pack_files})
        for run_type in run_types:
            group_a = [x for x in pack_files if x["exp"] == exp_a and x["run_type"] == run_type]
            group_b = [x for x in pack_files if x["exp"] == exp_b and x["run_type"] == run_type]
            matched_pairs, unmatched_a, unmatched_b = greedy_match(
                group_a, group_b, args.max_start_delta_sec
            )
            deltas = [abs(p[2]) for p in matched_pairs]
            pairing_rows.append({
                "pack": pack,
                "exp_A": exp_a,
                "exp_B": exp_b,
                "run_type": run_type,
                "files_A": len(group_a),
                "files_B": len(group_b),
                "matched_file_pairs": len(matched_pairs),
                "unmatched_A": unmatched_a,
                "unmatched_B": unmatched_b,
                "file_start_delta_median_sec": float(np.median(deltas)) if deltas else None,
                "file_start_delta_p95_sec": float(np.percentile(deltas, 95)) if deltas else None,
                "file_start_delta_max_sec": float(np.max(deltas)) if deltas else None,
            })
            selected_pairs.extend(choose_evenly_spaced(matched_pairs, args.pairs_per_group))

    if not selected_pairs:
        print("Не удалось сопоставить файлы. Проверьте имена и папки.")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    row_rows = []
    channel_rows = []
    total = len(selected_pairs)

    for index, (file_a, file_b, file_delta) in enumerate(selected_pairs, start=1):
        print(
            f"[{index}/{total}] {file_a['pack']} {file_a['run_type']}: "
            f"{file_a['path'].name} <-> {file_b['path'].name}"
        )
        try:
            row_summary, channel_summary = analyze_pair(
                file_a, file_b, file_delta, args.row_tolerance_sec
            )
            row_rows.append(row_summary)
            channel_rows.extend(channel_summary)
        except Exception as exc:
            row_rows.append({
                "pack": file_a["pack"],
                "run_type": file_a["run_type"],
                "file_A": file_a["relative_path"],
                "file_B": file_b["relative_path"],
                "error": f"{type(exc).__name__}: {exc}",
            })

    pairing_df = pd.DataFrame(pairing_rows)
    rows_df = pd.DataFrame(row_rows)
    channels_df = pd.DataFrame(channel_rows)

    pairing_df.to_csv(out_dir / "pairing_overview.csv", index=False, encoding="utf-8-sig")
    rows_df.to_csv(out_dir / "row_alignment.csv", index=False, encoding="utf-8-sig")
    channels_df.to_csv(out_dir / "channel_comparison.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Второй этап диагностики MOX",
        "",
        f"- Корневая папка: `{root.name}`",
        f"- Проверено файловых пар: **{len(row_rows)}**",
        f"- Пар с ошибкой чтения: **{int(rows_df.get('error', pd.Series(dtype=str)).notna().sum()) if 'error' in rows_df else 0}**",
        "",
        "## Сопоставление файлов",
        "",
        "| Pack | Тип | Файлов A | Файлов B | Пар | Без пары A | Без пары B | P95 разницы старта, с |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pairing_rows:
        lines.append(
            f"| {row['pack']} | {row['run_type']} | {row['files_A']} | {row['files_B']} | "
            f"{row['matched_file_pairs']} | {row['unmatched_A']} | {row['unmatched_B']} | "
            f"{row['file_start_delta_p95_sec']} |"
        )

    lines += [
        "",
        "## Сопоставление строк",
        "",
        "Подробные результаты находятся в `row_alignment.csv`. Строки сопоставляются "
        "по Timestamp и нормализованной фазе UserLabel; исходные строки не сохраняются.",
        "",
        "## Сравнение каналов",
        "",
        "Подробные результаты находятся в `channel_comparison.csv`. Pearson correlation "
        "и отношения рассчитаны только на положительных числовых значениях после "
        "сопоставления строк. Это диагностические метрики, не итоговая оценка хакатона.",
        "",
        "## Ограничения",
        "",
        "- Пары `exp` внутри Pack — предварительные гипотезы по структуре файлов и временным меткам; подтвердите их у организаторов.",
        "- Проверяется выборка из нескольких пар файлов для каждого типа записи, а не все измерения.",
        "- Сопоставление по Timestamp не доказывает физическую эквивалентность каналов.",
        "- Итоговая проверка переносимости должна выполняться по официальному протоколу разделения данных.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in out_dir.iterdir():
            if path.is_file():
                z.write(path, arcname=f"{out_dir.name}/{path.name}")

    print("\nГотово.")
    print(f"Папка отчёта: {out_dir}")
    print(f"ZIP для отправки: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
