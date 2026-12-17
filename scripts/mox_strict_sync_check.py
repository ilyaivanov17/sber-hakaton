#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Строгая локальная проверка синхронизации парных MOX-измерений.

Что делает:
  1) Находит CSV вида exp150_Analyte_1_YYYY-MM-DD_HH-MM-SS.csv.
  2) Предварительно сопоставляет файлы внутри каждого Pack по времени старта
     (монотонно, один файл не может попасть в две пары).
  3) Внутри каждой пары сопоставляет строки Timestamp методом one-to-one:
     каждая строка каждого сенсора используется не более одного раза.
  4) Независимо проверяет совпадение нормализованной фазы и Cycle.
     Если отдельной колонки Cycle нет, извлекает Cycle из части UserLabel
     после первой запятой (как в официальном preprocessing pipeline).
  5) Записывает только агрегаты, без сырых измерений.

Пары exp внутри Pack — предварительная гипотеза, не подтверждение организаторов.
Скрипт не отправляет данные в сеть.

Зависимости: pandas, numpy
Запуск:
  py mox_strict_sync_check.py "C:\\путь\\к\\Датасеты для хакатона"

Полная проверка может занять время, так как обрабатываются все найденные пары.
Для быстрого теста добавьте --max-pairs-per-group 3.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from collections import Counter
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
FILENAME_RE = re.compile(
    r"^(exp\d+)_(air|Analyte_\d+)_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})\.csv$",
    re.IGNORECASE,
)


def parse_filename(path: Path, root: Path) -> dict[str, Any] | None:
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    exp_id, run_type, day, clock = m.groups()
    stamp = pd.to_datetime(
        f"{day} {clock}", format="%Y-%m-%d %H-%M-%S", errors="coerce"
    )
    if pd.isna(stamp):
        return None
    rel = str(path.relative_to(root))
    pack = path.relative_to(root).parts[0] if path.relative_to(root).parts else ""
    return {
        "path": path,
        "relative_path": rel,
        "pack": pack,
        "exp": exp_id.lower(),
        "run_type": run_type,
        "filename_start": stamp,
    }


def greedy_file_match(a_items: list[dict[str, Any]], b_items: list[dict[str, Any]], max_sec: float):
    """Монотонное one-to-one сопоставление файлов по времени имени."""
    a = sorted(a_items, key=lambda x: x["filename_start"])
    b = sorted(b_items, key=lambda x: x["filename_start"])
    i = j = 0
    pairs = []
    used_a, used_b = set(), set()
    while i < len(a) and j < len(b):
        delta = (a[i]["filename_start"] - b[j]["filename_start"]).total_seconds()
        if abs(delta) <= max_sec:
            pairs.append((a[i], b[j], float(delta)))
            used_a.add(i)
            used_b.add(j)
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return pairs, len(a) - len(used_a), len(b) - len(used_b)


def is_missing_scalar(value: Any) -> bool:
    """Безопасно определить пропуск, не вычисляя bool(pd.NA)."""
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    # Для скалярного значения pd.isna возвращает bool/np.bool_.
    # Массивы и неоднозначные nullable-значения не используем как условие.
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    return False


def normalize_phase(value: Any) -> str:
    if is_missing_scalar(value):
        return "unknown"
    raw = str(value).strip()
    txt = raw.lower()
    # Попытка исправить частый случай UTF-8, ошибочно прочитанный как CP1251.
    try:
        repaired = raw.encode("cp1251").decode("utf-8").lower()
        if any(k in repaired for k in ("воздух", "аналит", "продув")):
            txt = repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    if any(k in txt for k in ("воздух", "air")):
        return "air"
    if any(k in txt for k in ("аналит", "analyte", "газ")):
        return "analyte"
    if any(k in txt for k in ("продув", "purge")):
        return "purge"
    if txt in ("", "nan", "none", "null"):
        return "unknown"
    return "other:" + txt[:60]


def normalize_cycle(value: Any) -> str | None:
    if is_missing_scalar(value):
        return None
    s = str(value).strip()
    if s.lower() in ("", "nan", "none", "null"):
        return None
    # 1.0 и 1 считаем одним номером цикла.
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return s


def find_column(columns, candidates: tuple[str, ...]) -> str | None:
    by_lower = {str(c).strip().lower(): c for c in columns}
    for name in candidates:
        if name.lower() in by_lower:
            return by_lower[name.lower()]
    return None


def read_index(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Загрузить только Timestamp, UserLabel, Cycle; сырые каналы не читаются."""
    last_error = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            header = pd.read_csv(path, nrows=0, encoding=encoding, on_bad_lines="error")
            ts_col = find_column(header.columns, ("Timestamp",))
            label_col = find_column(header.columns, ("UserLabel",))
            cycle_col = find_column(header.columns, ("Cycle",))
            if ts_col is None:
                raise ValueError("нет колонки Timestamp")
            usecols = [ts_col]
            if label_col is not None:
                usecols.append(label_col)
            if cycle_col is not None:
                usecols.append(cycle_col)
            df = pd.read_csv(
                path, usecols=usecols, encoding=encoding,
                low_memory=False, on_bad_lines="error",
            )
            df[ts_col] = pd.to_numeric(df[ts_col], errors="coerce")
            df = df.dropna(subset=[ts_col]).copy()
            df["_ts"] = df[ts_col].astype("float64")

            # В официальном pipeline UserLabel может иметь формат
            # "фаза, номер_цикла". Если отдельной колонки Cycle нет,
            # извлекаем номер цикла из части после первой запятой.
            embedded_cycle_available = False
            embedded_cycle = None
            if label_col is not None:
                # Разбираем значения скалярно: pandas StringDtype/str.split
                # может сохранять pd.NA, который нельзя использовать как bool.
                phase_values = []
                cycle_values = []
                for value in df[label_col].astype("object").tolist():
                    if is_missing_scalar(value):
                        phase_values.append(None)
                        cycle_values.append(None)
                        continue
                    raw_label = str(value)
                    if "," in raw_label:
                        phase_text, cycle_text = raw_label.split(",", 1)
                        phase_values.append(phase_text)
                        cycle_values.append(cycle_text)
                    else:
                        phase_values.append(raw_label)
                        cycle_values.append(None)
                df["_phase"] = pd.Series(phase_values, index=df.index, dtype="object").map(normalize_phase)
                embedded_cycle = pd.Series(cycle_values, index=df.index, dtype="object")
                embedded_cycle_available = any(
                    not is_missing_scalar(value) for value in cycle_values
                )
            else:
                df["_phase"] = "unknown"

            if cycle_col is not None:
                df["_cycle"] = df[cycle_col].map(normalize_cycle)
                cycle_source = str(cycle_col)
            elif embedded_cycle_available:
                df["_cycle"] = embedded_cycle.map(normalize_cycle)
                cycle_source = f"{label_col} (часть после первой запятой)"
            else:
                df["_cycle"] = None
                cycle_source = ""

            df = df.sort_values("_ts", kind="mergesort").reset_index(drop=True)
            meta = {
                "has_userlabel": label_col is not None,
                "has_cycle": cycle_col is not None or embedded_cycle_available,
                "label_column": str(label_col) if label_col else "",
                "cycle_column": cycle_source,
                "n_bad_timestamp": int(pd.to_numeric(
                    pd.read_csv(path, usecols=[ts_col], encoding=encoding, low_memory=False)[ts_col],
                    errors="coerce"
                ).isna().sum()),
            }
            return df, meta
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Не удалось прочитать {path.name}: {last_error}")


def match_rows_one_to_one(ts_a: np.ndarray, ts_b: np.ndarray, tolerance_ms: float):
    """Максимальное монотонное one-to-one сопоставление для отсортированных времён.

    Алгоритм не допускает повторного использования индекса ни на одной стороне.
    При разнице больше допуска пропускает более раннюю строку.
    """
    i = j = 0
    ia: list[int] = []
    ib: list[int] = []
    delta: list[float] = []
    while i < len(ts_a) and j < len(ts_b):
        d = float(ts_a[i] - ts_b[j])
        if abs(d) <= tolerance_ms:
            ia.append(i)
            ib.append(j)
            delta.append(d)
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64), np.asarray(delta, dtype=float)


def safe_pct(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 4) if den else None


def analyze_file_pair(a_info, b_info, file_delta, tolerance_sec: float):
    a, meta_a = read_index(a_info["path"])
    b, meta_b = read_index(b_info["path"])
    ia, ib, delta_ms = match_rows_one_to_one(
        a["_ts"].to_numpy(), b["_ts"].to_numpy(), tolerance_sec * 1000.0
    )
    n = len(ia)
    phases_a = a.loc[ia, "_phase"].to_numpy(dtype=object) if n else np.array([], dtype=object)
    phases_b = b.loc[ib, "_phase"].to_numpy(dtype=object) if n else np.array([], dtype=object)
    cycles_a = a.loc[ia, "_cycle"].to_numpy(dtype=object) if n else np.array([], dtype=object)
    cycles_b = b.loc[ib, "_cycle"].to_numpy(dtype=object) if n else np.array([], dtype=object)

    # Все метки после normalize_* должны быть обычными str/None.
    # Явно приводим их к bool-массивам, чтобы pd.NA не мог распространиться
    # в логические маски и вызвать "boolean value of NA is ambiguous".
    phase_valid = np.fromiter(
        (x != "unknown" and y != "unknown" for x, y in zip(phases_a, phases_b)),
        dtype=bool, count=n,
    )
    phase_equal = np.fromiter((x == y for x, y in zip(phases_a, phases_b)), dtype=bool, count=n)
    cycle_valid = np.fromiter(
        (x is not None and y is not None for x, y in zip(cycles_a, cycles_b)),
        dtype=bool, count=n,
    )
    cycle_equal = np.fromiter((x == y for x, y in zip(cycles_a, cycles_b)), dtype=bool, count=n)
    phase_cycle_valid = phase_valid & cycle_valid
    phase_cycle_equal = phase_equal & cycle_equal

    pair_id = (
        f"{a_info['pack']}__{a_info['run_type']}__"
        f"{a_info['filename_start'].strftime('%Y%m%d_%H%M%S')}"
    )
    summary = {
        "pair_id": pair_id,
        "pack": a_info["pack"],
        "exp_A": a_info["exp"],
        "exp_B": b_info["exp"],
        "run_type": a_info["run_type"],
        "file_A": a_info["relative_path"],
        "file_B": b_info["relative_path"],
        "file_start_delta_sec_A_minus_B": round(file_delta, 4),
        "rows_A": len(a),
        "rows_B": len(b),
        "matched_rows_1to1": n,
        "unmatched_rows_A": len(a) - n,
        "unmatched_rows_B": len(b) - n,
        "coverage_A_pct": safe_pct(n, len(a)),
        "coverage_B_pct": safe_pct(n, len(b)),
        "row_delta_abs_p50_sec": round(float(np.median(np.abs(delta_ms))) / 1000, 6) if n else None,
        "row_delta_abs_p95_sec": round(float(np.quantile(np.abs(delta_ms), .95)) / 1000, 6) if n else None,
        "row_delta_abs_max_sec": round(float(np.max(np.abs(delta_ms))) / 1000, 6) if n else None,
        "UserLabel_present_A": meta_a["has_userlabel"],
        "UserLabel_present_B": meta_b["has_userlabel"],
        "phase_compared_rows": int(phase_valid.sum()),
        "phase_equal_pct": safe_pct(int((phase_equal & phase_valid).sum()), int(phase_valid.sum())),
        "Cycle_present_A": meta_a["has_cycle"],
        "Cycle_present_B": meta_b["has_cycle"],
        "cycle_compared_rows": int(cycle_valid.sum()),
        "cycle_equal_pct": safe_pct(int((cycle_equal & cycle_valid).sum()), int(cycle_valid.sum())),
        "phase_cycle_compared_rows": int(phase_cycle_valid.sum()),
        "phase_and_cycle_equal_pct": safe_pct(int((phase_cycle_equal & phase_cycle_valid).sum()), int(phase_cycle_valid.sum())),
        "unknown_phase_pct_A": safe_pct(int((a["_phase"] == "unknown").sum()), len(a)),
        "unknown_phase_pct_B": safe_pct(int((b["_phase"] == "unknown").sum()), len(b)),
    }

    # Компактная таблица по сочетаниям фаз — помогает обнаружить сдвиг меток.
    phase_counts = Counter(zip(phases_a.tolist(), phases_b.tolist()))
    phase_rows = []
    for (pa, pb), count in sorted(phase_counts.items()):
        phase_rows.append({
            "pair_id": pair_id,
            "pack": a_info["pack"],
            "run_type": a_info["run_type"],
            "phase_A": str(pa),
            "phase_B": str(pb),
            "matched_rows": int(count),
        })
    return summary, phase_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Строгая one-to-one проверка синхронизации MOX-сенсоров")
    ap.add_argument("data_dir", help="Корневая папка с Pack_1, Pack_2, Pack_3, Pack_4")
    ap.add_argument("--out", default="mox_strict_sync_report", help="Папка выходного отчёта")
    ap.add_argument("--max-start-delta-sec", type=float, default=5.0,
                    help="Допуск для сопоставления начала файлов (сек), по умолчанию 5")
    ap.add_argument("--row-tolerance-sec", type=float, default=1.0,
                    help="Допуск для one-to-one сопоставления строк (сек), по умолчанию 1")
    ap.add_argument("--max-pairs-per-group", type=int, default=0,
                    help="Ограничение числа пар на Pack/тип; 0 = все пары (по умолчанию)")
    args = ap.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not root.is_dir():
        print(f"ОШИБКА: папка не найдена: {root}", file=sys.stderr)
        return 2

    infos = []
    for path in root.rglob("*.csv"):
        info = parse_filename(path, root)
        if info and info["pack"] in PAIR_MAP:
            infos.append(info)
    if not infos:
        print("Не найдены CSV подходящего формата имён.", file=sys.stderr)
        return 2

    pairing_rows = []
    selected_pairs = []
    for pack, (exp_a, exp_b) in PAIR_MAP.items():
        pack_files = [x for x in infos if x["pack"] == pack]
        run_types = sorted({x["run_type"] for x in pack_files})
        for run_type in run_types:
            ga = [x for x in pack_files if x["exp"] == exp_a and x["run_type"].lower() == run_type.lower()]
            gb = [x for x in pack_files if x["exp"] == exp_b and x["run_type"].lower() == run_type.lower()]
            pairs, ua, ub = greedy_file_match(ga, gb, args.max_start_delta_sec)
            deltas = [abs(p[2]) for p in pairs]
            pairing_rows.append({
                "pack": pack, "exp_A": exp_a, "exp_B": exp_b, "run_type": run_type,
                "files_A": len(ga), "files_B": len(gb), "matched_file_pairs": len(pairs),
                "unmatched_files_A": ua, "unmatched_files_B": ub,
                "file_start_delta_p50_sec": float(np.median(deltas)) if deltas else None,
                "file_start_delta_p95_sec": float(np.quantile(deltas, .95)) if deltas else None,
                "file_start_delta_max_sec": float(np.max(deltas)) if deltas else None,
            })
            if args.max_pairs_per_group > 0 and len(pairs) > args.max_pairs_per_group:
                idx = np.linspace(0, len(pairs)-1, args.max_pairs_per_group).round().astype(int)
                pairs = [pairs[int(i)] for i in sorted(set(idx))]
            selected_pairs.extend(pairs)

    out.mkdir(parents=True, exist_ok=True)
    row_summaries, phase_summaries, errors = [], [], []
    for k, (a_info, b_info, file_delta) in enumerate(selected_pairs, start=1):
        print(f"[{k}/{len(selected_pairs)}] {a_info['pack']} {a_info['run_type']} | {a_info['path'].name}")
        try:
            s, p = analyze_file_pair(a_info, b_info, file_delta, args.row_tolerance_sec)
            row_summaries.append(s)
            phase_summaries.extend(p)
        except Exception as exc:
            errors.append({
                "pack": a_info["pack"], "run_type": a_info["run_type"],
                "file_A": a_info["relative_path"], "file_B": b_info["relative_path"],
                "error": f"{type(exc).__name__}: {exc}",
            })

    pairing_df = pd.DataFrame(pairing_rows)
    rows_df = pd.DataFrame(row_summaries)
    phases_df = pd.DataFrame(phase_summaries)
    errors_df = pd.DataFrame(errors)
    pairing_df.to_csv(out / "file_pairing.csv", index=False, encoding="utf-8-sig")
    rows_df.to_csv(out / "row_alignment_1to1.csv", index=False, encoding="utf-8-sig")
    phases_df.to_csv(out / "phase_agreement.csv", index=False, encoding="utf-8-sig")
    errors_df.to_csv(out / "errors.csv", index=False, encoding="utf-8-sig")

    successful = len(rows_df)
    lines = [
        "# Строгая проверка синхронизации MOX", "",
        f"- Корневая папка: `{root.name}`",
        f"- Порог начала файлов: {args.max_start_delta_sec:g} с",
        f"- Порог сопоставления строк: {args.row_tolerance_sec:g} с",
        f"- Обработано пар файлов: {successful}",
        f"- Ошибок чтения/анализа: {len(errors_df)}", "",
        "## Как читать результаты", "",
        "`row_alignment_1to1.csv`: каждая строка каждого сенсора используется не более одного раза. "
        "`coverage_A_pct` и `coverage_B_pct` показывают долю сопоставленных строк с обеих сторон.",
        "`phase_equal_pct` — доля совпавших нормализованных UserLabel среди строк, где обе метки известны. "
        "`cycle_equal_pct` — совпадение Cycle при наличии поля у обоих сенсоров. "
        "Cycle читается из отдельной колонки, а при её отсутствии — из части UserLabel после первой запятой. "
        "`phase_and_cycle_equal_pct` — совпадение обоих полей одновременно.",
        "`phase_agreement.csv` содержит таблицу переходов phase_A → phase_B, включая несовпадения.",
        "", "## Важные ограничения", "",
        "- Пары exp внутри Pack предварительные и должны быть подтверждены организаторами.",
        "- Сопоставление строк использует Timestamp и монотонное one-to-one правило; это не доказывает тождество физических каналов.",
        "- Cycle извлекается из отдельной колонки, если она есть; иначе — из части UserLabel после первой запятой. "
        "Если оба варианта отсутствуют, сравнение Cycle недоступно.",
        "- При большом числе пар обработка может занять несколько минут; для теста используйте `--max-pairs-per-group 3`.",
    ]
    if successful:
        for col in ("coverage_A_pct", "coverage_B_pct", "phase_equal_pct", "cycle_equal_pct", "phase_and_cycle_equal_pct"):
            if col in rows_df and rows_df[col].notna().any():
                vals = rows_df[col].dropna()
                lines.append(f"- По обработанным парам: медиана `{col}` = **{vals.median():.2f}%**, минимум = **{vals.min():.2f}%**.")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    zip_path = out.parent / f"{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in out.iterdir():
            if f.is_file():
                zf.write(f, arcname=f"{out.name}/{f.name}")
    print("\nГотово:")
    print(f"  Отчёт: {out}")
    print(f"  ZIP: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
