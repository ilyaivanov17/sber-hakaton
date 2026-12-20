"""Strict Standard Library reader for raw MOX measurement CSV files.

The reader preserves row order and cell text. Numeric conversion, label/cycle
splitting, duplicate handling, and sensor-channel imputation belong to later
preprocessing stages and are deliberately not performed here.

The organizers' description mentions a strict repair for known malformed
UserLabel values but does not publish the exact repair rules. Therefore this
module supports the explicit reject_malformed policy only; it never guesses
how to reconstruct an ambiguous row.
"""
from __future__ import annotations

import codecs
import csv
from dataclasses import dataclass
from pathlib import Path


RAW_REQUIRED_COLUMNS = ("Timestamp", "UserLabel")
TEMPERATURE_COLUMN_ALTERNATIVES = (
    ("T_mean",),
    ("Chip_T0_C", "Chip_T1_C"),
    ("Chip_T(R1)", "Chip_T(R2)"),
)
SUPPORTED_REPAIR_POLICIES = ("reject_malformed",)


class RawCSVReadError(ValueError):
    """Raised when a raw measurement CSV cannot be read without guessing."""


@dataclass(frozen=True)
class RawCSVReadResult:
    """Raw rows plus structural diagnostics from one CSV file.

    source_line_numbers contains the first physical line for each logical data
    record. It therefore remains correct when quoted cells span several lines.
    Empty physical records are skipped and counted in blank_rows_skipped.
    """

    source_path: str
    encoding: str
    columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    source_line_numbers: tuple[int, ...]
    blank_rows_skipped: int
    physical_line_count: int = 0

    @property
    def row_count(self) -> int:
        return len(self.rows)


def validate_raw_measurement_columns(columns: tuple[str, ...] | list[str]) -> None:
    """Validate the documented raw measurement header without requiring R1-R17.

    Timestamp and UserLabel are required. Temperature must be represented by
    T_mean, Chip_T0_C + Chip_T1_C, or Chip_T(R1) + Chip_T(R2). Cycle and
    resistance columns may be absent and are preserved as-is when present.
    """
    observed = set(columns)
    missing = [name for name in RAW_REQUIRED_COLUMNS if name not in observed]
    if missing:
        raise RawCSVReadError(
            f"Raw measurement CSV is missing required columns: {missing}."
        )

    if not any(set(option).issubset(observed) for option in TEMPERATURE_COLUMN_ALTERNATIVES):
        alternatives = " or ".join(" + ".join(option) for option in TEMPERATURE_COLUMN_ALTERNATIVES)
        raise RawCSVReadError(
            "Raw measurement CSV has no complete temperature source; expected "
            + alternatives
            + "."
        )


def _normalize_header(raw_header: list[str], source_path: Path) -> tuple[str, ...]:
    if not raw_header:
        raise RawCSVReadError(f"{source_path}: CSV file is empty or has no header.")

    columns = [cell.strip() for cell in raw_header]
    if columns:
        columns[0] = columns[0].removeprefix("\ufeff")

    empty_positions = [index + 1 for index, name in enumerate(columns) if not name]
    if empty_positions:
        raise RawCSVReadError(
            f"{source_path}: header contains empty column names at positions {empty_positions}."
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in columns:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise RawCSVReadError(
            f"{source_path}: duplicate column names after trimming whitespace: {duplicates}."
        )
    return tuple(columns)



@dataclass(frozen=True)
class RawCSVInspectionResult:
    """Bounded structural inspection; this is not a full-file validation.

    sample_records_limit counts logical CSV records after the header, including
    blank records. sample_complete is true only when EOF was reached before the
    limit; false means the scan stopped at the configured cap.
    """

    source_path: str
    encoding: str
    file_size_bytes: int
    columns: tuple[str, ...]
    sample_records_limit: int
    sample_records_scanned: int
    sample_data_rows: int
    sample_blank_rows: int
    sample_complete: bool


def inspect_raw_measurement_csv(
    path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    sample_records: int = 25,
) -> RawCSVInspectionResult:
    """Inspect the header and at most N logical CSV records.

    This fast inventory helper is intended for large datasets. It validates the
    header and sampled rows only. It does NOT count all rows or certify records
    beyond the sample. Set sample_records=0 to inspect headers only.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Raw measurement CSV not found: {source_path}")
    if not isinstance(sample_records, int) or sample_records < 0:
        raise ValueError("sample_records must be a non-negative integer.")

    try:
        codecs.lookup(encoding)
    except LookupError as exc:
        raise ValueError(f"Unknown text encoding {encoding!r}.") from exc

    file_size_bytes = source_path.stat().st_size
    try:
        with source_path.open("r", encoding=encoding, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise RawCSVReadError(
                    f"{source_path}: CSV file is empty or has no header."
                ) from exc
            except csv.Error as exc:
                raise RawCSVReadError(
                    f"{source_path}: malformed CSV header near physical line "
                    f"{reader.line_num + 1}: {exc}."
                ) from exc

            columns = _normalize_header(raw_header, source_path)
            validate_raw_measurement_columns(columns)

            records_scanned = 0
            data_rows = 0
            blank_rows = 0
            sample_complete = False

            while records_scanned < sample_records:
                try:
                    record = next(reader)
                except StopIteration:
                    sample_complete = True
                    break
                except csv.Error as exc:
                    raise RawCSVReadError(
                        f"{source_path}: malformed sampled CSV record near physical line "
                        f"{reader.line_num + 1}: {exc}."
                    ) from exc

                records_scanned += 1
                if not record:
                    blank_rows += 1
                    continue
                if len(record) != len(columns):
                    raise RawCSVReadError(
                        f"{source_path}: malformed sampled row: expected "
                        f"{len(columns)} fields, found {len(record)}."
                    )
                data_rows += 1

    except UnicodeDecodeError as exc:
        raise RawCSVReadError(
            f"{source_path}: cannot decode using encoding {encoding!r}. "
            "Specify the file's actual encoding explicitly; automatic fallback is disabled."
        ) from exc

    return RawCSVInspectionResult(
        source_path=str(source_path),
        encoding=encoding,
        file_size_bytes=file_size_bytes,
        columns=columns,
        sample_records_limit=sample_records,
        sample_records_scanned=records_scanned,
        sample_data_rows=data_rows,
        sample_blank_rows=blank_rows,
        sample_complete=sample_complete,
    )

def read_raw_measurement_csv(
    path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    repair_policy: str = "reject_malformed",
) -> RawCSVReadResult:
    """Read one raw measurement CSV using strict csv.reader parsing.

    The default encoding is UTF-8 with optional BOM. Encoding fallback is never
    automatic: callers must explicitly pass e.g. encoding="cp1251" when the
    source file uses that encoding.

    Malformed quoting and rows with a field count different from the header are
    rejected. In particular, unescaped commas in UserLabel are not repaired:
    the exact organizer repair procedure is unavailable. The raw cell strings,
    original record order, and duplicate Timestamp values are preserved.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Raw measurement CSV not found: {source_path}")

    if repair_policy != "reject_malformed":
        supported = ", ".join(SUPPORTED_REPAIR_POLICIES)
        if repair_policy == "strict_known_repairs":
            raise NotImplementedError(
                "strict_known_repairs is not implemented because the organizers' "
                "exact UserLabel repair rules are unavailable. Use "
                "repair_policy='reject_malformed'; malformed records will fail closed."
            )
        raise ValueError(
            f"Unsupported repair_policy {repair_policy!r}; supported: {supported}."
        )

    try:
        codecs.lookup(encoding)
    except LookupError as exc:
        raise ValueError(f"Unknown text encoding {encoding!r}.") from exc

    try:
        with source_path.open("r", encoding=encoding, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise RawCSVReadError(
                    f"{source_path}: CSV file is empty or has no header."
                ) from exc
            except csv.Error as exc:
                raise RawCSVReadError(
                    f"{source_path}: malformed CSV header near physical line "
                    f"{reader.line_num + 1}: {exc}."
                ) from exc

            columns = _normalize_header(raw_header, source_path)
            validate_raw_measurement_columns(columns)

            rows: list[dict[str, str]] = []
            line_numbers: list[int] = []
            blank_rows_skipped = 0

            while True:
                line_start = reader.line_num + 1
                try:
                    record = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    raise RawCSVReadError(
                        f"{source_path}: malformed CSV record near physical line "
                        f"{reader.line_num + 1}: {exc}."
                    ) from exc

                if not record:
                    blank_rows_skipped += 1
                    continue

                if len(record) != len(columns):
                    raise RawCSVReadError(
                        f"{source_path}: malformed row starting at physical line "
                        f"{line_start}: expected {len(columns)} fields, found "
                        f"{len(record)}. No automatic row repair was attempted."
                    )

                rows.append(dict(zip(columns, record)))
                line_numbers.append(line_start)

            physical_line_count = reader.line_num

    except UnicodeDecodeError as exc:
        raise RawCSVReadError(
            f"{source_path}: cannot decode using encoding {encoding!r}. "
            "Specify the file's actual encoding explicitly; automatic fallback is disabled."
        ) from exc

    if not rows:
        raise RawCSVReadError(f"{source_path}: CSV contains a header but no data records.")

    return RawCSVReadResult(
        source_path=str(source_path),
        encoding=encoding,
        columns=columns,
        rows=tuple(rows),
        source_line_numbers=tuple(line_numbers),
        blank_rows_skipped=blank_rows_skipped,
        physical_line_count=physical_line_count,
    )


__all__ = [
    "RAW_REQUIRED_COLUMNS",
    "TEMPERATURE_COLUMN_ALTERNATIVES",
    "RawCSVReadError",
    "RawCSVReadResult",
    "RawCSVInspectionResult",
    "inspect_raw_measurement_csv",
    "read_raw_measurement_csv",
    "validate_raw_measurement_columns",
]
