from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.audit_raw_csv_quality import audit_file, build_report


HEADER = ["Timestamp", "UserLabel", "T_mean", *[f"R{i}" for i in range(1, 18)], "BME_Humidity"]


class ReadOnlyCSVQualityAuditTests(unittest.TestCase):
    def _write_csv(self, root: Path, rows: list[list[str]]) -> Path:
        path = root / "sample.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(rows)
        return path

    def _row(self, timestamp: str, *, r1: str = "100", temp: str = "25", bme: str = "40") -> list[str]:
        values = [timestamp, "air", temp, *["100"] * 17, bme]
        values[3] = r1
        return values

    def test_reports_timestamp_order_duplicates_adc_and_missing_without_mutating_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._write_csv(root, [
                self._row("1000"),
                self._row("1000", r1="10400000", temp=""),
                self._row("900", r1="NaN"),
            ])
            before = path.read_bytes()
            result = audit_file(path, root, encoding="utf-8-sig", adc_cap=10_400_000)
            self.assertEqual(result["rows"], 3)
            self.assertEqual(result["adjacent_duplicate_timestamp_transitions"], 1)
            self.assertEqual(result["non_monotonic_timestamp_transitions"], 1)
            self.assertEqual(result["adc_censored_counts_by_mox_channel"]["R1"], 1)
            self.assertEqual(result["numeric_columns"]["T_mean"]["missing"], 1)
            self.assertEqual(path.read_bytes(), before)

    def test_report_is_aggregate_and_marks_successful_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_csv(root, [self._row("1"), self._row("2")])
            report = build_report(root, pattern="*.csv", encoding="utf-8-sig", adc_cap=10_400_000)
            self.assertEqual(report["files_audited"], 1)
            self.assertEqual(report["files"][0]["status"], "audited")
            self.assertNotIn("raw_rows", report["files"][0])
            self.assertEqual(report["rows_scanned"], 2)

    def test_malformed_row_is_counted_and_causes_nonzero_file_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._write_csv(root, [self._row("1")])
            with path.open("a", encoding="utf-8", newline="") as stream:
                stream.write("2,air,25\n")
            result = audit_file(path, root, encoding="utf-8-sig", adc_cap=10_400_000)
            self.assertEqual(result["malformed_rows"], 1)
            self.assertEqual(result["status"], "malformed_rows")

    def test_missing_temperature_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "bad.csv"
            path.write_text("Timestamp,UserLabel,R1\n1,air,100\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "temperature source"):
                audit_file(path, root, encoding="utf-8", adc_cap=10_400_000)


if __name__ == "__main__":
    unittest.main()
