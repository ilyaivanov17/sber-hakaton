from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.torch_native.preprocessing.csv_reader import (
    RawCSVReadError,
    inspect_raw_measurement_csv,
    read_raw_measurement_csv,
)


class TestRawMeasurementCSVReader(unittest.TestCase):
    def _write(self, directory: str, content: str, encoding: str = "utf-8") -> Path:
        path = Path(directory) / "measurement.csv"
        path.write_bytes(content.encode(encoding))
        return path

    def test_reads_utf8_bom_and_preserves_raw_strings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp, UserLabel ,T_mean,R1\n"
                "1000,air,1.25, 123.0 \n"
                "2000,Analyte_1,2.50,456\n",
                encoding="utf-8-sig",
            )
            result = read_raw_measurement_csv(path)
            self.assertEqual(result.columns, ("Timestamp", "UserLabel", "T_mean", "R1"))
            self.assertEqual(result.row_count, 2)
            self.assertEqual(result.rows[0]["Timestamp"], "1000")
            self.assertEqual(result.rows[0]["R1"], " 123.0 ")
            self.assertEqual(result.source_line_numbers, (2, 3))
            self.assertEqual(result.encoding, "utf-8-sig")

    def test_cp1251_requires_explicit_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n1,воздух,200\n",
                encoding="cp1251",
            )
            with self.assertRaisesRegex(RawCSVReadError, "automatic fallback is disabled"):
                read_raw_measurement_csv(path)
            result = read_raw_measurement_csv(path, encoding="cp1251")
            self.assertEqual(result.rows[0]["UserLabel"], "воздух")

    def test_preserves_record_order_and_duplicate_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n"
                "2,first,200\n"
                "1,second,201\n"
                "2,third,202\n",
            )
            result = read_raw_measurement_csv(path)
            self.assertEqual(
                [row["UserLabel"] for row in result.rows],
                ["first", "second", "third"],
            )
            self.assertEqual(
                [row["Timestamp"] for row in result.rows],
                ["2", "1", "2"],
            )

    def test_preserves_quoted_commas_and_multiline_cells(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                'Timestamp,UserLabel,T_mean\n'
                '1,"air, cycle 1",200\n'
                '2,"analyte\ncontinued",201\n',
            )
            result = read_raw_measurement_csv(path)
            self.assertEqual(result.rows[0]["UserLabel"], "air, cycle 1")
            self.assertEqual(result.rows[1]["UserLabel"], "analyte\ncontinued")
            self.assertEqual(result.source_line_numbers, (2, 3))
            self.assertEqual(result.physical_line_count, 4)

    def test_counts_blank_physical_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n"
                "1,air,200\n"
                "\n"
                "2,Analyte_1,201\n",
            )
            result = read_raw_measurement_csv(path)
            self.assertEqual(result.blank_rows_skipped, 1)
            self.assertEqual(result.source_line_numbers, (2, 4))
            self.assertEqual(result.physical_line_count, 4)

    def test_allows_absent_cycle_and_absent_resistance_channels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C\n"
                "1,air,200,202\n",
            )
            result = read_raw_measurement_csv(path)
            self.assertNotIn("Cycle", result.columns)
            self.assertFalse(any(name.startswith("R") for name in result.columns))

    def test_accepts_each_documented_temperature_source(self) -> None:
        schemas = (
            ("Timestamp,UserLabel,T_mean", "1,air,200"),
            ("Timestamp,UserLabel,Chip_T0_C,Chip_T1_C", "1,air,200,201"),
            ("Timestamp,UserLabel,Chip_T(R1),Chip_T(R2)", "1,air,200,201"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, (header, row) in enumerate(schemas):
                path = Path(directory) / f"temperature_{index}.csv"
                path.write_text(header + "\n" + row + "\n", encoding="utf-8")
                result = read_raw_measurement_csv(path)
                self.assertEqual(result.row_count, 1)

    def test_requires_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "UserLabel,T_mean\nair,200\n")
            with self.assertRaisesRegex(RawCSVReadError, "Timestamp"):
                read_raw_measurement_csv(path)

    def test_requires_user_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "Timestamp,T_mean\n1,200\n")
            with self.assertRaisesRegex(RawCSVReadError, "UserLabel"):
                read_raw_measurement_csv(path)

    def test_requires_one_complete_temperature_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "Timestamp,UserLabel,Chip_T0_C\n1,air,200\n")
            with self.assertRaisesRegex(RawCSVReadError, "no complete temperature source"):
                read_raw_measurement_csv(path)

    def test_rejects_duplicate_headers_after_whitespace_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp, UserLabel ,UserLabel,T_mean\n1,air,air,200\n",
            )
            with self.assertRaisesRegex(RawCSVReadError, "duplicate column names"):
                read_raw_measurement_csv(path)

    def test_rejects_empty_header_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "Timestamp,,UserLabel,T_mean\n1,x,air,200\n")
            with self.assertRaisesRegex(RawCSVReadError, "empty column names"):
                read_raw_measurement_csv(path)

    def test_rejects_rows_with_too_many_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n1,air,cycle1,200\n",
            )
            with self.assertRaisesRegex(RawCSVReadError, "expected 3 fields, found 4"):
                read_raw_measurement_csv(path)

    def test_rejects_rows_with_too_few_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n1,air\n",
            )
            with self.assertRaisesRegex(RawCSVReadError, "expected 3 fields, found 2"):
                read_raw_measurement_csv(path)

    def test_rejects_unterminated_quotes_with_physical_line_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                'Timestamp,UserLabel,T_mean\n1,"air,200\n',
            )
            with self.assertRaisesRegex(RawCSVReadError, "malformed CSV record"):
                read_raw_measurement_csv(path)

    def test_does_not_guess_organizer_user_label_repairs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "Timestamp,UserLabel,T_mean\n1,air,200\n")
            with self.assertRaisesRegex(NotImplementedError, "exact UserLabel repair rules"):
                read_raw_measurement_csv(path, repair_policy="strict_known_repairs")

    def test_rejects_unknown_repair_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "Timestamp,UserLabel,T_mean\n1,air,200\n")
            with self.assertRaisesRegex(ValueError, "Unsupported repair_policy"):
                read_raw_measurement_csv(path, repair_policy="repair_anything")

    def test_rejects_empty_file_and_header_only_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "empty.csv"
            empty.write_bytes(b"")
            with self.assertRaisesRegex(RawCSVReadError, "no header"):
                read_raw_measurement_csv(empty)

            header_only = self._write(directory, "Timestamp,UserLabel,T_mean\n")
            with self.assertRaisesRegex(RawCSVReadError, "no data records"):
                read_raw_measurement_csv(header_only)

    def test_rejects_unknown_encoding_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "Timestamp,UserLabel,T_mean\n1,air,200\n")
            with self.assertRaisesRegex(ValueError, "Unknown text encoding"):
                read_raw_measurement_csv(path, encoding="not-a-real-codec")

    def test_rejects_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                read_raw_measurement_csv(missing)


    def test_header_only_inspection_does_not_read_malformed_body(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                'Timestamp,UserLabel,T_mean\n'
                '1,"unterminated,200\n',
            )
            result = inspect_raw_measurement_csv(path, sample_records=0)
            self.assertEqual(result.columns, ("Timestamp", "UserLabel", "T_mean"))
            self.assertEqual(result.sample_records_scanned, 0)
            self.assertFalse(result.sample_complete)
            self.assertGreater(result.file_size_bytes, 0)

    def test_bounded_inspection_stops_before_later_malformed_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n"
                "1,air,200\n"
                '2,"malformed,201\n',
            )
            result = inspect_raw_measurement_csv(path, sample_records=1)
            self.assertEqual(result.sample_records_scanned, 1)
            self.assertEqual(result.sample_data_rows, 1)
            self.assertFalse(result.sample_complete)

    def test_bounded_inspection_rejects_malformed_record_inside_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n"
                "1,air,200\n"
                "2,Analyte_1,201,unexpected\n",
            )
            with self.assertRaisesRegex(RawCSVReadError, "malformed sampled row"):
                inspect_raw_measurement_csv(path, sample_records=2)

    def test_bounded_inspection_marks_eof_when_file_shorter_than_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                directory,
                "Timestamp,UserLabel,T_mean\n"
                "1,air,200\n"
                "2,Analyte_1,201\n",
            )
            result = inspect_raw_measurement_csv(path, sample_records=10)
            self.assertEqual(result.sample_records_scanned, 2)
            self.assertEqual(result.sample_data_rows, 2)
            self.assertTrue(result.sample_complete)


if __name__ == "__main__":
    unittest.main()
