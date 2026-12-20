from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv
from src.torch_native.preprocessing.normalization import (
    CHANNEL_NAMES,
    RawRowNormalizationError,
    normalize_raw_measurement_rows,
)


class TestRawMeasurementRowNormalization(unittest.TestCase):
    def _normalize(self, content: str):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(content, encoding="utf-8")
            raw = read_raw_measurement_csv(path)
            return normalize_raw_measurement_rows(raw)

    def test_sorts_timestamp_stably_and_keeps_first_duplicate(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C,R1,Valve 0,Pump\n"
            "2000,acetone,2,200,202,5,OPEN,OFF\n"
            "1000,air,1,100,102,6,CLOSE,ON\n"
            "1000,duplicate,9,999,1001,7,OPEN,ON\n"
        )
        self.assertEqual([row.label for row in result.rows], ["air", "acetone"])
        self.assertEqual([row.timestamp_ms for row in result.rows], [1000.0, 2000.0])
        self.assertEqual(result.rows[0].temperature_values, (100.0, 102.0))
        self.assertEqual(result.rows[1].temperature_values, (200.0, 202.0))
        self.assertEqual(result.rows[0].source_line_number, 3)
        self.assertEqual(result.duplicates[0].source_line_number, 4)
        self.assertEqual(result.duplicates[0].reason_code, "duplicate_timestamp_keep_first")
        self.assertEqual(result.summary.duplicate_timestamp_rows, 1)
        self.assertEqual(result.summary.accepted_rows, 2)

    def test_splits_user_label_at_first_comma_and_normalizes_embedded_cycle(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C\n"
            '1000,"Analyte_1, cycle 2, note",200,202\n'
        )
        self.assertEqual(result.rows[0].label, "Analyte_1")
        self.assertEqual(result.rows[0].cycle, "2")

    def test_nonempty_separate_cycle_column_takes_precedence(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C\n"
            "1000,\"air, cycle 1\",3,200,202\n"
        )
        self.assertEqual(result.rows[0].label, "air")
        self.assertEqual(result.rows[0].cycle, "3")

    def test_empty_separate_cycle_falls_back_to_embedded_cycle(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C\n"
            "1000,\"air, cycle 1\",,200,202\n"
        )
        self.assertEqual(result.rows[0].cycle, "1")

    def test_t_mean_column_has_precedence_and_bad_value_is_not_silently_fallbacked(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,T_mean,Chip_T0_C,Chip_T1_C\n"
            '1000,"air,1",not-a-number,200,202\n'
        )
        self.assertEqual(result.row_count, 0)
        self.assertEqual(result.rejected[0].reason_code, "invalid_temperature")
        self.assertEqual(result.summary.temperature_source, "T_mean")

    def test_preserves_chip_t0_and_t1_inputs_for_later_tensor_mean(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C\n"
            '1000,"air,1",200,202\n'
        )
        self.assertEqual(result.rows[0].temperature_values, (200.0, 202.0))
        self.assertEqual(result.summary.temperature_source, "mean_chip_t0_t1")

    def test_preserves_chip_temperature_r1_and_r2_inputs(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Chip_T(R1),Chip_T(R2)\n"
            '1000,"air,1",198,202\n'
        )
        self.assertEqual(result.rows[0].temperature_values, (198.0, 202.0))
        self.assertEqual(result.summary.temperature_source, "mean_chip_t_r1_r2")

    def test_missing_and_invalid_resistance_values_are_preserved_not_imputed(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C,R1,R2\n"
            "1000,air,1,200,202,,not-numeric\n"
        )
        row = result.rows[0]
        self.assertEqual(len(row.resistance_ohm), 17)
        self.assertIsNone(row.resistance_ohm[0])
        self.assertIsNone(row.resistance_ohm[1])
        self.assertEqual(result.summary.missing_resistance_values[0], 1)
        self.assertEqual(result.summary.invalid_resistance_values[1], 1)
        self.assertEqual(
            result.summary.missing_resistance_columns,
            CHANNEL_NAMES[2:],
        )
        self.assertEqual(result.summary.accepted_rows, 1)

    def test_resistance_values_are_not_clipped_in_row_normalization(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C,R1\n"
            "1000,air,1,200,202,-5\n"
        )
        self.assertEqual(result.rows[0].resistance_ohm[0], -5.0)

    def test_maps_open_close_and_on_off_state_values(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C,Valve 0,Pump,Chip_heater_state\n"
            "1000,air,1,200,202,OPEN,off,ON\n"
        )
        self.assertEqual(
            result.rows[0].state_values,
            (("Valve 0", 1), ("Pump", 0), ("Chip_heater_state", 1)),
        )

    def test_rejects_rows_with_invalid_timestamp_label_cycle_or_temperature(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C\n"
            "bad,air,1,200,202\n"
            "1001,,1,200,202\n"
            "1002,air,,200,202\n"
            "1003,air,1,,202\n"
        )
        self.assertEqual(result.row_count, 0)
        self.assertEqual(
            [issue.reason_code for issue in result.rejected],
            [
                "invalid_timestamp",
                "missing_user_label",
                "missing_cycle",
                "invalid_temperature",
            ],
        )

    def test_converts_timestamp_milliseconds_to_utc_datetime(self) -> None:
        result = self._normalize(
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C\n"
            "1000,air,1,200,202\n"
        )
        self.assertEqual(result.rows[0].temperature_values, (200.0, 202.0))
        self.assertEqual(result.rows[0].time_utc.isoformat(), "1970-01-01T00:00:01+00:00")

    def test_rejects_unsupported_sort_or_duplicate_policies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(
                "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C\n"
                "1000,air,1,200,202\n",
                encoding="utf-8",
            )
            raw = read_raw_measurement_csv(path)
            with self.assertRaisesRegex(ValueError, "timestamp_order_policy"):
                normalize_raw_measurement_rows(raw, timestamp_order_policy="keep_input")
            with self.assertRaisesRegex(ValueError, "duplicate_timestamp_policy"):
                normalize_raw_measurement_rows(raw, duplicate_timestamp_policy="keep_last")

    def test_rejects_row_and_line_number_length_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(
                "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C\n"
                "1000,air,1,200,202\n",
                encoding="utf-8",
            )
            raw = read_raw_measurement_csv(path)
            malformed = type(raw)(
                source_path=raw.source_path,
                encoding=raw.encoding,
                columns=raw.columns,
                rows=raw.rows,
                source_line_numbers=(),
                blank_rows_skipped=raw.blank_rows_skipped,
            )
            with self.assertRaisesRegex(RawRowNormalizationError, "different lengths"):
                normalize_raw_measurement_rows(malformed)


if __name__ == "__main__":
    unittest.main()
