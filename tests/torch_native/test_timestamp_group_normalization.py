from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.torch_native.contracts import CLASS_COUNT, CLASS_NAMES
from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv
from src.torch_native.preprocessing.normalization import (
    ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE,
    CHANNEL_NAMES,
    AnnotationStatus,
    ResistanceStatus,
    normalize_raw_measurement_rows,
    normalize_timestamp_groups_csv,
)


HEADER = "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,R1,R2\n"


class TestTimestampGroupNormalization(unittest.TestCase):
    def _normalize(self, rows: str):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(HEADER + rows, encoding="utf-8")
            return normalize_timestamp_groups_csv(path)

    def test_01_unique_timestamp_with_valid_label_is_labeled(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,10,20\n'
        )
        self.assertEqual(result.group_count, 1)
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.LABELED)
        self.assertEqual(group.annotation.phase, "air")
        self.assertEqual(group.annotation.cycle, "1")
        self.assertEqual(group.numeric.temperature_values, (200.0, 202.0))
        self.assertEqual(group.numeric.resistance_ohm[:2], (10.0, 20.0))
        self.assertEqual(group.numeric.resistance_valid_mask[:2], (True, True))
        self.assertEqual(result.summary.labeled_groups, 1)

    def test_02_unique_timestamp_with_blank_label_is_unlabeled_and_kept(self) -> None:
        result = self._normalize("1000,,200,202,,\n")
        self.assertEqual(result.group_count, 1)
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.UNLABELED)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)
        self.assertIsNone(group.numeric.resistance_ohm[0])
        self.assertEqual(result.summary.unlabeled_groups, 1)
        self.assertEqual(result.summary.rejected_rows, 0)
        self.assertEqual(result.summary.accounted_groups, result.summary.numeric_groups)

    def test_03_duplicate_rows_with_identical_valid_labels_are_labeled(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,10,20\n'
            '1000,"air, cycle 1",200,202,11,21\n'
        )
        self.assertEqual(result.group_count, 1)
        group = result.groups[0]
        self.assertEqual(group.group_size, 2)
        self.assertEqual(group.annotation.status, AnnotationStatus.LABELED)
        self.assertEqual(group.numeric.resistance_ohm[:2], (10.0, 20.0))
        self.assertEqual(len(result.duplicates), 1)
        self.assertEqual(result.summary.labeled_duplicate_groups, 1)

    def test_04_all_blank_duplicate_group_is_unlabeled(self) -> None:
        result = self._normalize(
            "1000,,200,202,,\n"
            "1000,,200,202,,\n"
        )
        self.assertEqual(result.group_count, 1)
        group = result.groups[0]
        self.assertEqual(group.group_size, 2)
        self.assertEqual(group.annotation.status, AnnotationStatus.UNLABELED)
        self.assertEqual(result.summary.unlabeled_duplicate_groups, 1)
        self.assertEqual(result.summary.rejected_rows, 0)

    def test_05_blank_plus_nonblank_is_ambiguous_and_has_no_phase(self) -> None:
        result = self._normalize(
            "1000,,200,202,,\n"
            '1000,"purge, cycle 1",200,202,,\n'
        )
        self.assertEqual(result.group_count, 1)
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)
        self.assertEqual(
            result.summary.ambiguous_blank_plus_nonblank_groups,
            1,
        )
        self.assertEqual(result.summary.rejected_rows, 0)

    def test_06_two_different_nonblank_phases_are_ambiguous(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,,\n'
            '1000,"analyte, cycle 1",200,202,,\n'
        )
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)
        self.assertEqual(result.summary.ambiguous_conflicting_nonblank_groups, 1)

    def test_07_size_three_group_with_two_phase_keys_is_ambiguous(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,1,2\n'
            '1000,"air, cycle 1",200,202,3,4\n'
            '1000,"analyte, cycle 1",200,202,5,6\n'
        )
        self.assertEqual(result.group_count, 1)
        group = result.groups[0]
        self.assertEqual(group.group_size, 3)
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)
        self.assertEqual(len(result.duplicates), 2)
        self.assertEqual(group.numeric.resistance_ohm[:2], (1.0, 2.0))
        self.assertEqual(result.summary.ambiguous_conflicting_nonblank_groups, 1)

    def test_08_missing_r_channels_are_preserved_not_filled(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,,not-a-number\n'
        )
        group = result.groups[0]
        numeric = group.numeric
        self.assertEqual(len(numeric.resistance_ohm), 17)
        self.assertEqual(len(numeric.resistance_status), 17)
        self.assertIsNone(numeric.resistance_ohm[0])
        self.assertIsNone(numeric.resistance_ohm[1])
        self.assertEqual(numeric.resistance_status[0], ResistanceStatus.MISSING)
        self.assertEqual(numeric.resistance_status[1], ResistanceStatus.INVALID)
        self.assertFalse(numeric.resistance_valid_mask[0])
        self.assertFalse(numeric.resistance_valid_mask[1])
        self.assertEqual(numeric.resistance_status[2], ResistanceStatus.MISSING)
        self.assertEqual(
            result.summary.missing_resistance_columns,
            CHANNEL_NAMES[2:],
        )
        self.assertEqual(result.summary.missing_resistance_values[0], 1)
        self.assertEqual(result.summary.invalid_resistance_values[1], 1)
        self.assertEqual(result.summary.numeric_groups, 1)
        self.assertEqual(result.summary.rejected_rows, 0)

    def test_09_adc_out_of_range_is_preserved_and_diagnosed(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,-5,10400001\n'
        )
        numeric = result.groups[0].numeric
        self.assertEqual(numeric.resistance_ohm[0], -5.0)
        self.assertEqual(numeric.resistance_ohm[1], 10400001.0)
        self.assertEqual(numeric.resistance_status[0], ResistanceStatus.BELOW_ADC_MIN)
        self.assertEqual(numeric.resistance_status[1], ResistanceStatus.ABOVE_ADC_MAX)
        self.assertFalse(numeric.resistance_valid_mask[0])
        self.assertFalse(numeric.resistance_valid_mask[1])
        self.assertTrue(numeric.resistance_out_of_range_mask[0])
        self.assertTrue(numeric.resistance_out_of_range_mask[1])
        self.assertEqual(result.summary.out_of_range_resistance_values[0], 1)
        self.assertEqual(result.summary.out_of_range_resistance_values[1], 1)

    def test_10_stable_sorting_keeps_first_row_in_original_order(self) -> None:
        result = self._normalize(
            '2000,"air, cycle 1",200,202,1,2\n'
            '1000,"air, cycle 1",200,202,10,20\n'
            '1000,"air, cycle 1",200,202,30,40\n'
        )
        self.assertEqual(
            [group.numeric.timestamp_ms for group in result.groups],
            [1000.0, 2000.0],
        )
        self.assertEqual(result.groups[0].group_size, 2)
        self.assertEqual(result.groups[0].numeric.resistance_ohm[:2], (10.0, 20.0))
        self.assertEqual(result.groups[1].numeric.timestamp_ms, 2000.0)
        self.assertEqual(result.duplicates[0].source_line_number, 4)

    def test_11_one_numeric_record_per_unique_timestamp(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,1,2\n'
            '1000,"air, cycle 1",200,202,3,4\n'
            '2000,"air, cycle 1",200,202,5,6\n'
        )
        self.assertEqual(result.group_count, 2)
        self.assertEqual(len(result.numeric_records), 2)
        self.assertEqual(len(result.annotations), 2)
        self.assertEqual([group.group_size for group in result.groups], [2, 1])
        self.assertEqual(result.summary.unique_timestamp_groups, 2)
        self.assertEqual(result.summary.accounted_groups, 2)

    def test_12_label_status_does_not_change_numeric_values(self) -> None:
        result = self._normalize(
            "1000,,200,202,7,8\n"
            '2000,"air, cycle 1",200,202,7,8\n'
            '2000,"air, cycle 1",200,202,7,8\n'
            '3000,"air, cycle 1",200,202,7,8\n'
            "4000,,200,202,7,8\n"
            '4000,"purge, cycle 1",200,202,7,8\n'
        )
        self.assertEqual(
            [group.annotation.status for group in result.groups],
            [
                AnnotationStatus.UNLABELED,
                AnnotationStatus.LABELED,
                AnnotationStatus.LABELED,
                AnnotationStatus.AMBIGUOUS,
            ],
        )
        numeric_values = [
            (
                group.numeric.temperature_values,
                group.numeric.resistance_ohm,
                group.numeric.resistance_status,
            )
            for group in result.groups
        ]
        self.assertTrue(all(value == numeric_values[0] for value in numeric_values))

    def test_13_known_russian_phase_aliases_are_canonicalized(self) -> None:
        result = self._normalize(
            '1000,"воздух, цикл 1",200,202,,\n'
        )
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.LABELED)
        self.assertEqual(group.annotation.phase, "air")
        self.assertEqual(group.annotation.cycle, "1")

    def test_14_conflicting_cycles_with_same_phase_are_ambiguous(self) -> None:
        result = self._normalize(
            '1000,"air, cycle 1",200,202,,\n'
            '1000,"air, cycle 2",200,202,,\n'
        )
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)

    def test_15_legacy_row_normalizer_contract_remains_available(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(
                HEADER
                + "1000,,200,202,,\n"
                + '1000,"purge, cycle 1",200,202,,\n',
                encoding="utf-8",
            )
            raw = read_raw_measurement_csv(path)
            legacy = normalize_raw_measurement_rows(raw)
            grouped = normalize_timestamp_groups_csv(path)
        self.assertEqual(legacy.row_count, 0)
        self.assertEqual(
            legacy.rejected[0].reason_code,
            "missing_user_label",
        )
        self.assertEqual(grouped.group_count, 1)
        self.assertEqual(grouped.annotations[0].status, AnnotationStatus.AMBIGUOUS)

    def test_16_ambiguous_is_not_a_classification_class(self) -> None:
        self.assertEqual(CLASS_COUNT, 7)
        self.assertNotIn("AMBIGUOUS", CLASS_NAMES)

    def test_17_unknown_nonempty_phase_is_ambiguous_with_reason(self) -> None:
        result = self._normalize(
            '1000,"mystery_phase, cycle 1",200,202,10,20\\n'
            '1000,"mystery_phase, cycle 1",200,202,11,21\\n'
        )
        group = result.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)
        self.assertEqual(
            group.annotation.raw_user_labels,
            ("mystery_phase, cycle 1", "mystery_phase, cycle 1"),
        )
        self.assertEqual(
            group.annotation.diagnostic_reasons,
            (ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE,),
        )
        self.assertEqual(result.summary.ambiguous_unknown_phase_groups, 1)
        self.assertEqual(result.summary.numeric_groups, 1)
        self.assertEqual(result.summary.rejected_rows, 0)


if __name__ == "__main__":
    unittest.main()
