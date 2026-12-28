from __future__ import annotations

import unittest

from scripts.file_error_taxonomy import (
    classify_file_error,
    diagnostic_to_dict,
    quality_diagnostics,
)


class FileErrorTaxonomyTests(unittest.TestCase):
    def test_missing_file_is_rejected(self) -> None:
        item = classify_file_error("FileNotFoundError", "missing")
        self.assertEqual((item.code, item.disposition), ("FILE_NOT_FOUND", "reject_file"))

    def test_encoding_error_is_rejected(self) -> None:
        item = classify_file_error("RawCSVReadError", "cannot decode cp1251")
        self.assertEqual(item.code, "ENCODING_ERROR")

    def test_temperature_source_error_is_rejected(self) -> None:
        item = classify_file_error("ValueError", "no complete temperature source found")
        self.assertEqual(item.code, "TEMPERATURE_SOURCE_MISSING")

    def test_unknown_error_fails_closed(self) -> None:
        item = classify_file_error("RuntimeError", "unrecognized parser failure")
        self.assertEqual(item.code, "UNCLASSIFIED_READ_ERROR")
        self.assertEqual(item.disposition, "manual_review")

    def test_adc_censoring_masks_channel_not_entire_file(self) -> None:
        items = quality_diagnostics({
            "malformed_rows": 0,
            "invalid_timestamp_rows": 0,
            "non_monotonic_timestamp_transitions": 0,
            "adjacent_duplicate_timestamp_transitions": 0,
            "adc_censored_counts_by_mox_channel": {"R1": 4},
            "temperature_columns_used": ["T_mean"],
        })
        adc = next(item for item in items if item.code == "ADC_CENSORED_CHANNEL_VALUES")
        self.assertEqual(adc.disposition, "mask_channel_values")
        self.assertNotEqual(adc.disposition, "reject_file")

    def test_timestamp_flags_are_separate(self) -> None:
        items = quality_diagnostics({
            "malformed_rows": 0,
            "invalid_timestamp_rows": 1,
            "non_monotonic_timestamp_transitions": 2,
            "adjacent_duplicate_timestamp_transitions": 3,
            "adc_censored_counts_by_mox_channel": {},
            "temperature_columns_used": ["T_mean"],
        })
        self.assertEqual(
            {item.code for item in items},
            {"INVALID_TIMESTAMP", "NON_MONOTONIC_TIMESTAMP", "ADJACENT_DUPLICATE_TIMESTAMP"},
        )

    def test_diagnostic_serialization_is_stable(self) -> None:
        item = classify_file_error("ValueError", "odd failure")
        self.assertEqual(
            set(diagnostic_to_dict(item)),
            {"code", "severity", "disposition", "description"},
        )


if __name__ == "__main__":
    unittest.main()
