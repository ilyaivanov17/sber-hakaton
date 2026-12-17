from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.preprocessing import normalize_phase, preprocess_frame


def make_synthetic_measurement() -> pd.DataFrame:
    rows = []
    segments = [
        ("Analyte_1, цикл 1", 0.0),
        ("Analyte_1, цикл 2", 0.2),
        ("Analyte_1, цикл 3", 0.4),
    ]
    n_half = 160
    cooling = np.linspace(395.0, 168.0, n_half, endpoint=True)
    heating = np.linspace(168.0, 395.0, n_half, endpoint=True)
    temperature_cycle = np.concatenate([cooling, heating[1:]])
    ts = 1_800_000_000_000.0
    row_index = 0

    for raw_label, segment_offset in segments:
        for temp in temperature_cycle:
            row = {
                "Timestamp": ts + row_index * 100.0,
                "UserLabel": raw_label,
                "Chip_T0_C": temp - 0.1,
                "Chip_T1_C": temp + 0.1,
            }
            for channel_index in range(1, 18):
                row[f"R{channel_index}"] = (
                    800_000.0 + channel_index * 20_000.0
                    + (temp - 168.0) * (120.0 + channel_index)
                    + segment_offset * 100_000.0
                )
            rows.append(row)
            row_index += 1
    return pd.DataFrame(rows)


class TestPreprocessing(unittest.TestCase):
    def test_russian_phase_normalization_helper(self):
        # Kept as a text-normalization utility; phase names are not used to
        # identify p1/p2/p3 in the official feature pipeline.
        self.assertEqual(normalize_phase("воздух"), "air")
        self.assertEqual(normalize_phase("аналит"), "analyte")
        self.assertEqual(normalize_phase("продувка"), "purge")

    def test_feature_tensor_uses_ordered_userlabel_cycle_segments(self):
        features, metadata = preprocess_frame(make_synthetic_measurement(), "synthetic")
        self.assertEqual(features.shape, (36, 100))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(metadata["cycle_values"], ["1", "2", "3"])
        self.assertEqual(len(metadata["segment_order"]), 3)
        self.assertEqual(metadata["segment_labels"], ["Analyte_1"] * 3)
        self.assertEqual(metadata["extra_segment_groups_ignored"], 0)
        self.assertGreater(metadata["cooling_valid_grid_points"], 0)
        self.assertGreater(metadata["heating_valid_grid_points"], 0)

    def test_temperature_mapper_changes_coordinate_after_direction_selection(self):
        raw = make_synthetic_measurement()
        baseline, _ = preprocess_frame(raw, "synthetic")
        calls = []

        def mapper(values, direction):
            calls.append(direction)
            offset = 3.0 if direction == "heating" else -3.0
            return values + offset

        calibrated, metadata = preprocess_frame(
            raw, "synthetic-calibrated", temperature_mapper=mapper
        )
        self.assertEqual(calibrated.shape, (36, 100))
        self.assertTrue(np.isfinite(calibrated).all())
        self.assertIn("heating", calls)
        self.assertIn("cooling", calls)
        self.assertFalse(np.allclose(calibrated, baseline))
        self.assertGreater(metadata["cooling_valid_grid_points"], 0)
        self.assertGreater(metadata["heating_valid_grid_points"], 0)

    def test_explicit_baseline_options_preserve_default_features(self):
        raw = make_synthetic_measurement()
        default, _ = preprocess_frame(raw, "synthetic-default")
        explicit, _ = preprocess_frame(
            raw,
            "synthetic-explicit",
            direction_selector="baseline",
            temperature_coordinate="absolute",
        )
        np.testing.assert_array_equal(default, explicit)

    def test_relative_med11_selector_produces_full_validity_masks(self):
        raw = make_synthetic_measurement()
        features, metadata = preprocess_frame(
            raw,
            "synthetic-exp004-relative",
            direction_selector="med11_t005_longest",
            temperature_coordinate="relative",
        )
        self.assertEqual(features.shape, (36, 100))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(features[17], np.ones(100, dtype=np.float32))
        np.testing.assert_array_equal(features[35], np.ones(100, dtype=np.float32))
        self.assertEqual(metadata["direction_selector"], "med11_t005_longest")
        self.assertEqual(metadata["temperature_coordinate"], "relative")

    def test_unknown_experimental_selector_is_rejected(self):
        raw = make_synthetic_measurement()
        with self.assertRaises(ValueError):
            preprocess_frame(raw, "synthetic-invalid", direction_selector="unknown")


if __name__ == "__main__":
    unittest.main()
