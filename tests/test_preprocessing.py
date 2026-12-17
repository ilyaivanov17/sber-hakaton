from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.preprocessing import normalize_phase, preprocess_frame


def make_synthetic_measurement() -> pd.DataFrame:
    rows = []
    phases = [
        ("воздух, цикл 1", "air", 0.0),
        ("аналит, цикл 1", "analyte", 0.2),
        ("продувка, цикл 1", "purge", 0.4),
    ]
    n_half = 160
    cooling = np.linspace(395.0, 168.0, n_half, endpoint=True)
    heating = np.linspace(168.0, 395.0, n_half, endpoint=True)
    temperature_cycle = np.concatenate([cooling, heating[1:]])
    ts = 1_800_000_000_000.0
    row_index = 0

    for raw_label, _, phase_offset in phases:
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
                    + phase_offset * 100_000.0
                )
            rows.append(row)
            row_index += 1
    return pd.DataFrame(rows)


class TestPreprocessing(unittest.TestCase):
    def test_russian_phase_normalization(self):
        self.assertEqual(normalize_phase("воздух, цикл 1"), "air")
        self.assertEqual(normalize_phase("аналит, цикл 1"), "analyte")
        self.assertEqual(normalize_phase("продувка, цикл 1"), "purge")

    def test_feature_tensor_contract(self):
        features, metadata = preprocess_frame(make_synthetic_measurement(), "synthetic")
        self.assertEqual(features.shape, (36, 100))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(metadata["phase_order"], ["air", "analyte", "purge"])
        self.assertGreater(metadata["cooling_valid_grid_points"], 0)
        self.assertGreater(metadata["heating_valid_grid_points"], 0)


if __name__ == "__main__":
    unittest.main()
