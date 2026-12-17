import unittest

import numpy as np

from scripts.mox_temperature_calibration_diagnostics import selected_overlap


class TemperatureCalibrationWindowTests(unittest.TestCase):
    def test_mapping_does_not_change_selected_time_windows(self):
        source = np.linspace(180.0, 360.0, 100, dtype=float)
        target = source + 8.0
        identity = source.copy()
        compressed_monotone = 190.0 + 0.25 * (source - 180.0)

        identity_metrics = selected_overlap(
            source, identity, target, "heating"
        )
        mapped_metrics = selected_overlap(
            source, compressed_monotone, target, "heating"
        )

        # The temperature overlap may change after calibration, but the
        # temporal intersection is determined from original source/target.
        self.assertEqual(identity_metrics[0], mapped_metrics[0])
        self.assertEqual(identity_metrics[2], mapped_metrics[2])
        self.assertEqual(identity_metrics[0], 100.0)
        self.assertEqual(identity_metrics[2], 100)

    def test_cooling_windows_are_also_mapping_invariant(self):
        source = np.linspace(360.0, 180.0, 100, dtype=float)
        target = source - 8.0
        identity = source.copy()
        compressed_monotone = 190.0 + 0.25 * (source - 180.0)

        identity_metrics = selected_overlap(
            source, identity, target, "cooling"
        )
        mapped_metrics = selected_overlap(
            source, compressed_monotone, target, "cooling"
        )

        self.assertEqual(identity_metrics[0], mapped_metrics[0])
        self.assertEqual(identity_metrics[2], mapped_metrics[2])
        self.assertEqual(identity_metrics[0], 100.0)
        self.assertEqual(identity_metrics[2], 100)


if __name__ == "__main__":
    unittest.main()
