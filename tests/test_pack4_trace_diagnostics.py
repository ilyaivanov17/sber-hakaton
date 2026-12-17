import unittest
import numpy as np

from scripts.mox_pack4_trace_diagnostics import (
    split_mask_runs,
    temperature_overlap_grid_pct,
    time_overlap,
)


class Pack4TraceDiagnosticsTests(unittest.TestCase):
    def test_split_mask_runs_returns_sample_intervals(self):
        self.assertEqual(
            split_mask_runs(np.array([True, True, False, True, False])),
            [(0, 3), (3, 5)],
        )

    def test_temperature_overlap_is_clipped_to_canonical_grid(self):
        run_a = {"temperature_min_C": 200.0, "temperature_max_C": 300.0}
        run_b = {"temperature_min_C": 250.0, "temperature_max_C": 350.0}
        expected = 100.0 * 50.0 / (395.0 - 168.0)
        self.assertAlmostEqual(temperature_overlap_grid_pct(run_a, run_b), expected)

    def test_temperature_overlap_is_zero_without_shared_range(self):
        run_a = {"temperature_min_C": 170.0, "temperature_max_C": 200.0}
        run_b = {"temperature_min_C": 210.0, "temperature_max_C": 250.0}
        self.assertEqual(temperature_overlap_grid_pct(run_a, run_b), 0.0)

    def test_time_overlap_is_relative_to_shorter_run(self):
        run_a = {"start_time_sec": 0.0, "end_time_sec": 10.0, "duration_sec": 10.0}
        run_b = {"start_time_sec": 5.0, "end_time_sec": 15.0, "duration_sec": 10.0}
        seconds, pct = time_overlap(run_a, run_b)
        self.assertEqual(seconds, 5.0)
        self.assertEqual(pct, 50.0)


if __name__ == "__main__":
    unittest.main()
