from __future__ import annotations

import unittest

from scripts.mox_train_embargo import apply_train_embargo, nearest_test_interval_gaps


class TestExp006Embargo(unittest.TestCase):
    def test_nearest_gaps_for_before_after_and_overlapping_intervals(self):
        train = [(0, 10), (40, 50), (100, 110)]
        test = [(20, 30), (70, 80)]
        gaps = nearest_test_interval_gaps(train, test)
        self.assertEqual(gaps.tolist(), [10.0, 10.0, 20.0])

    def test_embargo_removes_only_train_near_test(self):
        intervals = {
            "train-near": (0.0, 10.0),
            "train-far": (5000.0, 5010.0),
            "test": (100.0, 110.0),
        }
        retained, rows = apply_train_embargo(
            ["train-near", "train-far"], ["test"], intervals, embargo_minutes=2
        )
        self.assertEqual(retained, ["train-far"])
        self.assertTrue(rows[0]["removed_by_embargo"])
        self.assertFalse(rows[1]["removed_by_embargo"])

    def test_zero_embargo_disables_filtering(self):
        intervals = {"train": (100.0, 110.0), "test": (100.0, 110.0)}
        retained, rows = apply_train_embargo(["train"], ["test"], intervals, embargo_minutes=0)
        self.assertEqual(retained, ["train"])
        self.assertFalse(rows[0]["removed_by_embargo"])

    def test_missing_interval_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing intervals"):
            apply_train_embargo(["train"], ["test"], {"train": (0.0, 1.0)}, 1)


if __name__ == "__main__":
    unittest.main()
