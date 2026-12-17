from __future__ import annotations

import unittest

from scripts.mox_exp005_session_integrity import (
    build_candidate_sessions,
    infer_timestamp_unit,
    interval_distance_seconds,
    nearest_interval_distance_seconds,
)


class TestExp005SessionIntegrity(unittest.TestCase):
    def test_infers_unix_milliseconds_and_seconds(self):
        self.assertEqual(infer_timestamp_unit([1_800_000_000_000.0]), "ms")
        self.assertEqual(infer_timestamp_unit([1_800_000_000.0]), "s")

    def test_interval_distance_handles_overlap_and_separation(self):
        self.assertEqual(interval_distance_seconds(0, 10, 5, 15), 0)
        self.assertEqual(interval_distance_seconds(0, 10, 10, 20), 0)
        self.assertEqual(interval_distance_seconds(0, 10, 15, 20), 5)
        self.assertEqual(interval_distance_seconds(15, 20, 0, 10), 5)

    def test_nearest_distance_uses_closest_test_interval(self):
        distance = nearest_interval_distance_seconds(
            110, 120, [(0, 10), (100, 105), (200, 210)]
        )
        self.assertEqual(distance, 5)

    def test_candidate_sessions_use_running_end_and_threshold(self):
        rows = [
            {"sample_id": "s1", "pack": "Pack_1", "class_label": "Pack_1::Analyte_1",
             "measurement_date": "2026-10-06", "pair_start_epoch_sec": 0, "pair_end_epoch_sec": 10,
             "pair_start_utc": "t0", "pair_end_utc": "t1"},
            {"sample_id": "s2", "pack": "Pack_1", "class_label": "Pack_1::Analyte_2",
             "measurement_date": "2026-10-06", "pair_start_epoch_sec": 600, "pair_end_epoch_sec": 610,
             "pair_start_utc": "t2", "pair_end_utc": "t3"},
            {"sample_id": "s3", "pack": "Pack_1", "class_label": "Pack_1::Analyte_3",
             "measurement_date": "2026-10-07", "pair_start_epoch_sec": 1700, "pair_end_epoch_sec": 1710,
             "pair_start_utc": "t4", "pair_end_utc": "t5"},
        ]
        summaries, mapping, members = build_candidate_sessions(rows, [15, 30])
        self.assertEqual(len([x for x in summaries if x["threshold_minutes"] == 15]), 2)
        self.assertEqual(len([x for x in summaries if x["threshold_minutes"] == 30]), 1)
        self.assertNotEqual(mapping[(15, "s1")], mapping[(15, "s3")])
        self.assertEqual(mapping[(30, "s1")], mapping[(30, "s3")])
        self.assertEqual(members[(30, mapping[(30, "s1")])], ["s1", "s2", "s3"])


if __name__ == "__main__":
    unittest.main()
