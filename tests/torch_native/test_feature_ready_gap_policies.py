from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.audit_feature_ready_gap_policies import (
    NO_TIME_CUTOFF_MS,
    compare_segmentation_results,
    policy_threshold_ms,
    summarize_segmentation,
)
from src.torch_native.preprocessing import normalize_timestamp_groups_csv, segment_timestamp_groups


HEADER = "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,R1,R2\n"
BOTH_SWEEPS = [10.0, 11.0, 12.0, 13.0, 12.0, 11.0, 10.0]
HEATING_ONLY = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]


def _rows(
    timestamps: list[int],
    phase: str,
    temperatures: list[float] = BOTH_SWEEPS,
) -> list[tuple[int, str, float]]:
    if len(timestamps) != len(temperatures):
        raise ValueError("timestamps and temperatures must have the same length")
    return [
        (timestamp, f"{phase}, cycle 1", temperature)
        for timestamp, temperature in zip(timestamps, temperatures)
    ]


def _normalize(rows: list[tuple[int, str, float]]):
    lines = [
        f'{timestamp},"{label}",{temperature},{temperature},,\n'
        for timestamp, label, temperature in rows
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "measurement.csv"
        path.write_text(HEADER + "".join(lines), encoding="utf-8")
        return normalize_timestamp_groups_csv(path)


class TestFeatureReadyGapPolicyAudit(unittest.TestCase):
    def _three_phases(self, *, purge_temperatures: list[float] = BOTH_SWEEPS):
        rows = _rows([1000, 1100, 1200, 1300, 1700, 1800, 1900], "purge", purge_temperatures)
        rows += _rows([10000 + index * 100 for index in range(7)], "analyte")
        rows += _rows([20000 + index * 100 for index in range(7)], "air")
        return _normalize(rows)

    def _segment(self, grouped, max_gap: float):
        return segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=max_gap,
            threshold_c=0.2,
        )

    def test_baseline_without_time_cutoff_matches_three_phase_feature_ready(self) -> None:
        grouped = self._three_phases()
        result = self._segment(grouped, NO_TIME_CUTOFF_MS)
        summary = summarize_segmentation(result)

        self.assertTrue(summary["feature_ready"])
        self.assertEqual(summary["segment_count"], 3)
        self.assertEqual(summary["phase_segment_counts"], {
            "air": 1,
            "analyte": 1,
            "purge": 1,
        })
        self.assertEqual(summary["reason_codes"], [])

    def test_gap_strictly_greater_than_threshold_loses_baseline_readiness(self) -> None:
        grouped = self._three_phases()
        baseline = self._segment(grouped, NO_TIME_CUTOFF_MS)
        candidate = self._segment(grouped, 399.0)
        comparison = compare_segmentation_results(
            baseline, candidate, threshold_ms=399.0
        )

        self.assertTrue(comparison["baseline_feature_ready"])
        self.assertFalse(comparison["feature_ready"])
        self.assertTrue(comparison["newly_ineligible"])
        self.assertEqual(comparison["added_segments_by_phase"], {"purge": 1})
        self.assertEqual(comparison["added_segment_count"], 1)

    def test_gap_equal_to_threshold_is_not_split(self) -> None:
        grouped = self._three_phases()
        baseline = self._segment(grouped, NO_TIME_CUTOFF_MS)
        candidate = self._segment(grouped, 400.0)
        comparison = compare_segmentation_results(
            baseline, candidate, threshold_ms=400.0
        )

        self.assertTrue(comparison["feature_ready"])
        self.assertFalse(comparison["newly_ineligible"])
        self.assertEqual(comparison["added_segments_by_phase"], {})

    def test_preexisting_ineligibility_is_not_counted_as_policy_loss(self) -> None:
        grouped = self._three_phases(purge_temperatures=HEATING_ONLY)
        baseline = self._segment(grouped, NO_TIME_CUTOFF_MS)
        candidate = self._segment(grouped, 399.0)
        comparison = compare_segmentation_results(
            baseline, candidate, threshold_ms=399.0
        )

        self.assertFalse(comparison["baseline_feature_ready"])
        self.assertFalse(comparison["feature_ready"])
        self.assertFalse(comparison["newly_ineligible"])

    def test_cadence_multipliers_use_observed_pack_specific_medians(self) -> None:
        self.assertEqual(policy_threshold_ms("cadence_1_5x", "Pack_1"), 150.0)
        self.assertEqual(policy_threshold_ms("cadence_1_5x", "Pack_3"), 150.0)
        self.assertEqual(policy_threshold_ms("cadence_1_5x", "Pack_4"), 75.0)
        self.assertEqual(policy_threshold_ms("cadence_1_5x", "UNMAPPED"), 76.5)
        self.assertEqual(policy_threshold_ms("cadence_10x", "Pack_4"), 500.0)


if __name__ == "__main__":
    unittest.main()
