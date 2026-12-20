from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.audit_phase_timestamp_gaps import (
    Aggregate,
    _serialize_aggregate,
    summarize_group_sequence,
)
from src.torch_native.preprocessing.normalization import (
    ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE,
    AnnotationStatus,
    normalize_timestamp_groups_csv,
)


class TestPhaseTimestampGapAudit(unittest.TestCase):
    def test_intervals_do_not_cross_annotation_or_phase_cycle_boundaries(self) -> None:
        csv_text = (
            "Timestamp,UserLabel,T_mean\n"
            '1000,"purge, cycle 1",200\n'
            '1100,"purge, cycle 1",201\n'
            '1300,"purge, cycle 1",202\n'
            "1400,,203\n"
            '1500,"purge, cycle 1",204\n'
            '1600,"analyte, cycle 1",205\n'
            '1700,"analyte, cycle 2",206\n'
            '1800,"analyte",207\n'
            '1900,"analyte, cycle 2",208\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(csv_text, encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(path)

        summary = summarize_group_sequence(grouped.groups)

        self.assertEqual(summary.group_count, 9)
        self.assertEqual(summary.annotation_counts["LABELED"], 7)
        self.assertEqual(summary.annotation_counts["UNLABELED"], 1)
        self.assertEqual(summary.annotation_counts["AMBIGUOUS"], 1)

        self.assertEqual(summary.intervals_by_phase["purge"], {100.0: 1, 200.0: 1})
        self.assertEqual(summary.intervals_by_phase.get("analyte", {}), {})

        self.assertEqual(summary.segments_by_phase["purge"], 2)
        self.assertEqual(summary.segment_lengths_by_phase["purge"], {1: 1, 3: 1})
        self.assertEqual(summary.segments_by_phase["analyte"], 3)
        self.assertEqual(
            summary.boundary_counts,
            {
                "unlabeled_interruptions": 1,
                "phase_changes": 1,
                "cycle_changes": 1,
                "ambiguous_interruptions": 1,
            },
        )

    def test_candidate_threshold_impact_is_diagnostic_and_strictly_greater(self) -> None:
        csv_text = (
            "Timestamp,UserLabel,T_mean\n"
            '1000,"purge, cycle 1",200\n'
            '1100,"purge, cycle 1",201\n'
            '1300,"purge, cycle 1",202\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(csv_text, encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(path)

        aggregate = Aggregate()
        aggregate.add(summarize_group_sequence(grouped.groups))
        serialized = _serialize_aggregate(aggregate)
        purge = serialized["within_phase_intervals_by_phase"]["purge"]

        self.assertEqual(purge["candidate_threshold_impact"]["100"]["intervals_over_threshold"], 1)
        self.assertEqual(purge["candidate_threshold_impact"]["100"]["segments_after_threshold"], 2)
        self.assertEqual(purge["candidate_threshold_impact"]["200"]["intervals_over_threshold"], 0)
        self.assertEqual(purge["candidate_threshold_impact"]["200"]["segments_after_threshold"], 1)


    def test_unknown_nonempty_phase_is_ambiguous_and_excluded_from_phase_intervals(self) -> None:
        csv_text = (
            "Timestamp,UserLabel,T_mean\n"
            '1000,"unknown_phase, cycle 1",200\n'
            '1100,"unknown_phase, cycle 1",201\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(csv_text, encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(path)

        self.assertEqual(grouped.group_count, 2)
        for group in grouped.groups:
            self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
            self.assertIsNone(group.annotation.phase)
            self.assertIsNone(group.annotation.cycle)
            self.assertEqual(
                group.annotation.diagnostic_reasons,
                (ANNOTATION_DIAGNOSTIC_UNKNOWN_PHASE,),
            )

        summary = summarize_group_sequence(grouped.groups)
        self.assertEqual(summary.group_count, 2)
        self.assertEqual(summary.annotation_counts["AMBIGUOUS"], 2)
        self.assertEqual(summary.annotation_counts["LABELED"], 0)
        self.assertEqual(summary.intervals_by_phase, {})
        self.assertEqual(summary.segments_by_phase, {})



if __name__ == "__main__":
    unittest.main()
