from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.torch_native.preprocessing import (
    AnnotationStatus,
    PhaseSegmentStatus,
    PhaseSegmentationError,
    SweepBounds,
    SweepStatus,
    normalize_timestamp_groups_csv,
    segment_timestamp_groups,
)


HEADER = "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,R1,R2\n"
BOTH_SWEEPS_TEMPS = [10.0, 11.0, 12.0, 13.0, 12.0, 11.0, 10.0]
SPLIT_PHASE_TEMPS = [10.0, 11.0, 12.0, 11.0]


def _phase_rows(
    start_timestamp: int,
    phase: str,
    cycle: str,
    temperatures: list[float],
) -> list[tuple[int, str, float]]:
    return [
        (start_timestamp + index * 1000, f"{phase}, cycle {cycle}", temperature)
        for index, temperature in enumerate(temperatures)
    ]


class TestPhaseSegmentation(unittest.TestCase):
    def _normalize(self, rows: list[tuple[int, str, float]]):
        lines = [
            f'{timestamp},"{label}",{temperature},{temperature},,\n'
            for timestamp, label, temperature in rows
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(HEADER + "".join(lines), encoding="utf-8")
            return normalize_timestamp_groups_csv(path)

    def _segment(self, rows: list[tuple[int, str, float]], tie: str = "earliest"):
        return segment_timestamp_groups(
            self._normalize(rows),
            tie_break_policy=tie,
            max_timestamp_gap_ms=1000.0,
        )

    def _three_phase_rows(
        self,
        order: tuple[str, str, str] = ("purge", "analyte", "air"),
    ) -> list[tuple[int, str, float]]:
        rows: list[tuple[int, str, float]] = []
        for index, phase in enumerate(order):
            rows += _phase_rows(
                1000 + index * 10000,
                phase,
                "1",
                BOTH_SWEEPS_TEMPS,
            )
        return rows

    def test_normal_three_phase_sequence_is_feature_ready(self) -> None:
        grouped = self._normalize(self._three_phase_rows())
        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )

        self.assertEqual(result.segment_count, 3)
        self.assertEqual(result.phase_sequence, ("purge", "analyte", "air"))
        self.assertEqual(result.cycle_sequence, ("1", "1", "1"))
        self.assertEqual(result.phase_order, ("purge", "analyte", "air"))
        self.assertEqual(result.missing_phases, ())
        self.assertTrue(result.phase_order_valid)
        self.assertTrue(result.feature_ready)
        self.assertEqual(result.groups, grouped.groups)
        self.assertEqual(result.numeric_records, grouped.numeric_records)
        self.assertEqual(result.annotations, grouped.annotations)

        for segment in result.segments:
            self.assertEqual(segment.diagnostic_status, PhaseSegmentStatus.FEATURE_READY)
            self.assertEqual(segment.heating_sweep, SweepBounds("heating", 0, 4))
            self.assertEqual(segment.cooling_sweep, SweepBounds("cooling", 3, 7))
            self.assertEqual(segment.heating_sweep_status, SweepStatus.READY)
            self.assertEqual(segment.cooling_sweep_status, SweepStatus.READY)
            self.assertEqual(segment.missing_directions, ())
            self.assertEqual(segment.short_directions, ())
            self.assertEqual(
                [group.numeric.timestamp_ms for group in segment.groups],
                list(segment.timestamp_ms),
            )
            self.assertEqual(
                [annotation.phase for annotation in segment.annotations],
                [segment.phase] * segment.group_count,
            )

    def test_ambiguous_middle_of_phase_breaks_block(self) -> None:
        rows = _phase_rows(1000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(10000, "analyte", "1", SPLIT_PHASE_TEMPS)
        rows += [
            (20000, "", 10.0),
            (20000, "analyte, cycle 1", 10.0),
        ]
        rows += _phase_rows(30000, "analyte", "1", SPLIT_PHASE_TEMPS)
        rows += _phase_rows(40000, "air", "1", BOTH_SWEEPS_TEMPS)

        grouped = self._normalize(rows)
        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )

        self.assertEqual(result.segment_count, 4)
        self.assertEqual(
            result.phase_sequence,
            ("purge", "analyte", "analyte", "air"),
        )
        self.assertEqual(result.phase_order, ("purge", "analyte", "air"))
        self.assertTrue(result.phase_order_valid)
        self.assertFalse(result.feature_ready)
        self.assertEqual(
            [segment.group_count for segment in result.segments],
            [7, 4, 4, 7],
        )
        self.assertEqual(result.segments[1].phase, "analyte")
        self.assertEqual(result.segments[2].phase, "analyte")
        self.assertLess(
            result.segments[1].timestamp_ms[-1],
            result.segments[2].timestamp_ms[0],
        )

        gap_groups = [
            group for group in result.groups if group.numeric.timestamp_ms == 20000
        ]
        self.assertEqual(len(gap_groups), 1)
        self.assertEqual(gap_groups[0].annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertNotIn(
            20000,
            {
                timestamp
                for segment in result.segments
                for timestamp in segment.timestamp_ms
            },
        )
        self.assertEqual(result.group_count, grouped.group_count)

    def test_unlabeled_middle_of_phase_breaks_block(self) -> None:
        rows = _phase_rows(1000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(10000, "analyte", "1", SPLIT_PHASE_TEMPS)
        rows += [(20000, "", 10.0)]
        rows += _phase_rows(30000, "analyte", "1", SPLIT_PHASE_TEMPS)
        rows += _phase_rows(40000, "air", "1", BOTH_SWEEPS_TEMPS)

        grouped = self._normalize(rows)
        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )

        self.assertEqual(result.segment_count, 4)
        self.assertEqual(
            result.phase_sequence,
            ("purge", "analyte", "analyte", "air"),
        )
        self.assertEqual(
            [segment.group_count for segment in result.segments],
            [7, 4, 4, 7],
        )
        self.assertTrue(result.phase_order_valid)
        self.assertFalse(result.feature_ready)

        gap_groups = [
            group for group in result.groups if group.numeric.timestamp_ms == 20000
        ]
        self.assertEqual(len(gap_groups), 1)
        self.assertEqual(gap_groups[0].annotation.status, AnnotationStatus.UNLABELED)
        self.assertNotIn(
            20000,
            {
                timestamp
                for segment in result.segments
                for timestamp in segment.timestamp_ms
            },
        )

    def test_all_numeric_records_preserved_across_unlabeled_and_ambiguous_gaps(self) -> None:
        rows = _phase_rows(1000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += [(10000, "", 10.0)]
        rows += _phase_rows(11000, "analyte", "1", BOTH_SWEEPS_TEMPS)
        rows += [
            (20000, "", 10.0),
            (20000, "air, cycle 1", 10.0),
        ]
        rows += _phase_rows(21000, "air", "1", BOTH_SWEEPS_TEMPS)

        grouped = self._normalize(rows)
        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )

        self.assertEqual(result.group_count, grouped.group_count)
        self.assertEqual(result.groups, grouped.groups)
        self.assertEqual(result.numeric_records, grouped.numeric_records)
        self.assertEqual(result.annotations, grouped.annotations)
        self.assertEqual(
            [group.numeric.timestamp_ms for group in result.groups],
            [1000, 2000, 3000, 4000, 5000, 6000, 7000, 10000,
             11000, 12000, 13000, 14000, 15000, 16000, 17000, 20000,
             21000, 22000, 23000, 24000, 25000, 26000, 27000],
        )
        self.assertEqual(result.segment_count, 3)
        self.assertEqual(result.phase_sequence, ("purge", "analyte", "air"))
        self.assertTrue(result.feature_ready)
        segment_timestamps = {
            timestamp
            for segment in result.segments
            for timestamp in segment.timestamp_ms
        }
        self.assertNotIn(10000, segment_timestamps)
        self.assertNotIn(20000, segment_timestamps)
        self.assertEqual(
            {
                group.annotation.status
                for group in result.groups
                if group.numeric.timestamp_ms in (10000, 20000)
            },
            {AnnotationStatus.UNLABELED, AnnotationStatus.AMBIGUOUS},
        )

    def test_wrong_phase_order_is_not_feature_ready(self) -> None:
        result = self._segment(
            self._three_phase_rows(("air", "analyte", "purge"))
        )
        self.assertEqual(result.phase_sequence, ("air", "analyte", "purge"))
        self.assertEqual(result.phase_order, ("air", "analyte", "purge"))
        self.assertEqual(result.missing_phases, ())
        self.assertFalse(result.phase_order_valid)
        self.assertFalse(result.feature_ready)

    def test_timestamp_gap_breaks_same_phase_cycle_block(self) -> None:
        rows = _phase_rows(1000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(100000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(110000, "analyte", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(120000, "air", "1", BOTH_SWEEPS_TEMPS)

        result = self._segment(rows)
        self.assertEqual(
            result.phase_sequence,
            ("purge", "purge", "analyte", "air"),
        )
        self.assertEqual(result.segment_count, 4)
        self.assertTrue(result.phase_order_valid)
        self.assertFalse(result.feature_ready)
        self.assertEqual(result.max_timestamp_gap_ms, 1000.0)
        self.assertLess(
            result.segments[0].timestamp_ms[-1],
            result.segments[1].timestamp_ms[0],
        )

    def test_feature_ready_requires_one_cycle_across_all_three_phases(self) -> None:
        rows = _phase_rows(1000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(10000, "analyte", "2", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(20000, "air", "2", BOTH_SWEEPS_TEMPS)

        result = self._segment(rows)
        self.assertTrue(result.phase_order_valid)
        self.assertEqual(result.cycle_sequence, ("1", "2", "2"))
        self.assertFalse(result.cycle_consistent)
        self.assertFalse(result.feature_ready)

    def test_cycle_change_starts_a_new_segment_and_cycle_is_preserved(self) -> None:
        rows = _phase_rows(1000, "purge", "1", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(10000, "purge", "2", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(20000, "analyte", "2", BOTH_SWEEPS_TEMPS)
        rows += _phase_rows(30000, "air", "2", BOTH_SWEEPS_TEMPS)

        result = self._segment(rows)
        self.assertEqual(result.segment_count, 4)
        self.assertEqual(result.phase_sequence, ("purge", "purge", "analyte", "air"))
        self.assertEqual(result.cycle_sequence, ("1", "2", "2", "2"))
        self.assertEqual(result.phase_order, ("purge", "analyte", "air"))
        self.assertTrue(result.phase_order_valid)
        self.assertFalse(result.feature_ready)
        self.assertEqual([segment.cycle for segment in result.segments], ["1", "2", "2", "2"])
        self.assertEqual(
            [segment.group_count for segment in result.segments],
            [7, 7, 7, 7],
        )

    def test_two_three_and_four_sample_sweeps_have_distinct_statuses(self) -> None:
        rows = _phase_rows(1000, "purge", "1", [0.0, 1.0])
        rows += _phase_rows(10000, "analyte", "1", [0.0, 1.0, 2.0, 1.0])
        rows += _phase_rows(20000, "air", "1", [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0])

        grouped = self._normalize(rows)
        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )

        self.assertEqual(result.segment_count, 3)
        purge, analyte, air = result.segments

        self.assertEqual(purge.heating_sweep, SweepBounds("heating", 0, 2))
        self.assertEqual(purge.heating_sweep_status, SweepStatus.TOO_SHORT)
        self.assertIsNone(purge.cooling_sweep)
        self.assertEqual(purge.cooling_sweep_status, SweepStatus.MISSING)
        self.assertEqual(purge.short_directions, ("heating",))
        self.assertEqual(purge.missing_directions, ("cooling",))

        self.assertEqual(analyte.heating_sweep, SweepBounds("heating", 0, 3))
        self.assertEqual(analyte.cooling_sweep, SweepBounds("cooling", 2, 4))
        self.assertEqual(analyte.heating_sweep_status, SweepStatus.TOO_SHORT)
        self.assertEqual(analyte.cooling_sweep_status, SweepStatus.TOO_SHORT)
        self.assertEqual(analyte.diagnostic_status, PhaseSegmentStatus.TOO_SHORT_BOTH_SWEEPS)

        self.assertEqual(air.heating_sweep, SweepBounds("heating", 0, 4))
        self.assertEqual(air.cooling_sweep, SweepBounds("cooling", 3, 7))
        self.assertEqual(air.heating_sweep_status, SweepStatus.READY)
        self.assertEqual(air.cooling_sweep_status, SweepStatus.READY)
        self.assertTrue(air.feature_ready)

        self.assertFalse(result.feature_ready)
        self.assertEqual(result.groups, grouped.groups)
        self.assertEqual(result.numeric_records, grouped.numeric_records)

    def test_unknown_nonempty_phase_is_ambiguous_at_normalization_boundary(self) -> None:
        grouped = self._normalize(
            _phase_rows(1000, "unknown", "1", BOTH_SWEEPS_TEMPS)
        )
        group = grouped.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)
        self.assertEqual(
            group.annotation.diagnostic_reasons,
            ("UNKNOWN_PHASE_LABEL",),
        )

        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )
        self.assertEqual(result.segment_count, 0)
        self.assertEqual(result.group_count, grouped.group_count)
        self.assertEqual(result.groups, grouped.groups)
        self.assertEqual(result.numeric_records, grouped.numeric_records)

        invalid_annotation = replace(
            group.annotation,
            status=AnnotationStatus.LABELED,
            phase="unknown",
            cycle="1",
            diagnostic_reasons=(),
        )
        invalid_group = replace(group, annotation=invalid_annotation)
        invalid_grouped = replace(grouped, groups=(invalid_group,))
        with self.assertRaisesRegex(PhaseSegmentationError, "Unknown nonempty phase"):
            segment_timestamp_groups(
                invalid_grouped,
                tie_break_policy="earliest",
                max_timestamp_gap_ms=1000.0,
            )

    def test_labeled_without_cycle_becomes_ambiguous_at_normalization_boundary(self) -> None:
        rows = [
            (1000 + index * 1000, "purge", temperature)
            for index, temperature in enumerate(BOTH_SWEEPS_TEMPS)
        ]
        grouped = self._normalize(rows)
        group = grouped.groups[0]
        self.assertEqual(group.annotation.status, AnnotationStatus.AMBIGUOUS)
        self.assertIsNone(group.annotation.phase)
        self.assertIsNone(group.annotation.cycle)

        result = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )
        self.assertEqual(result.segment_count, 0)
        self.assertEqual(result.group_count, grouped.group_count)
        self.assertEqual(result.numeric_records, grouped.numeric_records)

        # The segmentation boundary also rejects malformed external grouped results.
        invalid_annotation = replace(
            group.annotation,
            status=AnnotationStatus.LABELED,
            phase="purge",
            cycle=None,
        )
        invalid_group = replace(group, annotation=invalid_annotation)
        invalid_grouped = replace(grouped, groups=(invalid_group,))
        with self.assertRaisesRegex(PhaseSegmentationError, "no normalized cycle"):
            segment_timestamp_groups(
                invalid_grouped,
                tie_break_policy="earliest",
                max_timestamp_gap_ms=1000.0,
            )

    def test_tie_break_policy_is_explicit_and_applied_to_equal_runs(self) -> None:
        temperatures = [
            0.0, 1.0, 2.0, 3.0, 4.0,
            3.0, 2.0, 1.0, 0.0,
            1.0, 2.0, 3.0, 4.0,
            3.0, 2.0, 1.0, 0.0,
        ]
        grouped = self._normalize(
            _phase_rows(1000, "purge", "1", temperatures)
        )

        with self.assertRaises(TypeError):
            segment_timestamp_groups(grouped)  # type: ignore[call-arg]

        earliest = segment_timestamp_groups(
            grouped,
            tie_break_policy="earliest",
            max_timestamp_gap_ms=1000.0,
        )
        latest = segment_timestamp_groups(
            grouped,
            tie_break_policy="latest",
            max_timestamp_gap_ms=1000.0,
        )
        for result in (earliest, latest):
            self.assertEqual(result.segment_count, 1)
            self.assertEqual(result.segments[0].diagnostic_status, PhaseSegmentStatus.FEATURE_READY)
            self.assertEqual(result.direction_threshold_c, 0.2)

        self.assertEqual(
            earliest.segments[0].heating_sweep,
            SweepBounds("heating", 0, 5),
        )
        self.assertEqual(
            earliest.segments[0].cooling_sweep,
            SweepBounds("cooling", 4, 9),
        )
        self.assertEqual(
            latest.segments[0].heating_sweep,
            SweepBounds("heating", 8, 13),
        )
        self.assertEqual(
            latest.segments[0].cooling_sweep,
            SweepBounds("cooling", 12, 17),
        )
        self.assertEqual(earliest.sweep_tie_break_policy, "earliest")
        self.assertEqual(latest.sweep_tie_break_policy, "latest")

    def test_missing_directional_sweeps_get_explicit_diagnostics(self) -> None:
        rows = _phase_rows(1000, "purge", "1", [10.0, 11.0, 12.0, 13.0])
        rows += _phase_rows(10000, "analyte", "1", [13.0, 12.0, 11.0, 10.0])
        rows += _phase_rows(20000, "air", "1", BOTH_SWEEPS_TEMPS)

        result = self._segment(rows)
        self.assertEqual(result.segment_count, 3)
        self.assertTrue(result.phase_order_valid)
        self.assertFalse(result.feature_ready)
        self.assertEqual(
            [segment.diagnostic_status for segment in result.segments],
            [
                PhaseSegmentStatus.MISSING_COOLING_SWEEP,
                PhaseSegmentStatus.MISSING_HEATING_SWEEP,
                PhaseSegmentStatus.FEATURE_READY,
            ],
        )
        self.assertEqual(
            [segment.missing_directions for segment in result.segments],
            [("cooling",), ("heating",), ()],
        )
        self.assertEqual(result.segments[0].cooling_sweep, None)
        self.assertEqual(result.segments[0].heating_sweep, SweepBounds("heating", 0, 4))
        self.assertEqual(result.segments[1].cooling_sweep, SweepBounds("cooling", 0, 4))
        self.assertEqual(result.segments[1].heating_sweep, None)


if __name__ == "__main__":
    unittest.main()
