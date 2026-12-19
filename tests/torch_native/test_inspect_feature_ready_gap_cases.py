from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.inspect_feature_ready_gap_cases import extract_same_phase_gap_events
from src.torch_native.preprocessing import normalize_timestamp_groups_csv


HEADER = [
    "Timestamp",
    "UserLabel",
    "Chip_T0_C",
    "Chip_T1_C",
    "R1",
    "R2",
]
BOTH_SWEEPS = [10.0, 11.0, 12.0, 13.0, 12.0, 11.0, 10.0]


def _write_groups(*, include_unlabeled_gap: bool = False):
    rows: list[list[str | int | float]] = []
    purge_timestamps = [1000, 1100, 1200, 1300, 1700, 1800, 1900]
    for timestamp, temperature in zip(purge_timestamps, BOTH_SWEEPS):
        rows.append([timestamp, "purge, cycle 1", temperature, temperature, "", ""])
    if include_unlabeled_gap:
        rows.append([1650, "", 10.0, 10.0, "", ""])
    for phase, base in (("analyte", 10000), ("air", 20000)):
        for index, temperature in enumerate(BOTH_SWEEPS):
            rows.append([
                base + index * 100,
                f"{phase}, cycle 1",
                temperature,
                temperature,
                "",
                "",
            ])

    directory = tempfile.TemporaryDirectory()
    path = Path(directory.name) / "measurement.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return directory, path


class TestInspectFeatureReadyGapCases(unittest.TestCase):
    def test_extracts_strict_same_phase_gap_and_reports_thresholds(self) -> None:
        directory, path = _write_groups()
        try:
            grouped = normalize_timestamp_groups_csv(path)
        finally:
            # The normalizer reads the file completely; keep the directory alive
            # until after the read and event extraction below.
            pass

        try:
            events = extract_same_phase_gap_events(
                grouped.groups,
                {"3x": 300.0, "4x": 400.0, "5x": 500.0, "10x": 1000.0},
            )
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event["phase"], "purge")
            self.assertEqual(event["cycle"], "1")
            self.assertEqual(event["gap_ms"], 400.0)
            self.assertEqual(
                event["thresholds_exceeded"],
                {"3x": True, "4x": False, "5x": False, "10x": False},
            )
            self.assertGreater(event["current_source_line"], event["previous_source_line"])
        finally:
            directory.cleanup()

    def test_does_not_count_gap_equal_to_all_thresholds(self) -> None:
        directory, path = _write_groups()
        try:
            grouped = normalize_timestamp_groups_csv(path)
            events = extract_same_phase_gap_events(
                grouped.groups,
                {"equal": 400.0, "larger": 500.0},
            )
        finally:
            directory.cleanup()
        self.assertEqual(events, [])

    def test_does_not_bridge_unlabeled_groups(self) -> None:
        directory, path = _write_groups(include_unlabeled_gap=True)
        try:
            grouped = normalize_timestamp_groups_csv(path)
            events = extract_same_phase_gap_events(
                grouped.groups,
                {"3x": 300.0},
            )
        finally:
            directory.cleanup()
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
