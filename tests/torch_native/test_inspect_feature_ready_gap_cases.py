from __future__ import annotations

import csv
import subprocess
import sys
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


def _write_groups(path: Path, *, include_unlabeled_gap: bool = False) -> None:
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

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)


class TestInspectFeatureReadyGapCases(unittest.TestCase):
    def test_direct_cli_entrypoint_imports_from_outside_repository(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        script_path = repo_root / "scripts" / "inspect_feature_ready_gap_cases.py"
        with tempfile.TemporaryDirectory() as working_directory:
            result = subprocess.run(
                [sys.executable, str(script_path), "--help"],
                cwd=working_directory,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("Inspect exact Timestamp gaps", result.stdout)

    def test_extracts_strict_same_phase_gap_and_reports_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            _write_groups(path)
            grouped = normalize_timestamp_groups_csv(path)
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

    def test_does_not_count_gap_equal_to_all_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            _write_groups(path)
            grouped = normalize_timestamp_groups_csv(path)
            events = extract_same_phase_gap_events(
                grouped.groups,
                {"equal": 400.0, "larger": 500.0},
            )
        self.assertEqual(events, [])

    def test_does_not_bridge_unlabeled_groups(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            _write_groups(path, include_unlabeled_gap=True)
            grouped = normalize_timestamp_groups_csv(path)
            events = extract_same_phase_gap_events(
                grouped.groups,
                {"3x": 300.0},
            )
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
