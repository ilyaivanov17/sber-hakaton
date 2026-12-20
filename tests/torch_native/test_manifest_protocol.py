from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.torch_native import read_measurement_manifest, read_source_train_plans


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_SCRIPT = REPO_ROOT / "scripts" / "mox_prepare_manifest.py"
DATES = ("2026-10-19", "2026-10-20")
ANALYTES = tuple(f"Analyte_{index}" for index in range(1, 7))
SEVEN_CLASSES = ("air",) + ANALYTES


def write_input(path: Path) -> None:
    rows = []
    for measurement_date in DATES:
        for index, run_type in enumerate(SEVEN_CLASSES):
            pair_id = f"{measurement_date}-{run_type}"
            time_a = f"10-{index:02d}-00"
            time_b = f"10-{index:02d}-01"
            rows.append(
                {
                    "pair_id": pair_id,
                    "pack": "Pack_1",
                    "run_type": run_type,
                    "file_A": f"raw/{run_type}_{measurement_date}_{time_a}.csv",
                    "file_B": f"raw/{run_type}_{measurement_date}_{time_b}.csv",
                    "coverage_A_pct": "100",
                    "coverage_B_pct": "100",
                    "phase_equal_pct": "100",
                    "cycle_equal_pct": "100",
                }
            )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_manifest_builder(root: Path, config: dict[str, object]) -> subprocess.CompletedProcess[str]:
    input_path = root / "strict_sync.csv"
    config_path = root / "protocol.json"
    output_path = root / "output"
    write_input(input_path)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            str(MANIFEST_SCRIPT),
            "--input",
            str(input_path),
            "--config",
            str(config_path),
            "--out",
            str(output_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class TestManifestAirClassProtocol(unittest.TestCase):
    def test_competition_config_includes_air_as_seventh_supervised_class(self) -> None:
        config = {
            "seed": 42,
            "classes": list(SEVEN_CLASSES),
            "control_run_types": [],
            "exclude_dates_from_primary_cv": {},
            "transfer_evaluation": {"method": "paired_cross_sensor_zero_shot"},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_manifest_builder(root, config)
            self.assertEqual(result.returncode, 0, result.stderr)

            with (root / "output" / "measurement_manifest.csv").open(
                "r", encoding="utf-8-sig", newline=""
            ) as stream:
                manifest = list(csv.DictReader(stream))
            air_rows = [row for row in manifest if row["run_type"] == "air"]
            self.assertEqual(len(air_rows), len(DATES))
            self.assertTrue(all(row["class_label"] == "Pack_1::air" for row in air_rows))
            self.assertTrue(all(row["primary_cv_eligible"] == "true" for row in air_rows))

            with (root / "output" / "fold_summary.csv").open(
                "r", encoding="utf-8-sig", newline=""
            ) as stream:
                folds = list(csv.DictReader(stream))
            self.assertEqual(len(folds), len(DATES))
            self.assertTrue(all(row["n_classes_train"] == "7" for row in folds))
            self.assertTrue(all(row["n_classes_test"] == "7" for row in folds))

            report = (root / "output" / "manifest_report.md").read_text(encoding="utf-8")
            self.assertIn("Air is a supervised seventh class", report)
            self.assertIn("paired cross-sensor", report)
            self.assertTrue(report.startswith("# Baseline manifest and split plan\n"))
            self.assertNotIn(r"\n", report)
            measurement_rows = read_measurement_manifest(
                root / "output" / "measurement_manifest.csv"
            )
            source_plans = read_source_train_plans(
                root / "output" / "fold_assignments.csv",
                measurement_rows,
            )
            self.assertEqual(len(source_plans), len(DATES))
            dates_by_id = {row["sample_id"]: row["measurement_date"] for row in measurement_rows}
            expected_labels = {f"Pack_1::{name}" for name in SEVEN_CLASSES}
            for plan in source_plans:
                self.assertEqual(set(plan.train_class_labels), expected_labels)
                self.assertTrue(
                    all(dates_by_id[sample_id] != plan.test_date for sample_id in plan.train_sample_ids)
                )
                self.assertEqual(plan.source, "fold_assignments")


    def test_legacy_config_keeps_air_as_control_only(self) -> None:
        config = {
            "seed": 42,
            "classes": list(ANALYTES),
            "control_run_types": ["air"],
            "exclude_dates_from_primary_cv": {},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_manifest_builder(root, config)
            self.assertEqual(result.returncode, 0, result.stderr)

            with (root / "output" / "measurement_manifest.csv").open(
                "r", encoding="utf-8-sig", newline=""
            ) as stream:
                manifest = list(csv.DictReader(stream))
            air_rows = [row for row in manifest if row["run_type"] == "air"]
            self.assertEqual(len(air_rows), len(DATES))
            self.assertTrue(all(row["class_label"] == "" for row in air_rows))
            self.assertTrue(all(row["primary_cv_eligible"] == "false" for row in air_rows))
            self.assertTrue(
                all(row["excluded_reason"] == "control_only_not_supervised_class" for row in air_rows)
            )

    def test_air_cannot_be_both_supervised_and_control(self) -> None:
        config = {
            "classes": list(SEVEN_CLASSES),
            "control_run_types": ["air"],
            "exclude_dates_from_primary_cv": {},
        }
        with tempfile.TemporaryDirectory() as temporary:
            result = run_manifest_builder(Path(temporary), config)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cannot classify air as both", result.stderr)


if __name__ == "__main__":
    unittest.main()
