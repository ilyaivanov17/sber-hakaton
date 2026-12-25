from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.torch_native.contracts import CLASS_NAMES
from src.torch_native.target_eval import (
    read_eval_ids_only,
    read_eval_labels_posthash,
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
    read_target_feature_rows_without_labels,
)


class TargetLabelAccessTests(unittest.TestCase):
    def write_csv(self, path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def test_measurement_manifest_reader_does_not_return_class_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement_manifest.csv"
            self.write_csv(
                path,
                ["sample_id", "pack", "measurement_date", "file_A", "file_B", "class_label"],
                [
                    {
                        "sample_id": "sample-001",
                        "pack": "Pack_1",
                        "measurement_date": "2026-10-06",
                        "file_A": "raw/a.csv",
                        "file_B": "raw/b.csv",
                        "class_label": "target-label-must-not-be-returned",
                    }
                ],
            )

            rows = read_measurement_metadata_without_labels(path)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sample_id"], "sample-001")
            self.assertNotIn("class_label", rows[0])
            self.assertEqual(
                set(rows[0]),
                {"sample_id", "pack", "measurement_date", "file_A", "file_B"},
            )

    def test_metadata_reader_exposes_eligibility_without_class_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement_manifest.csv"
            self.write_csv(
                path,
                [
                    "sample_id",
                    "pack",
                    "measurement_date",
                    "file_A",
                    "file_B",
                    "primary_cv_eligible",
                    "excluded_reason",
                    "run_type",
                    "class_label",
                ],
                [
                    {
                        "sample_id": "source-001",
                        "pack": "Pack_1",
                        "measurement_date": "2026-10-06",
                        "file_A": "raw/a.csv",
                        "file_B": "raw/b.csv",
                        "primary_cv_eligible": "true",
                        "excluded_reason": "",
                        "run_type": "Analyte_2",
                        "class_label": "Pack_1::Analyte_2",
                    }
                ],
            )

            rows = read_measurement_metadata_without_labels(path)

            self.assertEqual(rows[0]["primary_cv_eligible"], "true")
            self.assertEqual(rows[0]["excluded_reason"], "")
            self.assertNotIn("run_type", rows[0])
            self.assertNotIn("class_label", rows[0])

    def test_source_measurement_labels_are_extracted_only_for_selected_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement_manifest.csv"
            self.write_csv(
                path,
                [
                    "sample_id",
                    "pack",
                    "run_type",
                    "measurement_date",
                    "primary_cv_eligible",
                    "excluded_reason",
                    "class_label",
                ],
                [
                    {
                        "sample_id": "source-001",
                        "pack": "Pack_1",
                        "run_type": "Analyte_2",
                        "measurement_date": "2026-10-06",
                        "primary_cv_eligible": "true",
                        "excluded_reason": "",
                        "class_label": "Pack_1::Analyte_2",
                    },
                    {
                        "sample_id": "target-001",
                        "pack": "Pack_1",
                        "run_type": "not-a-source-class-and-must-not-be-read",
                        "measurement_date": "2026-10-07",
                        "primary_cv_eligible": "false",
                        "excluded_reason": "target_evaluation",
                        "class_label": "target-label-must-not-be-read",
                    },
                ],
            )

            rows = read_source_measurement_rows(
                path,
                expected_source_ids={"source-001"},
            )

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sample_id"], "source-001")
            self.assertEqual(rows[0]["run_type"], "Analyte_2")
            self.assertNotIn("class_label", rows[0])
            self.assertNotIn("target-001", {row["sample_id"] for row in rows})

    def test_source_measurement_reader_fails_when_selected_source_id_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement_manifest.csv"
            self.write_csv(
                path,
                ["sample_id", "pack", "run_type", "measurement_date"],
                [
                    {
                        "sample_id": "source-001",
                        "pack": "Pack_1",
                        "run_type": "air",
                        "measurement_date": "2026-10-06",
                    }
                ],
            )

            with self.assertRaisesRegex(RuntimeError, "missing 1 selected source rows"):
                read_source_measurement_rows(
                    path,
                    expected_source_ids={"source-001", "source-002"},
                )

    def test_eval_id_reader_does_not_return_target_class_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval_ids.csv"
            self.write_csv(
                path,
                ["split", "repeat", "pack", "direction", "sample_id", "eval_cohort_id", "class"],
                [
                    {
                        "split": "evaluation",
                        "repeat": "0",
                        "pack": "Pack_1",
                        "direction": "A_to_B",
                        "sample_id": "sample-001",
                        "eval_cohort_id": "cohort-1",
                        "class": "target-label-must-not-be-returned",
                    },
                    {
                        "split": "calibration",
                        "repeat": "0",
                        "pack": "Pack_1",
                        "direction": "A_to_B",
                        "sample_id": "calibration-001",
                        "eval_cohort_id": "cohort-1",
                        "class": "air",
                    },
                ],
            )

            rows = read_eval_ids_only(path)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sample_id"], "sample-001")
            self.assertNotIn("class", rows[0])
            self.assertNotIn("split", rows[0])
            self.assertNotIn("repeat", rows[0])

    def test_target_feature_manifest_reader_does_not_return_class_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feature_manifest.csv"
            self.write_csv(
                path,
                [
                    "sample_id",
                    "pack",
                    "class_label",
                    "measurement_date",
                    "feature_file_A",
                    "feature_file_B",
                    "preprocessing_version",
                    "status",
                ],
                [
                    {
                        "sample_id": "sample-001",
                        "pack": "Pack_1",
                        "class_label": "target-label-must-not-be-returned",
                        "measurement_date": "2026-10-06",
                        "feature_file_A": "cache/a.pt",
                        "feature_file_B": "cache/b.pt",
                        "preprocessing_version": "v1",
                        "status": "ok",
                    },
                    {
                        "sample_id": "sample-002",
                        "pack": "Pack_1",
                        "class_label": "air",
                        "measurement_date": "2026-10-07",
                        "feature_file_A": "cache/c.pt",
                        "feature_file_B": "cache/d.pt",
                        "preprocessing_version": "v1",
                        "status": "ok",
                    },
                ],
            )

            rows = read_target_feature_rows_without_labels(
                path,
                expected_pack="Pack_1",
                expected_sample_ids={"sample-001"},
            )

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sample_id"], "sample-001")
            self.assertNotIn("class_label", rows[0])
            self.assertEqual(
                set(rows[0]),
                {
                    "sample_id",
                    "pack",
                    "measurement_date",
                    "feature_file_A",
                    "feature_file_B",
                    "preprocessing_version",
                    "status",
                },
            )

    def test_labels_are_loaded_only_through_explicit_posthash_api(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval_ids.csv"
            self.write_csv(
                path,
                ["split", "repeat", "pack", "direction", "sample_id", "eval_cohort_id", "class"],
                [
                    {
                        "split": "evaluation",
                        "repeat": "0",
                        "pack": "Pack_1",
                        "direction": "A_to_B",
                        "sample_id": "sample-001",
                        "eval_cohort_id": "cohort-1",
                        "class": "air",
                    },
                    {
                        "split": "evaluation",
                        "repeat": "0",
                        "pack": "Pack_1",
                        "direction": "A_to_B",
                        "sample_id": "sample-002",
                        "eval_cohort_id": "cohort-1",
                        "class": "Analyte_2",
                    },
                ],
            )

            labels = read_eval_labels_posthash(
                path,
                {
                    ("Pack_1", "A_to_B", "sample-001"),
                    ("Pack_1", "A_to_B", "sample-002"),
                },
            )

            self.assertEqual(labels[("Pack_1", "A_to_B", "sample-001")], CLASS_NAMES.index("air"))
            self.assertEqual(labels[("Pack_1", "A_to_B", "sample-002")], CLASS_NAMES.index("Analyte_2"))

    def test_posthash_label_reader_fails_on_missing_or_unknown_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval_ids.csv"
            self.write_csv(
                path,
                ["split", "repeat", "pack", "direction", "sample_id", "eval_cohort_id", "class"],
                [
                    {
                        "split": "evaluation",
                        "repeat": "0",
                        "pack": "Pack_1",
                        "direction": "A_to_B",
                        "sample_id": "sample-001",
                        "eval_cohort_id": "cohort-1",
                        "class": "air",
                    }
                ],
            )

            with self.assertRaisesRegex(RuntimeError, "Missing 1 target labels"):
                read_eval_labels_posthash(
                    path,
                    {
                        ("Pack_1", "A_to_B", "sample-001"),
                        ("Pack_1", "A_to_B", "sample-002"),
                    },
                )

            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["split", "repeat", "pack", "direction", "sample_id", "eval_cohort_id", "class"],
                )
                writer.writeheader()
                writer.writerow({
                    "split": "evaluation",
                    "repeat": "0",
                    "pack": "Pack_1",
                    "direction": "A_to_B",
                    "sample_id": "sample-001",
                    "eval_cohort_id": "cohort-1",
                    "class": "not-an-official-class",
                })

            with self.assertRaisesRegex(RuntimeError, "Unknown target class"):
                read_eval_labels_posthash(
                    path,
                    {("Pack_1", "A_to_B", "sample-001")},
                )


if __name__ == "__main__":
    unittest.main()
