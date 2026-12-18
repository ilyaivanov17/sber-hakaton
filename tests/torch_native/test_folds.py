from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.torch_native.contracts import CLASS_NAMES
from src.torch_native.folds import FOLD_ASSIGNMENT_FIELDS, FoldPlan, read_fold_assignments


class TestTorchFoldPlans(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.manifest_rows = self._make_manifest_rows()
        self.assignment_rows = self._make_assignment_rows(self.manifest_rows)
        self.assignment_path = self.root / "fold_assignments.csv"
        self._write_assignments(self.assignment_rows)

    @staticmethod
    def _make_manifest_rows() -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for measurement_date in ("2026-10-19", "2026-10-20"):
            for class_index, class_name in enumerate(CLASS_NAMES, start=1):
                sample_id = f"{measurement_date}-class-{class_index}"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": "Pack_1",
                        "class_label": f"Pack_1::{class_name}",
                        "measurement_date": measurement_date,
                        "feature_file_A": f"cache/{sample_id}__A.pt",
                        "feature_file_B": f"cache/{sample_id}__B.pt",
                        "preprocessing_version": "synthetic-v1",
                        "status": "ok",
                    }
                )
        return rows

    @staticmethod
    def _make_assignment_rows(
        manifest_rows: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        dates = sorted({row["measurement_date"] for row in manifest_rows})
        for test_date in dates:
            fold_id = f"Pack_1_leave_date_{test_date}"
            for sample in manifest_rows:
                rows.append(
                    {
                        "fold_id": fold_id,
                        "pack": "Pack_1",
                        "test_date": test_date,
                        "sample_id": sample["sample_id"],
                        "class_label": sample["class_label"],
                        "split": (
                            "TEST"
                            if sample["measurement_date"] == test_date
                            else "TRAIN"
                        ),
                    }
                )
        return rows

    def _write_assignments(
        self,
        rows: list[dict[str, str]],
        fieldnames: tuple[str, ...] = FOLD_ASSIGNMENT_FIELDS,
    ) -> None:
        with self.assignment_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def test_reads_date_folds_and_keeps_train_labels_aligned(self) -> None:
        plans = read_fold_assignments(self.assignment_path, self.manifest_rows)

        self.assertEqual(len(plans), 2)
        for plan in plans:
            self.assertIsInstance(plan, FoldPlan)
            self.assertEqual(plan.pack, "Pack_1")
            self.assertEqual(len(plan.train_sample_ids), len(CLASS_NAMES))
            self.assertEqual(len(plan.train_class_labels), len(CLASS_NAMES))
            self.assertEqual(len(plan.test_sample_ids), len(CLASS_NAMES))
            self.assertEqual(set(plan.train_class_labels), {f"Pack_1::{name}" for name in CLASS_NAMES})
            self.assertTrue(
                set(plan.train_sample_ids).isdisjoint(plan.test_sample_ids)
            )
            self.assertEqual(
                tuple(sorted(plan.train_sample_ids)),
                plan.train_sample_ids,
            )
            self.assertEqual(
                tuple(sorted(plan.test_sample_ids)),
                plan.test_sample_ids,
            )

    def test_test_labels_are_ignored_and_not_exposed(self) -> None:
        poisoned = [dict(row) for row in self.assignment_rows]
        for row in poisoned:
            if row["split"] == "TEST":
                row["class_label"] = "DO_NOT_USE_TEST_LABEL"
        self._write_assignments(poisoned)

        plans = read_fold_assignments(self.assignment_path, self.manifest_rows)

        self.assertEqual(len(plans), 2)
        self.assertNotIn("test_class_labels", FoldPlan.__dataclass_fields__)
        self.assertFalse(
            any("DO_NOT_USE" in label for plan in plans for label in plan.train_class_labels)
        )

    def test_rejects_duplicate_sample_within_fold(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows.append(dict(rows[0]))
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_assignment_for_unknown_sample(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows[0]["sample_id"] = "not-in-feature-manifest"
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "absent from the feature manifest"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_pack_mismatch(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows[0]["pack"] = "Pack_2"
        rows[0]["fold_id"] = f"Pack_2_leave_date_{rows[0]['test_date']}"
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "Pack mismatch"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_split_that_disagrees_with_measurement_date(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows[0]["split"] = "TRAIN" if rows[0]["split"] == "TEST" else "TEST"
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "must be"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_inconsistent_fold_id(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows[0]["fold_id"] = "wrong-fold-id"
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "fold_id must be"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_incomplete_pack_cohort_in_a_fold(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows = [
            row
            for row in rows
            if not (
                row["fold_id"] == "Pack_1_leave_date_2026-10-19"
                and row["sample_id"] == "2026-10-20-class-7"
            )
        ]
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "does not cover the same Pack cohort"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_train_assignment_class_label_mismatch(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        train_row = next(row for row in rows if row["split"] == "TRAIN")
        train_row["class_label"] = "Pack_1::Analyte_wrong"
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "TRAIN class_label mismatch"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_train_partition_missing_a_class(self) -> None:
        manifest_rows = [dict(row) for row in self.manifest_rows]
        sample_id = "2026-10-20-class-7"
        manifest_row = next(row for row in manifest_rows if row["sample_id"] == sample_id)
        manifest_row["class_label"] = "Pack_1::Analyte_1"
        for row in self.assignment_rows:
            if row["sample_id"] == sample_id and row["split"] == "TRAIN":
                row["class_label"] = "Pack_1::Analyte_1"
        self._write_assignments(self.assignment_rows)

        with self.assertRaisesRegex(ValueError, "TRAIN class coverage mismatch"):
            read_fold_assignments(self.assignment_path, manifest_rows)

    def test_rejects_missing_required_columns(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        fieldnames = tuple(field for field in FOLD_ASSIGNMENT_FIELDS if field != "test_date")
        self._write_assignments(rows, fieldnames=fieldnames)

        with self.assertRaisesRegex(ValueError, "missing columns"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)

    def test_rejects_non_iso_test_date(self) -> None:
        rows = [dict(row) for row in self.assignment_rows]
        rows[0]["test_date"] = "19-10-2026"
        self._write_assignments(rows)

        with self.assertRaisesRegex(ValueError, "invalid test_date"):
            read_fold_assignments(self.assignment_path, self.manifest_rows)


if __name__ == "__main__":
    unittest.main()
