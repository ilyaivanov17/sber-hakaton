from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.run_exp026_pack_local_same_sensor_control import (
    DIRECTIONS,
    EXPERIMENT_ID,
    make_run_id,
    read_outer_folds,
)


class TestEXP025OuterFoldReader(unittest.TestCase):
    def _write_two_date_fixture(self, path: Path) -> None:
        classes = (
            "air",
            "Analyte_1",
            "Analyte_2",
            "Analyte_3",
            "Analyte_4",
            "Analyte_5",
            "Analyte_6",
        )
        rows = []
        first_ids = [f"Pack_1__{name}__20261006_{i:06d}" for i, name in enumerate(classes)]
        second_ids = [f"Pack_1__{name}__20261007_{i:06d}" for i, name in enumerate(classes)]
        for fold_date, train_ids, test_ids in (
            ("2026-10-06", second_ids, first_ids),
            ("2026-10-07", first_ids, second_ids),
        ):
            fold_id = f"Pack_1_leave_date_{fold_date}"
            for index, sample_id in enumerate(train_ids):
                label = f"Pack_1::{classes[index]}"
                rows.append({
                    "fold_id": fold_id,
                    "pack": "Pack_1",
                    "test_date": fold_date,
                    "sample_id": sample_id,
                    "class_label": label,
                    "split": "TRAIN",
                })
            for sample_id in test_ids:
                rows.append({
                    "fold_id": fold_id,
                    "pack": "Pack_1",
                    "test_date": fold_date,
                    "sample_id": sample_id,
                    # This deliberately invalid value must be ignored for TEST.
                    "class_label": "__FORBIDDEN_TEST_LABEL_SENTINEL__",
                    "split": "TEST",
                })
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("fold_id", "pack", "test_date", "sample_id", "class_label", "split"),
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_test_class_label_is_not_used_and_train_labels_remain_pack_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fold_assignments.csv"
            self._write_two_date_fixture(path)

            plans = read_outer_folds(path)

        self.assertEqual(len(plans), 2)
        for plan in plans:
            self.assertEqual(len(plan.train_ids), 7)
            self.assertEqual(len(plan.test_ids), 7)
            self.assertTrue(all(label.startswith("Pack_1::") for label in plan.train_labels))
            self.assertEqual(set(plan.train_labels), {
                "Pack_1::air",
                "Pack_1::Analyte_1",
                "Pack_1::Analyte_2",
                "Pack_1::Analyte_3",
                "Pack_1::Analyte_4",
                "Pack_1::Analyte_5",
                "Pack_1::Analyte_6",
            })
            self.assertNotIn("__FORBIDDEN_TEST_LABEL_SENTINEL__", plan.train_labels)

    def test_experiment_identity_and_run_ids_are_stable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fold_assignments.csv"
            self._write_two_date_fixture(path)
            plan = read_outer_folds(path)[0]

        run_id = make_run_id(plan, "A_to_A", 42)
        self.assertEqual(
            EXPERIMENT_ID,
            "exp026_pack_local_same_sensor_date_holdout_pt005_v1",
        )
        self.assertEqual(run_id, "Pack_1__2026-10-06__A_to_A__seed42")
        self.assertNotIn("/", run_id)
        self.assertNotIn("\\", run_id)
        self.assertEqual(DIRECTIONS, (("A", "A", "A_to_A"), ("B", "B", "B_to_B")))


if __name__ == "__main__":
    unittest.main()
