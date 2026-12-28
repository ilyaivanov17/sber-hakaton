from __future__ import annotations

import unittest

import torch

from scripts.run_exp025_pt005_pack_local_source_cv import (
    EXP025Error,
    aggregate_results,
    metric_payload,
)


class TestEXP025PackLocalSourceCV(unittest.TestCase):
    def _fixture(self):
        sample_ids = [f"Pack_1__class_{index}" for index in range(7)]
        labels = list(range(7))
        metrics = metric_payload(
            torch.tensor(labels, dtype=torch.int64),
            torch.tensor(labels, dtype=torch.int64),
        )
        prediction = {
            "sample_ids": list(sample_ids),
            "true_labels": labels,
            "predicted_labels": labels,
            "metrics": metrics,
        }
        fit = {
            "pack": "Pack_1",
            "fold_id": "Pack_1_leave_date_2026-10-06",
            "test_date": "2026-10-06",
            "train_sensor": "A",
            "seed": 42,
            "predictions_by_eval_sensor": {
                "A": prediction,
                "B": prediction,
            },
        }
        preflight = {
            "folds": [{
                "pack": "Pack_1",
                "outer_test_paired_ready_ids": list(sample_ids),
            }]
        }
        return fit, preflight, sample_ids

    def test_metric_payload_reports_all_seven_classes(self) -> None:
        labels = torch.arange(7, dtype=torch.int64)
        result = metric_payload(labels, labels)
        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["class_support"], [1] * 7)
        self.assertEqual(len(result["confusion_matrix"]), 7)
        self.assertTrue(all(len(row) == 7 for row in result["confusion_matrix"]))

    def test_aggregate_results_keeps_same_and_cross_sensor_controls(self) -> None:
        fit, preflight, sample_ids = self._fixture()
        result = aggregate_results([fit], preflight)

        self.assertEqual(result["experiment"], "EXP-025")
        self.assertEqual(result["run_status"], "complete")
        self.assertEqual(result["target_access"], "none")
        self.assertEqual(result["completed_fits"], 1)
        self.assertEqual(result["oof_prediction_sets"], 2)
        self.assertEqual(len(result["aggregate_oof_rows"]), 2)
        by_mode = {row["mode"]: row for row in result["aggregate_oof_rows"]}
        self.assertEqual(set(by_mode), {"same_sensor", "cross_sensor"})
        self.assertEqual(by_mode["same_sensor"]["oof_sample_count"], len(sample_ids))
        self.assertEqual(by_mode["cross_sensor"]["oof_sample_count"], len(sample_ids))
        self.assertEqual(by_mode["same_sensor"]["balanced_accuracy"], 1.0)
        self.assertEqual(by_mode["cross_sensor"]["balanced_accuracy"], 1.0)
        self.assertIn("not Target BACC", result["interpretation_guard"])

    def test_aggregate_results_rejects_duplicate_oof_ids(self) -> None:
        fit, preflight, _ = self._fixture()
        with self.assertRaises(EXP025Error):
            aggregate_results([fit, fit], preflight)

    def test_aggregate_results_rejects_incomplete_oof_coverage(self) -> None:
        fit, preflight, _ = self._fixture()
        preflight["folds"][0]["outer_test_paired_ready_ids"].append("unexpected-id")
        with self.assertRaises(EXP025Error):
            aggregate_results([fit], preflight)


if __name__ == "__main__":
    unittest.main()
