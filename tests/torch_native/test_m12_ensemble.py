from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_m12_ensemble import (  # noqa: E402
    build_complete_oof_scores,
    build_sample_audit_rows,
    class_metrics,
    hard_prediction_selector_oracle,
    hard_vote,
    nested_date_temperature_calibration,
    simple_class,
    soft_vote,
    unique_index,
    validate_probability_matrix,
)


class TestM12Ensemble(unittest.TestCase):
    @staticmethod
    def _three_date_source():
        rows = []
        labels = []
        dates = []
        for date_index in range(3):
            for class_index in range(7):
                rows.append([
                    class_index * 1.7 + date_index * 0.13,
                    (class_index % 3) * 0.8 - date_index * 0.21,
                    class_index * class_index * 0.04 + date_index * 0.07,
                ])
                labels.append(class_index)
                dates.append(f"2026-12-{20 + date_index}")
        return np.asarray(rows, dtype=np.float64), np.asarray(labels), np.asarray(dates)

    def test_simple_class_and_class_metrics(self) -> None:
        self.assertEqual(simple_class("Pack_2::Analyte_5"), "Analyte_5")
        y_true = [0, 1, 2, 3, 4, 5, 6]
        y_pred = [0, 1, 2, 3, 4, 5, 0]
        result = class_metrics(np.asarray(y_true), np.asarray(y_pred))
        self.assertEqual(len(result["per_class_recall"]), 7)
        self.assertAlmostEqual(result["per_class_recall"][6], 0.0)
        self.assertEqual(sum(result["support"]), 7)

    def test_hard_vote_majority_and_tie_priority(self) -> None:
        preds = {
            "M0": [1, 1, 2, 3],
            "M7": [1, 2, 2, 4],
            "M10": [2, 2, 3, 5],
        }
        all_three = hard_vote(preds, ("M0", "M7", "M10"))
        self.assertEqual(list(all_three), [1, 2, 2, 3])
        pair = hard_vote(preds, ("M7", "M10"))
        self.assertEqual(list(pair), [2, 2, 3, 5])
        m0_m10 = hard_vote(preds, ("M0", "M10"))
        self.assertEqual(list(m0_m10), [1, 1, 2, 3])

    def test_soft_vote_equal_weight_and_one_hot_m7(self) -> None:
        probs = {
            "M0": [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
            "M7": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "M10": [[0.6, 0.3, 0.1], [0.2, 0.1, 0.7]],
        }
        self.assertEqual(list(soft_vote(probs, ("M0", "M10"))), [0, 2])
        self.assertEqual(list(soft_vote(probs, ("M0", "M7", "M10"))), [1, 2])
        self.assertEqual(list(soft_vote(probs, ("M7",))), [1, 2])

    def test_soft_vote_rejects_non_normalized_probabilities(self) -> None:
        probs = {
            "M0": [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
            "M10": [[0.6, 0.3, 0.1], [0.2, 0.1, 0.7]],
        }
        scaled = {name: [[10.0 * v for v in row] for row in rows] for name, rows in probs.items()}
        # The validator deliberately rejects non-normalized probabilities.
        with self.assertRaises(ValueError):
            soft_vote(scaled, ("M0", "M10"))

    def test_probability_matrix_rejects_bad_rows(self) -> None:
        good = validate_probability_matrix(np.asarray([[0.2, 0.8]]), expected_rows=1, expected_classes=2)
        self.assertEqual(good.shape, (1, 2))
        with self.assertRaises(ValueError):
            validate_probability_matrix(np.asarray([[0.2, 0.7]]))
        with self.assertRaises(ValueError):
            validate_probability_matrix(np.asarray([[0.2, np.nan]]))
        with self.assertRaises(ValueError):
            validate_probability_matrix(np.asarray([[0.2, -0.1, 0.9]]))

    def test_unique_index_rejects_duplicate_keys(self) -> None:
        rows = [
            {"pack": "Pack_1", "sample_id": "s1"},
            {"pack": "Pack_1", "sample_id": "s2"},
        ]
        indexed = unique_index(rows, ("pack", "sample_id"), "fixture")
        self.assertEqual(len(indexed), 2)
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            unique_index(rows + [rows[0]], ("pack", "sample_id"), "fixture")

    def test_date_oof_scores_cover_every_source_row_once(self) -> None:
        x, y, dates = self._three_date_source()
        scores, coverage = build_complete_oof_scores(x, y, dates, dates.tolist())
        self.assertEqual(scores.shape, (21, 7))
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(coverage["status"], "complete")
        self.assertEqual(coverage["coverage_min"], 1)
        self.assertEqual(coverage["coverage_max"], 1)
        self.assertEqual(coverage["source_dates"], 3)

    def test_date_oof_rejects_missing_fold_date(self) -> None:
        x, y, dates = self._three_date_source()
        with self.assertRaisesRegex(ValueError, "do not cover source dates"):
            build_complete_oof_scores(x, y, dates, ["2026-12-20", "2026-12-21"])

    def test_date_oof_rejects_fold_without_all_training_classes(self) -> None:
        x, y, dates = self._three_date_source()
        # Class 6 appears only on the first date, so holding that date out
        # leaves no class-6 examples in the source training fold.
        keep = ~((dates == "2026-12-21") & (y == 6))
        x, y, dates = x[keep], y[keep], dates[keep]
        # Keep class 6 globally present but only on the first source date.
        keep = ~((dates == "2026-12-22") & (y == 6))
        x, y, dates = x[keep], y[keep], dates[keep]
        with self.assertRaisesRegex(ValueError, "leaves classes absent"):
            build_complete_oof_scores(x, y, dates, dates.tolist())

    def test_nested_date_calibration_is_outer_date_held_out(self) -> None:
        x, y, dates = self._three_date_source()
        result = nested_date_temperature_calibration(x, y, dates)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["coverage"], len(y))
        self.assertEqual(result["n_dates"], 3)
        self.assertTrue(np.isfinite(result["ece"]))
        self.assertEqual(len(result["outer_temperatures"]), 3)

    def test_nested_date_calibration_reports_insufficient_dates(self) -> None:
        x, y, dates = self._three_date_source()
        keep = dates != "2026-12-22"
        result = nested_date_temperature_calibration(x[keep], y[keep], dates[keep])
        self.assertEqual(result["status"], "not_estimable")
        self.assertIn("at least 3 dates", result["reason"])

    def test_hard_prediction_selector_is_scoped_to_existing_argmax_outputs(self) -> None:
        labels = np.asarray([2, 1, 3])
        predictions = {
            "M0": np.asarray([0, 0, 0]),
            "M7": np.asarray([2, 0, 1]),
            "M10": np.asarray([1, 1, 2]),
        }
        oracle = hard_prediction_selector_oracle(labels, predictions)
        self.assertEqual(oracle.tolist(), [2, 1, 0])
        # Row 2 has all experts wrong; fallback is the first-priority expert.
        self.assertEqual(int(oracle[2]), int(predictions["M0"][2]))

    def test_soft_average_can_correct_a_class_absent_from_all_hard_argmax_outputs(self) -> None:
        labels = np.asarray([1])
        predictions = {
            "M0": np.asarray([0]),
            "M10": np.asarray([2]),
        }
        probabilities = {
            "M0": np.asarray([[0.40, 0.35, 0.25]]),
            "M10": np.asarray([[0.25, 0.35, 0.40]]),
        }
        hard_selector = hard_prediction_selector_oracle(labels, predictions, priority=("M0", "M10"))
        soft_prediction = soft_vote(probabilities, ("M0", "M10"))
        self.assertEqual(hard_selector.tolist(), [0])
        self.assertEqual(soft_prediction.tolist(), [1])
        self.assertNotEqual(int(hard_selector[0]), int(labels[0]))
        self.assertEqual(int(soft_prediction[0]), int(labels[0]))

    def test_sample_audit_contains_ids_predictions_and_only_real_probabilities(self) -> None:
        ids = [f"sample-{i}" for i in range(7)]
        labels = np.arange(7, dtype=int)
        predictions = {
            "M0": labels.copy(),
            "M7": np.roll(labels, 1),
            "M10": np.roll(labels, 2),
        }
        probabilities = {
            "M0": np.eye(7),
            "M7": np.eye(7)[predictions["M7"]],
            "M10": np.eye(7),
            "M10_raw": np.eye(7),
        }
        rows = build_sample_audit_rows("Pack_1", "A_to_B", ids, labels, predictions, probabilities)
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["sample_id"], "sample-0")
        self.assertEqual(rows[0]["M0_correct"], 1)
        self.assertEqual(rows[0]["M7_probability_status"], "unavailable_not_saved")
        self.assertIn("M0_p_air", rows[0])
        self.assertIn("M10_p_Analyte_6", rows[0])
        self.assertIn("M10_raw_p_Analyte_6", rows[0])
        self.assertNotIn("M7_p_air", rows[0])
        self.assertIn("hard_M0+M10_predicted_class", rows[0])
        self.assertIn("soft_M0+M10_predicted_class", rows[0])


if __name__ == "__main__":
    unittest.main()
