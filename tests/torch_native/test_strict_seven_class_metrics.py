from __future__ import annotations

import unittest

from src.torch_native.contracts import CLASS_COUNT, encode_labels, pack_class_order
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.strict_seven_class_metrics import compute_strict_seven_class_metrics


class TestStrictSevenClassMetricContract(unittest.TestCase):
    def setUp(self) -> None:
        self.pack = "Pack_1"
        self.direction = "A_to_B"
        self.order = pack_class_order(self.pack)

    def test_all_seven_classes_present_is_valid(self) -> None:
        y_true = [label for label in self.order for _ in range(2)]
        result = compute_strict_seven_class_metrics(
            y_true, list(y_true), pack=self.pack, direction=self.direction,
            class_order=self.order,
        )
        self.assertEqual(result.status, "VALID")
        self.assertEqual(result.balanced_accuracy, 1.0)
        self.assertEqual(tuple(label for label, _ in result.support_by_class), self.order)
        self.assertEqual(tuple(count for _, count in result.support_by_class), (2,) * CLASS_COUNT)
        self.assertEqual(len(result.confusion_matrix or ()), CLASS_COUNT)

    def test_missing_air_returns_invalid_without_numeric_bacc(self) -> None:
        y_true = list(self.order[1:])
        result = compute_strict_seven_class_metrics(
            y_true, y_true, pack=self.pack, direction=self.direction,
            class_order=self.order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)
        self.assertEqual(dict(result.support_by_class)[self.order[0]], 0)
        self.assertIn(self.order[0], result.invalid_reasons[-1])

    def test_missing_one_analyte_returns_invalid(self) -> None:
        y_true = [label for index, label in enumerate(self.order) if index != 4]
        result = compute_strict_seven_class_metrics(
            y_true, y_true, pack=self.pack, direction=self.direction,
            class_order=self.order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)
        self.assertEqual(dict(result.support_by_class)[self.order[4]], 0)
        self.assertIsNotNone(result.confusion_matrix)

    def test_multiple_missing_classes_return_invalid(self) -> None:
        y_true = [self.order[0], self.order[3], self.order[0]]
        result = compute_strict_seven_class_metrics(
            y_true, y_true, pack=self.pack, direction="B_to_A",
            class_order=self.order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)
        missing = [label for label, count in result.support_by_class if count == 0]
        self.assertEqual(missing, [self.order[1], self.order[2], self.order[4], self.order[5], self.order[6]])

    def test_zero_support_is_explicit_in_support_and_recall(self) -> None:
        y_true = [label for label in self.order if label != self.order[6]]
        result = compute_strict_seven_class_metrics(
            y_true, y_true, pack=self.pack, direction=self.direction,
            class_order=self.order,
        )
        self.assertEqual(dict(result.support_by_class)[self.order[6]], 0)
        self.assertIsNone(dict(result.per_class_recall)[self.order[6]])
        self.assertIsNone(result.balanced_accuracy)
        self.assertIsNotNone(result.confusion_matrix)

    def test_wrong_class_ordering_returns_invalid(self) -> None:
        wrong_order = (self.order[1], self.order[0], *self.order[2:])
        y_true = list(self.order)
        result = compute_strict_seven_class_metrics(
            y_true, y_true, pack=self.pack, direction=self.direction,
            class_order=wrong_order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)
        self.assertTrue(any("class_order" in reason for reason in result.invalid_reasons))

    def test_foreign_pack_local_labels_do_not_alias_by_analyte_suffix(self) -> None:
        foreign_order = pack_class_order("Pack_2")
        foreign_labels = list(foreign_order)
        result = compute_strict_seven_class_metrics(
            foreign_labels, foreign_labels, pack=self.pack, direction=self.direction,
            class_order=self.order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)
        self.assertTrue(any("outside Pack_1" in reason for reason in result.invalid_reasons))
        self.assertEqual(tuple(count for _, count in result.support_by_class), (0,) * CLASS_COUNT)
        self.assertIsNone(result.confusion_matrix)

    def test_mixed_pack_local_labels_are_rejected(self) -> None:
        foreign_order = pack_class_order("Pack_2")
        labels = list(self.order)
        labels[-1] = foreign_order[-1]
        result = compute_strict_seven_class_metrics(
            labels, labels, pack=self.pack, direction=self.direction,
            class_order=self.order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)
        self.assertIsNone(result.confusion_matrix)

    def test_valid_result_matches_canonical_torch_scorer_exactly(self) -> None:
        y_true = [label for label in self.order for _ in range(3)]
        y_pred = [
            self.order[0], self.order[1], self.order[0],
            self.order[1], self.order[1], self.order[2],
            self.order[2], self.order[3], self.order[2],
            self.order[3], self.order[4], self.order[3],
            self.order[4], self.order[5], self.order[4],
            self.order[5], self.order[6], self.order[5],
            self.order[6], self.order[0], self.order[6],
        ]
        result = compute_strict_seven_class_metrics(
            y_true, y_pred, pack=self.pack, direction="B_to_A",
            class_order=self.order,
        )
        canonical = compute_classification_metrics(
            encode_labels(y_true, self.order),
            encode_labels(y_pred, self.order),
            class_count=CLASS_COUNT,
            require_all_true_classes=True,
        )
        self.assertEqual(result.status, "VALID")
        self.assertEqual(result.balanced_accuracy, float(canonical.balanced_accuracy.item()))
        self.assertEqual(
            result.confusion_matrix,
            tuple(tuple(int(value) for value in row) for row in canonical.confusion_matrix.tolist()),
        )
        self.assertEqual(
            dict(result.per_class_recall),
            {
                label: float(canonical.per_class_recall[index].item())
                for index, label in enumerate(self.order)
            },
        )

    def test_direction_is_required_and_explicit(self) -> None:
        y_true = list(self.order)
        result = compute_strict_seven_class_metrics(
            y_true, y_true, pack=self.pack, direction="both",
            class_order=self.order,
        )
        self.assertEqual(result.status, "INVALID")
        self.assertIsNone(result.balanced_accuracy)


if __name__ == "__main__":
    unittest.main()