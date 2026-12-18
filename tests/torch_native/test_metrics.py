from __future__ import annotations

import unittest

import torch

from src.torch_native.metrics import (
    build_confusion_matrix,
    compute_classification_metrics,
)


class TestTorchMetrics(unittest.TestCase):
    def test_confusion_matrix_orientation_and_metrics(self) -> None:
        y_true = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
        y_pred = torch.tensor([0, 1, 0, 0, 2, 2], dtype=torch.int64)

        result = compute_classification_metrics(y_true, y_pred, class_count=3)

        expected = torch.tensor(
            [[2, 0, 0], [0, 1, 1], [1, 0, 1]],
            dtype=torch.int64,
        )
        self.assertTrue(torch.equal(result.confusion_matrix, expected))
        self.assertAlmostEqual(float(result.balanced_accuracy.item()), 2.0 / 3.0, places=8)
        self.assertAlmostEqual(float(result.recall_macro.item()), 2.0 / 3.0, places=8)
        expected_precision = (2.0 / 3.0 + 1.0 + 0.5) / 3.0
        self.assertAlmostEqual(
            float(result.precision_macro.item()),
            expected_precision,
            places=8,
        )
        self.assertEqual(int(result.confusion_matrix.sum().item()), y_true.numel())

    def test_class_with_no_predictions_gets_zero_precision(self) -> None:
        y_true = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
        y_pred = torch.zeros(6, dtype=torch.int64)
        result = compute_classification_metrics(y_true, y_pred, class_count=3)
        self.assertEqual(float(result.per_class_precision[1].item()), 0.0)
        self.assertEqual(float(result.per_class_precision[2].item()), 0.0)
        self.assertAlmostEqual(float(result.balanced_accuracy.item()), 1.0 / 3.0, places=8)

    def test_missing_true_class_is_rejected_by_default(self) -> None:
        y_true = torch.tensor([0, 1, 0], dtype=torch.int64)
        y_pred = torch.tensor([0, 1, 1], dtype=torch.int64)
        with self.assertRaises(ValueError):
            compute_classification_metrics(y_true, y_pred, class_count=3)

        diagnostic = compute_classification_metrics(
            y_true,
            y_pred,
            class_count=3,
            require_all_true_classes=False,
        )
        self.assertTrue(torch.isfinite(diagnostic.balanced_accuracy))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
    def test_confusion_matrix_cuda_with_deterministic_algorithms(self) -> None:
        y_true = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64, device="cuda")
        y_pred = torch.tensor([0, 1, 0, 0, 2, 2], dtype=torch.int64, device="cuda")
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            result = compute_classification_metrics(y_true, y_pred, class_count=3)
            self.assertEqual(result.confusion_matrix.device.type, "cuda")
            self.assertAlmostEqual(float(result.balanced_accuracy.item()), 2.0 / 3.0, places=8)
        finally:
            torch.use_deterministic_algorithms(previous)

    def test_shape_range_and_device_contracts(self) -> None:
        with self.assertRaises(ValueError):
            build_confusion_matrix(
                torch.tensor([0, 1], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
                class_count=2,
            )
        with self.assertRaises(ValueError):
            build_confusion_matrix(
                torch.tensor([0, 3], dtype=torch.int64),
                torch.tensor([0, 1], dtype=torch.int64),
                class_count=3,
            )


if __name__ == "__main__":
    unittest.main()
