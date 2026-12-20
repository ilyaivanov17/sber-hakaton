from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts import mox_exp012_pytorch as exp


class Exp012PyTorchTests(unittest.TestCase):
    def test_measurement_date_from_sample_id(self):
        value = "Pack_1__Analyte_2__20261006_121046"
        self.assertEqual(exp.measurement_date_from_id(value), "2026-10-06")

    def test_date_group_splits_are_disjoint(self):
        ids = [
            f"Pack_1__Analyte_{class_id}__{date}_120000"
            for date in ("20261006", "20261007", "20261008")
            for class_id in range(1, 7)
        ]
        splits, n_dates = exp.date_group_splits(ids)
        self.assertEqual(n_dates, 3)
        self.assertEqual(len(splits), 3)
        for train_idx, valid_idx in splits:
            train_dates = {exp.measurement_date_from_id(ids[int(i)]) for i in train_idx}
            valid_dates = {exp.measurement_date_from_id(ids[int(i)]) for i in valid_idx}
            self.assertTrue(train_dates.isdisjoint(valid_dates))
            self.assertEqual(len(valid_dates), 1)

    def test_one_date_disables_inner_cv(self):
        ids = [
            f"Pack_1__Analyte_{class_id}__20261006_120000"
            for class_id in range(1, 7)
        ]
        splits, n_dates = exp.date_group_splits(ids)
        self.assertEqual(n_dates, 1)
        self.assertEqual(splits, [])

    def test_normalizer_uses_only_valid_source_train_values(self):
        train = np.zeros((2, 36, 100), dtype=np.float32)
        train[:, 17, :80] = 1.0
        train[:, 35, :60] = 1.0
        for row in exp.SIGNAL_ROWS:
            train[:, row, :] = 2.0
        train[:, 0, 80:] = 999.0
        means, scales = exp.fit_normalizer(train)
        self.assertAlmostEqual(float(means[0]), 2.0, places=6)
        self.assertAlmostEqual(float(scales[0]), 1.0, places=6)

        target = np.full((1, 36, 100), 100.0, dtype=np.float32)
        target[:, 17, :80] = 1.0
        target[:, 17, 80:] = 0.0
        target[:, 35, :60] = 1.0
        target[:, 35, 60:] = 0.0
        normalized = exp.apply_normalizer(target, means, scales)

        # Invalid signal positions must be zero after normalization.
        self.assertTrue(np.all(normalized[:, 0, 80:] == 0.0))
        self.assertTrue(np.all(normalized[:, 18, 60:] == 0.0))
        # Valid target values are transformed with source-only stats, not refit.
        self.assertTrue(np.all(normalized[:, 0, :80] == 98.0))
        self.assertTrue(np.all(normalized[:, 18, :60] == 98.0))
        # Masks remain binary and are not standardized.
        self.assertTrue(np.array_equal(normalized[:, 17, :], target[:, 17, :]))
        self.assertTrue(np.array_equal(normalized[:, 35, :], target[:, 35, :]))

    def test_normalizer_rejects_empty_source_training(self):
        with self.assertRaises(ValueError):
            exp.fit_normalizer(np.empty((0, 36, 100), dtype=np.float32))

    def test_feature_tensor_validates_shape_and_binary_masks(self):
        tensor = np.zeros((36, 100), dtype=np.float32)
        tensor[17, :50] = 1.0
        tensor[35, :40] = 1.0
        exp.validate_feature_tensor(tensor, "sample", "A")
        tensor[17, 0] = 0.5
        with self.assertRaises(ValueError):
            exp.validate_feature_tensor(tensor, "sample", "A")

    def test_loader_reads_only_requested_sensor_from_paired_npz(self):
        valid_a = np.zeros((36, 100), dtype=np.float32)
        valid_a[17, :30] = 1.0
        valid_a[35, :25] = 1.0
        invalid_b = np.zeros((1,), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "paired.npz"
            np.savez_compressed(archive, X_A=valid_a, X_B=invalid_b)
            loaded = exp.load_feature_tensor(Path(directory), "paired.npz", "sample", "A")
            self.assertEqual(loaded.shape, (36, 100))
            with self.assertRaises(ValueError):
                exp.load_feature_tensor(Path(directory), "paired.npz", "sample", "B")

    def test_mlp_preserves_expected_input_output_contract(self):
        model = exp.MLPClassifier(dropout=0.2)
        inputs = torch.zeros((3, 36, 100), dtype=torch.float32)
        outputs = model(inputs)
        self.assertEqual(tuple(outputs.shape), (3, 6))
        with self.assertRaises(ValueError):
            model(torch.zeros((3, 35, 100), dtype=torch.float32))

    def test_macro_metrics_and_confusion_matrix(self):
        y_true = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int64)
        y_pred = np.asarray([0, 1, 0, 0, 2, 2], dtype=np.int64)
        ba, precision, recall, matrix = exp.macro_metrics(y_true, y_pred, 3)
        self.assertAlmostEqual(ba, 2.0 / 3.0)
        self.assertAlmostEqual(recall, 2.0 / 3.0)
        self.assertAlmostEqual(precision, (2.0 / 3.0 + 1.0 + 0.5) / 3.0)
        self.assertEqual(int(matrix.sum()), len(y_true))
        self.assertEqual(matrix.shape, (3, 3))

    def test_inner_tune_declares_fallback_for_single_date(self):
        ids = [
            f"Pack_1__Analyte_{class_id}__20261006_120000"
            for class_id in range(1, 7)
        ]
        x = np.zeros((6, 36, 100), dtype=np.float32)
        y = np.arange(6, dtype=np.int64)
        classes = [f"Pack_1::Analyte_{i}" for i in range(1, 7)]
        result = exp.inner_tune(
            ids, x, y, classes, torch.device("cpu"),
            seed=42, max_epochs=3, patience=1, batch_size=4,
        )
        self.assertEqual(result["status"], "fallback_fewer_than_two_train_dates")
        self.assertEqual(result["config"]["name"], "mlp_dropout_020")
        self.assertEqual(result["epochs"], 3)
        self.assertEqual(result["n_inner_folds"], 0)


if __name__ == "__main__":
    unittest.main()
