from __future__ import annotations

import inspect
import math
import unittest

import torch

from src.torch_native.m9_uda import (
    MLPFeatureClassifier,
    UDAConfig,
    coral_loss,
    gradient_reverse,
    m2_align_eval,
    select_label_free_calibration,
    train_coral,
    train_dann,
    train_mmd,
    validate_uda_split,
)
from src.torch_native.model import MLPClassifier
from src.torch_native.normalization import NormalizerState


class TestM9Protocol(unittest.TestCase):
    def test_label_free_calibration_is_deterministic_and_disjoint(self) -> None:
        ids = [f"sample_{i}" for i in range(30)]
        keys = [f"2026-10-{(i % 3) + 1:02d}|12:{i:02d}:00" for i in range(30)]
        calibration_a, evaluation_a = select_label_free_calibration(ids, keys, calibration_size=10)
        calibration_b, evaluation_b = select_label_free_calibration(ids, keys, calibration_size=10)
        self.assertEqual(calibration_a, calibration_b)
        self.assertEqual(evaluation_a, evaluation_b)
        validate_uda_split(calibration_a, evaluation_a)
        self.assertEqual(len(calibration_a), 10)
        self.assertEqual(len(evaluation_a), 20)
        self.assertEqual(set(calibration_a) & set(evaluation_a), set())
        self.assertEqual(set(calibration_a) | set(evaluation_a), set(ids))

    def test_selection_does_not_depend_on_labels(self) -> None:
        ids = [f"sample_{i}" for i in range(20)]
        keys = [f"2026-10-01|12:{i:02d}:00" for i in range(20)]
        labels_a = ["air"] * 10 + ["Analyte_1"] * 10
        labels_b = list(reversed(labels_a))
        selected_a, _ = select_label_free_calibration(ids, keys, calibration_size=7)
        selected_b, _ = select_label_free_calibration(ids, keys, calibration_size=7)
        self.assertEqual(selected_a, selected_b)
        self.assertNotEqual(labels_a, labels_b)

    def test_selection_is_order_invariant(self) -> None:
        ids = [f"sample_{i}" for i in range(24)]
        keys = [f"2026-10-02|12:{i:02d}:00" for i in range(24)]
        first, eval_first = select_label_free_calibration(ids, keys, calibration_size=6)
        rev_ids, rev_keys = list(reversed(ids)), list(reversed(keys))
        second, eval_second = select_label_free_calibration(rev_ids, rev_keys, calibration_size=6)
        self.assertEqual(first, second)

    def test_overlap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_uda_split(["a", "b"], ["b", "c"])
        with self.assertRaises(ValueError):
            validate_uda_split([], ["a"])

    def test_training_signatures_have_no_target_labels_or_eval_features(self) -> None:
        for function in (train_coral, train_dann, train_mmd):
            parameters = set(inspect.signature(function).parameters)
            self.assertFalse({p for p in parameters if "label" in p and "source" not in p})
            self.assertFalse({p for p in parameters if "evaluation" in p or "eval_" in p})
            self.assertIn("normalized_target_calibration_features", parameters)
            self.assertIn("target_calibration_masks", parameters)
        m2_parameters = set(inspect.signature(m2_align_eval).parameters)
        self.assertIn("calibration_features", m2_parameters)
        self.assertIn("evaluation_features", m2_parameters)
        self.assertFalse({p for p in m2_parameters if "label" in p})

    def test_m2_statistics_receive_calibration_only(self) -> None:
        from unittest.mock import patch

        import src.torch_native.adaptation_protocol as adaptation_protocol
        import src.torch_native.m9_uda as m9_uda

        calibration_features = torch.zeros(3, 36, 100)
        calibration_masks = torch.ones(3, 2, 17, 100, dtype=torch.bool)
        evaluation_features = torch.ones(5, 36, 100)
        evaluation_masks = torch.ones(5, 2, 17, 100, dtype=torch.bool)
        captured = {}

        def fake_stats(features, masks, indices):
            captured["stats_rows"] = int(features.shape[0])
            captured["stats_indices"] = list(indices)
            return "stats"

        def fake_align(features, masks, stats, normalizer):
            captured["align_rows"] = int(features.shape[0])
            return features

        with patch.object(adaptation_protocol, "target_batch_statistics", side_effect=fake_stats), \
             patch.object(adaptation_protocol, "align_target_to_source", side_effect=fake_align), \
             patch.object(m9_uda, "apply_normalizer", side_effect=lambda features, *a, **k: features):
            m9_uda.m2_align_eval(
                calibration_features, calibration_masks, evaluation_features, evaluation_masks, object()
            )
        self.assertEqual(captured["stats_rows"], 3)
        self.assertEqual(captured["stats_indices"], [0, 1, 2])
        self.assertEqual(captured["align_rows"], 5)

    def test_coral_loss_zero_for_identical_and_positive_for_shifted(self) -> None:
        features = torch.randn(12, 8)
        self.assertAlmostEqual(float(coral_loss(features, features).item()), 0.0, places=8)
        shifted = features + 2.0
        self.assertGreater(float(coral_loss(features, shifted).item()), 0.0)

    def test_gradient_reversal_negates_gradient(self) -> None:
        inputs = torch.ones(4, requires_grad=True)
        output = gradient_reverse(inputs, 0.5)
        output.sum().backward()
        self.assertTrue(torch.allclose(inputs.grad, torch.full_like(inputs, -0.5)))

    def _tiny_model(self) -> MLPClassifier:
        torch.manual_seed(123)
        return MLPClassifier(dropout=0.0, use_feature_mask=True)

    def test_tiny_coral_and_dann_training_runs_without_target_labels(self) -> None:
        torch.manual_seed(7)
        source_features = torch.randn(8, 36, 100)
        source_masks = torch.ones(8, 2, 17, 100, dtype=torch.bool)
        source_labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.long)
        target_features = torch.randn(4, 36, 100) + 0.5
        target_masks = torch.ones(4, 2, 17, 100, dtype=torch.bool)
        config = UDAConfig(epochs=1, source_batch_size=4, learning_rate=1e-3)
        coral_model, coral_history = train_coral(
            self._tiny_model(),
            normalized_source_features=source_features,
            source_masks=source_masks,
            source_labels=source_labels,
            normalized_target_calibration_features=target_features,
            target_calibration_masks=target_masks,
            config=config,
            seed=42,
        )
        self.assertIsInstance(coral_model, MLPFeatureClassifier)
        self.assertEqual(len(coral_history), 1)
        self.assertTrue(math.isfinite(float(coral_history[0]["loss_total"])))
        dann_model, dann_history, discriminator = train_dann(
            self._tiny_model(),
            normalized_source_features=source_features,
            source_masks=source_masks,
            source_labels=source_labels,
            normalized_target_calibration_features=target_features,
            target_calibration_masks=target_masks,
            config=config,
            seed=42,
        )
        self.assertIsInstance(dann_model, MLPFeatureClassifier)
        self.assertEqual(len(dann_history), 1)
        self.assertTrue(math.isfinite(float(dann_history[0]["loss_total"])))
        self.assertGreaterEqual(float(dann_history[0]["domain_discriminator_accuracy"]), 0.0)
        self.assertLessEqual(float(dann_history[0]["domain_discriminator_accuracy"]), 1.0)
        with torch.no_grad():
            logits = dann_model(target_features, target_masks)
        self.assertEqual(tuple(logits.shape), (4, 7))


    def test_tiny_mmd_training_runs_without_target_labels(self) -> None:
        torch.manual_seed(17)
        source_features = torch.randn(8, 36, 100)
        source_masks = torch.ones(8, 2, 17, 100, dtype=torch.bool)
        source_labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.long)
        target_features = torch.randn(4, 36, 100) + 0.6
        target_masks = torch.ones(4, 2, 17, 100, dtype=torch.bool)
        config = UDAConfig(
            epochs=1,
            source_batch_size=4,
            learning_rate=1e-3,
            mmd_weight=0.25,
            mmd_kernel_num=3,
            mmd_fix_sigma=1.0,
        )
        model, history = train_mmd(
            self._tiny_model(),
            normalized_source_features=source_features,
            source_masks=source_masks,
            source_labels=source_labels,
            normalized_target_calibration_features=target_features,
            target_calibration_masks=target_masks,
            config=config,
            seed=17,
        )
        self.assertIsInstance(model, MLPFeatureClassifier)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["method"], "MMD")
        self.assertTrue(math.isfinite(float(history[0]["loss_total"])))
        self.assertTrue(math.isfinite(float(history[0]["loss_mmd"])))
        with torch.no_grad():
            logits = model(target_features, target_masks)
        self.assertEqual(tuple(logits.shape), (4, 7))


if __name__ == "__main__":
    unittest.main()
