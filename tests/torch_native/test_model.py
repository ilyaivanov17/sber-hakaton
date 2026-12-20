from __future__ import annotations

import unittest

import torch
from torch import nn

from src.torch_native.contracts import (
    CLASS_COUNT,
    FEATURE_MASK_SHAPE,
    INPUT_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
)
from src.torch_native.model import (
    CNN_MODEL_ARCHITECTURE,
    DEFAULT_DROPOUT,
    HIDDEN_FEATURES,
    INPUT_FEATURE_COUNT,
    MaskedCNN1D,
    MLPClassifier,
    predict_classes,
)


def make_synthetic_batch(
    sample_count: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create valid-shape synthetic features; not representative of MOX data."""
    features = torch.zeros(
        sample_count,
        INPUT_SHAPE[0],
        INPUT_SHAPE[1],
        dtype=torch.float32,
        device=device,
    )
    for row in SIGNAL_ROWS:
        features[:, row, :] = torch.randn(
            sample_count,
            INPUT_SHAPE[1],
            dtype=torch.float32,
            device=device,
        )
    for mask_row in MASK_ROWS:
        features[:, mask_row, :] = 1.0
    return features


class TestTorchNativeMLP(unittest.TestCase):
    def test_forward_returns_finite_seven_class_logits(self) -> None:
        model = MLPClassifier()
        features = make_synthetic_batch(5)

        logits = model(features)

        self.assertEqual(tuple(logits.shape), (5, CLASS_COUNT))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(logits).all().item()))
        self.assertEqual(DEFAULT_DROPOUT, 0.20)
        self.assertEqual(HIDDEN_FEATURES, (128, 64))
        self.assertEqual(INPUT_FEATURE_COUNT, 3600)

    def test_forward_rejects_wrong_single_sensor_shape(self) -> None:
        model = MLPClassifier()
        wrong_shape = torch.zeros(3, INPUT_SHAPE[0], INPUT_SHAPE[1] - 1)

        with self.assertRaisesRegex(ValueError, "Expected feature batch shape"):
            model(wrong_shape)

    def test_forward_rejects_non_binary_mask(self) -> None:
        model = MLPClassifier()
        features = make_synthetic_batch(2)
        features[0, MASK_ROWS[0], 10] = 0.25

        with self.assertRaisesRegex(ValueError, "validity mask row"):
            model(features)

    def test_dropout_probability_is_validated(self) -> None:
        for value in (-0.1, 1.0, float("nan"), float("inf")):
            with self.subTest(dropout=value):
                with self.assertRaises(ValueError):
                    MLPClassifier(dropout=value)
        with self.assertRaises(TypeError):
            MLPClassifier(dropout=True)  # bool is not an intended probability input

    def test_predict_classes_uses_one_sensor_and_restores_training_mode(self) -> None:
        model = MLPClassifier()
        model.train()
        features = make_synthetic_batch(7)

        predictions = predict_classes(model, features)

        self.assertEqual(tuple(predictions.shape), (7,))
        self.assertEqual(predictions.dtype, torch.int64)
        self.assertTrue(bool(((predictions >= 0) & (predictions < CLASS_COUNT)).all().item()))
        self.assertTrue(model.training)

        model.eval()
        _ = predict_classes(model, features)
        self.assertFalse(model.training)

    def test_synthetic_training_step_has_finite_gradients_and_updates_weights(self) -> None:
        torch.manual_seed(2026)
        model = MLPClassifier()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        features = make_synthetic_batch(12)
        labels = torch.arange(12, dtype=torch.int64) % CLASS_COUNT
        weight_before = model.network[1].weight.detach().clone()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = nn.CrossEntropyLoss()(logits, labels)
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()

        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(
            all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)
        )
        optimizer.step()

        self.assertFalse(torch.equal(weight_before, model.network[1].weight))
        predictions = predict_classes(model, features[:4])
        self.assertEqual(tuple(predictions.shape), (4,))

    def test_initialization_is_repeatable_for_the_same_seed(self) -> None:
        torch.manual_seed(417)
        first = MLPClassifier()
        torch.manual_seed(417)
        second = MLPClassifier()

        first_parameters = list(first.parameters())
        second_parameters = list(second.parameters())
        self.assertEqual(len(first_parameters), len(second_parameters))
        for left, right in zip(first_parameters, second_parameters):
            self.assertTrue(torch.equal(left, right))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available.")
    def test_cuda_forward_backward_and_single_sensor_prediction(self) -> None:
        device = torch.device("cuda")
        model = MLPClassifier().to(device)
        features = make_synthetic_batch(8, device=device)
        labels = torch.arange(8, dtype=torch.int64, device=device) % CLASS_COUNT

        logits = model(features)
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()

        self.assertEqual(logits.device.type, "cuda")
        self.assertTrue(bool(torch.isfinite(loss).item()))
        predictions = predict_classes(model, features[:3])
        self.assertEqual(tuple(predictions.shape), (3,))
        self.assertEqual(predictions.device.type, "cuda")


class TestMaskedCNN1D(unittest.TestCase):
    def test_forward_requires_mask_and_predicts_classes(self) -> None:
        model = MaskedCNN1D(dropout=0.0)
        features = make_synthetic_batch(4)
        mask = torch.ones((4, *FEATURE_MASK_SHAPE), dtype=torch.bool)
        logits = model(features, feature_mask=mask)
        self.assertEqual(tuple(logits.shape), (4, CLASS_COUNT))
        self.assertTrue(bool(torch.isfinite(logits).all().item()))
        self.assertEqual(model.architecture, CNN_MODEL_ARCHITECTURE)
        with self.assertRaises(ValueError):
            model(features)
        predictions = predict_classes(model, features, feature_mask=mask)
        self.assertEqual(tuple(predictions.shape), (4,))
        self.assertEqual(predictions.dtype, torch.int64)

    def test_all_false_mask_is_rejected(self) -> None:
        model = MaskedCNN1D(dropout=0.0)
        features = make_synthetic_batch(2)
        mask = torch.zeros((2, *FEATURE_MASK_SHAPE), dtype=torch.bool)
        with self.assertRaises(ValueError):
            model(features, feature_mask=mask)
        with self.assertRaises(ValueError):
            predict_classes(model, features, feature_mask=mask)


if __name__ == "__main__":
    unittest.main()
