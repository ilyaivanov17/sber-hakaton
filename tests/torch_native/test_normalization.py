from __future__ import annotations

import unittest

import torch

from src.torch_native.contracts import SIGNAL_ROWS
from src.torch_native.normalization import (
    NormalizerState,
    apply_normalizer,
    fit_normalizer,
)


def make_train_batch() -> torch.Tensor:
    features = torch.zeros((2, 36, 100), dtype=torch.float32)
    features[:, 17, :2] = 1.0
    features[:, 35, :2] = 1.0
    for row in SIGNAL_ROWS:
        features[:, row, :] = 4.0
    # Valid cooling values have mean=2 and population std=1.
    features[:, 0, :] = 999.0
    features[0, 0, :2] = torch.tensor([1.0, 3.0])
    features[1, 0, :2] = torch.tensor([1.0, 3.0])
    # Valid heating values are constant, so the scale fallback must be 1.
    features[:, 18, :] = 77.0
    features[:, 18, :2] = 4.0
    return features


class TestTorchNormalization(unittest.TestCase):
    def test_fit_uses_only_valid_source_train_points(self) -> None:
        train = make_train_batch()
        original = train.clone()
        state = fit_normalizer(train)

        self.assertAlmostEqual(float(state.means[0].item()), 2.0, places=6)
        self.assertAlmostEqual(float(state.scales[0].item()), 1.0, places=6)
        self.assertEqual(int(state.valid_counts[0].item()), 4)
        self.assertAlmostEqual(float(state.means[18].item()), 4.0, places=6)
        self.assertEqual(float(state.scales[18].item()), 1.0)
        self.assertTrue(torch.equal(state.means[torch.tensor([17, 35])], torch.zeros(2)))
        self.assertTrue(torch.equal(state.scales[torch.tensor([17, 35])], torch.ones(2)))
        self.assertTrue(torch.equal(train, original))

    def test_apply_preserves_masks_and_zeros_invalid_positions(self) -> None:
        state = fit_normalizer(make_train_batch())
        target = torch.full((1, 36, 100), 100.0, dtype=torch.float32)
        target[:, 17, :] = 0.0
        target[:, 35, :] = 0.0
        target[:, 17, :2] = 1.0
        target[:, 35, :2] = 1.0
        original = target.clone()

        normalized = apply_normalizer(target, state)

        self.assertEqual(float(normalized[0, 0, 0].item()), 98.0)
        self.assertEqual(float(normalized[0, 0, 1].item()), 98.0)
        self.assertTrue(torch.equal(normalized[0, 0, 2:], torch.zeros(98)))
        self.assertEqual(float(normalized[0, 18, 0].item()), 96.0)
        self.assertTrue(torch.equal(normalized[:, 17, :], target[:, 17, :]))
        self.assertTrue(torch.equal(normalized[:, 35, :], target[:, 35, :]))
        self.assertTrue(torch.equal(target, original))

    def test_apply_supports_one_measurement_tensor(self) -> None:
        state = fit_normalizer(make_train_batch())
        sample = make_train_batch()[0]
        normalized = apply_normalizer(sample, state)
        self.assertEqual(tuple(normalized.shape), (36, 100))

    def test_empty_train_and_empty_valid_support_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_normalizer(torch.empty((0, 36, 100), dtype=torch.float32))

        no_support = torch.zeros((2, 36, 100), dtype=torch.float32)
        with self.assertRaises(ValueError):
            fit_normalizer(no_support)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
    def test_normalization_runs_on_cuda(self) -> None:
        train = make_train_batch().to("cuda")
        state = fit_normalizer(train)
        normalized = apply_normalizer(train, state)
        self.assertEqual(normalized.device.type, "cuda")
        self.assertTrue(bool(torch.isfinite(normalized).all().item()))

    def test_non_positive_scale_epsilon_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_normalizer(make_train_batch(), scale_epsilon=0.0)

    def test_state_with_non_positive_scale_is_rejected(self) -> None:
        features = make_train_batch()
        state = fit_normalizer(features)
        bad_state = NormalizerState(
            means=state.means,
            scales=torch.zeros_like(state.scales),
            valid_counts=state.valid_counts,
        )
        with self.assertRaises(ValueError):
            apply_normalizer(features, bad_state)


if __name__ == "__main__":
    unittest.main()
