from __future__ import annotations

import unittest

import torch

from src.torch_native.phase_residual import PHASE_RESIDUAL_SHAPE
from src.torch_native.phase_residual_normalization import (
    PhaseResidualNormalizerState,
    apply_phase_residual_normalizer,
    fit_phase_residual_normalizer,
)


def make_source_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Small deterministic Source-TRAIN-only tensor fixture."""
    features = torch.zeros((2, *PHASE_RESIDUAL_SHAPE), dtype=torch.float32)
    masks = torch.ones_like(features, dtype=torch.bool)

    features[0, 0, 0, 0, 0] = 1.0
    features[1, 0, 0, 0, 0] = 3.0
    features[0, 1, 0, 0, 0] = 10.0
    features[1, 1, 0, 0, 0] = 14.0
    features[0, 2, 0, 0, 0] = 100.0
    features[1, 2, 0, 0, 0] = 104.0

    # This position is absent throughout Source TRAIN, but available in a
    # later target file. The fitted normalizer must not learn target support.
    masks[:, :, 0, 1, 1] = False
    features[:, :, 0, 1, 1] = 0.0
    return features, masks


class TestPhaseResidualNormalizer(unittest.TestCase):
    def test_fit_uses_only_valid_source_train_values_per_block(self) -> None:
        source_features, source_mask = make_source_batch()
        original = source_features.clone()
        state = fit_phase_residual_normalizer(source_features, source_mask)

        self.assertEqual(state.source_train_count, 2)
        self.assertAlmostEqual(float(state.means[0, 0, 0, 0].item()), 2.0, places=6)
        self.assertAlmostEqual(float(state.scales[0, 0, 0, 0].item()), 1.0, places=6)
        self.assertEqual(int(state.valid_counts[0, 0, 0, 0].item()), 2)

        self.assertAlmostEqual(float(state.means[1, 0, 0, 0].item()), 12.0, places=6)
        self.assertAlmostEqual(float(state.scales[1, 0, 0, 0].item()), 2.0, places=6)
        self.assertAlmostEqual(float(state.means[2, 0, 0, 0].item()), 102.0, places=6)
        self.assertAlmostEqual(float(state.scales[2, 0, 0, 0].item()), 2.0, places=6)

        self.assertEqual(int(state.valid_counts[0, 0, 1, 1].item()), 0)
        self.assertEqual(float(state.means[0, 0, 1, 1].item()), 0.0)
        self.assertEqual(float(state.scales[0, 0, 1, 1].item()), 1.0)
        self.assertTrue(torch.equal(source_features, original))

    def test_apply_uses_fixed_source_statistics_and_intersects_support(self) -> None:
        source_features, source_mask = make_source_batch()
        state = fit_phase_residual_normalizer(source_features, source_mask)

        target_features = torch.full(
            (1, *PHASE_RESIDUAL_SHAPE), 100.0, dtype=torch.float32
        )
        target_mask = torch.ones_like(target_features, dtype=torch.bool)
        original = target_features.clone()

        normalized, normalized_mask = apply_phase_residual_normalizer(
            target_features,
            target_mask,
            state,
        )

        self.assertAlmostEqual(float(normalized[0, 0, 0, 0, 0].item()), 98.0, places=5)
        self.assertAlmostEqual(float(normalized[0, 1, 0, 0, 0].item()), 44.0, places=5)
        self.assertAlmostEqual(float(normalized[0, 2, 0, 0, 0].item()), -1.0, places=5)
        self.assertFalse(bool(normalized_mask[0, :, 0, 1, 1].any()))
        self.assertTrue(bool((normalized[0, :, 0, 1, 1] == 0).all()))
        self.assertTrue(torch.equal(target_features, original))
        self.assertTrue(bool(torch.isfinite(normalized).all()))

    def test_apply_rejects_measurement_without_source_support_overlap(self) -> None:
        source_features, source_mask = make_source_batch()
        state = fit_phase_residual_normalizer(source_features, source_mask)

        target_features = torch.zeros((1, *PHASE_RESIDUAL_SHAPE), dtype=torch.float32)
        target_mask = torch.zeros_like(target_features, dtype=torch.bool)
        target_mask[0, 0, 0, 1, 1] = True

        with self.assertRaisesRegex(ValueError, "no overlap with Source TRAIN"):
            apply_phase_residual_normalizer(target_features, target_mask, state)

    def test_fit_rejects_invalid_input_and_epsilon(self) -> None:
        source_features, source_mask = make_source_batch()
        with self.assertRaises(ValueError):
            fit_phase_residual_normalizer(
                source_features[:0],
                source_mask[:0],
            )
        with self.assertRaises(ValueError):
            fit_phase_residual_normalizer(
                source_features,
                source_mask,
                scale_epsilon=0.0,
            )
        with self.assertRaises(TypeError):
            fit_phase_residual_normalizer(
                source_features,
                source_mask,
                scale_epsilon=True,
            )

    def test_invalid_state_is_rejected(self) -> None:
        source_features, source_mask = make_source_batch()
        state = fit_phase_residual_normalizer(source_features, source_mask)
        invalid_state = PhaseResidualNormalizerState(
            means=state.means,
            scales=torch.zeros_like(state.scales),
            valid_counts=state.valid_counts,
            source_train_count=state.source_train_count,
        )
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            apply_phase_residual_normalizer(
                source_features,
                source_mask,
                invalid_state,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
    def test_normalization_runs_on_cuda(self) -> None:
        source_features, source_mask = make_source_batch()
        source_features = source_features.to("cuda")
        source_mask = source_mask.to("cuda")
        state = fit_phase_residual_normalizer(source_features, source_mask)
        normalized, normalized_mask = apply_phase_residual_normalizer(
            source_features,
            source_mask,
            state,
        )
        self.assertEqual(normalized.device.type, "cuda")
        self.assertEqual(normalized_mask.device.type, "cuda")
        self.assertTrue(bool(torch.isfinite(normalized).all()))


if __name__ == "__main__":
    unittest.main()
