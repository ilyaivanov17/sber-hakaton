from __future__ import annotations

import unittest

import torch

from src.torch_native.phase_residual import (
    PHASE_RESIDUAL_MODEL_ARCHITECTURE,
    PHASE_RESIDUAL_MODEL_INPUT_COUNT,
    PHASE_RESIDUAL_SHAPE,
    PhaseResidualMLP,
    build_phase_residual_representation,
    derive_official_baseline_compensation,
    validate_phase_residual_batch,
)


def make_raw_phase_batch(
    sample_count: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic phase curves with distinct values; not MOX measurements."""
    phase_curves = torch.empty(
        sample_count,
        3,
        2,
        17,
        100,
        dtype=torch.float32,
    )
    phase_curves[:, 0] = 1.25
    phase_curves[:, 1] = 3.25
    phase_curves[:, 2] = 5.25
    phase_masks = torch.ones_like(phase_curves, dtype=torch.bool)
    return phase_curves, phase_masks


class TestPhaseResidualRepresentation(unittest.TestCase):
    def test_builds_reference_response_and_recovery_with_intersection_masks(self) -> None:
        phase_curves, phase_masks = make_raw_phase_batch(sample_count=1)

        # Missing purge support invalidates all three derived blocks.
        phase_masks[0, 0, 0, 0, 1] = False
        # Missing analyte support invalidates response only.
        phase_masks[0, 1, 0, 0, 2] = False
        # Missing post-air support invalidates recovery only.
        phase_masks[0, 2, 0, 0, 3] = False

        features, feature_mask = build_phase_residual_representation(
            phase_curves,
            phase_masks,
        )

        self.assertEqual(tuple(features.shape), (1, *PHASE_RESIDUAL_SHAPE))
        self.assertEqual(tuple(feature_mask.shape), tuple(features.shape))
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(feature_mask.dtype, torch.bool)

        self.assertAlmostEqual(float(features[0, 0, 0, 0, 0]), 1.25)
        self.assertAlmostEqual(float(features[0, 1, 0, 0, 0]), 2.0)
        self.assertAlmostEqual(float(features[0, 2, 0, 0, 0]), 4.0)

        self.assertFalse(bool(feature_mask[0, :, 0, 0, 1].any()))
        self.assertTrue(bool(feature_mask[0, 0, 0, 0, 2]))
        self.assertFalse(bool(feature_mask[0, 1, 0, 0, 2]))
        self.assertTrue(bool(feature_mask[0, 2, 0, 0, 2]))
        self.assertTrue(bool(feature_mask[0, 0, 0, 0, 3]))
        self.assertTrue(bool(feature_mask[0, 1, 0, 0, 3]))
        self.assertFalse(bool(feature_mask[0, 2, 0, 0, 3]))

        self.assertEqual(float(features[0, 0, 0, 0, 1]), 0.0)
        self.assertEqual(float(features[0, 1, 0, 0, 2]), 0.0)
        self.assertEqual(float(features[0, 2, 0, 0, 3]), 0.0)

    def test_official_compensation_is_reconstructed_exactly_on_common_support(self) -> None:
        phase_curves, phase_masks = make_raw_phase_batch(sample_count=2)
        phase_curves[:, 0] = torch.linspace(1.0, 2.0, 100).view(1, 1, 1, 100)
        phase_curves[:, 1] = torch.linspace(3.0, 5.0, 100).view(1, 1, 1, 100)
        phase_curves[:, 2] = torch.linspace(7.0, 10.0, 100).view(1, 1, 1, 100)
        phase_masks[0, 1, 0, 0, 5] = False
        phase_masks[1, 2, 1, 3, 9] = False

        residual, residual_mask = build_phase_residual_representation(
            phase_curves, phase_masks
        )
        baseline, baseline_mask = derive_official_baseline_compensation(
            phase_curves, phase_masks
        )
        common_mask = residual_mask[:, 0] & residual_mask[:, 1] & residual_mask[:, 2]
        reconstructed = 0.5 * residual[:, 2] - residual[:, 1]
        reconstructed = torch.where(common_mask, reconstructed, torch.zeros_like(reconstructed))

        self.assertTrue(torch.equal(baseline_mask, common_mask))
        self.assertTrue(torch.allclose(baseline, reconstructed, atol=1e-6, rtol=0.0))
        self.assertFalse(bool(baseline_mask[0, 0, 0, 5]))
        self.assertFalse(bool(baseline_mask[1, 1, 3, 9]))

    def test_rejects_noncanonical_shape_dtype_and_nonfinite_values(self) -> None:
        phase_curves, phase_masks = make_raw_phase_batch(sample_count=1)

        with self.assertRaisesRegex(ValueError, "Expected raw phase curves"):
            build_phase_residual_representation(
                phase_curves[:, :, :, :, :-1],
                phase_masks[:, :, :, :, :-1],
            )
        with self.assertRaisesRegex(TypeError, "must be float32"):
            build_phase_residual_representation(
                phase_curves.double(),
                phase_masks,
            )

        invalid = phase_curves.clone()
        invalid[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            build_phase_residual_representation(invalid, phase_masks)

        with self.assertRaisesRegex(TypeError, "torch.bool"):
            build_phase_residual_representation(
                phase_curves,
                phase_masks.to(dtype=torch.float32),
            )

    def test_rejects_sample_without_any_phase_residual_support(self) -> None:
        features = torch.zeros((1, *PHASE_RESIDUAL_SHAPE), dtype=torch.float32)
        feature_mask = torch.zeros_like(features, dtype=torch.bool)

        with self.assertRaisesRegex(ValueError, "no usable"):
            validate_phase_residual_batch(features, feature_mask)


class TestPhaseResidualMLP(unittest.TestCase):
    def test_forward_uses_expected_input_width_and_returns_seven_logits(self) -> None:
        phase_curves, phase_masks = make_raw_phase_batch(sample_count=4)
        features, feature_mask = build_phase_residual_representation(
            phase_curves,
            phase_masks,
        )
        model = PhaseResidualMLP(dropout=0.0)

        logits = model(features, feature_mask)

        self.assertEqual(tuple(logits.shape), (4, 7))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(logits).all()))
        self.assertEqual(model.architecture, PHASE_RESIDUAL_MODEL_ARCHITECTURE)
        self.assertEqual(model.network[0].in_features, PHASE_RESIDUAL_MODEL_INPUT_COUNT)
        self.assertEqual(PHASE_RESIDUAL_MODEL_INPUT_COUNT, 20_400)

    def test_rejects_response_mask_outside_purge_reference(self) -> None:
        phase_curves, phase_masks = make_raw_phase_batch(sample_count=1)
        features, feature_mask = build_phase_residual_representation(
            phase_curves,
            phase_masks,
        )
        feature_mask[0, 0, 0, 0, 0] = False
        feature_mask[0, 1, 0, 0, 0] = True
        features[0, 0, 0, 0, 0] = 0.0

        model = PhaseResidualMLP(dropout=0.0)
        with self.assertRaisesRegex(ValueError, "outside purge-reference support"):
            model(features, feature_mask)

    def test_rejects_nonzero_values_outside_mask(self) -> None:
        phase_curves, phase_masks = make_raw_phase_batch(sample_count=1)
        features, feature_mask = build_phase_residual_representation(
            phase_curves,
            phase_masks,
        )
        feature_mask[0, 0, 0, 0, 0] = False
        feature_mask[0, 1, 0, 0, 0] = False
        feature_mask[0, 2, 0, 0, 0] = False
        features[0, 0, 0, 0, 0] = 2.0

        model = PhaseResidualMLP(dropout=0.0)
        with self.assertRaisesRegex(ValueError, "zero sentinel"):
            model(features, feature_mask)

    def test_dropout_is_validated(self) -> None:
        for value in (-0.1, 1.0, float("nan"), float("inf")):
            with self.subTest(dropout=value):
                with self.assertRaises(ValueError):
                    PhaseResidualMLP(dropout=value)
        with self.assertRaises(TypeError):
            PhaseResidualMLP(dropout=True)


if __name__ == "__main__":
    unittest.main()
