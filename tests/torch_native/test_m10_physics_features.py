from __future__ import annotations

import math
import unittest

import torch

from src.torch_native.m10_physics_features import (
    CHANNELS,
    DIRECTIONS,
    T_MAX_C,
    T_MIN_C,
    extract_m10_features,
    feature_group_counts,
)


def make_curve(pre_g: float, analyte_g: float, post_g: float) -> tuple[torch.Tensor, torch.Tensor]:
    curves = torch.zeros(1, 3, 2, len(CHANNELS), 100)
    masks = torch.ones(1, 3, 2, len(CHANNELS), 100, dtype=torch.bool)
    for direction in range(2):
        for channel in range(len(CHANNELS)):
            curves[0, 0, direction, channel, :] = pre_g
            curves[0, 1, direction, channel, :] = analyte_g
            curves[0, 2, direction, channel, :] = post_g
    return curves, masks


class TestM10PhysicsFeatures(unittest.TestCase):
    def test_delta_sign_is_data_driven(self) -> None:
        # Analyte conductance lower -> resistance higher -> positive logR delta.
        curves, masks = make_curve(1e-7, 1e-8, 1e-7)
        features, names, groups = extract_m10_features(curves, masks)
        index = {name: i for i, name in enumerate(names)}
        expected = math.log(10.0)
        self.assertTrue(torch.isfinite(features).all())
        self.assertAlmostEqual(float(features[0, index["cooling_R1_delta_analyte_mean"]]), expected, places=4)
        self.assertAlmostEqual(float(features[0, index["cooling_R1_phase_delta_analyte"]]), expected, places=4)
        self.assertAlmostEqual(float(features[0, index["heating_R2_delta_analyte_mean"]]), expected, places=4)
        self.assertAlmostEqual(float(features[0, index["cooling_R1_delta_post_mean"]]), 0.0, places=6)
        # Negative sign when analyte conductance is higher.
        curves_neg, masks_neg = make_curve(1e-7, 1e-6, 1e-7)
        features_neg, names_neg, _ = extract_m10_features(curves_neg, masks_neg)
        index_neg = {name: i for i, name in enumerate(names_neg)}
        self.assertAlmostEqual(float(features_neg[0, index_neg["cooling_R1_delta_analyte_mean"]]), -expected, places=4)

    def test_post_is_separate_residual_not_reference(self) -> None:
        # Analyte and post differ; post delta is computed relative to pre, not analyte.
        curves, masks = make_curve(1e-7, 1e-8, 1e-9)
        features, names, _ = extract_m10_features(curves, masks)
        index = {name: i for i, name in enumerate(names)}
        log10 = math.log(10.0)
        self.assertAlmostEqual(float(features[0, index["cooling_R1_delta_post_mean"]]), 2 * log10, places=4)
        self.assertAlmostEqual(float(features[0, index["cooling_R1_recovery_ratio"]]), 2.0, places=4)

    def test_feature_dimensions_and_groups(self) -> None:
        curves, masks = make_curve(1e-7, 5e-8, 8e-8)
        features, names, groups = extract_m10_features(curves, masks)
        self.assertEqual(features.shape, (1, 255))
        self.assertEqual(len(names), 255)
        counts = feature_group_counts(groups)
        self.assertEqual(counts["A_absolute_phase"], 24)
        self.assertEqual(counts["A_response_contrast"], 112)
        self.assertEqual(counts["B_residual_response"], 72)
        self.assertEqual(counts["D_hysteresis"], 12)
        self.assertEqual(counts["E_channel_interactions"], 12)
        self.assertEqual(counts["E_masks"], 23)
        self.assertEqual(counts["C_temperature_response"], 48)
        self.assertEqual(len(set(names)), 255)

    def test_missing_support_is_zero_and_finite(self) -> None:
        curves, masks = make_curve(1e-7, 1e-8, 1e-7)
        masks[:, 1, :, :, :] = False  # no analyte support
        features, names, _ = extract_m10_features(curves, masks)
        index = {name: i for i, name in enumerate(names)}
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(float(features[0, index["cooling_R1_delta_analyte_mean"]]), 0.0)
        self.assertEqual(float(features[0, index["cooling_R1_common_cov_analyte"]]), 0.0)
        self.assertEqual(float(features[0, index["support_analyte_mean"]]), 0.0)
        self.assertEqual(float(features[0, index["active_channels_analyte"]]), 0.0)

    def test_hysteresis_and_channel_interactions(self) -> None:
        curves, masks = make_curve(1e-7, 1e-8, 1e-7)
        # Make heating analyte conductance 1e-7 (zero delta) while cooling stays 1e-8.
        for channel in range(len(CHANNELS)):
            curves[0, 1, 1, channel, :] = 1e-7
        features, names, _ = extract_m10_features(curves, masks)
        index = {name: i for i, name in enumerate(names)}
        self.assertAlmostEqual(
            float(features[0, index["R1_hysteresis_mean_abs"]]), math.log(10.0), places=4
        )
        self.assertAlmostEqual(
            float(features[0, index["R2_hysteresis_mean_signed"]]), math.log(10.0), places=4
        )

    def test_temperature_extremum_and_mask_coverage(self) -> None:
        curves, masks = make_curve(1e-7, 1e-8, 1e-7)
        # One channel only has analyte support in a short middle temperature window.
        masks[:, 1, :, 0, :] = False
        masks[:, 1, :, 0, 40:60] = True
        features, names, _ = extract_m10_features(curves, masks)
        index = {name: i for i, name in enumerate(names)}
        self.assertGreater(float(features[0, index["common_cov_analyte_mean"]]), 0.0)
        self.assertLess(float(features[0, index["common_cov_analyte_mean"]]), 1.0)
        self.assertEqual(float(features[0, index["active_channels_analyte"]]), 1.0)


if __name__ == "__main__":
    unittest.main()
