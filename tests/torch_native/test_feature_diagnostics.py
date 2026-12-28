from __future__ import annotations

import unittest

import torch

from src.torch_native.feature_diagnostics import diagnose_feature_sample


def _sample() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.zeros((36, 100), dtype=torch.float32)
    positions = torch.arange(100, dtype=torch.float32)
    features[17] = 1.0
    features[35] = 1.0
    for channel in range(17):
        features[channel] = positions + float(channel)
        features[18 + channel] = positions * 2.0 + float(channel)
    mask = torch.ones((2, 17, 100), dtype=torch.bool)
    return features, mask


class TestFeatureDiagnostics(unittest.TestCase):
    def test_valid_synthetic_sample_passes(self) -> None:
        features, mask = _sample()
        report = diagnose_feature_sample(features, mask, sample_id="synthetic-01")
        self.assertEqual(report.status, "PASS")
        self.assertEqual(len(report.channels), 34)
        self.assertEqual(report.issue_counts, {})
        self.assertEqual(report.channels[0].support_count, 100)
        self.assertEqual(report.channels[0].channel, "R1")
        self.assertEqual(report.channels[17].direction, "heating")

    def test_empty_channel_is_warning_not_automatic_sample_rejection(self) -> None:
        features, mask = _sample()
        mask[0, 3] = False
        features[3] = 0.0
        report = diagnose_feature_sample(features, mask)
        self.assertEqual(report.status, "WARNING")
        self.assertEqual(report.issue_counts["CHANNEL_NO_SUPPORT"], 1)
        channel = next(
            item for item in report.channels
            if item.direction == "cooling" and item.channel == "R4"
        )
        self.assertEqual(channel.support_count, 0)
        self.assertIsNone(channel.mean)

    def test_low_support_is_reported_with_count(self) -> None:
        features, mask = _sample()
        mask[1, 5, 10:] = False
        features[23, 10:] = 0.0
        report = diagnose_feature_sample(features, mask, min_support_points=20)
        channel = next(
            item for item in report.channels
            if item.direction == "heating" and item.channel == "R6"
        )
        self.assertEqual(channel.support_count, 10)
        self.assertEqual(channel.support_fraction, 0.1)
        self.assertIn("CHANNEL_LOW_SUPPORT", report.issue_counts)

    def test_constant_channel_is_warning(self) -> None:
        features, mask = _sample()
        features[7] = 4.0
        report = diagnose_feature_sample(features, mask)
        self.assertEqual(report.status, "WARNING")
        self.assertIn("CHANNEL_CONSTANT", report.issue_counts)

    def test_channel_mask_outside_shared_support_is_invalid(self) -> None:
        features, mask = _sample()
        features[17, 20:30] = 0.0
        report = diagnose_feature_sample(features, mask)
        self.assertEqual(report.status, "INVALID")
        self.assertEqual(report.issue_counts["CHANNEL_MASK_OUTSIDE_SHARED_SUPPORT"], 1)

    def test_nonzero_signal_at_masked_position_is_invalid(self) -> None:
        features, mask = _sample()
        mask[0, 0, 0] = False
        features[0, 0] = 5.0
        report = diagnose_feature_sample(features, mask)
        self.assertEqual(report.status, "INVALID")
        self.assertEqual(report.issue_counts["NONZERO_AT_MASKED_POSITION"], 1)

    def test_nonfinite_feature_is_invalid(self) -> None:
        features, mask = _sample()
        features[0, 0] = float("nan")
        report = diagnose_feature_sample(features, mask)
        self.assertEqual(report.status, "INVALID")
        self.assertIn("FEATURE_NONFINITE", report.issue_counts)

    def test_bad_shape_and_dtype_are_invalid(self) -> None:
        features, mask = _sample()
        bad_shape = diagnose_feature_sample(features[:, :99], mask)
        self.assertEqual(bad_shape.status, "INVALID")
        self.assertIn("FEATURE_SHAPE_INVALID", bad_shape.issue_counts)
        bad_dtype = diagnose_feature_sample(features.double(), mask)
        self.assertEqual(bad_dtype.status, "INVALID")
        self.assertIn("FEATURE_DTYPE_INVALID", bad_dtype.issue_counts)
        bad_integer_dtype = diagnose_feature_sample(features.to(torch.int64), mask)
        self.assertEqual(bad_integer_dtype.status, "INVALID")
        self.assertIn("FEATURE_DTYPE_INVALID", bad_integer_dtype.issue_counts)

    def test_bad_mask_shape_and_dtype_are_invalid(self) -> None:
        features, mask = _sample()
        bad_shape = diagnose_feature_sample(features, mask[:, :, :99])
        self.assertEqual(bad_shape.status, "INVALID")
        self.assertIn("MASK_SHAPE_INVALID", bad_shape.issue_counts)
        bad_dtype = diagnose_feature_sample(features, mask.float())
        self.assertEqual(bad_dtype.status, "INVALID")
        self.assertIn("MASK_DTYPE_INVALID", bad_dtype.issue_counts)

    def test_inputs_are_not_mutated_and_report_is_serializable(self) -> None:
        features, mask = _sample()
        features_before = features.clone()
        mask_before = mask.clone()
        report = diagnose_feature_sample(features, mask, sample_id="immutable")
        self.assertTrue(torch.equal(features, features_before))
        self.assertTrue(torch.equal(mask, mask_before))
        payload = report.to_dict()
        self.assertEqual(payload["schema"], "feature_diagnostics_v1")
        self.assertEqual(payload["sample_id"], "immutable")
        self.assertEqual(payload["status"], "PASS")
        self.assertIn("channels", payload)


if __name__ == "__main__":
    unittest.main()
