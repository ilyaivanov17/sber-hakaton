from __future__ import annotations

import unittest

import torch

from src.torch_native.contracts import (
    CLASS_NAMES,
    encode_labels,
    validate_feature_batch,
    validate_feature_sample,
    validate_label_tensor,
)


def valid_sample() -> torch.Tensor:
    sample = torch.zeros((36, 100), dtype=torch.float32)
    sample[17, :80] = 1.0
    sample[35, :60] = 1.0
    return sample


class TestTensorContracts(unittest.TestCase):
    def test_valid_single_sample_and_batch(self) -> None:
        sample = valid_sample()
        self.assertIs(validate_feature_sample(sample), sample)
        batch = torch.stack((sample, sample.clone()))
        self.assertIs(validate_feature_batch(batch, sample_ids=["s1", "s2"]), batch)

    def test_sample_rejects_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            validate_feature_sample(torch.zeros((35, 100), dtype=torch.float32))

    def test_sample_rejects_wrong_dtype(self) -> None:
        with self.assertRaises(TypeError):
            validate_feature_sample(torch.zeros((36, 100), dtype=torch.float64))

    def test_sample_rejects_non_finite_values(self) -> None:
        sample = valid_sample()
        sample[0, 0] = torch.nan
        with self.assertRaises(ValueError):
            validate_feature_sample(sample)

    def test_sample_rejects_non_binary_mask(self) -> None:
        sample = valid_sample()
        sample[17, 0] = 0.5
        with self.assertRaises(ValueError):
            validate_feature_sample(sample)

    def test_batch_rejects_empty_batch(self) -> None:
        with self.assertRaises(ValueError):
            validate_feature_batch(torch.empty((0, 36, 100), dtype=torch.float32))

    def test_batch_checks_sample_id_count(self) -> None:
        sample = valid_sample()
        with self.assertRaises(ValueError):
            validate_feature_batch(torch.stack((sample, sample)), sample_ids=["only-one"])

    def test_pack_scoped_label_encoding(self) -> None:
        order = [f"Pack_2::{name}" for name in CLASS_NAMES]
        labels = [order[2], order[0], order[6]]
        encoded = encode_labels(labels, order)
        self.assertEqual(encoded.dtype, torch.int64)
        self.assertEqual(encoded.tolist(), [2, 0, 6])

    def test_label_encoding_rejects_unknown_and_duplicate_classes(self) -> None:
        with self.assertRaises(ValueError):
            encode_labels(["Pack_1::Analyte_1", "Pack_2::Analyte_1"], ["Pack_1::Analyte_1"])
        with self.assertRaises(ValueError):
            encode_labels(["a"], ["a", "a"])
        with self.assertRaises(ValueError):
            encode_labels(["a"], ["a"])

    def test_label_tensor_validates_range_and_required_classes(self) -> None:
        with self.assertRaises(ValueError):
            validate_label_tensor(torch.tensor([0, 6], dtype=torch.int64), class_count=6)
        with self.assertRaises(ValueError):
            validate_label_tensor(
                torch.tensor([0, 1, 1], dtype=torch.int64),
                class_count=3,
                require_all_classes=True,
            )


if __name__ == "__main__":
    unittest.main()
