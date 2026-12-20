from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mox_exp013_pytorch_top2 import apply_channel_selection, select_top2_channels


def make_features() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261218)
    labels = np.repeat(np.arange(6, dtype=np.int64), 10)
    features = rng.normal(0.0, 0.04, size=(len(labels), 36, 100)).astype(np.float32)
    features[:, 17, :] = 1.0
    features[:, 35, :] = 1.0

    for sample_index, class_index in enumerate(labels):
        features[sample_index, 2, :] = class_index * 0.8 + rng.normal(0, 0.01, 100)
        features[sample_index, 7, :] = class_index * 0.5 + rng.normal(0, 0.015, 100)
        features[sample_index, 18 + 4, :] = class_index * 0.7 + rng.normal(0, 0.01, 100)
        features[sample_index, 18 + 9, :] = class_index * 0.4 + rng.normal(0, 0.015, 100)

    return features, labels


class TestExp013Top2(unittest.TestCase):
    def test_selects_separating_channels_independently_per_phase(self):
        features, labels = make_features()
        selections, audit = select_top2_channels(features, labels)
        self.assertEqual(len(selections["cooling"]), 2)
        self.assertEqual(len(selections["heating"]), 2)
        self.assertEqual(selections["cooling"][0], 2)
        self.assertEqual(selections["heating"][0], 4)
        self.assertEqual(len(audit), 4)

    def test_selection_preserves_masks_and_zeros_unselected_channels(self):
        features, _ = make_features()
        selections = {"cooling": [2, 7], "heating": [4, 9]}
        selected = apply_channel_selection(features, selections)

        np.testing.assert_array_equal(selected[:, 17, :], features[:, 17, :])
        np.testing.assert_array_equal(selected[:, 35, :], features[:, 35, :])
        np.testing.assert_array_equal(selected[:, 2, :], features[:, 2, :])
        np.testing.assert_array_equal(selected[:, 7, :], features[:, 7, :])
        np.testing.assert_array_equal(selected[:, 22, :], features[:, 22, :])
        np.testing.assert_array_equal(selected[:, 27, :], features[:, 27, :])

        selected_rows = {2, 7, 22, 27, 17, 35}
        for row in set(range(36)) - selected_rows:
            self.assertTrue(np.all(selected[:, row, :] == 0.0))

    def test_missing_class_is_rejected(self):
        features, labels = make_features()
        keep = labels != 5
        with self.assertRaises(ValueError):
            select_top2_channels(features[keep], labels[keep])

    def test_invalid_selection_is_rejected(self):
        features, _ = make_features()
        with self.assertRaises(ValueError):
            apply_channel_selection(
                features, {"cooling": [2, 2], "heating": [4, 9]}
            )


if __name__ == "__main__":
    unittest.main()
