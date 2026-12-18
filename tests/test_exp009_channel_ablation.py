import unittest

import numpy as np

from scripts.mox_exp009_channel_ablation import feature_vector, select_top_channels


def make_train_items():
    items = []
    labels = [f"Pack_1::Analyte_{i}" for i in range(1, 7)]
    for class_index, label in enumerate(labels):
        for replicate in range(5):
            xa = np.zeros((36, 100), dtype=np.float32)
            xb = np.zeros((36, 100), dtype=np.float32)
            for tensor in (xa, xb):
                tensor[17, :] = 1.0
                tensor[35, :] = 1.0
            xa[0, :] = class_index * 0.1 + replicate * 1.0
            xa[1, :] = class_index * 1.0 + replicate * 0.2
            xa[2, :] = class_index * 2.0 + replicate * 0.1
            xa[18, :] = class_index * 0.1 + replicate * 1.0
            xa[19, :] = class_index * 1.0 + replicate * 0.2
            xa[20, :] = class_index * 2.0 + replicate * 0.1
            xb[0, :] = class_index * 0.1 + replicate * 1.0
            xb[4, :] = class_index * 2.0 + replicate * 0.1
            xb[5, :] = class_index * 1.0 + replicate * 0.2
            xb[18, :] = class_index * 0.1 + replicate * 1.0
            xb[22, :] = class_index * 2.0 + replicate * 0.1
            xb[23, :] = class_index * 1.0 + replicate * 0.2
            items.append((f"s{class_index}_{replicate}", label, xa, xb))
    return items, labels


class Exp009ChannelAblationTests(unittest.TestCase):
    def test_selects_top_channels_separately_for_each_source_sensor(self):
        items, labels = make_train_items()
        selected_a, audit_a = select_top_channels(items, "A", labels, 2)
        selected_b, audit_b = select_top_channels(items, "B", labels, 2)
        self.assertEqual(selected_a["cooling"], [2, 1])
        self.assertEqual(selected_a["heating"], [2, 1])
        self.assertEqual(selected_b["cooling"], [4, 5])
        self.assertEqual(selected_b["heating"], [4, 5])
        self.assertEqual(len(audit_a), 4)
        self.assertEqual(len(audit_b), 4)
        self.assertTrue(all(
            row["selection_scope"] == "source_sensor_labeled_TRAIN_only"
            for row in audit_a
        ))

    def test_all_scored_variant_keeps_every_finite_train_channel(self):
        items, labels = make_train_items()
        selected_a, audit = select_top_channels(items, "A", labels, 0)
        self.assertEqual(selected_a["cooling"], [2, 1, 0])
        self.assertEqual(selected_a["heating"], [2, 1, 0])
        self.assertEqual(len(audit), 6)

    def test_selection_rejects_insufficient_class_support(self):
        items, labels = make_train_items()
        filtered = [item for item in items if item[1] != labels[0] or item[0] != "s0_4"]
        with self.assertRaisesRegex(ValueError, "only 0 channels"):
            select_top_channels(filtered, "A", labels, 2)

    def test_feature_vector_retains_phase_masks_and_selected_rows(self):
        tensor = np.arange(36 * 100, dtype=np.float32).reshape(36, 100)
        selected = {"cooling": [0, 1], "heating": [2, 3]}
        vector = feature_vector(tensor, selected)
        expected = tensor[[0, 1, 17, 20, 21, 35], :].reshape(-1)
        np.testing.assert_array_equal(vector, expected)
        self.assertEqual(vector.shape, (600,))

    def test_full_and_top_three_feature_dimensions(self):
        tensor = np.zeros((36, 100), dtype=np.float32)
        self.assertEqual(feature_vector(tensor).shape, (3600,))
        selected = {"cooling": [0, 1, 2], "heating": [3, 4, 5]}
        self.assertEqual(feature_vector(tensor, selected).shape, (800,))

    def test_invalid_selection_is_rejected(self):
        tensor = np.zeros((36, 100), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Invalid channel indices"):
            feature_vector(tensor, {"cooling": [0, 0], "heating": [1, 2]})


if __name__ == "__main__":
    unittest.main()
