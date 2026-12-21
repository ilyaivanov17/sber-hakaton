from __future__ import annotations

import inspect
import unittest

import torch

from src.torch_native.adaptation_protocol import (
    CALIBRATION_ANALYTES,
    CALIBRATION_CLASSES_ALL,
    align_target_to_source,
    apply_affine_target_to_source,
    fit_affine_target_to_source,
    sample_channel_means,
    select_calibration_budget,
    select_calibration_pool,
    select_label_free_batch_indices,
    select_other_packs,
    target_batch_statistics,
)
from src.torch_native.contracts import CLASS_NAMES, SIGNAL_ROWS
from src.torch_native.normalization import apply_normalizer, fit_normalizer


def make_synthetic_batch(rows_per_class: int = 10):
    sample_ids = []
    labels = []
    features = []
    masks = []
    active_rows = (0, 1, 11, 12, 18, 19, 29, 30)
    for class_index, class_name in enumerate(CLASS_NAMES):
        for repeat in range(rows_per_class):
            sample_ids.append(f"{class_name}_{repeat}")
            labels.append(class_name)
            x = torch.zeros(36, 100, dtype=torch.float32)
            x[17, :] = 1.0
            x[35, :] = 1.0
            m = torch.zeros(2, 17, 100, dtype=torch.bool)
            for row in active_rows:
                direction = 0 if row < 17 else 1
                channel = row if row < 17 else row - 18
                m[direction, channel, :] = True
                x[row, :] = (
                    class_index * 0.25
                    + repeat * 0.01
                    + torch.linspace(0.0, 1.0, 100)
                )
            features.append(x)
            masks.append(m)
    return sample_ids, labels, torch.stack(features), torch.stack(masks)


class TestP7AdaptationProtocol(unittest.TestCase):
    def test_split_is_disjoint_deterministic_and_keeps_all_classes(self) -> None:
        sample_ids, labels, _, _ = make_synthetic_batch()
        first = select_calibration_pool(sample_ids, labels, k_max=5, seed=17)
        second = select_calibration_pool(sample_ids, labels, k_max=5, seed=17)
        different = select_calibration_pool(sample_ids, labels, k_max=5, seed=18)
        self.assertEqual(first, second)
        self.assertEqual(len(first.calibration_pool_ids), 5 * len(CLASS_NAMES))
        self.assertEqual(len(first.evaluation_ids), 5 * len(CLASS_NAMES))
        self.assertFalse(set(first.calibration_pool_ids) & set(first.evaluation_ids))
        self.assertEqual(set(first.calibration_pool_ids) | set(first.evaluation_ids), set(sample_ids))
        for class_name in CLASS_NAMES:
            self.assertEqual(sum(1 for label in labels if label == class_name), 10)
            self.assertEqual(
                sum(1 for sample_id in first.evaluation_ids if sample_id.startswith(f"{class_name}_")),
                5,
            )
        self.assertNotEqual(first.calibration_pool_ids, different.calibration_pool_ids)

    def test_calibration_budget_uses_only_pool_rows_and_never_eval_rows(self) -> None:
        sample_ids, labels, _, _ = make_synthetic_batch()
        split = select_calibration_pool(sample_ids, labels, k_max=5, seed=3)
        pool_labels = [label for sample_id, label in zip(sample_ids, labels) if sample_id in set(split.calibration_pool_ids)]
        self.assertEqual(len(pool_labels), len(split.calibration_pool_ids))
        eval_ids = set(split.evaluation_ids)
        one = select_calibration_budget(
            split.calibration_pool_ids, pool_labels, classes=("Analyte_1",), k=2
        )
        multi = select_calibration_budget(
            split.calibration_pool_ids, pool_labels, classes=CALIBRATION_ANALYTES, k=2
        )
        pairs = select_calibration_budget(
            split.calibration_pool_ids, pool_labels, classes=CALIBRATION_CLASSES_ALL, k=2
        )
        self.assertEqual(len(one), 2)
        self.assertEqual(len(multi), 2 * len(CALIBRATION_ANALYTES))
        self.assertEqual(len(pairs), 2 * len(CLASS_NAMES))
        self.assertFalse(set(one) & eval_ids)
        self.assertFalse(set(multi) & eval_ids)
        self.assertFalse(set(pairs) & eval_ids)
        self.assertTrue(set(one).issubset(set(multi)))
        self.assertTrue(set(multi).issubset(set(pairs)))
        nested = select_calibration_budget(
            split.calibration_pool_ids, pool_labels, classes=CALIBRATION_ANALYTES, k=5
        )
        self.assertTrue(set(multi).issubset(set(nested)))

    def test_m1_excludes_evaluated_pack(self) -> None:
        for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
            others = select_other_packs(pack)
            self.assertNotIn(pack, others)
            self.assertEqual(len(others), 3)
        with self.assertRaises(ValueError):
            select_other_packs("Pack_9")

    def test_target_stats_and_alignment_do_not_accept_labels_or_metadata(self) -> None:
        stats_params = list(inspect.signature(target_batch_statistics).parameters)
        align_params = list(inspect.signature(align_target_to_source).parameters)
        batch_params = list(inspect.signature(select_label_free_batch_indices).parameters)
        for params in (stats_params, align_params, batch_params):
            for forbidden in ("labels", "class_labels", "metadata", "sample_ids", "dates"):
                self.assertNotIn(forbidden, params)

        _, _, features, masks = make_synthetic_batch(rows_per_class=4)
        source_stats = target_batch_statistics(features, masks, list(range(0, 14)))
        target_stats = target_batch_statistics(features, masks, list(range(14, 28)))
        aligned = align_target_to_source(
            features[14:28], masks[14:28], target_stats, source_stats
        )
        normalized = apply_normalizer(aligned, source_stats, feature_mask=masks[14:28])
        for row in SIGNAL_ROWS:
            direction = 0 if row < 17 else 1
            channel = row if row < 17 else row - 18
            valid = masks[14:28, direction, channel, :]
            if not bool(valid.any().item()):
                continue
            self.assertTrue(torch.isfinite(normalized[:, row, :][valid]).all().item())
            # Mask-false cells must remain deterministic zero sentinels.
            self.assertTrue((normalized[:, row, :][~valid].abs() < 1e-6).all().item())
        # Reapplying the same stats is deterministic.
        aligned_again = align_target_to_source(
            features[14:28], masks[14:28], target_stats, source_stats
        )
        self.assertTrue(torch.equal(aligned, aligned_again))

    def test_target_batch_stats_are_order_independent(self) -> None:
        _, _, features, masks = make_synthetic_batch(rows_per_class=4)
        indices = list(range(0, 14))
        first = target_batch_statistics(features, masks, indices)
        second = target_batch_statistics(features, masks, list(reversed(indices)))
        self.assertTrue(torch.allclose(first.means, second.means, atol=1e-7))
        self.assertTrue(torch.allclose(first.scales, second.scales, atol=1e-7))

    def test_label_free_batch_selection_is_deterministic_and_support_based(self) -> None:
        coverage = [0.1 * index for index in range(20)]
        random_first = select_label_free_batch_indices(
            coverage, batch_size=5, composition="random", seed=7
        )
        random_second = select_label_free_batch_indices(
            coverage, batch_size=5, composition="random", seed=7
        )
        self.assertEqual(random_first, random_second)
        low = select_label_free_batch_indices(
            coverage, batch_size=5, composition="support_low", seed=7
        )
        high = select_label_free_batch_indices(
            coverage, batch_size=5, composition="support_high", seed=7
        )
        self.assertEqual(low, (0, 1, 2, 3, 4))
        self.assertEqual(high, (15, 16, 17, 18, 19))

    def test_affine_map_fits_and_recovers_forward_target_to_source_mapping(self) -> None:
        fit_params = list(inspect.signature(fit_affine_target_to_source).parameters)
        apply_params = list(inspect.signature(apply_affine_target_to_source).parameters)
        for forbidden in ("labels", "class_labels", "metadata"):
            self.assertNotIn(forbidden, fit_params)
            self.assertNotIn(forbidden, apply_params)
        _, _, target_features, masks = make_synthetic_batch(rows_per_class=4)
        # Construct source features = 2 * target + 3 on active rows.
        source_features = target_features.clone()
        for row in SIGNAL_ROWS:
            direction = 0 if row < 17 else 1
            channel = row if row < 17 else row - 18
            valid = masks[:, direction, channel, :]
            transformed = 2.0 * target_features[:, row, :] + 3.0
            source_features[:, row, :] = torch.where(valid, transformed, torch.zeros_like(transformed))
        source_means = sample_channel_means(source_features[:14], masks[:14])
        target_means = sample_channel_means(target_features[:14], masks[:14])
        affine = fit_affine_target_to_source(source_means, target_means, min_pairs=5)
        aligned = apply_affine_target_to_source(target_features[14:28], masks[14:28], affine)
        for row in SIGNAL_ROWS:
            direction = 0 if row < 17 else 1
            channel = row if row < 17 else row - 18
            valid = masks[14:28, direction, channel, :]
            expected = torch.where(
                valid,
                source_features[14:28, row, :],
                torch.zeros_like(source_features[14:28, row, :]),
            )
            self.assertTrue(torch.allclose(aligned[:, row, :], expected, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
