from __future__ import annotations

import inspect
import unittest

import torch

from src.torch_native.m9_4_calibration import (
    M94Config,
    apply_channel_affine,
    apply_channel_bias,
    apply_global_affine,
    apply_global_bias,
    apply_latent_bias,
    chosen_analyte_ids,
    fit_channel_affine,
    fit_channel_bias,
    fit_global_affine,
    fit_global_bias,
    fit_latent_bias,
    nested_calibration_subsets,
    partition_nested_draws,
    validate_calibration_eval_split,
)


def toy_features(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    features = torch.randn(n, 36, 100)
    masks = torch.ones(n, 2, 17, 100, dtype=torch.bool)
    return features, masks


def signal_support(masks: torch.Tensor) -> torch.Tensor:
    support = torch.zeros(masks.shape[0], 36, 100, dtype=torch.bool)
    for direction, rows in ((0, range(17)), (1, range(18, 35))):
        for row in rows:
            channel = row if direction == 0 else row - 18
            support[:, row, :] = masks[:, direction, channel, :]
    return support


class TestM94OneAnalyte(unittest.TestCase):
    def test_chosen_analyte_ids_only_uses_chosen_label(self) -> None:
        ids = [f"s{i}" for i in range(8)]
        labels = {
            "s0": "Analyte_1", "s1": "Analyte_5", "s2": "Analyte_1", "s3": "air",
            "s4": "Analyte_2", "s5": "Analyte_1", "s6": "Analyte_6", "s7": "Analyte_5",
        }
        self.assertEqual(chosen_analyte_ids(ids, labels, "Analyte_1"), ("s0", "s2", "s5"))
        self.assertEqual(chosen_analyte_ids(ids, labels, "Analyte_5"), ("s1", "s7"))

    def test_partition_draws_deterministic_disjoint_and_nested(self) -> None:
        ids = [f"a{i}" for i in range(46)]
        draws_a = partition_nested_draws(ids, draw_size=10, max_draws=5, seed=123)
        draws_b = partition_nested_draws(ids, draw_size=10, max_draws=5, seed=123)
        self.assertEqual(draws_a, draws_b)
        self.assertEqual(len(draws_a), 4)  # 46 // 10
        flat = [sample_id for draw in draws_a for sample_id in draw]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertTrue(set(flat) <= set(ids))
        subsets = nested_calibration_subsets(draws_a[0], (1, 2, 3, 5, 10))
        self.assertEqual(subsets[1], draws_a[0][:1])
        self.assertEqual(subsets[2][:1], subsets[1])
        self.assertEqual(subsets[3][:2], subsets[2])
        self.assertEqual(subsets[5][:3], subsets[3])
        self.assertEqual(subsets[10][:5], subsets[5])
        self.assertEqual(len(subsets[10]), 10)

    def test_split_guard_requires_complement_and_disjointness(self) -> None:
        all_ids = [f"s{i}" for i in range(10)]
        validate_calibration_eval_split(all_ids, ["s0", "s1"], [f"s{i}" for i in range(2, 10)])
        with self.assertRaises(ValueError):
            validate_calibration_eval_split(all_ids, ["s0"], ["s0", "s1"])
        with self.assertRaises(ValueError):
            validate_calibration_eval_split(all_ids, ["s0"], ["s2"])
        with self.assertRaises(ValueError):
            validate_calibration_eval_split(all_ids, [], all_ids)

    def test_global_and_channel_bias_shifts_only_supported_cells(self) -> None:
        source, source_masks = toy_features(3, 1)
        calibration, calibration_masks = toy_features(2, 2)
        masks = source_masks.clone()
        masks[0, 0, 0, 0] = False
        state = fit_global_bias(source, masks, calibration, calibration_masks)
        shifted = apply_global_bias(source, masks, state)
        # Unsupported cell at [0,0,0] stays zero; supported cells shift by a scalar.
        self.assertEqual(float(shifted[0, 0, 0]), 0.0)
        supported = signal_support(masks)
        self.assertGreater(int(supported.sum()), 0)
        self.assertTrue(torch.allclose(shifted[supported] - source[supported], state["bias"].expand_as(shifted[supported])))
        cstate = fit_channel_bias(source, masks, calibration, calibration_masks)
        cshifted = apply_channel_bias(source, masks, cstate)
        self.assertEqual(float(cshifted[0, 0, 0]), 0.0)
        self.assertEqual(cstate["biases"].shape[0], 34)

    def test_affine_scale_is_regularized_and_n1_is_bias_only(self) -> None:
        source, source_masks = toy_features(4, 3)
        calibration, calibration_masks = toy_features(4, 4)
        config = M94Config(scale_shrinkage=5.0, scale_min=0.5, scale_max=2.0)
        state_1 = fit_global_affine(
            source, source_masks, calibration, calibration_masks, n_calibration=1, config=config
        )
        self.assertAlmostEqual(float(state_1["scale"]), 1.0)
        self.assertGreaterEqual(float(state_1["scale"]), 0.5)
        self.assertLessEqual(float(state_1["scale"]), 2.0)
        state_10 = fit_global_affine(
            source, source_masks, calibration, calibration_masks, n_calibration=10, config=config
        )
        self.assertGreaterEqual(float(state_10["scale"]), 0.5)
        self.assertLessEqual(float(state_10["scale"]), 2.0)
        cstate_1 = fit_channel_affine(
            source, source_masks, calibration, calibration_masks, n_calibration=1, config=config
        )
        self.assertTrue(torch.allclose(cstate_1["scales"], torch.ones_like(cstate_1["scales"])))
        cstate_10 = fit_channel_affine(
            source, source_masks, calibration, calibration_masks, n_calibration=10, config=config
        )
        self.assertTrue(bool((cstate_10["scales"] >= 0.5).all()))
        self.assertTrue(bool((cstate_10["scales"] <= 2.0).all()))

    def test_affine_maps_target_mean_to_source_mean(self) -> None:
        source, source_masks = toy_features(6, 5)
        calibration, calibration_masks = toy_features(6, 6)
        config = M94Config(scale_shrinkage=5.0)
        state = fit_global_affine(
            source, source_masks, calibration, calibration_masks, n_calibration=6, config=config
        )
        # Applying x' = s*x + b to calibration makes its global mean equal source mean.
        shifted = apply_global_affine(calibration, calibration_masks, state)
        calibration_support = signal_support(calibration_masks)
        source_support = signal_support(source_masks)
        self.assertAlmostEqual(
            float(shifted[calibration_support].mean()),
            float(source[source_support].mean()),
            places=4,
        )
        self.assertTrue(torch.isfinite(shifted).all())

    def test_latent_bias_shift_is_compact_and_correct(self) -> None:
        source = torch.zeros(3, 64)
        source[:, 0] = 2.0
        calibration = torch.zeros(2, 64)
        calibration[:, 0] = 0.5
        state = fit_latent_bias(source, calibration)
        self.assertEqual(state["shift"].shape, (64,))
        self.assertAlmostEqual(float(state["shift"][0]), 1.5)
        out = apply_latent_bias(torch.ones(2, 64), state)
        self.assertAlmostEqual(float(out[0, 0]), 2.5)

    def test_fit_signatures_have_no_evaluation_or_labels(self) -> None:
        for function in (fit_global_bias, fit_channel_bias, fit_global_affine, fit_channel_affine, fit_latent_bias):
            names = set(inspect.signature(function).parameters)
            self.assertFalse({p for p in names if "evaluation" in p or "eval" in p})
            self.assertFalse({p for p in names if "label" in p})
        for function in (apply_global_bias, apply_channel_bias, apply_global_affine, apply_channel_affine, apply_latent_bias):
            names = set(inspect.signature(function).parameters)
            self.assertFalse({p for p in names if "label" in p})


if __name__ == "__main__":
    unittest.main()
