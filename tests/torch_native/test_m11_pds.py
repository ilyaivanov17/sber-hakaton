from __future__ import annotations

import inspect
import unittest

import torch

from src.torch_native.m11_pds import (
    PDSConfig,
    fit_pds,
    reconstruction_metrics,
    select_pair_blocks,
    shuffled_correspondences,
    transform_pds,
    validate_outer_exclusion,
)


def synthetic_curves(n: int = 24, groups: int = 2, length: int = 100, seed: int = 7):
    torch.manual_seed(seed)
    target = torch.randn(n, groups, length)
    slope = torch.linspace(0.5, 1.5, length)
    source = target * slope.view(1, 1, -1) + 0.3
    masks = torch.ones(n, groups, length, dtype=torch.bool)
    return target, masks, source, masks.clone()


class TestM11PDS(unittest.TestCase):
    def test_pds_config_window_validation(self) -> None:
        PDSConfig(window=5, ridge=1.0)
        with self.assertRaises(ValueError):
            PDSConfig(window=4, ridge=1.0)
        with self.assertRaises(ValueError):
            PDSConfig(window=5, ridge=0.0)

    def test_pair_selection_deterministic_nested_and_disjoint(self) -> None:
        ids = [f"pair_{i}" for i in range(80)]
        keys = [f"2026-10-{(i % 4) + 1:02d}|12:{i:02d}:00" for i in range(80)]
        draws_a = select_pair_blocks(ids, keys, per_pack=20, draws=3, seed=123)
        draws_b = select_pair_blocks(ids, keys, per_pack=20, draws=3, seed=123)
        self.assertEqual(draws_a, draws_b)
        self.assertEqual(len(draws_a), 3)
        self.assertTrue(all(len(draw) == 20 for draw in draws_a))
        flat = [pair_id for draw in draws_a for pair_id in draw]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertTrue(set(flat) <= set(ids))

    def test_outer_exclusion_fails_closed(self) -> None:
        validate_outer_exclusion("Pack_4", ["Pack_1", "Pack_2", "Pack_3"])
        with self.assertRaises(ValueError):
            validate_outer_exclusion("Pack_4", ["Pack_1", "Pack_4"])
        with self.assertRaises(ValueError):
            validate_outer_exclusion("Pack_4", [])

    def test_fit_and_transform_reconstruct_local_affine_and_boundaries(self) -> None:
        target, target_masks, source, source_masks = synthetic_curves()
        config = PDSConfig(window=5, ridge=0.1)
        state = fit_pds(target, target_masks, source, source_masks, config=config)
        self.assertEqual(state["window"], 5)
        self.assertEqual(state["groups"][0][0]["window_indices"], [0, 1, 2])
        self.assertEqual(state["groups"][0][-1]["window_indices"], [97, 98, 99])
        pred, pred_masks, diag = transform_pds(target, target_masks, state)
        self.assertEqual(pred.shape, target.shape)
        self.assertTrue(torch.isfinite(pred).all())
        self.assertEqual(int(pred_masks.sum()), int(target_masks.sum()))
        rec = reconstruction_metrics(pred, pred_masks, source, source_masks)
        self.assertLess(rec["mae"], 0.15)
        self.assertLess(rec["rmse"], 0.25)
        self.assertEqual(diag["fallback_cells"], 0)

    def test_masks_missing_support_and_fallback(self) -> None:
        target, target_masks, source, source_masks = synthetic_curves()
        # Target is valid everywhere, but source support is tiny -> fallback cells.
        source_masks[:, :, :] = False
        source_masks[:, :, 10:13] = True
        state = fit_pds(target, target_masks, source, source_masks, config=PDSConfig(window=3, ridge=1.0))
        pred, pred_masks, diag = transform_pds(target, target_masks, state)
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(bool((pred_masks <= target_masks).all()))
        self.assertGreater(diag["fallback_cells"], 0)
        # Fully unsupported group gives an all-invalid output mask.
        target2 = target.clone()
        masks2 = target_masks.clone()
        masks2[:, 1, :] = False
        state2 = fit_pds(target2, masks2, source, source_masks, config=PDSConfig(window=3, ridge=1.0))
        pred2, pred2_masks, _ = transform_pds(target2, masks2, state2)
        self.assertFalse(bool(pred2_masks[:, 1, :].any()))

    def test_directionality_and_correspondence_shuffle(self) -> None:
        target, target_masks, source, source_masks = synthetic_curves()
        config = PDSConfig(window=5, ridge=0.1)
        forward = fit_pds(target, target_masks, source, source_masks, config=config)
        reverse = fit_pds(source, source_masks, target, target_masks, config=config)
        pred_forward, _, _ = transform_pds(target, target_masks, forward)
        pred_reverse, _, _ = transform_pds(source, source_masks, reverse)
        self.assertGreater(float((pred_forward - pred_reverse).abs().mean()), 0.01)
        _, _, shuffled_source, shuffled_masks = shuffled_correspondences(
            target, target_masks, source, source_masks, seed=99
        )
        self.assertTrue(torch.equal(shuffled_masks, source_masks))
        shuffled_state = fit_pds(target, target_masks, shuffled_source, shuffled_masks, config=config)
        pred_shuffled, _, _ = transform_pds(target, target_masks, shuffled_state)
        self.assertGreater(float((pred_forward - pred_shuffled).abs().mean()), 0.01)

    def test_fit_signatures_have_no_labels_or_outer_pack(self) -> None:
        for function in (fit_pds, transform_pds, reconstruction_metrics):
            names = set(inspect.signature(function).parameters)
            self.assertFalse({p for p in names if "label" in p})
            self.assertFalse({"outer_pack", "outer", "heldout_pack"} & names)


if __name__ == "__main__":
    unittest.main()
