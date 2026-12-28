from __future__ import annotations

import unittest

import torch

from src.torch_native.ensemble import (
    align_probability_roster,
    deterministic_hard_vote,
    validate_probability_matrix,
    weighted_soft_vote,
)


class TestReusableEnsembleFusion(unittest.TestCase):
    def test_alignment_reorders_each_member_by_sample_id(self) -> None:
        canonical = ["s1", "s2", "s3"]
        first = torch.eye(7)[:3]
        order = [2, 0, 1]
        second_ids = [canonical[index] for index in order]
        second = first[order]
        aligned = align_probability_roster(
            {
                "A": (canonical, first),
                "B": (second_ids, second),
            },
            canonical,
        )
        self.assertTrue(torch.equal(aligned["A"], aligned["B"]))
        self.assertTrue(torch.equal(aligned["B"], first))

    def test_alignment_rejects_duplicate_or_mismatched_ids(self) -> None:
        probs = torch.eye(7)[:2]
        with self.assertRaises(ValueError):
            align_probability_roster({"A": (["s1", "s1"], probs)}, ["s1", "s2"])
        with self.assertRaises(ValueError):
            align_probability_roster({"A": (["s1", "s3"], probs)}, ["s1", "s2"])
        with self.assertRaises(ValueError):
            align_probability_roster({"A": (["s1", "s2"], probs)}, ["s1", "s1"])

    def test_weighted_soft_vote_respects_frozen_weights(self) -> None:
        a = torch.tensor([[0.7, 0.2, 0.1] + [0.0] * 4])
        b = torch.tensor([[0.1, 0.2, 0.7] + [0.0] * 4])
        fused, predicted = weighted_soft_vote({"A": a, "B": b}, {"A": 0.75, "B": 0.25})
        self.assertTrue(torch.allclose(fused[0, :3], torch.tensor([0.55, 0.2, 0.25]), atol=1e-7))
        self.assertEqual(predicted.tolist(), [0])
        self.assertAlmostEqual(float(fused.sum().item()), 1.0, places=6)

    def test_weighted_soft_vote_rejects_invalid_weights(self) -> None:
        probs = {"A": torch.eye(7)[:2], "B": torch.eye(7)[:2]}
        for weights in (
            {"A": 0.5},
            {"A": 0.5, "B": 0.4},
            {"A": -0.1, "B": 1.1},
            {"A": float("nan"), "B": 1.0},
            {"A": 0.0, "B": 0.0},
        ):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                weighted_soft_vote(probs, weights)

    def test_weighted_soft_vote_rejects_shape_or_probability_errors(self) -> None:
        with self.assertRaises(ValueError):
            weighted_soft_vote(
                {"A": torch.eye(7)[:2], "B": torch.eye(7)[:3]},
                {"A": 0.5, "B": 0.5},
            )
        with self.assertRaises(ValueError):
            validate_probability_matrix(torch.tensor([[0.2, 0.2]]), expected_classes=2)
        with self.assertRaises(ValueError):
            validate_probability_matrix(torch.tensor([[0.5, -0.5, 1.0]]), expected_classes=3)

    def test_hard_vote_uses_declared_priority_for_ties(self) -> None:
        predictions = {
            "M0": torch.tensor([1, 2, 3]),
            "M7": torch.tensor([2, 2, 4]),
            "M10": torch.tensor([2, 3, 3]),
        }
        result = deterministic_hard_vote(predictions, ("M0", "M10", "M7"))
        self.assertEqual(result.tolist(), [2, 2, 3])

    def test_hard_vote_rejects_invalid_class_indices_and_priority(self) -> None:
        with self.assertRaises(ValueError):
            deterministic_hard_vote({"A": torch.tensor([7])}, ("A",))
        with self.assertRaises(ValueError):
            deterministic_hard_vote({"A": torch.tensor([0]), "B": torch.tensor([1])}, ("A",))
        with self.assertRaises(ValueError):
            deterministic_hard_vote({"A": torch.tensor([0.0])}, ("A",))


if __name__ == "__main__":
    unittest.main()
