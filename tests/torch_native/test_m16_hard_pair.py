# -*- coding: utf-8 -*-
"""Targeted tests for M16 hard-pair metric objective (research-only)."""
from __future__ import annotations

import unittest

import torch
from torch import nn

from src.torch_native.m16_hard_pair import (
    HardPairMLP,
    hard_pair_loss,
    masked_model_input,
    train_m16,
)
from src.torch_native.contracts import CLASS_NAMES, CLASS_COUNT


def make_x(n: int) -> torch.Tensor:
    """Valid feature tensor: random signal rows; shared support rows 17/35 binary 1."""
    x = torch.randn(n, 36, 100) * 0.01
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    return x


class M16HardPairTests(unittest.TestCase):
    def test_embedding_dim_and_forward_finite(self):
        torch.manual_seed(0)
        n = 16
        x = make_x(n)
        m = torch.ones(n, 2, 17, 100, dtype=torch.bool)
        model = HardPairMLP(dropout=0.2)
        logits, emb = model(x, feature_mask=m, return_embedding=True)
        self.assertEqual(tuple(emb.shape), (n, 64))
        self.assertEqual(tuple(logits.shape), (n, CLASS_COUNT))
        self.assertTrue(torch.isfinite(emb).all())
        self.assertTrue(torch.isfinite(logits).all())

    def test_normalized_centroid_distance_and_gradient(self):
        torch.manual_seed(1)
        emb = torch.randn(14, 64, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        loss, active = hard_pair_loss(emb, labels, margin=2.0)
        self.assertEqual(active, 5)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(emb.grad)
        self.assertTrue(torch.isfinite(emb.grad).all().item())
        self.assertGreater(float(emb.grad.abs().sum().item()), 0.0)

    def test_missing_class_skips_pairs(self):
        torch.manual_seed(2)
        emb = torch.randn(6, 64)
        labels = torch.tensor([2, 2, 5, 5, 1, 1], dtype=torch.long)
        loss, active = hard_pair_loss(emb, labels, margin=0.5)
        # Only A2-A5 present among the five hard pairs.
        self.assertEqual(active, 1)
        self.assertTrue(torch.isfinite(loss).item())

    def test_no_hard_pair_returns_zero(self):
        emb = torch.randn(4, 64)
        labels = torch.tensor([0, 0, 3, 3], dtype=torch.long)
        loss, active = hard_pair_loss(emb, labels, margin=0.5)
        self.assertEqual(active, 0)
        self.assertEqual(float(loss.item()), 0.0)
        # Still differentiable.
        label_emb = emb.clone().requires_grad_(True)
        loss2, active2 = hard_pair_loss(label_emb, labels, margin=0.5)
        loss2.backward()
        self.assertEqual(float(label_emb.grad.abs().sum().item()), 0.0)

    def test_reproducible_loss(self):
        torch.manual_seed(3)
        emb = torch.randn(14, 64)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        a, aa = hard_pair_loss(emb, labels, margin=0.5)
        b, bb = hard_pair_loss(emb.clone(), labels, margin=0.5)
        self.assertEqual(aa, bb)
        self.assertTrue(torch.equal(a, b))

    def test_lambda_zero_total_equals_ce_and_training_finite(self):
        torch.manual_seed(4)
        n = 14
        x = make_x(n)
        m = torch.ones(n, 2, 17, 100, dtype=torch.bool)
        y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        res = train_m16(x, y, m, seed=42, lam=0.0, max_epochs=2, batch_size=14, patience=6)
        self.assertEqual(len(res.history), 2)
        for h in res.history:
            self.assertTrue(torch.isfinite(torch.tensor(h["ce_loss"])))
            self.assertTrue(torch.isfinite(torch.tensor(h["hard_pair_loss"])))
            self.assertTrue(torch.isfinite(torch.tensor(h["total_loss"])))
            self.assertAlmostEqual(h["total_loss"], h["ce_loss"], places=6)
            self.assertEqual(h["active_batch_fraction"], 1.0)
        # lambda=0 should not alter CE; nonzero lambda increases total by lambda * hard.
        res2 = train_m16(x, y, m, seed=42, lam=0.10, max_epochs=1, batch_size=14, patience=6)
        h2 = res2.history[0]
        self.assertAlmostEqual(h2["total_loss"], h2["ce_loss"] + 0.10 * h2["hard_pair_loss"], places=5)

    def test_missing_class_training_batch(self):
        torch.manual_seed(5)
        n = 12
        x = make_x(n)
        m = torch.ones(n, 2, 17, 100, dtype=torch.bool)
        # Only A2/A5 present: one hard pair active; CE classes missing is invalid for training.
        y = torch.tensor([2, 2, 2, 2, 2, 2, 5, 5, 5, 5, 5, 5], dtype=torch.long)
        emb = torch.randn(6, 64)
        loss, active = hard_pair_loss(emb, torch.tensor([2, 2, 2, 5, 5, 5]), margin=0.5)
        self.assertEqual(active, 1)
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
