# -*- coding: utf-8 -*-
"""Targeted tests for M17 structured channel/support augmentation (training-only)."""
from __future__ import annotations

import unittest

import torch

from src.torch_native.contracts import validate_feature_batch, validate_feature_mask_batch
from src.torch_native.m17_support_aug import available_channels, structured_channel_dropout, train_m17
from src.torch_native.model import MLPClassifier


def make_batch(n=8, channels=(0, 1, 10, 11)):
    x = torch.randn(n, 36, 100) * 0.01
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    m = torch.zeros(n, 2, 17, 100, dtype=torch.bool)
    for c in channels:
        m[:, :, c, :] = True
    for c in range(17):
        if c not in channels:
            x[:, c, :] = 0.0
            x[:, 18 + c, :] = 0.0
    return x, m


class M17SupportAugTests(unittest.TestCase):
    def test_available_channels(self):
        x, m = make_batch()
        avail = available_channels(m)
        self.assertEqual(tuple(avail.shape), (8, 17))
        self.assertTrue(avail[:, [0, 1, 10, 11]].all())
        self.assertFalse(avail[:, 2].any())

    def test_drop_channel_mask_correct(self):
        torch.manual_seed(0)
        x, m = make_batch()
        x0, m0 = x.clone(), m.clone()
        xa, ma, st = structured_channel_dropout(x, m, p=1.0)
        self.assertEqual(st["samples_augmented"], 8)
        self.assertEqual(st["samples_skipped_single_channel"], 0)
        # Original tensors untouched.
        self.assertTrue(torch.equal(x, x0)); self.assertTrue(torch.equal(m, m0))
        validate_feature_batch(xa); validate_feature_mask_batch(ma, features=xa, require_support=True)
        for c in (0, 1, 10, 11):
            # exactly one channel dropped per sample, and it must be one of available ones.
            dropped = []
            for i in range(8):
                if not bool(ma[i, :, c, :].any()):
                    dropped.append(c)
            # verify per sample at least 3 channels remain and shared rows unchanged
        for i in range(8):
            self.assertEqual(int((~available_channels(ma)[i] & available_channels(m)[i]).sum().item()), 1)
            self.assertGreaterEqual(int(available_channels(ma)[i].sum().item()), 3)
            self.assertTrue(torch.equal(xa[i, 17], x0[i, 17]))
            self.assertTrue(torch.equal(xa[i, 35], x0[i, 35]))
            self.assertEqual(tuple(xa[i].shape), (36, 100))
            self.assertEqual(tuple(ma[i].shape), (2, 17, 100))
        self.assertEqual(st["augmented_support_mean"] < st["original_support_mean"], True)

    def test_p0_identity(self):
        torch.manual_seed(1)
        x, m = make_batch()
        xa, ma, st = structured_channel_dropout(x, m, p=0.0)
        self.assertTrue(torch.equal(xa, x)); self.assertTrue(torch.equal(ma, m))
        self.assertEqual(st["samples_augmented"], 0)
        self.assertEqual(st["samples_unchanged"], 8)

    def test_single_channel_skipped(self):
        torch.manual_seed(2)
        x, m = make_batch(channels=(1,))
        xa, ma, st = structured_channel_dropout(x, m, p=1.0)
        self.assertEqual(st["samples_skipped_single_channel"], 8)
        self.assertEqual(st["samples_augmented"], 0)
        self.assertTrue(torch.equal(xa, x)); self.assertTrue(torch.equal(ma, m))

    def test_only_available_channel_selected(self):
        torch.manual_seed(3)
        x, m = make_batch(channels=(1, 10))
        xa, ma, st = structured_channel_dropout(x, m, p=1.0)
        for c, n in enumerate(st["channel_drops"]):
            if c not in (1, 10):
                self.assertEqual(n, 0)
        self.assertEqual(sum(st["channel_drops"]), 8)

    def test_deterministic(self):
        torch.manual_seed(4)
        x, m = make_batch()
        g1 = torch.Generator(device="cpu"); g1.manual_seed(123)
        g2 = torch.Generator(device="cpu"); g2.manual_seed(123)
        a1, m1, s1 = structured_channel_dropout(x, m, p=0.2, generator=g1)
        a2, m2, s2 = structured_channel_dropout(x, m, p=0.2, generator=g2)
        self.assertTrue(torch.equal(a1, a2)); self.assertTrue(torch.equal(m1, m2)); self.assertEqual(s1["channel_drops"], s2["channel_drops"])

    def test_model_input_dimension_and_finite(self):
        torch.manual_seed(5)
        x, m = make_batch(n=12)
        xa, ma, _ = structured_channel_dropout(x, m, p=0.5)
        model = MLPClassifier(dropout=0.2, use_feature_mask=True)
        logits = model(xa, feature_mask=ma)
        self.assertEqual(tuple(logits.shape), (12, 7))
        self.assertTrue(torch.isfinite(logits).all())

    def test_labels_unchanged_and_training_finite(self):
        torch.manual_seed(6)
        n = 14
        x, m = make_batch(n=n)
        y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        y0 = y.clone()
        res = train_m17(x, y, m, seed=42, p=0.2, max_epochs=2, batch_size=7, patience=6)
        self.assertTrue(torch.equal(y, y0))
        self.assertEqual(len(res.history), 2)
        for h in res.history:
            self.assertTrue(torch.isfinite(torch.tensor(h["train_loss"])))
            self.assertGreaterEqual(h["augmented_fraction"], 0.0)
            self.assertLessEqual(h["augmented_fraction"], 1.0)
            self.assertEqual(h["augmented_support_mean"] <= h["original_support_mean"] + 1e-9, True)
        x2, m2 = make_batch(n=2)
        logits = res.model(x2, feature_mask=m2)
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
