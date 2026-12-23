# -*- coding: utf-8 -*-
"""Targeted tests for M19 candidate feature subsets and M13 no-branch path."""
from __future__ import annotations

import unittest

import torch

from src.torch_native.m19_attribution import (
    ABSOLUTE_FEATURES,
    CANDIDATE_FEATURES,
    DELTA_FEATURES,
    FULL_FEATURES,
    M19MLP,
    fit_h_scaler,
    h_tensor,
    predict_m19,
    train_m19,
)


def make_x(n):
    x = torch.randn(n, 36, 100) * 0.01
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    return x, torch.ones(n, 2, 17, 100, dtype=torch.bool)


def make_h(n, dim):
    return [[float(i + j) for j in range(dim)] for i in range(n)]


class M19Tests(unittest.TestCase):
    def test_feature_sets_partition(self):
        self.assertEqual(set(CANDIDATE_FEATURES["M18"]), set(FULL_FEATURES))
        self.assertTrue(set(DELTA_FEATURES) & set(ABSOLUTE_FEATURES))
        self.assertNotIn("h_delta", ABSOLUTE_FEATURES)
        self.assertNotIn("h_pre_post_diff", ABSOLUTE_FEATURES)
        self.assertIn("h_delta", DELTA_FEATURES)
        self.assertEqual(set(DELTA_FEATURES) | set(ABSOLUTE_FEATURES), set(FULL_FEATURES) - {"h_pre_post_diff"})

    def test_m13_no_branch_and_humidity_branch(self):
        torch.manual_seed(0)
        x, m = make_x(8)
        m13 = M19MLP(0); logits = m13(x, None, feature_mask=m)
        self.assertEqual(tuple(logits.shape), (8, 7))
        self.assertTrue(torch.isfinite(logits).all())
        dm = M19MLP(len(DELTA_FEATURES)); logits = dm(x, torch.tensor(make_h(8, len(DELTA_FEATURES)), dtype=torch.float32), feature_mask=m)
        self.assertEqual(tuple(logits.shape), (8, 7))

    def test_missing_humidity_imputation(self):
        rows = [[None, None, None] for _ in range(4)]
        means, scales = fit_h_scaler(rows, 3)
        t = h_tensor(rows, means, scales)
        self.assertTrue(torch.isfinite(t).all())
        self.assertEqual(float(t.abs().sum()), 0.0)

    def test_train_candidates(self):
        torch.manual_seed(1)
        n = 14
        x, m = make_x(n); y = torch.tensor([i % 7 for i in range(n)], dtype=torch.long)
        for cand in ("Delta-only", "Absolute-H-control", "M18"):
            dim = len(CANDIDATE_FEATURES[cand]); h = make_h(n, dim); h[0] = [None] * dim
            res = train_m19(x, y, m, h, dim, candidate=cand, seed=42, max_epochs=2, batch_size=7, patience=6)
            p = predict_m19(res, x, m, h)
            self.assertEqual(len(p), n); self.assertTrue(all(0 <= v < 7 for v in p))

    def test_m13_train_finite(self):
        torch.manual_seed(2)
        n = 14; x, m = make_x(n); y = torch.tensor([i % 7 for i in range(n)], dtype=torch.long)
        res = train_m19(x, y, m, [[] for _ in range(n)], 0, candidate="M13", seed=42, max_epochs=2, batch_size=7, patience=6)
        p = predict_m19(res, x, m, [[] for _ in range(n)])
        self.assertEqual(len(p), n)


if __name__ == "__main__":
    unittest.main()
