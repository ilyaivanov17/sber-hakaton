# -*- coding: utf-8 -*-
"""Targeted tests for M18 optional humidity branch and fallback helper."""
from __future__ import annotations

import unittest

import torch

from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURES,
    HumidityAwareMLP,
    humidity_tensor,
    humidity_usable,
    predict_m18,
    train_m18,
)
from src.torch_native.m18_humidity import fit_humidity_scaler
from src.torch_native.model import MLPClassifier


def make_x(n):
    x = torch.randn(n, 36, 100) * 0.01
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    m = torch.ones(n, 2, 17, 100, dtype=torch.bool)
    return x, m


def make_hum(n, available=True):
    rows = []
    for i in range(n):
        vals = [float(i) + 0.1 * j for j in range(len(HUMIDITY_FEATURES))]
        vals[-2] = 0.8  # reliability
        vals[-1] = 1.0 if available else 0.0
        rows.append(vals)
    return rows


class M18HumidityTests(unittest.TestCase):
    def test_model_forward_and_branch_finite(self):
        torch.manual_seed(0)
        x, m = make_x(12)
        h = make_hum(12)
        model = HumidityAwareMLP(dropout=0.2)
        logits, mox, hum, fused = model(x, torch.tensor(h, dtype=torch.float32), feature_mask=m, return_embedding=True)
        self.assertEqual(tuple(logits.shape), (12, 7))
        self.assertEqual(tuple(mox.shape), (12, 64))
        self.assertEqual(tuple(hum.shape), (12, 16))
        self.assertEqual(tuple(fused.shape), (12, 80))
        self.assertTrue(torch.isfinite(logits).all())

    def test_missing_humidity_imputation_no_nan(self):
        torch.manual_seed(1)
        rows = [[None] * len(HUMIDITY_FEATURES) for _ in range(4)]
        means, scales = fit_humidity_scaler(rows)
        t = humidity_tensor(rows, means, scales)
        self.assertEqual(tuple(t.shape), (4, len(HUMIDITY_FEATURES)))
        self.assertTrue(torch.isfinite(t).all())
        self.assertEqual(float(t.abs().sum().item()), 0.0)
        # mixed available/missing
        mixed = make_hum(2) + [[None] * len(HUMIDITY_FEATURES)]
        means, scales = fit_humidity_scaler(mixed)
        t = humidity_tensor(mixed, means, scales)
        self.assertTrue(torch.isfinite(t).all())
        self.assertEqual(float(t[-1].abs().sum().item()), 0.0)

    def test_humidity_usable_fallback(self):
        self.assertTrue(humidity_usable(True, 0.8))
        self.assertFalse(humidity_usable(False, 0.8))
        self.assertFalse(humidity_usable(True, 0.25))
        self.assertFalse(humidity_usable(True, None))

    def test_training_missing_humidity_finite(self):
        torch.manual_seed(2)
        n = 14
        x, m = make_x(n)
        y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        h = make_hum(n, available=True); h[0] = [None] * len(HUMIDITY_FEATURES); h[0][-1] = 0.0
        y0 = y.clone()
        res = train_m18(x, y, m, h, seed=42, max_epochs=2, batch_size=7, patience=6)
        self.assertTrue(torch.equal(y, y0))
        self.assertEqual(len(res.history), 2)
        for row in res.history:
            self.assertTrue(torch.isfinite(torch.tensor(row["train_loss"])))
        # Inference with all-missing humidity.
        hm = [[None] * len(HUMIDITY_FEATURES) for _ in range(n)]
        preds = predict_m18(res.model, x, m, hm, res.normalizer, res.hum_means, res.hum_scales)
        self.assertEqual(len(preds), n)
        self.assertTrue(all(0 <= p < 7 for p in preds))

    def test_reproducible(self):
        torch.manual_seed(3)
        x, m = make_x(14); h = make_hum(14); y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        a = train_m18(x, y, m, h, seed=42, max_epochs=1, batch_size=14, patience=6)
        b = train_m18(x, y, m, h, seed=42, max_epochs=1, batch_size=14, patience=6)
        pa = predict_m18(a.model, x, m, h, a.normalizer, a.hum_means, a.hum_scales)
        pb = predict_m18(b.model, x, m, h, b.normalizer, b.hum_means, b.hum_scales)
        self.assertEqual(pa, pb)

    def test_model_uses_humidity_branch(self):
        torch.manual_seed(4)
        x, m = make_x(8); model = HumidityAwareMLP(dropout=0.2)
        h1 = torch.tensor(make_hum(8), dtype=torch.float32); h2 = h1.clone(); h2[:, 0] += 5.0
        with torch.inference_mode():
            model.eval(); l1 = model(x, h1, feature_mask=m); l2 = model(x, h2, feature_mask=m)
        self.assertGreater(float((l1 - l2).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
