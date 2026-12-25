# -*- coding: utf-8 -*-
"""Targeted unit tests for the M20 sample-wise residual humidity gate."""
from __future__ import annotations

import unittest

import torch

from src.torch_native.m18_humidity import HUMIDITY_FEATURES
from src.torch_native.m20_residual_humidity import (
    M20_GATE_INITIAL_BIAS,
    ResidualHumidityGateMLP,
    predict_m20,
    train_m20,
    validate_m20_checkpoint_metadata,
)


def make_batch(n: int):
    torch.manual_seed(101)
    x = torch.randn(n, 36, 100, dtype=torch.float32) * 0.01
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    mask = torch.ones(n, 2, 17, 100, dtype=torch.bool)
    return x, mask


def make_humidity(n: int, available: bool = True):
    rows = []
    for i in range(n):
        row = [float(i) * 0.1 + j * 0.02 for j in range(len(HUMIDITY_FEATURES))]
        row[-2] = 0.8
        row[-1] = 1.0 if available else 0.0
        rows.append(row)
    return rows


class M20ResidualGateTests(unittest.TestCase):
    def test_checkpoint_metadata_contract(self):
        from src.torch_native.m18_humidity import (
            HUMIDITY_FEATURE_SCHEMA_VERSION,
        )
        from src.torch_native.m20_residual_humidity import (
            M20_ARCHITECTURE,
            M20_CHECKPOINT_SCHEMA,
        )

        payload = {
            "schema": M20_CHECKPOINT_SCHEMA,
            "humidity_feature_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
            "humidity_features": HUMIDITY_FEATURES,
            "architecture": M20_ARCHITECTURE,
        }
        validate_m20_checkpoint_metadata(payload)
        for key in ("schema", "humidity_feature_schema_version", "humidity_features", "architecture"):
            broken = dict(payload)
            broken[key] = "invalid"
            with self.assertRaises(ValueError):
                validate_m20_checkpoint_metadata(broken)

    def test_forward_shapes_gate_bounds_and_initialization(self):
        x, mask = make_batch(10)
        humidity = torch.tensor(make_humidity(10), dtype=torch.float32)
        model = ResidualHumidityGateMLP(dropout=0.0).eval()
        with torch.inference_mode():
            logits, gate = model(x, humidity, feature_mask=mask, return_gate=True)
        self.assertEqual(tuple(logits.shape), (10, 7))
        self.assertEqual(tuple(gate.shape), (10,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.all((gate > 0) & (gate < 1)))
        self.assertTrue(torch.allclose(gate, torch.sigmoid(torch.tensor(M20_GATE_INITIAL_BIAS)).expand_as(gate)))

    def test_sample_wise_gate_and_humidity_branch_have_effect(self):
        x, mask = make_batch(8)
        humidity = torch.tensor(make_humidity(8), dtype=torch.float32)
        model = ResidualHumidityGateMLP(dropout=0.0).eval()
        with torch.no_grad():
            model.gate.weight.fill_(0.01)
            _, gate_a = model(x, humidity, feature_mask=mask, return_gate=True)
            changed_humidity = humidity.clone()
            changed_humidity[:, 0] += torch.arange(8, dtype=torch.float32) * 2.0
            logits_a = model(x, humidity, feature_mask=mask)
            logits_b = model(x, changed_humidity, feature_mask=mask)
            _, gate_b = model(x, changed_humidity, feature_mask=mask, return_gate=True)
        self.assertGreater(float((gate_a - gate_b).abs().max()), 1e-7)
        self.assertGreater(float((logits_a - logits_b).abs().max()), 1e-7)

    def test_gradients_reach_humidity_projection_and_gate(self):
        x, mask = make_batch(14)
        humidity = torch.tensor(make_humidity(14), dtype=torch.float32)
        labels = torch.tensor([i for i in range(7) for _ in range(2)], dtype=torch.long)
        model = ResidualHumidityGateMLP(dropout=0.0)
        loss = torch.nn.functional.cross_entropy(
            model(x, humidity, feature_mask=mask), labels
        )
        loss.backward()
        self.assertIsNotNone(model.humidity_projection.weight.grad)
        self.assertIsNotNone(model.gate.weight.grad)
        self.assertGreater(float(model.humidity_projection.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.gate.bias.grad.abs().sum()), 0.0)

    def test_training_validation_missing_humidity_and_predict_finite(self):
        x, mask = make_batch(14)
        y = torch.tensor([i for i in range(7) for _ in range(2)], dtype=torch.long)
        h = make_humidity(14)
        h[0] = [None] * len(HUMIDITY_FEATURES)
        h[0][-1] = 0.0
        result = train_m20(
            x, y, mask, h, seed=42, max_epochs=2, batch_size=7, patience=6,
            validation={"x": x, "y": y, "mask": mask, "humidity": h},
        )
        self.assertEqual(len(result.history), 2)
        self.assertIn(result.best_epoch, (1, 2))
        self.assertTrue(all(torch.isfinite(torch.tensor(row["train_loss"])) for row in result.history))
        self.assertTrue(all(0.0 <= row["train_mean_gate"] <= 1.0 for row in result.history))
        predictions, gates = predict_m20(result, x, mask, h, return_gate=True)
        self.assertEqual(len(predictions), 14)
        self.assertEqual(len(gates), 14)
        self.assertTrue(all(0 <= value < 7 for value in predictions))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in gates))

    def test_reproducibility(self):
        x, mask = make_batch(14)
        y = torch.tensor([i for i in range(7) for _ in range(2)], dtype=torch.long)
        h = make_humidity(14)
        first = train_m20(x, y, mask, h, seed=43, max_epochs=2, batch_size=14)
        second = train_m20(x, y, mask, h, seed=43, max_epochs=2, batch_size=14)
        self.assertEqual(
            predict_m20(first, x, mask, h),
            predict_m20(second, x, mask, h),
        )


if __name__ == "__main__":
    unittest.main()
