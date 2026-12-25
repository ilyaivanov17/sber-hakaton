# -*- coding: utf-8 -*-
"""Focused tests for M21 source-only whole-humidity-modality dropout."""
from __future__ import annotations

import unittest

import torch

from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURES,
    HUMIDITY_FEATURE_SCHEMA_VERSION,
)
from src.torch_native.m20_residual_humidity import ResidualHumidityGateMLP
from src.torch_native.m21_humidity_modality_dropout import (
    M21_ARCHITECTURE,
    M21_CHECKPOINT_SCHEMA,
    M21_HUMIDITY_MODALITY_DROPOUT,
    HumidityModalityDropoutGateMLP,
    predict_m21,
    train_m21,
    validate_m21_checkpoint_metadata,
    validate_m21_modality_dropout_probability,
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


class M21HumidityModalityDropoutTests(unittest.TestCase):
    def test_probability_validation(self):
        for value in (0.0, 0.2, 0.999):
            self.assertEqual(validate_m21_modality_dropout_probability(value), float(value))
        for value in (-0.01, 1.0, float("nan"), float("inf"), True, "bad"):
            with self.assertRaises(ValueError):
                validate_m21_modality_dropout_probability(value)

    def test_checkpoint_metadata_contract(self):
        payload = {
            "schema": M21_CHECKPOINT_SCHEMA,
            "humidity_feature_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
            "humidity_features": HUMIDITY_FEATURES,
            "architecture": M21_ARCHITECTURE,
            "humidity_modality_dropout_probability": M21_HUMIDITY_MODALITY_DROPOUT,
        }
        validate_m21_checkpoint_metadata(payload)
        for key in (
            "schema",
            "humidity_feature_schema_version",
            "humidity_features",
            "architecture",
            "humidity_modality_dropout_probability",
        ):
            broken = dict(payload)
            broken[key] = "invalid"
            with self.assertRaises(ValueError):
                validate_m21_checkpoint_metadata(broken)

    def test_eval_is_exact_m20_inference_contract(self):
        x, mask = make_batch(12)
        humidity = torch.tensor(make_humidity(12), dtype=torch.float32)
        m20 = ResidualHumidityGateMLP(dropout=0.0).eval()
        m21 = HumidityModalityDropoutGateMLP(
            dropout=0.0, modality_dropout_probability=0.2
        ).eval()
        m21.load_state_dict(m20.state_dict())
        with torch.inference_mode():
            logits20, gate20 = m20(x, humidity, feature_mask=mask, return_gate=True)
            logits21, gate21, keep = m21(
                x, humidity, feature_mask=mask,
                return_gate=True, return_keep_mask=True,
            )
        self.assertTrue(torch.equal(keep, torch.ones_like(keep, dtype=torch.bool)))
        self.assertTrue(torch.equal(logits20, logits21))
        self.assertTrue(torch.equal(gate20, gate21))

    def test_training_uses_one_keep_decision_per_sample(self):
        x, mask = make_batch(256)
        humidity = torch.tensor(make_humidity(256), dtype=torch.float32)
        model = HumidityModalityDropoutGateMLP(
            dropout=0.0, modality_dropout_probability=0.2
        ).train()
        torch.manual_seed(701)
        logits, gate, keep = model(
            x, humidity, feature_mask=mask,
            return_gate=True, return_keep_mask=True,
        )
        self.assertEqual(tuple(logits.shape), (256, 7))
        self.assertEqual(tuple(gate.shape), (256,))
        self.assertEqual(tuple(keep.shape), (256,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.all((gate > 0) & (gate < 1)))
        keep_fraction = float(keep.float().mean())
        self.assertGreater(keep_fraction, 0.68)
        self.assertLess(keep_fraction, 0.92)
        self.assertTrue(bool(keep.any()))
        self.assertTrue(bool((~keep).any()))

    def test_modality_dropout_is_reproducible_for_fixed_seed(self):
        x, mask = make_batch(64)
        humidity = torch.tensor(make_humidity(64), dtype=torch.float32)
        model = HumidityModalityDropoutGateMLP(
            dropout=0.2, modality_dropout_probability=0.2
        ).train()
        torch.manual_seed(2026)
        first = model(
            x, humidity, feature_mask=mask,
            return_gate=True, return_keep_mask=True,
        )
        torch.manual_seed(2026)
        second = model(
            x, humidity, feature_mask=mask,
            return_gate=True, return_keep_mask=True,
        )
        for first_value, second_value in zip(first, second):
            self.assertTrue(torch.equal(first_value, second_value))

    def test_zero_modality_dropout_matches_m20_forward(self):
        x, mask = make_batch(9)
        humidity = torch.tensor(make_humidity(9), dtype=torch.float32)
        m20 = ResidualHumidityGateMLP(dropout=0.0).train()
        m21 = HumidityModalityDropoutGateMLP(
            dropout=0.0, modality_dropout_probability=0.0
        ).train()
        m21.load_state_dict(m20.state_dict())
        torch.manual_seed(333)
        logits20 = m20(x, humidity, feature_mask=mask)
        torch.manual_seed(333)
        logits21 = m21(x, humidity, feature_mask=mask)
        self.assertTrue(torch.equal(logits20, logits21))

    def test_training_persists_inner_validation_diagnostics_and_predicts(self):
        x, mask = make_batch(14)
        y = torch.tensor([i for i in range(7) for _ in range(2)], dtype=torch.long)
        h = make_humidity(14)
        h[0] = [None] * len(HUMIDITY_FEATURES)
        h[0][-2] = 0.0
        h[0][-1] = 0.0
        result = train_m21(
            x, y, mask, h, seed=42, max_epochs=2, batch_size=7, patience=6,
            validation={"x": x, "y": y, "mask": mask, "humidity": h},
        )
        self.assertEqual(len(result.history), 2)
        self.assertIn(result.best_epoch, (1, 2))
        self.assertEqual(len(result.best_validation_predictions), 14)
        self.assertEqual(len(result.best_validation_gate_values), 14)
        self.assertEqual(result.best_validation_metrics["n"], 14)
        self.assertEqual(len(result.best_validation_metrics["per_class_precision"]), 7)
        self.assertEqual(len(result.best_validation_metrics["per_class_recall"]), 7)
        self.assertEqual(len(result.best_validation_metrics["per_class_f1"]), 7)
        self.assertEqual(len(result.best_validation_metrics["confusion_matrix"]), 7)
        self.assertTrue(all(len(row) == 7 for row in result.best_validation_metrics["confusion_matrix"]))
        self.assertTrue(all(0.0 <= row["train_humidity_keep_fraction"] <= 1.0 for row in result.history))
        self.assertTrue(all(row["validation_mean_gate"] is not None for row in result.history))
        predictions, gates = predict_m21(result, x, mask, h, return_gate=True)
        self.assertEqual(len(predictions), 14)
        self.assertEqual(len(gates), 14)
        self.assertTrue(all(0 <= value < 7 for value in predictions))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in gates))

    def test_reproducible_training(self):
        x, mask = make_batch(14)
        y = torch.tensor([i for i in range(7) for _ in range(2)], dtype=torch.long)
        h = make_humidity(14)
        first = train_m21(x, y, mask, h, seed=43, max_epochs=2, batch_size=14)
        second = train_m21(x, y, mask, h, seed=43, max_epochs=2, batch_size=14)
        self.assertEqual(
            predict_m21(first, x, mask, h),
            predict_m21(second, x, mask, h),
        )
        self.assertEqual(first.history, second.history)

    def test_rejects_mismatched_training_humidity_rows(self):
        x, mask = make_batch(14)
        y = torch.tensor([i for i in range(7) for _ in range(2)], dtype=torch.long)
        with self.assertRaises(ValueError):
            train_m21(x, y, mask, make_humidity(13), seed=42)


if __name__ == "__main__":
    unittest.main()
