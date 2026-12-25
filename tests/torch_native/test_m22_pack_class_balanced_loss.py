# -*- coding: utf-8 -*-
"""Focused tests for M22 source-only square-root Pack×class-balanced loss."""
from __future__ import annotations

import inspect
import unittest

import torch
import torch.nn.functional as F

from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURES,
    HUMIDITY_FEATURE_SCHEMA_VERSION,
)
from src.torch_native.m20_residual_humidity import (
    M20_ARCHITECTURE,
    ResidualHumidityGateMLP,
)
from src.torch_native.m22_pack_class_balanced_loss import (
    M22_ALPHA,
    M22_ARCHITECTURE,
    M22_CHECKPOINT_SCHEMA,
    M22_OBJECTIVE,
    M22_PACKS,
    M22Model,
    pack_balanced_cross_entropy,
    pack_class_sample_weights,
    predict_m22,
    train_m22,
    validate_m22_checkpoint_metadata,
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


def make_balanced_labels_and_packs():
    labels = []
    packs = []
    for class_id in range(7):
        labels.extend([class_id] * 3)
        packs.extend(["Pack_1", "Pack_2", "Pack_2"])
    return torch.tensor(labels, dtype=torch.long), packs


class M22PackClassBalancedLossTests(unittest.TestCase):
    def test_formula_exactly_preserves_class_mass_and_mean_one(self):
        labels, packs = make_balanced_labels_and_packs()
        weights, diagnostics = pack_class_sample_weights(labels, packs)
        expected = labels.numel() / 7.0

        self.assertEqual(tuple(weights.shape), (labels.numel(),))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue(torch.all(weights > 0))
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertAlmostEqual(float(weights.sum()), float(labels.numel()), places=5)
        for class_id in range(7):
            class_mass = float(weights[labels == class_id].sum())
            self.assertAlmostEqual(class_mass, expected, places=6)
            self.assertEqual(diagnostics["active_pack_count_by_class"][str(class_id)], 2)

        # With one sample in Pack_1 and two in Pack_2, their class-cell
        # objective masses must be in the ratio sqrt(1):sqrt(2).
        for class_id in range(7):
            p1_mass = diagnostics["pack_class_weight_mass"]["Pack_1"][f"class_{class_id}"]
            p2_mass = diagnostics["pack_class_weight_mass"]["Pack_2"][f"class_{class_id}"]
            self.assertAlmostEqual(p2_mass / p1_mass, 2.0 ** 0.5, places=6)

    def test_absent_pack_class_cells_use_active_packs_only(self):
        labels, packs = make_balanced_labels_and_packs()
        weights, diagnostics = pack_class_sample_weights(labels, packs)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertEqual(diagnostics["active_packs_by_class"]["0"], ["Pack_1", "Pack_2"])
        self.assertEqual(diagnostics["active_packs_by_class"]["6"], ["Pack_1", "Pack_2"])
        for class_id in range(7):
            self.assertEqual(
                diagnostics["pack_class_counts"]["Pack_3"][str(class_id)], 0
            )
            self.assertEqual(
                diagnostics["pack_class_weight_mass"]["Pack_3"][f"class_{class_id}"], 0.0
            )

    def test_rejects_missing_global_class(self):
        labels, packs = make_balanced_labels_and_packs()
        keep = labels != 6
        with self.assertRaisesRegex(ValueError, "missing canonical classes"):
            pack_class_sample_weights(labels[keep], [p for p, k in zip(packs, keep.tolist()) if k])

    def test_rejects_invalid_alpha_and_pack_ids(self):
        labels, packs = make_balanced_labels_and_packs()
        for bad_alpha in (0.0, 0.25, 0.75, 1.0, float("nan"), float("inf"), True):
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(ValueError):
                    pack_class_sample_weights(labels, packs, alpha=bad_alpha)
        invalid = list(packs)
        invalid[0] = "Pack_5"
        with self.assertRaisesRegex(ValueError, "unknown source Pack"):
            pack_class_sample_weights(labels, invalid)

    def test_rejects_pack_and_label_shape_mismatches(self):
        labels, packs = make_balanced_labels_and_packs()
        with self.assertRaisesRegex(ValueError, "match the source TRAIN"):
            pack_class_sample_weights(labels, packs[:-1])
        with self.assertRaises(ValueError):
            pack_class_sample_weights(labels.reshape(7, 3), packs)
        bad = labels.clone()
        bad[0] = 7
        with self.assertRaises(ValueError):
            pack_class_sample_weights(bad, packs)

    def test_weighted_cross_entropy_matches_manual_per_sample_formula(self):
        torch.manual_seed(22)
        logits = torch.randn(15, 7, requires_grad=True)
        labels = torch.arange(15, dtype=torch.long) % 7
        weights = torch.linspace(0.5, 1.5, 15)
        actual = pack_balanced_cross_entropy(logits, labels, weights)
        expected = (
            F.cross_entropy(logits, labels, reduction="none") * weights
        ).mean()
        self.assertTrue(torch.allclose(actual, expected, atol=1e-8, rtol=1e-7))
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_weighted_cross_entropy_rejects_invalid_weights(self):
        logits = torch.randn(7, 7)
        labels = torch.arange(7, dtype=torch.long)
        for bad in (
            torch.zeros(7),
            torch.full((7,), float("nan")),
            torch.ones(6),
        ):
            with self.subTest(weights=bad):
                with self.assertRaises(ValueError):
                    pack_balanced_cross_entropy(logits, labels, bad)

    def test_m22_topology_is_unchanged_m20_and_pack_is_not_forward_input(self):
        self.assertIs(M22Model, ResidualHumidityGateMLP)
        self.assertEqual(M22_ARCHITECTURE, M20_ARCHITECTURE)
        parameters = inspect.signature(M22Model.forward).parameters
        self.assertNotIn("pack_ids", parameters)
        self.assertNotIn("pack_id", parameters)

        x, mask = make_batch(8)
        humidity = torch.tensor(make_humidity(8), dtype=torch.float32)
        m20 = ResidualHumidityGateMLP(dropout=0.0).eval()
        m22 = M22Model(dropout=0.0).eval()
        m22.load_state_dict(m20.state_dict())
        with torch.inference_mode():
            logits20, gate20 = m20(x, humidity, feature_mask=mask, return_gate=True)
            logits22, gate22 = m22(x, humidity, feature_mask=mask, return_gate=True)
        self.assertTrue(torch.equal(logits20, logits22))
        self.assertTrue(torch.equal(gate20, gate22))

    def test_checkpoint_metadata_contract(self):
        payload = {
            "schema": M22_CHECKPOINT_SCHEMA,
            "humidity_feature_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
            "humidity_features": HUMIDITY_FEATURES,
            "architecture": M22_ARCHITECTURE,
            "training_objective": M22_OBJECTIVE,
            "pack_balance_alpha": M22_ALPHA,
        }
        validate_m22_checkpoint_metadata(payload)
        for key in payload:
            broken = dict(payload)
            broken[key] = "invalid"
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate_m22_checkpoint_metadata(broken)

    def test_train_and_predict_persist_inner_metrics_without_validation_pack_metadata(self):
        x, mask = make_batch(21)
        y, packs = make_balanced_labels_and_packs()
        humidity = make_humidity(21)
        # One unavailable humidity row exercises the existing M18 schema path.
        humidity[0] = [None] * len(HUMIDITY_FEATURES)
        humidity[0][-2] = 0.0
        humidity[0][-1] = 0.0
        idx_train = torch.arange(21, dtype=torch.long)
        result = train_m22(
            x, y, mask, humidity, packs, seed=42, max_epochs=2,
            batch_size=7, patience=6,
            validation={
                "x": x.index_select(0, idx_train),
                "y": y.index_select(0, idx_train),
                "mask": mask.index_select(0, idx_train),
                "humidity": humidity,
            },
        )
        self.assertEqual(len(result.history), 2)
        self.assertIn(result.best_epoch, (1, 2))
        self.assertEqual(len(result.best_validation_predictions), 21)
        self.assertEqual(len(result.best_validation_gate_values), 21)
        self.assertEqual(result.best_validation_metrics["n"], 21)
        self.assertEqual(len(result.best_validation_metrics["per_class_recall"]), 7)
        self.assertEqual(len(result.best_validation_metrics["confusion_matrix"]), 7)
        self.assertTrue(all(len(row) == 7 for row in result.best_validation_metrics["confusion_matrix"]))
        self.assertAlmostEqual(result.train_weight_diagnostics["mean_sample_weight"], 1.0, places=6)
        self.assertLess(result.train_weight_diagnostics["max_class_mass_absolute_error"], 1e-5)
        self.assertTrue(all(row["train_weight_mean"] == 1.0 for row in result.history))
        self.assertTrue(all(row["validation_mean_gate"] is not None for row in result.history))
        predictions, gates = predict_m22(result, x, mask, humidity, return_gate=True)
        self.assertEqual(len(predictions), 21)
        self.assertEqual(len(gates), 21)
        self.assertTrue(all(0 <= value < 7 for value in predictions))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in gates))

    def test_trainer_rejects_alpha_change_from_preregistered_value(self):
        x, mask = make_batch(21)
        y, packs = make_balanced_labels_and_packs()
        humidity = make_humidity(21)
        with self.assertRaisesRegex(ValueError, "alpha is frozen at 0.5"):
            train_m22(x, y, mask, humidity, packs, seed=42, alpha=0.75, max_epochs=1)

    def test_train_fails_closed_if_source_train_pack_ids_missing(self):
        x, mask = make_batch(21)
        y, packs = make_balanced_labels_and_packs()
        humidity = make_humidity(21)
        with self.assertRaisesRegex(ValueError, "pack_ids must match"):
            train_m22(x, y, mask, humidity, packs[:-1], seed=42, max_epochs=1)

    def test_training_is_reproducible_for_fixed_seed_and_weights(self):
        x, mask = make_batch(21)
        y, packs = make_balanced_labels_and_packs()
        humidity = make_humidity(21)
        first = train_m22(x, y, mask, humidity, packs, seed=43, max_epochs=2, batch_size=21)
        second = train_m22(x, y, mask, humidity, packs, seed=43, max_epochs=2, batch_size=21)
        self.assertEqual(first.history, second.history)
        self.assertEqual(
            predict_m22(first, x, mask, humidity),
            predict_m22(second, x, mask, humidity),
        )


if __name__ == "__main__":
    unittest.main()
