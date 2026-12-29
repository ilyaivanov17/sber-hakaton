from __future__ import annotations

import inspect
import unittest

import torch

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.phase_residual import PHASE_RESIDUAL_SHAPE
from src.torch_native.phase_residual_adaptation import (
    PhaseResidualAdaptationConfig,
    predict_phase_residual_adapted,
    train_phase_residual_adaptation,
    train_phase_residual_paired_contrastive,
)


def make_batch(samples: int, *, offset: float = 0.0, seed: int = 4407):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    features = torch.randn((samples, *PHASE_RESIDUAL_SHAPE), generator=generator, dtype=torch.float32) + offset
    mask = torch.ones_like(features, dtype=torch.bool)
    labels = torch.arange(samples, dtype=torch.int64) % CLASS_COUNT
    return features, mask, labels


def run_uda(method: str, *, seed: int = 2026, **kwargs: object):
    source_x, source_mask, source_y = make_batch(14, seed=11)
    target_x, target_mask, _ = make_batch(7, offset=0.7, seed=22)
    return train_phase_residual_adaptation(
        source_x,
        source_mask,
        source_y,
        target_x,
        target_mask,
        target_calibration_ids=[f"t{i}" for i in range(7)],
        evaluation_ids=[f"e{i}" for i in range(5)],
        pack="Pack_1",
        class_order=pack_class_order("Pack_1"),
        sensor="A",
        preprocessing_version="phase-residual-synthetic-v1",
        config=PhaseResidualAdaptationConfig(method=method, max_epochs=2, batch_size=7, adaptation_weight=0.25, seed=seed),
        **kwargs,
    )


class TestPhaseResidualAdaptation(unittest.TestCase):
    def test_coral_mmd_dann_finite_and_prediction_shape(self) -> None:
        for method in ("coral", "mmd", "dann"):
            with self.subTest(method=method):
                result = run_uda(method)
                self.assertEqual(result.method, method)
                self.assertEqual(len(result.history), 2)
                self.assertEqual(result.source_train_count, 14)
                self.assertEqual(result.target_calibration_count, 7)
                self.assertEqual(len(result.target_calibration_roster_sha256), 64)
                self.assertTrue(result.evaluation_overlap_checked)
                self.assertFalse(result.model.training)
                for row in result.history:
                    self.assertTrue(torch.isfinite(torch.tensor(row["train_loss"])))
                    self.assertTrue(torch.isfinite(torch.tensor(row["source_ce_loss"])))
                    self.assertTrue(torch.isfinite(torch.tensor(row["adaptation_loss"])))
                x, mask, _ = make_batch(8, seed=33)
                preds = predict_phase_residual_adapted(result, x, mask)
                self.assertEqual(len(preds), 8)
                self.assertTrue(all(0 <= p < CLASS_COUNT for p in preds))

    def test_source_normalizer_not_fit_on_shifted_target(self) -> None:
        source_x, source_mask, source_y = make_batch(14, seed=11)
        target_x, target_mask, _ = make_batch(7, offset=50.0, seed=22)
        result = train_phase_residual_adaptation(
            source_x, source_mask, source_y, target_x, target_mask,
            target_calibration_ids=[f"t{i}" for i in range(7)],
            pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="A",
            preprocessing_version="phase-residual-synthetic-v1",
            config=PhaseResidualAdaptationConfig(method="coral", max_epochs=1, batch_size=7, seed=1),
        )
        self.assertLess(float(result.normalizer.means[0, 0, 0, 0].item()), 10.0)
        self.assertGreater(float(target_x.mean().item()), 40.0)
        self.assertEqual(result.normalizer.source_train_count, 14)

    def test_target_calibration_overlap_and_duplicates_rejected(self) -> None:
        source_x, source_mask, source_y = make_batch(14, seed=11)
        target_x, target_mask, _ = make_batch(7, offset=0.7, seed=22)
        with self.assertRaises(ValueError):
            train_phase_residual_adaptation(
                source_x, source_mask, source_y, target_x, target_mask,
                target_calibration_ids=[f"t{i}" for i in range(7)],
                evaluation_ids=["t3", "e1"], pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="A",
                preprocessing_version="phase-residual-synthetic-v1",
                config=PhaseResidualAdaptationConfig(method="coral", max_epochs=1, batch_size=7),
            )
        with self.assertRaises(ValueError):
            train_phase_residual_adaptation(
                source_x, source_mask, source_y, target_x, target_mask,
                target_calibration_ids=["dup"] * 7, pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="A",
                preprocessing_version="phase-residual-synthetic-v1",
                config=PhaseResidualAdaptationConfig(method="coral", max_epochs=1, batch_size=7),
            )

    def test_paired_contrastive_exact_pair_alignment_and_no_target_labels(self) -> None:
        source_x, source_mask, source_y = make_batch(14, seed=11)
        target_x, target_mask, _ = make_batch(14, offset=0.4, seed=22)
        source_ids = [f"p{i}" for i in range(14)]
        target_ids = list(reversed(source_ids))
        result = train_phase_residual_paired_contrastive(
            source_x, source_mask, source_y, source_ids,
            target_x, target_mask, target_ids,
            evaluation_ids=["e0", "e1"], pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="B",
            preprocessing_version="phase-residual-synthetic-v1",
            config=PhaseResidualAdaptationConfig(method="paired_contrastive", max_epochs=2, batch_size=7, adaptation_weight=0.2, seed=3),
        )
        self.assertEqual(result.method, "paired_contrastive")
        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.target_calibration_count, 14)
        self.assertEqual(len(result.target_calibration_roster_sha256), 64)
        self.assertTrue(all(torch.isfinite(torch.tensor(row["paired_contrastive_loss"])) for row in result.history))
        with self.assertRaises(ValueError):
            train_phase_residual_paired_contrastive(
                source_x, source_mask, source_y, source_ids,
                target_x, target_mask, [f"other{i}" for i in range(14)],
                pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="B",
                preprocessing_version="phase-residual-synthetic-v1",
                config=PhaseResidualAdaptationConfig(method="paired_contrastive", max_epochs=1, batch_size=7),
            )

    def test_adaptation_public_api_has_no_target_label_argument(self) -> None:
        for fn in (train_phase_residual_adaptation, train_phase_residual_paired_contrastive):
            params = inspect.signature(fn).parameters
            self.assertNotIn("target_labels", params)
            self.assertNotIn("target_pair_labels", params)

    def test_method_and_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            PhaseResidualAdaptationConfig(method="unknown")
        source_x, source_mask, source_y = make_batch(14, seed=11)
        target_x, target_mask, _ = make_batch(7, offset=0.7, seed=22)
        with self.assertRaises(ValueError):
            train_phase_residual_adaptation(
                source_x, source_mask, source_y, target_x, target_mask,
                target_calibration_ids=[f"t{i}" for i in range(7)],
                pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="A",
                preprocessing_version="phase-residual-synthetic-v1",
                config=PhaseResidualAdaptationConfig(method="paired_contrastive", max_epochs=1),
            )
        with self.assertRaises(ValueError):
            train_phase_residual_adaptation(
                source_x, source_mask, source_y, target_x, target_mask,
                target_calibration_ids=[f"t{i}" for i in range(7)],
                pack="Pack_1", class_order=pack_class_order("Pack_1"), sensor="A",
                preprocessing_version="phase-residual-synthetic-v1",
                config=PhaseResidualAdaptationConfig(method="coral", max_epochs=1, batch_size=7),
                source_validation_features=source_x,
                source_validation_mask=source_mask,
                source_validation_labels=None,
            )


if __name__ == "__main__":
    unittest.main()
