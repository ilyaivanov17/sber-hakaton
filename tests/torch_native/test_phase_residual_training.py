from __future__ import annotations

import unittest

import torch

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.phase_residual import PHASE_RESIDUAL_SHAPE, PhaseResidualMLP
from src.torch_native.phase_residual_training import train_phase_residual_model
from src.torch_native.training import TrainingConfig


def make_batch(
    samples_per_class: int = 2,
    *,
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = samples_per_class * CLASS_COUNT
    generator = torch.Generator(device="cpu")
    generator.manual_seed(3021)
    features = torch.randn(
        (count, *PHASE_RESIDUAL_SHAPE),
        generator=generator,
        dtype=torch.float32,
    ) + offset
    mask = torch.ones_like(features, dtype=torch.bool)
    labels = torch.arange(count, dtype=torch.int64) % CLASS_COUNT
    return features, mask, labels


def run_training(
    features: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    **kwargs: object,
):
    return train_phase_residual_model(
        features,
        mask,
        labels,
        pack="Pack_1",
        class_order=pack_class_order("Pack_1"),
        sensor="A",
        preprocessing_version="phase-residual-synthetic-v1",
        **kwargs,
    )


class TestPhaseResidualTraining(unittest.TestCase):
    def test_fixed_epoch_training_returns_model_and_source_normalizer(self) -> None:
        features, mask, labels = make_batch()
        config = TrainingConfig(max_epochs=2, batch_size=7, seed=2026)

        result = run_training(features, mask, labels, config=config)

        self.assertIsInstance(result.model, PhaseResidualMLP)
        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.best_epoch, 2)
        self.assertIsNone(result.best_validation_balanced_accuracy)
        self.assertEqual(tuple(result.normalizer.means.shape), PHASE_RESIDUAL_SHAPE)
        self.assertEqual(result.normalizer.source_train_count, features.shape[0])
        self.assertEqual(result.sensor, "A")
        self.assertEqual(result.pack, "Pack_1")
        self.assertFalse(result.model.training)
        self.assertTrue(
            all(torch.isfinite(torch.tensor(item.train_loss)) for item in result.history)
        )

    def test_normalizer_is_fitted_from_source_train_not_validation(self) -> None:
        train_x, train_mask, train_y = make_batch(offset=0.0)
        valid_x, valid_mask, valid_y = make_batch(offset=500.0)
        config = TrainingConfig(max_epochs=2, batch_size=14, seed=17)

        result = run_training(
            train_x,
            train_mask,
            train_y,
            config=config,
            source_validation_features=valid_x,
            source_validation_mask=valid_mask,
            source_validation_labels=valid_y,
        )

        self.assertLess(float(result.normalizer.means[0, 0, 0, 0].item()), 10.0)
        self.assertGreater(float(valid_x.mean().item()), 400.0)
        self.assertEqual(result.normalizer.source_train_count, train_x.shape[0])
        self.assertTrue(
            all(item.validation_balanced_accuracy is not None for item in result.history)
        )

    def test_validation_early_stopping_uses_only_source_validation_ba(self) -> None:
        train_x, train_mask, train_y = make_batch()
        valid_x, valid_mask, valid_y = make_batch(offset=0.01)
        config = TrainingConfig(
            max_epochs=4,
            batch_size=14,
            patience=2,
            min_delta=1.0,
            seed=23,
        )

        result = run_training(
            train_x,
            train_mask,
            train_y,
            config=config,
            source_validation_features=valid_x,
            source_validation_mask=valid_mask,
            source_validation_labels=valid_y,
        )

        self.assertEqual(len(result.history), 3)
        self.assertEqual(result.best_epoch, 1)
        self.assertIsNotNone(result.best_validation_balanced_accuracy)

    def test_training_is_repeatable_for_the_same_seed(self) -> None:
        features, mask, labels = make_batch(samples_per_class=1)
        config = TrainingConfig(max_epochs=2, batch_size=7, seed=417)
        first = run_training(features, mask, labels, config=config)
        second = run_training(features, mask, labels, config=config)

        for name, value in first.model.state_dict().items():
            self.assertTrue(torch.equal(value, second.model.state_dict()[name]))
        self.assertEqual(
            [record.train_loss for record in first.history],
            [record.train_loss for record in second.history],
        )

    def test_requires_all_seven_classes_and_pack_scoped_order(self) -> None:
        features, mask, labels = make_batch()
        keep = labels != (CLASS_COUNT - 1)
        with self.assertRaisesRegex(ValueError, "missing required classes"):
            run_training(features[keep], mask[keep], labels[keep])

        wrong_order = tuple(f"Pack_2::{name}" for name in (
            "air", "Analyte_1", "Analyte_2", "Analyte_3",
            "Analyte_4", "Analyte_5", "Analyte_6",
        ))
        with self.assertRaisesRegex(ValueError, "Pack-scoped"):
            train_phase_residual_model(
                features,
                mask,
                labels,
                pack="Pack_1",
                class_order=wrong_order,
                sensor="A",
                preprocessing_version="phase-residual-synthetic-v1",
            )

    def test_validation_tensors_must_be_supplied_together(self) -> None:
        features, mask, labels = make_batch()
        valid_x, valid_mask, valid_y = make_batch()
        with self.assertRaisesRegex(ValueError, "must be supplied together"):
            run_training(
                features,
                mask,
                labels,
                source_validation_features=valid_x,
                source_validation_mask=valid_mask,
            )
        with self.assertRaisesRegex(ValueError, "sensor"):
            train_phase_residual_model(
                features,
                mask,
                labels,
                pack="Pack_1",
                class_order=pack_class_order("Pack_1"),
                sensor="C",
                preprocessing_version="phase-residual-synthetic-v1",
            )


if __name__ == "__main__":
    unittest.main()
