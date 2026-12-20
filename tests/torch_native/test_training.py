from __future__ import annotations

import unittest

import torch

from src.torch_native.contracts import (
    CLASS_COUNT,
    CLASS_NAMES,
    FEATURE_MASK_SHAPE,
    INPUT_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
    pack_class_order,
)
from src.torch_native.model import MaskedCNN1D, MLPClassifier, predict_classes
from src.torch_native.training import TrainingConfig, train_source_model


def make_batch(
    samples_per_class: int = 3,
    *,
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = samples_per_class * CLASS_COUNT
    features = torch.zeros(count, INPUT_SHAPE[0], INPUT_SHAPE[1], dtype=torch.float32)
    labels = torch.arange(count, dtype=torch.int64) % CLASS_COUNT
    generator = torch.Generator(device="cpu")
    generator.manual_seed(101)
    for row in SIGNAL_ROWS:
        features[:, row, :] = torch.randn(
            count,
            INPUT_SHAPE[1],
            generator=generator,
        ) + offset
    for mask_row in MASK_ROWS:
        features[:, mask_row, :] = 1.0
    return features, labels


def run_training(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    **kwargs: object,
):
    return train_source_model(
        train_x,
        train_y,
        pack="Pack_1",
        class_order=pack_class_order("Pack_1"),
        sensor="A",
        preprocessing_version="synthetic-v1",
        **kwargs,
    )


class TestTorchSourceTraining(unittest.TestCase):
    def test_fixed_epoch_training_returns_finite_history_and_model(self) -> None:
        features, labels = make_batch()
        config = TrainingConfig(max_epochs=3, batch_size=6, seed=2026)

        result = run_training(features, labels, config=config)

        self.assertIsInstance(result.model, MLPClassifier)
        self.assertEqual(len(result.history), 3)
        self.assertEqual(result.best_epoch, 3)
        self.assertIsNone(result.best_validation_balanced_accuracy)
        self.assertTrue(all(record.epoch == i for i, record in enumerate(result.history, 1)))
        self.assertTrue(all(torch.isfinite(torch.tensor(record.train_loss)) for record in result.history))
        self.assertTrue(all(record.validation_balanced_accuracy is None for record in result.history))
        self.assertEqual(result.normalizer.means.shape, (36,))
        self.assertEqual(result.sensor, "A")

    def test_cnn_model_factory_is_mask_aware_and_trains(self) -> None:
        features, labels = make_batch()
        masks = torch.ones((features.shape[0], *FEATURE_MASK_SHAPE), dtype=torch.bool)
        config = TrainingConfig(max_epochs=2, batch_size=6, seed=77)

        result = run_training(
            features,
            labels,
            config=config,
            feature_mask=masks,
            model_factory=lambda: MaskedCNN1D(dropout=config.dropout),
        )

        self.assertIsInstance(result.model, MaskedCNN1D)
        self.assertEqual(len(result.history), 2)
        predictions = predict_classes(result.model, features, feature_mask=masks)
        self.assertEqual(tuple(predictions.shape), (features.shape[0],))

    def test_normalizer_is_fitted_from_source_train_not_validation(self) -> None:
        train_x, train_y = make_batch(offset=0.0)
        valid_x, valid_y = make_batch(offset=500.0)
        config = TrainingConfig(max_epochs=2, batch_size=18, seed=17)

        result = run_training(
            train_x,
            train_y,
            config=config,
            validation_features=valid_x,
            validation_labels=valid_y,
        )

        self.assertLess(float(result.normalizer.means[0].item()), 10.0)
        self.assertGreater(float(valid_x[:, 0, :].mean().item()), 400.0)
        self.assertEqual(len(result.history), 2)
        self.assertTrue(
            all(record.validation_balanced_accuracy is not None for record in result.history)
        )

    def test_validation_early_stopping_uses_only_validation_ba(self) -> None:
        train_x, train_y = make_batch()
        valid_x, valid_y = make_batch(offset=0.01)
        config = TrainingConfig(
            max_epochs=4,
            batch_size=18,
            patience=2,
            min_delta=1.0,
            seed=23,
        )

        result = run_training(
            train_x,
            train_y,
            config=config,
            validation_features=valid_x,
            validation_labels=valid_y,
        )

        self.assertGreaterEqual(result.best_epoch, 1)
        self.assertLessEqual(result.best_epoch, len(result.history))
        self.assertEqual(len(result.history), 3)
        self.assertEqual(result.best_epoch, 1)
        self.assertIsNotNone(result.best_validation_balanced_accuracy)
        self.assertTrue(
            all(
                record.validation_balanced_accuracy is not None
                for record in result.history
            )
        )
        self.assertFalse(result.model.training)

    def test_validation_feature_and_label_arguments_must_be_paired(self) -> None:
        train_x, train_y = make_batch()
        valid_x, _ = make_batch()
        with self.assertRaisesRegex(ValueError, "must be supplied together"):
            run_training(
                train_x,
                train_y,
                validation_features=valid_x,
            )

    def test_source_train_must_contain_all_seven_classes(self) -> None:
        features, labels = make_batch()
        keep = labels != (CLASS_COUNT - 1)
        with self.assertRaisesRegex(ValueError, "missing required classes"):
            run_training(features[keep], labels[keep])

    def test_inner_validation_must_contain_all_seven_classes(self) -> None:
        train_x, train_y = make_batch()
        valid_x, valid_y = make_batch()
        keep = valid_y != (CLASS_COUNT - 2)
        with self.assertRaisesRegex(ValueError, "missing required classes"):
            run_training(
                train_x,
                train_y,
                validation_features=valid_x[keep],
                validation_labels=valid_y[keep],
            )

    def test_pack_class_order_must_be_scoped_and_unique(self) -> None:
        features, labels = make_batch()
        wrong_order = [f"Pack_2::{name}" for name in CLASS_NAMES]
        with self.assertRaisesRegex(ValueError, "scoped to the selected Pack"):
            train_source_model(
                features,
                labels,
                pack="Pack_1",
                class_order=wrong_order,
                sensor="A",
                preprocessing_version="synthetic-v1",
            )
        duplicate = list(pack_class_order("Pack_1"))
        duplicate[-1] = duplicate[-2]
        with self.assertRaisesRegex(ValueError, "7 unique labels"):
            train_source_model(
                features,
                labels,
                pack="Pack_1",
                class_order=duplicate,
                sensor="A",
                preprocessing_version="synthetic-v1",
            )

    def test_training_is_repeatable_for_the_same_seed(self) -> None:
        features, labels = make_batch(samples_per_class=2)
        config = TrainingConfig(max_epochs=2, batch_size=6, seed=417)
        first = run_training(features, labels, config=config)
        second = run_training(features, labels, config=config)

        for name, value in first.model.state_dict().items():
            self.assertTrue(torch.equal(value, second.model.state_dict()[name]))
        self.assertEqual(
            [record.train_loss for record in first.history],
            [record.train_loss for record in second.history],
        )

    def test_prediction_works_on_the_trained_single_sensor_model(self) -> None:
        features, labels = make_batch(samples_per_class=2)
        config = TrainingConfig(max_epochs=2, batch_size=6)
        result = run_training(features, labels, config=config)

        predictions = predict_classes(result.model, features[:5])
        self.assertEqual(tuple(predictions.shape), (5,))
        self.assertEqual(predictions.dtype, torch.int64)

    def test_training_rejects_invalid_sensor_or_preprocessing_identity(self) -> None:
        features, labels = make_batch()
        with self.assertRaisesRegex(ValueError, "sensor"):
            train_source_model(
                features,
                labels,
                pack="Pack_1",
                class_order=pack_class_order("Pack_1"),
                sensor="C",
                preprocessing_version="synthetic-v1",
            )
        with self.assertRaisesRegex(ValueError, "preprocessing_version"):
            train_source_model(
                features,
                labels,
                pack="Pack_1",
                class_order=pack_class_order("Pack_1"),
                sensor="A",
                preprocessing_version=" ",
            )

    def test_training_config_rejects_invalid_values(self) -> None:
        for kwargs in (
            {"max_epochs": 0},
            {"batch_size": 0},
            {"patience": 0},
            {"learning_rate": 0.0},
            {"weight_decay": -1e-4},
            {"dropout": 1.0},
            {"min_delta": -0.1},
            {"seed": -1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((ValueError, TypeError)):
                    TrainingConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
