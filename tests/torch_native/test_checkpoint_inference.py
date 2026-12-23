from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.checkpoint import load_training_checkpoint, save_training_checkpoint
from src.torch_native.checkpoint_inference import predict_with_loaded_checkpoint
from src.torch_native.contracts import (
    CLASS_COUNT,
    CLASS_NAMES,
    FEATURE_MASK_SHAPE,
    INPUT_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
)
from src.torch_native.model import MaskedCNN1D, predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.training import TrainingConfig, train_source_model


PACK = "Pack_1"
CLASS_ORDER = tuple(f"{PACK}::{name}" for name in CLASS_NAMES)
SENSOR = "A"
PREPROCESSING_VERSION = "synthetic-v1"


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.zeros(CLASS_COUNT * 2, INPUT_SHAPE[0], INPUT_SHAPE[1], dtype=torch.float32)
    labels = torch.arange(CLASS_COUNT * 2, dtype=torch.int64) % CLASS_COUNT
    generator = torch.Generator(device="cpu")
    generator.manual_seed(41)
    for row in SIGNAL_ROWS:
        features[:, row, :] = torch.randn(
            features.shape[0], INPUT_SHAPE[1], generator=generator
        )
    for row in MASK_ROWS:
        features[:, row, :] = 1.0
    masks = torch.ones((features.shape[0], *FEATURE_MASK_SHAPE), dtype=torch.bool)
    return features, labels, masks


class TestCheckpointInference(unittest.TestCase):
    def _trained_checkpoint(self, *, cnn: bool, dropout: float = 0.0):
        features, labels, masks = _batch()
        config = TrainingConfig(max_epochs=2, batch_size=6, seed=17, dropout=dropout)
        factory = (lambda: MaskedCNN1D(dropout=dropout)) if cnn else None
        result = train_source_model(
            features,
            labels,
            pack=PACK,
            class_order=CLASS_ORDER,
            sensor=SENSOR,
            preprocessing_version=PREPROCESSING_VERSION,
            config=config,
            feature_mask=masks,
            model_factory=factory,
        )
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "model.pt"
        save_training_checkpoint(path, result)
        restored = load_training_checkpoint(
            path,
            expected_pack=PACK,
            expected_class_order=CLASS_ORDER,
            expected_sensor=SENSOR,
            expected_preprocessing_version=PREPROCESSING_VERSION,
            device="cpu",
        )
        return restored, features, masks

    def test_loaded_checkpoint_predicts_without_retraining_for_mlp_and_cnn(self) -> None:
        for cnn in (False, True):
            with self.subTest(cnn=cnn):
                restored, features, masks = self._trained_checkpoint(cnn=cnn)
                sample_ids = tuple(f"sample-{index}" for index in range(features.shape[0]))
                prediction = predict_with_loaded_checkpoint(
                    restored,
                    features,
                    masks,
                    sample_ids=sample_ids,
                )
                manually_normalized = apply_normalizer(
                    features, restored.normalizer, feature_mask=masks
                )
                manual = predict_classes(
                    restored.model, manually_normalized, feature_mask=masks
                )
                self.assertTrue(torch.equal(prediction.predicted_class_indices, manual))
                self.assertEqual(prediction.sample_ids, sample_ids)
                self.assertEqual(prediction.pack, PACK)
                self.assertEqual(prediction.source_sensor, SENSOR)
                self.assertEqual(prediction.class_order, CLASS_ORDER)
                self.assertEqual(prediction.model_architecture, restored.model.architecture)
                self.assertEqual(prediction.preprocessing_version, PREPROCESSING_VERSION)
                self.assertEqual(
                    tuple(prediction.predicted_class_indices.shape),
                    (features.shape[0],),
                )

    def test_mask_aware_checkpoint_rejects_missing_mask_and_bad_ids(self) -> None:
        restored, features, masks = self._trained_checkpoint(cnn=False)
        with self.assertRaisesRegex(ValueError, "feature_mask is required"):
            predict_with_loaded_checkpoint(restored, features)
        with self.assertRaisesRegex(ValueError, "sample_ids length"):
            predict_with_loaded_checkpoint(
                restored,
                features,
                masks,
                sample_ids=("only-one",),
            )
        with self.assertRaises(ValueError):
            predict_with_loaded_checkpoint(
                restored,
                features,
                torch.zeros_like(masks),
            )

        with self.assertRaisesRegex(ValueError, "sample_ids must be unique"):
            predict_with_loaded_checkpoint(
                restored,
                features,
                masks,
                sample_ids=("duplicate",) * features.shape[0],
            )


    def test_inference_uses_eval_mode_and_restores_training_mode(self) -> None:
        restored, features, masks = self._trained_checkpoint(cnn=False, dropout=0.5)
        restored.model.train()

        first = predict_with_loaded_checkpoint(restored, features, masks)
        self.assertTrue(restored.model.training)

        second = predict_with_loaded_checkpoint(restored, features, masks)
        self.assertTrue(restored.model.training)
        self.assertTrue(
            torch.equal(first.predicted_class_indices, second.predicted_class_indices)
        )


if __name__ == "__main__":
    unittest.main()
