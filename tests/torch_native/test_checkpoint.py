from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_TYPE,
    load_training_checkpoint,
    read_training_checkpoint_metadata,
    save_training_checkpoint,
)
from src.torch_native.contracts import (
    CLASS_COUNT,
    CLASS_NAMES,
    FEATURE_MASK_SHAPE,
    INPUT_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
)
from src.torch_native.model import CNN_MODEL_ARCHITECTURE, MaskedCNN1D, predict_classes
from src.torch_native.normalization import apply_normalizer
from src.torch_native.training import TrainingConfig, train_source_model


PACK = "Pack_1"
CLASS_ORDER = tuple(f"{PACK}::{name}" for name in CLASS_NAMES)
SENSOR = "A"
PREPROCESSING_VERSION = "synthetic-v1"


def make_batch(samples_per_class: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    count = samples_per_class * CLASS_COUNT
    features = torch.zeros(count, INPUT_SHAPE[0], INPUT_SHAPE[1], dtype=torch.float32)
    labels = torch.arange(count, dtype=torch.int64) % CLASS_COUNT
    generator = torch.Generator(device="cpu")
    generator.manual_seed(73)
    for row in SIGNAL_ROWS:
        features[:, row, :] = torch.randn(count, INPUT_SHAPE[1], generator=generator)
    for mask_row in MASK_ROWS:
        features[:, mask_row, :] = 1.0
    return features, labels


def make_result(device: torch.device | str = "cpu"):
    features, labels = make_batch()
    result = train_source_model(
        features.to(device),
        labels.to(device),
        pack=PACK,
        class_order=CLASS_ORDER,
        sensor=SENSOR,
        preprocessing_version=PREPROCESSING_VERSION,
        config=TrainingConfig(max_epochs=2, batch_size=6, seed=991),
        device=device,
    )
    return result, features


def expected_identity(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "expected_pack": PACK,
        "expected_class_order": CLASS_ORDER,
        "expected_sensor": SENSOR,
        "expected_preprocessing_version": PREPROCESSING_VERSION,
        "device": "cpu",
    }
    values.update(overrides)
    return values


class TestTorchCheckpointIO(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "model.pt"
        self.result, self.features = make_result()

    def save_and_load(self):
        save_training_checkpoint(self.path, self.result)
        return load_training_checkpoint(self.path, **expected_identity())

    def test_round_trip_restores_model_normalizer_and_training_metadata(self) -> None:
        original_normalized = apply_normalizer(self.features, self.result.normalizer)
        original_predictions = predict_classes(self.result.model, original_normalized)
        restored = self.save_and_load()
        restored_features = apply_normalizer(self.features, restored.normalizer)
        restored_predictions = predict_classes(restored.model, restored_features)

        self.assertTrue(torch.equal(original_predictions, restored_predictions))
        self.assertEqual(restored.pack, PACK)
        self.assertEqual(restored.class_order, CLASS_ORDER)
        self.assertEqual(restored.sensor, SENSOR)
        self.assertEqual(restored.preprocessing_version, PREPROCESSING_VERSION)
        self.assertEqual(restored.best_epoch, self.result.best_epoch)
        self.assertEqual(restored.history, self.result.history)
        self.assertTrue(torch.equal(restored.normalizer.means, self.result.normalizer.means))
        self.assertTrue(torch.equal(restored.normalizer.scales, self.result.normalizer.scales))
        self.assertTrue(torch.equal(restored.normalizer.valid_counts, self.result.normalizer.valid_counts))
        self.assertFalse(restored.model.training)

    def test_round_trip_preserves_validation_history_and_best_epoch(self) -> None:
        features, labels = make_batch()
        result = train_source_model(
            features,
            labels,
            pack=PACK,
            class_order=CLASS_ORDER,
            sensor=SENSOR,
            preprocessing_version=PREPROCESSING_VERSION,
            config=TrainingConfig(
                max_epochs=3,
                batch_size=6,
                patience=2,
                min_delta=1.0,
                seed=119,
            ),
            validation_features=features,
            validation_labels=labels,
        )
        save_training_checkpoint(self.path, result)
        restored = load_training_checkpoint(self.path, **expected_identity())

        self.assertEqual(restored.history, result.history)
        self.assertEqual(restored.best_epoch, result.best_epoch)
        self.assertEqual(
            restored.best_validation_balanced_accuracy,
            result.best_validation_balanced_accuracy,
        )
        self.assertTrue(
            all(record.validation_balanced_accuracy is not None for record in restored.history)
        )

    def test_payload_is_compatible_with_weights_only_loading(self) -> None:
        save_training_checkpoint(self.path, self.result)
        payload = torch.load(self.path, map_location="cpu", weights_only=True)

        self.assertEqual(set(payload), {"schema_version", "checkpoint_type", "metadata", "model_state", "normalizer_state"})
        self.assertEqual(payload["schema_version"], CHECKPOINT_SCHEMA_VERSION)
        self.assertEqual(payload["checkpoint_type"], CHECKPOINT_TYPE)
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in payload["model_state"].values()))
        self.assertEqual(set(payload["normalizer_state"]), {"means", "scales", "valid_counts"})
        self.assertTrue(all(type(value) in {str, int, float, list, dict, type(None)} for value in payload["metadata"].values()))

    def test_save_refuses_overwrite_by_default(self) -> None:
        save_training_checkpoint(self.path, self.result)
        with self.assertRaises(FileExistsError):
            save_training_checkpoint(self.path, self.result)

    def test_save_rejects_non_training_result(self) -> None:
        with self.assertRaises(TypeError):
            save_training_checkpoint(self.path, object())

    def test_load_rejects_wrong_pack(self) -> None:
        save_training_checkpoint(self.path, self.result)
        pack_two_classes = tuple(f"Pack_2::{name}" for name in CLASS_NAMES)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            load_training_checkpoint(
                self.path,
                **expected_identity(expected_pack="Pack_2", expected_class_order=pack_two_classes),
            )

    def test_load_rejects_wrong_class_order(self) -> None:
        save_training_checkpoint(self.path, self.result)
        wrong = tuple(reversed(CLASS_ORDER))
        with self.assertRaisesRegex(ValueError, "class_order must be air followed by"):
            load_training_checkpoint(self.path, **expected_identity(expected_class_order=wrong))

    def test_load_rejects_wrong_sensor(self) -> None:
        save_training_checkpoint(self.path, self.result)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            load_training_checkpoint(self.path, **expected_identity(expected_sensor="B"))

    def test_load_rejects_wrong_preprocessing_version(self) -> None:
        save_training_checkpoint(self.path, self.result)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            load_training_checkpoint(self.path, **expected_identity(expected_preprocessing_version="official-v1"))

    def test_load_rejects_unknown_schema_and_extra_payload_keys(self) -> None:
        payload = save_to_payload(self.result)
        payload["schema_version"] = CHECKPOINT_SCHEMA_VERSION + 1
        torch.save(payload, self.path)
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint schema_version"):
            load_training_checkpoint(self.path, **expected_identity())

        payload = save_to_payload(self.result)
        payload["unexpected"] = True
        torch.save(payload, self.path)
        with self.assertRaisesRegex(ValueError, "payload keys"):
            load_training_checkpoint(self.path, **expected_identity())

        payload = save_to_payload(self.result)
        payload["metadata"]["model_architecture"] = "unknown_mlp"
        torch.save(payload, self.path)
        with self.assertRaisesRegex(ValueError, "model architecture"):
            load_training_checkpoint(self.path, **expected_identity())

    def test_load_rejects_corrupted_model_tensor_shape(self) -> None:
        payload = save_to_payload(self.result)
        payload["model_state"]["network.1.weight"] = torch.zeros(1, dtype=torch.float32)
        torch.save(payload, self.path)

        with self.assertRaisesRegex(ValueError, "invalid device/dtype/shape"):
            load_training_checkpoint(self.path, **expected_identity())

    def test_load_rejects_corrupted_normalizer_state(self) -> None:
        payload = save_to_payload(self.result)
        payload["normalizer_state"]["scales"][0] = 0.0
        torch.save(payload, self.path)

        with self.assertRaisesRegex(ValueError, "strictly positive"):
            load_training_checkpoint(self.path, **expected_identity())

    def test_cnn_checkpoint_round_trip_preserves_architecture_and_predictions(self) -> None:
        features, labels = make_batch()
        masks = torch.ones((features.shape[0], *FEATURE_MASK_SHAPE), dtype=torch.bool)
        config = TrainingConfig(max_epochs=2, batch_size=6, seed=991, dropout=0.0)
        result = train_source_model(
            features,
            labels,
            pack=PACK,
            class_order=CLASS_ORDER,
            sensor=SENSOR,
            preprocessing_version=PREPROCESSING_VERSION,
            config=config,
            feature_mask=masks,
            model_factory=lambda: MaskedCNN1D(dropout=config.dropout),
        )
        save_training_checkpoint(self.path, result)
        metadata = read_training_checkpoint_metadata(self.path)
        self.assertEqual(metadata["model_architecture"], CNN_MODEL_ARCHITECTURE)
        self.assertEqual(metadata["pack"], PACK)
        self.assertEqual(metadata["sensor"], SENSOR)
        restored = load_training_checkpoint(self.path, **expected_identity())
        self.assertIsInstance(restored.model, MaskedCNN1D)
        self.assertEqual(restored.model.architecture, CNN_MODEL_ARCHITECTURE)
        original_normalized = apply_normalizer(features, result.normalizer, feature_mask=masks)
        restored_normalized = apply_normalizer(features, restored.normalizer, feature_mask=masks)
        self.assertTrue(torch.equal(original_normalized, restored_normalized))
        original_predictions = predict_classes(result.model, original_normalized, feature_mask=masks)
        restored_predictions = predict_classes(restored.model, restored_normalized, feature_mask=masks)
        self.assertTrue(torch.equal(original_predictions, restored_predictions))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available.")
    def test_cuda_checkpoint_round_trip_returns_model_and_normalizer_on_cuda(self) -> None:
        result, features = make_result("cuda")
        save_training_checkpoint(self.path, result)
        restored = load_training_checkpoint(self.path, **expected_identity(device="cuda"))

        self.assertEqual(next(restored.model.parameters()).device.type, "cuda")
        self.assertEqual(restored.normalizer.means.device.type, "cuda")
        normalized = apply_normalizer(features.to("cuda"), restored.normalizer)
        predictions = predict_classes(restored.model, normalized)
        self.assertEqual(predictions.device.type, "cuda")


def save_to_payload(result):
    from src.torch_native.checkpoint import _validate_result

    return _validate_result(result)


if __name__ == "__main__":
    unittest.main()
