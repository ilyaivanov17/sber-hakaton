from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.phase_residual import PHASE_RESIDUAL_SHAPE
from src.torch_native.phase_residual_checkpoint import (
    load_phase_residual_checkpoint,
    read_phase_residual_checkpoint_metadata,
    save_phase_residual_checkpoint,
)
from src.torch_native.phase_residual_inference import predict_phase_residual_file
from src.torch_native.phase_residual_training import train_phase_residual_model
from src.torch_native.training import TrainingConfig


def make_source_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = CLASS_COUNT
    generator = torch.Generator(device="cpu")
    generator.manual_seed(911)
    features = torch.randn(
        (count, *PHASE_RESIDUAL_SHAPE),
        generator=generator,
        dtype=torch.float32,
    )
    masks = torch.ones_like(features, dtype=torch.bool)
    labels = torch.arange(count, dtype=torch.int64)
    return features, masks, labels


def make_target_file() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(912)
    purge = torch.randn((2, 17, 100), generator=generator)
    analyte = purge + torch.randn((2, 17, 100), generator=generator) * 0.3
    air = purge + torch.randn((2, 17, 100), generator=generator) * 0.2
    curves = torch.stack((purge, analyte, air), dim=0).to(torch.float32)
    return curves, torch.ones_like(curves, dtype=torch.bool)


class TestPhaseResidualCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        features, masks, labels = make_source_batch()
        cls.training_result = train_phase_residual_model(
            features,
            masks,
            labels,
            pack="Pack_1",
            class_order=pack_class_order("Pack_1"),
            sensor="A",
            preprocessing_version="phase-residual-checkpoint-test-v1",
            config=TrainingConfig(max_epochs=1, batch_size=7, seed=72),
        )
        cls.target_curves, cls.target_masks = make_target_file()

    def test_round_trip_preserves_single_file_prediction_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "phase-residual.pt"
            save_phase_residual_checkpoint(checkpoint_path, self.training_result)

            metadata = read_phase_residual_checkpoint_metadata(checkpoint_path)
            self.assertEqual(metadata["pack"], "Pack_1")
            self.assertEqual(metadata["sensor"], "A")
            self.assertEqual(
                metadata["model_architecture"],
                "phase_residual_mlp_20400_128_64_7_gelu",
            )
            self.assertEqual(metadata["class_order"], list(pack_class_order("Pack_1")))

            loaded = load_phase_residual_checkpoint(
                checkpoint_path,
                expected_pack="Pack_1",
                expected_class_order=pack_class_order("Pack_1"),
                expected_sensor="A",
                expected_preprocessing_version="phase-residual-checkpoint-test-v1",
            )
            before = predict_phase_residual_file(
                self.training_result,
                self.target_curves,
                self.target_masks,
                sample_id="checkpoint-target-1",
                target_sensor="B",
                preprocessing_version="phase-residual-checkpoint-test-v1",
            )
            after = predict_phase_residual_file(
                loaded,
                self.target_curves,
                self.target_masks,
                sample_id="checkpoint-target-1",
                target_sensor="B",
                preprocessing_version="phase-residual-checkpoint-test-v1",
            )
            self.assertTrue(torch.equal(before.logits, after.logits))
            self.assertTrue(torch.equal(before.probabilities, after.probabilities))
            self.assertEqual(before.predicted_class, after.predicted_class)
            self.assertEqual(loaded.normalizer.source_train_count, 7)

    def test_checkpoint_payload_is_weights_only_and_contains_no_sample_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "phase-residual.pt"
            save_phase_residual_checkpoint(checkpoint_path, self.training_result)
            payload = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(
                set(payload),
                {"schema_version", "checkpoint_type", "metadata", "model_state", "normalizer_state"},
            )
            self.assertNotIn("optimizer_state", payload)
            self.assertNotIn("features", payload)
            self.assertNotIn("labels", payload)
            self.assertNotIn("predictions", payload)
            self.assertNotIn("sample_ids", payload)

    def test_load_requires_exact_task_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "phase-residual.pt"
            save_phase_residual_checkpoint(checkpoint_path, self.training_result)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_phase_residual_checkpoint(
                    checkpoint_path,
                    expected_pack="Pack_2",
                    expected_class_order=pack_class_order("Pack_2"),
                    expected_sensor="A",
                    expected_preprocessing_version="phase-residual-checkpoint-test-v1",
                )
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_phase_residual_checkpoint(
                    checkpoint_path,
                    expected_pack="Pack_1",
                    expected_class_order=pack_class_order("Pack_1"),
                    expected_sensor="B",
                    expected_preprocessing_version="phase-residual-checkpoint-test-v1",
                )
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_phase_residual_checkpoint(
                    checkpoint_path,
                    expected_pack="Pack_1",
                    expected_class_order=pack_class_order("Pack_1"),
                    expected_sensor="A",
                    expected_preprocessing_version="different-preprocessing",
                )

    def test_existing_checkpoint_is_not_overwritten_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "phase-residual.pt"
            save_phase_residual_checkpoint(checkpoint_path, self.training_result)
            with self.assertRaises(FileExistsError):
                save_phase_residual_checkpoint(checkpoint_path, self.training_result)

    def test_corrupt_model_tensor_shape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "phase-residual.pt"
            save_phase_residual_checkpoint(checkpoint_path, self.training_result)
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            first_key = next(iter(payload["model_state"]))
            payload["model_state"][first_key] = torch.zeros((1,), dtype=torch.float32)
            corrupt_path = Path(directory) / "corrupt.pt"
            torch.save(payload, corrupt_path)
            with self.assertRaisesRegex(ValueError, "invalid device/dtype/shape"):
                load_phase_residual_checkpoint(
                    corrupt_path,
                    expected_pack="Pack_1",
                    expected_class_order=pack_class_order("Pack_1"),
                    expected_sensor="A",
                    expected_preprocessing_version="phase-residual-checkpoint-test-v1",
                )


if __name__ == "__main__":
    unittest.main()
