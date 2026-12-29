from __future__ import annotations

import unittest

import torch

from src.torch_native.contracts import CLASS_COUNT, pack_class_order
from src.torch_native.phase_residual import PHASE_RESIDUAL_SHAPE
from src.torch_native.phase_residual_inference import predict_phase_residual_file
from src.torch_native.phase_residual_training import train_phase_residual_model
from src.torch_native.training import TrainingConfig


def make_source_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = CLASS_COUNT
    generator = torch.Generator(device="cpu")
    generator.manual_seed(601)
    features = torch.randn(
        (count, *PHASE_RESIDUAL_SHAPE),
        generator=generator,
        dtype=torch.float32,
    )
    masks = torch.ones_like(features, dtype=torch.bool)
    labels = torch.arange(count, dtype=torch.int64)
    return features, masks, labels


def make_one_raw_target_file() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(778)
    purge = torch.randn((2, 17, 100), generator=generator)
    analyte = purge + 0.25 * torch.randn((2, 17, 100), generator=generator)
    air = purge + 0.15 * torch.randn((2, 17, 100), generator=generator)
    curves = torch.stack((purge, analyte, air), dim=0).to(torch.float32)
    masks = torch.ones_like(curves, dtype=torch.bool)
    return curves, masks


class TestPhaseResidualPerFileInference(unittest.TestCase):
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
            preprocessing_version="phase-residual-synthetic-v1",
            config=TrainingConfig(max_epochs=1, batch_size=7, seed=51),
        )

    def test_predicts_one_file_without_target_fit_or_labels(self) -> None:
        curves, masks = make_one_raw_target_file()
        result = predict_phase_residual_file(
            self.training_result,
            curves,
            masks,
            sample_id="synthetic-target-file-001",
            target_sensor="B",
            preprocessing_version="phase-residual-synthetic-v1",
        )

        self.assertEqual(result.sample_id, "synthetic-target-file-001")
        self.assertEqual(result.pack, "Pack_1")
        self.assertEqual(result.source_sensor, "A")
        self.assertEqual(result.target_sensor, "B")
        self.assertEqual(result.class_order, pack_class_order("Pack_1"))
        self.assertEqual(result.predicted_class, result.class_order[result.predicted_class_index])
        self.assertGreaterEqual(result.predicted_class_index, 0)
        self.assertLess(result.predicted_class_index, CLASS_COUNT)
        self.assertEqual(tuple(result.logits.shape), (CLASS_COUNT,))
        self.assertEqual(tuple(result.probabilities.shape), (CLASS_COUNT,))
        self.assertAlmostEqual(float(result.probabilities.sum().item()), 1.0, places=6)
        self.assertEqual(result.supported_feature_count, 3 * 2 * 17 * 100)
        self.assertEqual(result.total_feature_count, 3 * 2 * 17 * 100)

    def test_prediction_restores_model_training_mode(self) -> None:
        curves, masks = make_one_raw_target_file()
        model = self.training_result.model
        model.train()
        _ = predict_phase_residual_file(
            self.training_result,
            curves,
            masks,
            sample_id="synthetic-target-file-002",
            target_sensor="B",
            preprocessing_version="phase-residual-synthetic-v1",
        )
        self.assertTrue(model.training)
        model.eval()

    def test_reverse_direction_source_b_to_target_a(self) -> None:
        features, masks, labels = make_source_batch()
        reverse_fit = train_phase_residual_model(
            features,
            masks,
            labels,
            pack="Pack_1",
            class_order=pack_class_order("Pack_1"),
            sensor="B",
            preprocessing_version="phase-residual-synthetic-reverse-v1",
            config=TrainingConfig(max_epochs=1, batch_size=7, seed=52),
        )
        curves, curve_masks = make_one_raw_target_file()
        prediction = predict_phase_residual_file(
            reverse_fit,
            curves,
            curve_masks,
            sample_id="synthetic-reverse-target-file",
            target_sensor="A",
            preprocessing_version="phase-residual-synthetic-reverse-v1",
        )
        self.assertEqual(prediction.source_sensor, "B")
        self.assertEqual(prediction.target_sensor, "A")
        self.assertEqual(prediction.pack, "Pack_1")
        self.assertIn(prediction.predicted_class, pack_class_order("Pack_1"))

    def test_rejects_same_sensor_wrong_preprocessing_and_batched_input(self) -> None:
        curves, masks = make_one_raw_target_file()
        with self.assertRaisesRegex(ValueError, "must differ"):
            predict_phase_residual_file(
                self.training_result,
                curves,
                masks,
                sample_id="synthetic-target-file-003",
                target_sensor="A",
                preprocessing_version="phase-residual-synthetic-v1",
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            predict_phase_residual_file(
                self.training_result,
                curves,
                masks,
                sample_id="synthetic-target-file-003",
                target_sensor="B",
                preprocessing_version="wrong-version",
            )
        with self.assertRaisesRegex(ValueError, "One-file phase_curves"):
            predict_phase_residual_file(
                self.training_result,
                curves.unsqueeze(0),
                masks.unsqueeze(0),
                sample_id="synthetic-target-file-003",
                target_sensor="B",
                preprocessing_version="phase-residual-synthetic-v1",
            )


if __name__ == "__main__":
    unittest.main()
