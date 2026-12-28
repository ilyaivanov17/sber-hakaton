from __future__ import annotations

import unittest

import torch

from src.torch_native.checkpoint_inference import ProbabilityPrediction
from src.torch_native.inference_pipeline import fuse_probability_predictions


CLASS_ORDER = tuple(
    f"Pack_1::{name}"
    for name in (
        "air",
        "Analyte_1",
        "Analyte_2",
        "Analyte_3",
        "Analyte_4",
        "Analyte_5",
        "Analyte_6",
    )
)


def _prediction(
    sample_ids: tuple[str, ...],
    probabilities: torch.Tensor,
    *,
    source_sensor: str,
    inference_sensor: str = "B",
    class_order: tuple[str, ...] = CLASS_ORDER,
    pack: str = "Pack_1",
    preprocessing: str = "pt005-v1",
    probability_status: str = "softmax_uncalibrated",
) -> ProbabilityPrediction:
    return ProbabilityPrediction(
        sample_ids=sample_ids,
        probabilities=probabilities,
        predicted_class_indices=probabilities.argmax(dim=1),
        class_order=class_order,
        pack=pack,
        source_sensor=source_sensor,
        inference_sensor=inference_sensor,
        model_architecture="synthetic_mlp",
        preprocessing_version=preprocessing,
        adapter="source_checkpoint",
        probability_status=probability_status,
    )


class TestSharedInferencePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.ids = ("sample-1", "sample-2")
        a = torch.tensor([
            [0.70, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            [0.05, 0.70, 0.05, 0.05, 0.05, 0.05, 0.05],
        ], dtype=torch.float32)
        # Rows are deliberately reversed: sample-2 first, sample-1 second.
        b_reversed = torch.tensor([
            [0.20, 0.60, 0.04, 0.04, 0.04, 0.04, 0.04],
            [0.60, 0.20, 0.04, 0.04, 0.04, 0.04, 0.04],
        ], dtype=torch.float32)
        self.member_a = _prediction(self.ids, a, source_sensor="A")
        self.member_b = _prediction(
            ("sample-2", "sample-1"),
            b_reversed,
            source_sensor="B",
        )

    def test_weighted_fusion_aligns_rows_by_sample_id(self) -> None:
        result = fuse_probability_predictions(
            {"source_A": self.member_a, "source_B": self.member_b},
            {"source_A": 0.25, "source_B": 0.75},
        )
        self.assertEqual(result.sample_ids, self.ids)
        self.assertEqual(result.inference_sensor, "B")
        self.assertEqual(result.source_sensor, "ENSEMBLE")
        self.assertEqual(result.adapter, "weighted_soft_vote")
        self.assertEqual(result.probability_status, "softmax_uncalibrated")
        self.assertAlmostEqual(float(result.probabilities[0, 0]), 0.625, places=6)
        self.assertAlmostEqual(float(result.probabilities[1, 1]), 0.625, places=6)
        self.assertEqual(result.predicted_class_indices.tolist(), [0, 1])
        self.assertTrue(torch.allclose(
            result.probabilities.sum(dim=1), torch.ones(2), atol=1e-6
        ))

    def test_fusion_rejects_different_inference_sensors(self) -> None:
        wrong_sensor = _prediction(
            self.member_b.sample_ids,
            self.member_b.probabilities,
            source_sensor="B",
            inference_sensor="A",
        )
        with self.assertRaisesRegex(ValueError, "same inference sensor"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": wrong_sensor},
                {"a": 0.5, "b": 0.5},
            )

    def test_fusion_rejects_pack_class_and_preprocessing_mismatch(self) -> None:
        wrong_pack = _prediction(
            self.member_b.sample_ids, self.member_b.probabilities,
            source_sensor="B", pack="Pack_2",
        )
        with self.assertRaisesRegex(ValueError, "same Pack"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": wrong_pack},
                {"a": 0.5, "b": 0.5},
            )

        wrong_classes = _prediction(
            self.member_b.sample_ids, self.member_b.probabilities,
            source_sensor="B", class_order=tuple(reversed(CLASS_ORDER)),
        )
        with self.assertRaisesRegex(ValueError, "same class order"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": wrong_classes},
                {"a": 0.5, "b": 0.5},
            )

        wrong_preprocessing = _prediction(
            self.member_b.sample_ids, self.member_b.probabilities,
            source_sensor="B", preprocessing="other-preprocessing",
        )
        with self.assertRaisesRegex(ValueError, "preprocessing version"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": wrong_preprocessing},
                {"a": 0.5, "b": 0.5},
            )

    def test_fusion_rejects_roster_and_weight_mismatch(self) -> None:
        wrong_roster = _prediction(
            ("sample-2", "sample-3"),
            self.member_b.probabilities,
            source_sensor="B",
        )
        with self.assertRaisesRegex(ValueError, "roster mismatch"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": wrong_roster},
                {"a": 0.5, "b": 0.5},
            )
        with self.assertRaisesRegex(ValueError, "Weight keys"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": self.member_b},
                {"a": 1.0},
            )


    def test_fusion_rejects_mixed_calibration_status(self) -> None:
        calibrated = _prediction(
            self.member_b.sample_ids,
            self.member_b.probabilities,
            source_sensor="B",
            probability_status="temperature_scaled",
        )
        with self.assertRaisesRegex(ValueError, "same probability calibration status"):
            fuse_probability_predictions(
                {"a": self.member_a, "b": calibrated},
                {"a": 0.5, "b": 0.5},
            )


if __name__ == "__main__":
    unittest.main()
