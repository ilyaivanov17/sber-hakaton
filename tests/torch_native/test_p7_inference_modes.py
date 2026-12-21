from __future__ import annotations

import unittest

import torch

from src.torch_native.checkpoint_inference import predict_with_loaded_checkpoint
from src.torch_native.contracts import CLASS_NAMES, SIGNAL_ROWS
from src.torch_native.p7_inference import run_mode_inference
from src.torch_native.training import TrainingConfig, train_source_model


PACK = "Pack_2"
CLASS_ORDER = tuple(f"{PACK}::{name}" for name in CLASS_NAMES)


def make_synthetic_batch(rows_per_class: int = 4, offset: float = 0.0):
    sample_ids: list[str] = []
    labels: list[str] = []
    features: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    active_rows = (0, 1, 11, 12, 18, 19, 29, 30)
    for class_index, class_name in enumerate(CLASS_NAMES):
        for repeat in range(rows_per_class):
            sample_ids.append(f"Pack_2__{class_name}__r{repeat}")
            labels.append(class_name)
            x = torch.zeros(36, 100, dtype=torch.float32)
            x[17, :] = 1.0
            x[35, :] = 1.0
            m = torch.zeros(2, 17, 100, dtype=torch.bool)
            for row in active_rows:
                direction = 0 if row < 17 else 1
                channel = row if row < 17 else row - 18
                m[direction, channel, :] = True
                x[row, :] = class_index * 0.2 + repeat * 0.02 + offset + torch.linspace(0.0, 1.0, 100)
            features.append(x)
            masks.append(m)
    return sample_ids, labels, torch.stack(features), torch.stack(masks)


class TestP7InferenceModes(unittest.TestCase):
    def setUp(self) -> None:
        self.ids, self.class_names, self.features, self.masks = make_synthetic_batch()
        labels = torch.tensor(
            [CLASS_NAMES.index(name) for name in self.class_names], dtype=torch.long
        )
        self.result = train_source_model(
            self.features,
            labels,
            pack=PACK,
            class_order=CLASS_ORDER,
            sensor="B",
            preprocessing_version="synthetic-v1",
            config=TrainingConfig(max_epochs=2, batch_size=8, seed=19, dropout=0.0),
            feature_mask=self.masks,
            device="cpu",
        )
        self.target_ids, self.target_class_names, target_features, target_masks = make_synthetic_batch(offset=0.3)
        self.target_features = target_features
        self.target_masks = target_masks

    def test_m0_predicts_all_rows_and_matches_checkpoint_inference(self) -> None:
        result = run_mode_inference(
            self.result,
            self.target_features,
            self.target_masks,
            self.target_ids,
            mode="M0",
        )
        baseline = predict_with_loaded_checkpoint(
            self.result,
            self.target_features,
            self.target_masks,
            sample_ids=self.target_ids,
        )
        self.assertEqual(result.mode, "M0")
        self.assertEqual(result.predicted_ids, tuple(self.target_ids))
        self.assertEqual(result.evaluation_ids, tuple(self.target_ids))
        self.assertEqual(result.calibration_ids, ())
        self.assertTrue(result.metadata["strict_zero_shot"])
        self.assertFalse(result.metadata["target_statistics_used"])
        self.assertEqual(result.batch_statistics_rows, 0)
        self.assertTrue(torch.equal(result.predicted_class_indices, baseline.predicted_class_indices))

    def test_m2_is_label_free_and_deterministic(self) -> None:
        first = run_mode_inference(
            self.result,
            self.target_features,
            self.target_masks,
            self.target_ids,
            mode="M2",
        )
        second = run_mode_inference(
            self.result,
            self.target_features,
            self.target_masks,
            self.target_ids,
            mode="M2",
        )
        self.assertEqual(first.mode, "M2")
        self.assertFalse(first.metadata["strict_zero_shot"])
        self.assertTrue(first.metadata["target_statistics_used"])
        self.assertFalse(first.metadata["calibration_labels_used"])
        self.assertEqual(first.batch_statistics_rows, len(self.target_ids))
        self.assertEqual(first.predicted_ids, tuple(self.target_ids))
        self.assertTrue(torch.equal(first.predicted_class_indices, second.predicted_class_indices))
        with self.assertRaisesRegex(ValueError, "does not accept calibration labels"):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M2",
                calibration_labels={self.target_ids[0]: "Analyte_1"},
            )

    def test_m3_uses_only_explicit_calibration_and_excludes_calibration_rows(self) -> None:
        calibration_labels = {
            sample_id: class_name
            for sample_id, class_name in zip(self.target_ids, self.target_class_names)
            if class_name == "Analyte_1"
        }
        result = run_mode_inference(
            self.result,
            self.target_features,
            self.target_masks,
            self.target_ids,
            mode="M3",
            calibration_labels=calibration_labels,
            calibration_analyte="Analyte_1",
        )
        calibration_set = set(calibration_labels)
        evaluation_ids = tuple(sample_id for sample_id in self.target_ids if sample_id not in calibration_set)
        self.assertEqual(result.mode, "M3")
        self.assertEqual(set(result.calibration_ids), calibration_set)
        self.assertEqual(result.evaluation_ids, evaluation_ids)
        self.assertEqual(result.predicted_ids, evaluation_ids)
        self.assertFalse(set(result.predicted_ids) & calibration_set)
        self.assertEqual(result.batch_statistics_rows, len(calibration_set))
        self.assertTrue(result.metadata["calibration_rows_excluded_from_evaluation"])
        self.assertEqual(result.metadata["calibration_analyte"], "Analyte_1")
        self.assertEqual(
            tuple(result.metadata["calibration_ids"]),
            tuple(sample_id for sample_id in self.target_ids if sample_id in calibration_set),
        )
        self.assertEqual(
            result.predicted_class_indices.shape[0],
            len(evaluation_ids),
        )

    def test_m3_rejects_missing_mixed_unknown_and_duplicate_calibration_labels(self) -> None:
        calibration_labels = {
            sample_id: class_name
            for sample_id, class_name in zip(self.target_ids, self.target_class_names)
            if class_name == "Analyte_1"
        }
        with self.assertRaisesRegex(ValueError, "requires explicit calibration labels"):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M3",
                calibration_analyte="Analyte_1",
            )
        with self.assertRaisesRegex(ValueError, "exactly one known calibration analyte"):
            mixed = dict(calibration_labels)
            mixed[self.target_ids[0]] = "Analyte_2"
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M3",
                calibration_labels=mixed,
                calibration_analyte="Analyte_1",
            )
        with self.assertRaisesRegex(ValueError, "not present in the target batch"):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M3",
                calibration_labels={"unknown_sample": "Analyte_1"},
                calibration_analyte="Analyte_1",
            )
        with self.assertRaisesRegex(ValueError, "calibration_analyte must be one of"):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M3",
                calibration_labels=calibration_labels,
                calibration_analyte="air",
            )
        with self.assertRaises(ValueError):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                ("duplicate", "duplicate", *self.target_ids[2:]),
                mode="M3",
                calibration_labels={"duplicate": "Analyte_1"},
                calibration_analyte="Analyte_1",
            )

    def test_m3_rejects_calibration_covering_whole_batch_and_m0_rejects_labels(self) -> None:
        all_labels = {sample_id: "Analyte_1" for sample_id in self.target_ids}
        with self.assertRaisesRegex(ValueError, "covers the whole target batch"):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M3",
                calibration_labels=all_labels,
                calibration_analyte="Analyte_1",
            )
        with self.assertRaisesRegex(ValueError, "does not accept calibration labels"):
            run_mode_inference(
                self.result,
                self.target_features,
                self.target_masks,
                self.target_ids,
                mode="M0",
                calibration_labels={self.target_ids[0]: "Analyte_1"},
            )


if __name__ == "__main__":
    unittest.main()
