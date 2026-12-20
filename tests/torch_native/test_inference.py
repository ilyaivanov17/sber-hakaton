from __future__ import annotations

import csv
import tempfile
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from src.torch_native.contracts import CLASS_NAMES, FEATURE_MASK_SHAPE, MASK_ROWS, SIGNAL_ROWS
from src.torch_native.dataset import load_source_train_batch, load_target_test_batch
from src.torch_native.folds import FOLD_ASSIGNMENT_FIELDS, read_fold_assignments
from src.torch_native.inference import run_transfer_inference
from src.torch_native.io import (
    feature_mask_relative_path,
    save_feature_mask,
    save_sensor_tensor,
)
from src.torch_native.training import TrainingConfig


PACK = "Pack_1"
CLASS_ORDER = tuple(f"{PACK}::{name}" for name in CLASS_NAMES)
PREPROCESSING_VERSION = "synthetic-v1"
TRAIN_DATE = "2026-10-19"
TEST_DATE = "2026-10-20"


class LabelGuardRow(Mapping[str, Any]):
    """Mapping that fails if an integration loader tries to inspect class_label."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self._row = dict(row)

    def __getitem__(self, key: str) -> Any:
        if key == "class_label":
            raise AssertionError("Manifest class_label must not be accessed by dataset/inference.")
        return self._row[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key in self._row if key != "class_label")

    def __len__(self) -> int:
        return len(self._row) - 1


def make_features(class_index: int) -> torch.Tensor:
    features = torch.zeros((36, 100), dtype=torch.float32)
    for row in SIGNAL_ROWS:
        features[row, :] = float(class_index + 1)
    for row in MASK_ROWS:
        features[row, :] = 1.0
    return features


def make_feature_mask() -> torch.Tensor:
    return torch.ones(FEATURE_MASK_SHAPE, dtype=torch.bool)


class TestTorchFoldDatasetAndTransferInference(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.manifest_rows = self._make_manifest_rows()
        self.fold_plan = self._make_fold_plan()
        self.guarded_rows = [LabelGuardRow(row) for row in self.manifest_rows]

    def _make_manifest_rows(self) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for measurement_date in (TRAIN_DATE, TEST_DATE):
            for class_index, class_name in enumerate(CLASS_NAMES):
                sample_id = f"{measurement_date}-class-{class_index + 1}"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": PACK,
                        "class_label": CLASS_ORDER[class_index],
                        "measurement_date": measurement_date,
                        "feature_file_A": f"cache/{sample_id}__A.pt",
                        "feature_file_B": f"cache/{sample_id}__B.pt",
                        "preprocessing_version": PREPROCESSING_VERSION,
                        "status": "ok",
                    }
                )
        return rows

    def _make_fold_plan(self):
        assignment_path = self.root / "fold_assignments.csv"
        rows: list[dict[str, str]] = []
        for test_date in (TRAIN_DATE, TEST_DATE):
            for manifest_row in self.manifest_rows:
                is_test = manifest_row["measurement_date"] == test_date
                rows.append(
                    {
                        "fold_id": f"{PACK}_leave_date_{test_date}",
                        "pack": PACK,
                        "test_date": test_date,
                        "sample_id": manifest_row["sample_id"],
                        # Deliberately poison TEST labels; the fold parser must ignore them.
                        "class_label": (
                            "DO_NOT_USE_TARGET_LABEL"
                            if is_test
                            else manifest_row["class_label"]
                        ),
                        "split": "TEST" if is_test else "TRAIN",
                    }
                )
        with assignment_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FOLD_ASSIGNMENT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        plans = read_fold_assignments(assignment_path, self.manifest_rows)
        return next(plan for plan in plans if plan.test_date == TEST_DATE)

    def _save_partition(self, sample_ids: tuple[str, ...], sensor: str) -> None:
        for sample_id in sample_ids:
            class_index = int(sample_id.rsplit("-", 1)[1]) - 1
            features = make_features(class_index)
            feature_mask = make_feature_mask()
            path = self.root / "cache" / f"{sample_id}__{sensor}.pt"
            save_sensor_tensor(
                path,
                sample_id=sample_id,
                sensor=sensor,
                preprocessing_version=PREPROCESSING_VERSION,
                features=features,
            )
            save_feature_mask(
                self.root / feature_mask_relative_path(sample_id, sensor),
                sample_id=sample_id,
                sensor=sensor,
                preprocessing_version=PREPROCESSING_VERSION,
                feature_mask=feature_mask,
            )

    def test_source_batch_uses_fold_plan_labels_and_only_one_sensor(self) -> None:
        self._save_partition(self.fold_plan.train_sample_ids, "A")

        batch = load_source_train_batch(
            self.root,
            self.guarded_rows,
            self.fold_plan,
            sensor="A",
            class_order=CLASS_ORDER,
            expected_preprocessing_version=PREPROCESSING_VERSION,
        )

        self.assertEqual(batch.sample_ids, self.fold_plan.train_sample_ids)
        self.assertEqual(batch.class_labels, self.fold_plan.train_class_labels)
        self.assertEqual(batch.features.shape, (len(CLASS_NAMES), 36, 100))
        self.assertEqual(batch.feature_masks.shape, (len(CLASS_NAMES), *FEATURE_MASK_SHAPE))
        self.assertTrue(bool(batch.feature_masks.all().item()))
        self.assertEqual(batch.labels.dtype, torch.int64)
        self.assertEqual(batch.labels.tolist(), list(range(len(CLASS_NAMES))))
        self.assertFalse(hasattr(batch, "target_labels"))
        self.assertFalse(
            any((self.root / "cache" / f"{sample_id}__B.pt").exists()
                for sample_id in self.fold_plan.train_sample_ids)
        )

    def test_target_batch_contains_only_test_features_and_never_reads_labels(self) -> None:
        self._save_partition(self.fold_plan.test_sample_ids, "B")

        batch = load_target_test_batch(
            self.root,
            self.guarded_rows,
            self.fold_plan,
            sensor="B",
            expected_preprocessing_version=PREPROCESSING_VERSION,
        )

        self.assertEqual(batch.sample_ids, self.fold_plan.test_sample_ids)
        self.assertEqual(batch.features.shape, (len(CLASS_NAMES), 36, 100))
        self.assertEqual(batch.feature_masks.shape, (len(CLASS_NAMES), *FEATURE_MASK_SHAPE))
        self.assertFalse(hasattr(batch, "labels"))
        self.assertFalse(
            any((self.root / "cache" / f"{sample_id}__B.pt").exists()
                for sample_id in self.fold_plan.train_sample_ids)
        )

    def test_a_to_b_inference_reads_source_train_and_target_test_only(self) -> None:
        self._save_partition(self.fold_plan.train_sample_ids, "A")
        self._save_partition(self.fold_plan.test_sample_ids, "B")

        result = run_transfer_inference(
            self.root,
            self.guarded_rows,
            self.fold_plan,
            class_order=CLASS_ORDER,
            source_sensor="A",
            target_sensor="B",
            preprocessing_version=PREPROCESSING_VERSION,
            config=TrainingConfig(max_epochs=1, batch_size=6, seed=2026),
            device="cpu",
        )

        self.assertEqual(result.fold_id, self.fold_plan.fold_id)
        self.assertEqual(result.source_sensor, "A")
        self.assertEqual(result.target_sensor, "B")
        self.assertEqual(result.sample_ids, self.fold_plan.test_sample_ids)
        self.assertEqual(tuple(result.predicted_class_indices.shape), (len(CLASS_NAMES),))
        self.assertEqual(result.predicted_class_indices.dtype, torch.int64)
        self.assertEqual(result.predicted_class_indices.device.type, "cpu")
        self.assertFalse(hasattr(result, "target_labels"))
        self.assertFalse(
            any((self.root / "cache" / f"{sample_id}__B.pt").exists()
                for sample_id in self.fold_plan.train_sample_ids)
        )
        self.assertFalse(
            any((self.root / "cache" / f"{sample_id}__A.pt").exists()
                for sample_id in self.fold_plan.test_sample_ids)
        )

    def test_b_to_a_inference_reads_source_train_and_target_test_only(self) -> None:
        self._save_partition(self.fold_plan.train_sample_ids, "B")
        self._save_partition(self.fold_plan.test_sample_ids, "A")

        result = run_transfer_inference(
            self.root,
            self.guarded_rows,
            self.fold_plan,
            class_order=CLASS_ORDER,
            source_sensor="B",
            target_sensor="A",
            preprocessing_version=PREPROCESSING_VERSION,
            config=TrainingConfig(max_epochs=1, batch_size=6, seed=2026),
            device="cpu",
        )

        self.assertEqual(result.source_sensor, "B")
        self.assertEqual(result.target_sensor, "A")
        self.assertEqual(result.sample_ids, self.fold_plan.test_sample_ids)
        self.assertEqual(tuple(result.predicted_class_indices.shape), (len(CLASS_NAMES),))
        self.assertFalse(
            any((self.root / "cache" / f"{sample_id}__A.pt").exists()
                for sample_id in self.fold_plan.train_sample_ids)
        )
        self.assertFalse(
            any((self.root / "cache" / f"{sample_id}__B.pt").exists()
                for sample_id in self.fold_plan.test_sample_ids)
        )

    def test_transfer_inference_rejects_same_sensor_control(self) -> None:
        with self.assertRaisesRegex(ValueError, "different source and target"):
            run_transfer_inference(
                self.root,
                self.guarded_rows,
                self.fold_plan,
                class_order=CLASS_ORDER,
                source_sensor="A",
                target_sensor="A",
                preprocessing_version=PREPROCESSING_VERSION,
                config=TrainingConfig(max_epochs=1, batch_size=6),
            )

    def test_source_loader_rejects_preprocessing_version_mismatch(self) -> None:
        self._save_partition(self.fold_plan.train_sample_ids, "A")
        with self.assertRaisesRegex(ValueError, "Preprocessing version mismatch"):
            load_source_train_batch(
                self.root,
                self.guarded_rows,
                self.fold_plan,
                sensor="A",
                class_order=CLASS_ORDER,
                expected_preprocessing_version="different-version",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available.")
    def test_transfer_inference_runs_on_cuda(self) -> None:
        self._save_partition(self.fold_plan.train_sample_ids, "A")
        self._save_partition(self.fold_plan.test_sample_ids, "B")

        result = run_transfer_inference(
            self.root,
            self.guarded_rows,
            self.fold_plan,
            class_order=CLASS_ORDER,
            source_sensor="A",
            target_sensor="B",
            preprocessing_version=PREPROCESSING_VERSION,
            config=TrainingConfig(max_epochs=1, batch_size=6, seed=2026),
            device="cuda",
        )

        self.assertEqual(next(result.training_result.model.parameters()).device.type, "cuda")
        self.assertEqual(result.predicted_class_indices.device.type, "cpu")
        self.assertEqual(tuple(result.predicted_class_indices.shape), (len(CLASS_NAMES),))


if __name__ == "__main__":
    unittest.main()
