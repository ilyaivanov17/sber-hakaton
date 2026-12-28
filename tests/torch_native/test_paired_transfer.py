from __future__ import annotations

import tempfile
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from src.torch_native.contracts import (
    CLASS_NAMES,
    FEATURE_MASK_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
    pack_class_order,
)
from src.torch_native.dataset import SourceTrainBatch, TargetTestBatch
from src.torch_native.io import (
    feature_mask_relative_path,
    save_feature_mask,
    save_sensor_tensor,
)
from src.torch_native.paired_transfer import (
    PairedTransferPlan,
    build_paired_transfer_plan,
    evaluate_paired_transfer_result,
    load_paired_source_train_batch,
    load_paired_target_test_batch,
    run_paired_transfer_inference,
)
from src.torch_native.training import TrainingConfig


PACK = "Pack_1"
CLASS_ORDER = pack_class_order(PACK)
PREPROCESSING_VERSION = "paired-synthetic-v1"
INCLUDED_DATE = "2026-10-19"
EXCLUDED_DATE = "2026-10-20"


class LabelGuardRow(Mapping[str, Any]):
    """Fail if the target-side loader tries to inspect a label."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self._row = dict(row)

    def __getitem__(self, key: str) -> Any:
        if key == "class_label":
            raise AssertionError("Target loader must not access class_label.")
        return self._row[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key in self._row if key != "class_label")

    def __len__(self) -> int:
        return len(self._row) - 1


def make_features(class_index: int, offset: float = 0.0) -> torch.Tensor:
    features = torch.zeros((36, 100), dtype=torch.float32)
    for row in SIGNAL_ROWS:
        features[row, :] = float(class_index + 1) + offset
    for row in MASK_ROWS:
        features[row, :] = 1.0
    return features


def make_feature_mask() -> torch.Tensor:
    return torch.ones(FEATURE_MASK_SHAPE, dtype=torch.bool)


class TestPairedZeroShotTransfer(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.manifest_rows = self._make_manifest_rows()
        self.plan = build_paired_transfer_plan(
            self.manifest_rows,
            pack=PACK,
            source_sensor="A",
            target_sensor="B",
            expected_preprocessing_version=PREPROCESSING_VERSION,
            excluded_dates=(EXCLUDED_DATE,),
        )
        self.guarded_rows = [LabelGuardRow(row) for row in self.manifest_rows]

    def _make_manifest_rows(self) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for measurement_date in (INCLUDED_DATE, EXCLUDED_DATE):
            for class_index, class_name in enumerate(CLASS_NAMES):
                sample_id = f"{measurement_date}-class-{class_index + 1}"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": PACK,
                        "class_label": f"{PACK}::{class_name}",
                        "measurement_date": measurement_date,
                        "feature_file_A": f"cache/{sample_id}__A.pt",
                        "feature_file_B": f"cache/{sample_id}__B.pt",
                        "preprocessing_version": PREPROCESSING_VERSION,
                        "status": "ok",
                    }
                )
        return rows

    def _save_sensor(self, sample_ids: tuple[str, ...], sensor: str) -> None:
        for sample_id in sample_ids:
            class_index = int(sample_id.rsplit("-", 1)[1]) - 1
            offset = 0.0 if sensor == "A" else 0.25
            path = self.root / "cache" / f"{sample_id}__{sensor}.pt"
            if path.exists():
                continue
            save_sensor_tensor(
                path,
                sample_id=sample_id,
                sensor=sensor,
                preprocessing_version=PREPROCESSING_VERSION,
                features=make_features(class_index, offset),
            )
            save_feature_mask(
                self.root / feature_mask_relative_path(sample_id, sensor),
                sample_id=sample_id,
                sensor=sensor,
                preprocessing_version=PREPROCESSING_VERSION,
                feature_mask=make_feature_mask(),
            )

    def test_plan_contains_seven_canonical_classes_and_excludes_date(self) -> None:
        self.assertIsInstance(self.plan, PairedTransferPlan)
        self.assertEqual(self.plan.class_order, CLASS_ORDER)
        self.assertEqual(len(self.plan.sample_ids), len(CLASS_NAMES))
        self.assertEqual(len(self.plan.source_class_labels), len(CLASS_NAMES))
        self.assertEqual(self.plan.source_class_labels, CLASS_ORDER)
        self.assertEqual(self.plan.excluded_dates, (EXCLUDED_DATE,))
        self.assertEqual(self.plan.source_sensor, "A")
        self.assertEqual(self.plan.target_sensor, "B")

    def test_plan_rejects_same_sensor_and_missing_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "different source and target"):
            build_paired_transfer_plan(
                self.manifest_rows,
                pack=PACK,
                source_sensor="A",
                target_sensor="A",
                expected_preprocessing_version=PREPROCESSING_VERSION,
                excluded_dates=(EXCLUDED_DATE,),
            )
        incomplete = [
            row for row in self.manifest_rows
            if row["class_label"] != f"{PACK}::air"
        ]
        with self.assertRaisesRegex(ValueError, "class coverage mismatch"):
            build_paired_transfer_plan(
                incomplete,
                pack=PACK,
                source_sensor="A",
                target_sensor="B",
                expected_preprocessing_version=PREPROCESSING_VERSION,
                excluded_dates=(EXCLUDED_DATE,),
            )

    def test_source_loader_reads_only_source_files(self) -> None:
        self._save_sensor(self.plan.sample_ids, "A")
        batch = load_paired_source_train_batch(
            self.root, self.guarded_rows, self.plan
        )
        self.assertIsInstance(batch, SourceTrainBatch)
        self.assertEqual(batch.sample_ids, self.plan.sample_ids)
        self.assertEqual(batch.class_labels, self.plan.source_class_labels)
        self.assertEqual(batch.labels.tolist(), list(range(len(CLASS_NAMES))))
        self.assertEqual(tuple(batch.features.shape), (len(CLASS_NAMES), 36, 100))
        self.assertEqual(
            tuple(batch.feature_masks.shape),
            (len(CLASS_NAMES), *FEATURE_MASK_SHAPE),
        )
        self.assertFalse(any(
            (self.root / "cache" / f"{sample_id}__B.pt").exists()
            for sample_id in self.plan.sample_ids
        ))

    def test_target_loader_is_label_free_and_reads_only_target_files(self) -> None:
        self._save_sensor(self.plan.sample_ids, "B")
        batch = load_paired_target_test_batch(
            self.root, self.guarded_rows, self.plan
        )
        self.assertIsInstance(batch, TargetTestBatch)
        self.assertEqual(batch.sample_ids, self.plan.sample_ids)
        self.assertEqual(tuple(batch.features.shape), (len(CLASS_NAMES), 36, 100))
        self.assertEqual(
            tuple(batch.feature_masks.shape),
            (len(CLASS_NAMES), *FEATURE_MASK_SHAPE),
        )
        self.assertFalse(hasattr(batch, "labels"))
        self.assertFalse(any(
            (self.root / "cache" / f"{sample_id}__A.pt").exists()
            for sample_id in self.plan.sample_ids
        ))

    def _run(self, source: str, target: str, device: str = "cpu"):
        plan = build_paired_transfer_plan(
            self.manifest_rows,
            pack=PACK,
            source_sensor=source,
            target_sensor=target,
            expected_preprocessing_version=PREPROCESSING_VERSION,
            excluded_dates=(EXCLUDED_DATE,),
        )
        self._save_sensor(plan.sample_ids, source)
        self._save_sensor(plan.sample_ids, target)
        result = run_paired_transfer_inference(
            self.root,
            self.guarded_rows,
            plan,
            config=TrainingConfig(max_epochs=1, batch_size=len(CLASS_NAMES), seed=2026),
            device=device,
        )
        return plan, result

    def test_paired_zero_shot_a_to_b_and_b_to_a_inference(self) -> None:
        plan_ab, result_ab = self._run("A", "B")
        self.assertEqual(result_ab.sample_ids, plan_ab.sample_ids)
        self.assertEqual(result_ab.source_sensor, "A")
        self.assertEqual(result_ab.target_sensor, "B")
        self.assertEqual(tuple(result_ab.predicted_class_indices.shape), (len(CLASS_NAMES),))
        self.assertIsNotNone(result_ab.probabilities)
        self.assertEqual(tuple(result_ab.probabilities.shape), (len(CLASS_NAMES), len(CLASS_NAMES)))
        self.assertTrue(torch.isfinite(result_ab.probabilities).all())
        self.assertTrue(torch.allclose(result_ab.probabilities.sum(dim=1), torch.ones(len(CLASS_NAMES)), atol=1e-5))
        self.assertTrue(torch.equal(result_ab.probabilities.argmax(dim=1), result_ab.predicted_class_indices))
        self.assertEqual(result_ab.training_result.class_order, CLASS_ORDER)
        self.assertFalse(hasattr(result_ab, "target_labels"))

        plan_ba, result_ba = self._run("B", "A")
        self.assertEqual(result_ba.sample_ids, plan_ba.sample_ids)
        self.assertEqual(result_ba.source_sensor, "B")
        self.assertEqual(result_ba.target_sensor, "A")
        self.assertEqual(tuple(result_ba.predicted_class_indices.shape), (len(CLASS_NAMES),))
        self.assertIsNotNone(result_ba.probabilities)
        self.assertEqual(tuple(result_ba.probabilities.shape), (len(CLASS_NAMES), len(CLASS_NAMES)))
        self.assertTrue(torch.isfinite(result_ba.probabilities).all())
        self.assertTrue(torch.allclose(result_ba.probabilities.sum(dim=1), torch.ones(len(CLASS_NAMES)), atol=1e-5))
        self.assertTrue(torch.equal(result_ba.probabilities.argmax(dim=1), result_ba.predicted_class_indices))

    def test_evaluator_scores_paired_predictions_after_inference(self) -> None:
        plan, result = self._run("A", "B")
        metrics = evaluate_paired_transfer_result(plan, result)
        self.assertEqual(tuple(metrics.confusion_matrix.shape), (len(CLASS_NAMES), len(CLASS_NAMES)))
        self.assertEqual(int(metrics.confusion_matrix.sum().item()), len(plan.sample_ids))
        self.assertTrue(torch.isfinite(metrics.balanced_accuracy))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available.")
    def test_paired_zero_shot_transfer_runs_on_cuda(self) -> None:
        plan, result = self._run("A", "B", device="cuda")
        self.assertEqual(next(result.training_result.model.parameters()).device.type, "cuda")
        self.assertEqual(result.predicted_class_indices.device.type, "cpu")
        self.assertEqual(tuple(result.predicted_class_indices.shape), (len(CLASS_NAMES),))


if __name__ == "__main__":
    unittest.main()
