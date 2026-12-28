from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.checkpoint import save_training_checkpoint
from src.torch_native.m6_fewshot import head_module
from src.torch_native.contracts import CLASS_NAMES, INPUT_SHAPE, MASK_ROWS, SIGNAL_ROWS
from src.torch_native.deployment import (
    benchmark_offline_predictor,
    build_release_manifest,
    load_offline_predictor,
    sha256_file,
    verify_release_manifest,
)
from src.torch_native.training import TrainingConfig, train_source_model


PACK = "Pack_1"
CLASS_ORDER = tuple(f"{PACK}::{name}" for name in CLASS_NAMES)
SENSOR = "A"
PREPROCESSING = "synthetic-release-v1"


def make_training_result():
    count = 14
    features = torch.zeros(count, INPUT_SHAPE[0], INPUT_SHAPE[1], dtype=torch.float32)
    labels = torch.arange(count, dtype=torch.int64) % len(CLASS_NAMES)
    generator = torch.Generator().manual_seed(9201)
    for row in SIGNAL_ROWS:
        features[:, row, :] = torch.randn(count, INPUT_SHAPE[1], generator=generator)
    for row in MASK_ROWS:
        features[:, row, :] = 1.0
    result = train_source_model(
        features,
        labels,
        pack=PACK,
        class_order=CLASS_ORDER,
        sensor=SENSOR,
        preprocessing_version=PREPROCESSING,
        config=TrainingConfig(max_epochs=1, batch_size=7, seed=9201),
        device="cpu",
    )
    return result, features


class TestOfflineDeployment(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / "model.pt"
        self.manifest = self.root / "release.json"
        self.result, self.features = make_training_result()
        save_training_checkpoint(self.checkpoint, self.result)
        self.identity = {
            "pack": PACK,
            "class_order": list(CLASS_ORDER),
            "sensor": SENSOR,
            "preprocessing_version": PREPROCESSING,
        }
        build_release_manifest(
            self.manifest,
            task_identity=self.identity,
            artifacts={"checkpoint": self.checkpoint},
        )

    def test_release_manifest_verifies_checkpoint_hash_and_size(self) -> None:
        verified = verify_release_manifest(
            self.manifest, expected_task_identity=self.identity
        )
        self.assertEqual(verified["artifacts"]["checkpoint"]["sha256"], sha256_file(self.checkpoint))
        self.assertEqual(
            verified["artifacts"]["checkpoint"]["size_bytes"], self.checkpoint.stat().st_size
        )
        self.assertTrue(verified["runtime"]["python"])
        self.assertTrue(verified["runtime"]["pytorch"])
        self.assertTrue(verified["runtime"]["platform"])

    def test_offline_predictor_loads_and_returns_stable_predictions(self) -> None:
        predictor = load_offline_predictor(
            self.manifest,
            checkpoint_name="checkpoint",
            expected_pack=PACK,
            expected_class_order=CLASS_ORDER,
            expected_sensor=SENSOR,
            expected_preprocessing_version=PREPROCESSING,
        )
        ids = tuple(f"sample-{index}" for index in range(len(self.features)))
        first = predictor.predict(self.features, sample_ids=ids)
        second = predictor.predict(self.features, sample_ids=ids)
        self.assertEqual(first.sample_ids, ids)
        self.assertEqual(first.class_order, CLASS_ORDER)
        self.assertTrue(torch.equal(first.predicted_class_indices, second.predicted_class_indices))

    def test_manifest_rejects_artifact_tampering(self) -> None:
        with self.checkpoint.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "failed size/SHA-256"):
            verify_release_manifest(self.manifest, expected_task_identity=self.identity)

    def test_manifest_rejects_task_identity_mismatch(self) -> None:
        wrong = dict(self.identity)
        wrong["sensor"] = "B"
        with self.assertRaisesRegex(ValueError, "task identity mismatch"):
            verify_release_manifest(self.manifest, expected_task_identity=wrong)

    def test_loader_rejects_checkpoint_not_listed(self) -> None:
        with self.assertRaisesRegex(ValueError, "not in the release manifest"):
            load_offline_predictor(
                self.manifest,
                checkpoint_name="other",
                expected_pack=PACK,
                expected_class_order=CLASS_ORDER,
                expected_sensor=SENSOR,
                expected_preprocessing_version=PREPROCESSING,
            )

    def test_benchmark_reports_batch_latency_and_no_fake_cpu_memory(self) -> None:
        predictor = load_offline_predictor(
            self.manifest,
            checkpoint_name="checkpoint",
            expected_pack=PACK,
            expected_class_order=CLASS_ORDER,
            expected_sensor=SENSOR,
            expected_preprocessing_version=PREPROCESSING,
        )
        report = benchmark_offline_predictor(
            predictor,
            self.features[:7],
            sample_ids=tuple(f"bench-{i}" for i in range(7)),
            warmup_runs=1,
            measured_runs=3,
        )
        self.assertEqual(report["batch_size"], 7)
        self.assertEqual(report["measured_runs"], 3)
        self.assertGreater(float(report["latency_median_ms"]), 0.0)
        self.assertIsNone(report["cuda_peak_allocated_bytes"])

    def test_manifest_refuses_overwrite_without_explicit_flag(self) -> None:
        with self.assertRaises(FileExistsError):
            build_release_manifest(
                self.manifest,
                task_identity=self.identity,
                artifacts={"checkpoint": self.checkpoint},
            )


    def test_probability_and_fewshot_adapters_share_the_checkpoint_pipeline(self) -> None:
        predictor = load_offline_predictor(
            self.manifest,
            checkpoint_name="checkpoint",
            expected_pack=PACK,
            expected_class_order=CLASS_ORDER,
            expected_sensor=SENSOR,
            expected_preprocessing_version=PREPROCESSING,
        )
        ids = tuple(f"prob-{index}" for index in range(len(self.features)))
        baseline = predictor.predict_probabilities(
            self.features,
            sample_ids=ids,
            inference_sensor="A",
        )
        fewshot = predictor.predict_with_fewshot_head(
            head_module(self.result.model),
            self.features,
            sample_ids=ids,
            inference_sensor="A",
        )
        self.assertEqual(baseline.sample_ids, ids)
        self.assertEqual(baseline.adapter, "source_checkpoint")
        self.assertEqual(baseline.probability_status, "softmax_uncalibrated")
        self.assertEqual(fewshot.adapter, "sparse_fewshot_linear_head")
        self.assertEqual(fewshot.probability_status, "softmax_uncalibrated")
        self.assertTrue(torch.allclose(baseline.probabilities.sum(dim=1), torch.ones(len(ids))))
        self.assertTrue(torch.allclose(baseline.probabilities, fewshot.probabilities, atol=1e-6))
        self.assertTrue(torch.equal(baseline.predicted_class_indices, fewshot.predicted_class_indices))

    def test_probability_api_requires_explicit_valid_inference_sensor(self) -> None:
        predictor = load_offline_predictor(
            self.manifest,
            checkpoint_name="checkpoint",
            expected_pack=PACK,
            expected_class_order=CLASS_ORDER,
            expected_sensor=SENSOR,
            expected_preprocessing_version=PREPROCESSING,
        )
        ids = tuple(f"prob-{index}" for index in range(len(self.features)))
        with self.assertRaisesRegex(ValueError, "inference_sensor"):
            predictor.predict_probabilities(
                self.features,
                sample_ids=ids,
                inference_sensor="C",
            )


if __name__ == "__main__":
    unittest.main()
