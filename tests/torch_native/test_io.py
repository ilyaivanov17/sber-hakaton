from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.io import (
    CACHE_SCHEMA_VERSION,
    load_sensor_by_reference,
    load_sensor_from_manifest,
    load_sensor_tensor,
    read_feature_manifest,
    save_sensor_tensor,
    sensor_feature_relative_path,
    validate_feature_manifest_rows,
    write_feature_manifest,
)


PREPROCESSING_VERSION = "torch-native-test-v1"


def valid_features(offset: float = 0.0) -> torch.Tensor:
    features = torch.zeros((36, 100), dtype=torch.float32)
    features[17, :80] = 1.0
    features[35, :60] = 1.0
    features[0, :80] = torch.arange(80, dtype=torch.float32) + offset
    features[18, :60] = torch.arange(60, dtype=torch.float32) - offset
    return features


def manifest_row(sample_id: str = "Pack_1__Analyte_1__20261006_120000") -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "pack": "Pack_1",
        "class_label": "Pack_1::Analyte_1",
        "measurement_date": "2026-10-06",
        "feature_file_A": sensor_feature_relative_path(sample_id, "A"),
        "feature_file_B": sensor_feature_relative_path(sample_id, "B"),
        "preprocessing_version": PREPROCESSING_VERSION,
        "status": "ok",
    }


class TestTorchFeatureIO(unittest.TestCase):
    def test_sensor_tensor_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache" / "sample__A.pt"
            original = valid_features()
            saved_path = save_sensor_tensor(
                path,
                sample_id="sample-1",
                sensor="A",
                preprocessing_version=PREPROCESSING_VERSION,
                features=original,
            )
            loaded = load_sensor_tensor(
                saved_path,
                expected_sample_id="sample-1",
                expected_sensor="A",
                expected_preprocessing_version=PREPROCESSING_VERSION,
            )
            self.assertEqual(loaded.device.type, "cpu")
            self.assertEqual(loaded.dtype, torch.float32)
            self.assertEqual(tuple(loaded.shape), (36, 100))
            self.assertTrue(torch.equal(loaded, original))

    def test_save_rejects_overwrite_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pt"
            save_sensor_tensor(
                path,
                sample_id="sample",
                sensor="A",
                preprocessing_version=PREPROCESSING_VERSION,
                features=valid_features(),
            )
            with self.assertRaises(FileExistsError):
                save_sensor_tensor(
                    path,
                    sample_id="sample",
                    sensor="A",
                    preprocessing_version=PREPROCESSING_VERSION,
                    features=valid_features(5.0),
                )

    def test_load_rejects_sample_sensor_and_preprocessing_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pt"
            save_sensor_tensor(
                path,
                sample_id="sample",
                sensor="A",
                preprocessing_version=PREPROCESSING_VERSION,
                features=valid_features(),
            )
            with self.assertRaises(ValueError):
                load_sensor_tensor(path, expected_sample_id="other", expected_sensor="A")
            with self.assertRaises(ValueError):
                load_sensor_tensor(path, expected_sample_id="sample", expected_sensor="B")
            with self.assertRaises(ValueError):
                load_sensor_tensor(
                    path,
                    expected_sample_id="sample",
                    expected_sensor="A",
                    expected_preprocessing_version="other-version",
                )

    def test_load_rejects_unknown_schema_and_invalid_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save(
                {
                    "schema_version": CACHE_SCHEMA_VERSION + 1,
                    "sample_id": "sample",
                    "sensor": "A",
                    "preprocessing_version": PREPROCESSING_VERSION,
                    "features": valid_features(),
                },
                path,
            )
            with self.assertRaises(ValueError):
                load_sensor_tensor(path, expected_sample_id="sample", expected_sensor="A")

            bad_tensor = valid_features()
            bad_tensor[17, 0] = 0.5
            torch.save(
                {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "sample_id": "sample",
                    "sensor": "A",
                    "preprocessing_version": PREPROCESSING_VERSION,
                    "features": bad_tensor,
                },
                path,
            )
            with self.assertRaises(ValueError):
                load_sensor_tensor(path, expected_sample_id="sample", expected_sensor="A")

    def test_deterministic_sensor_paths_are_distinct_and_path_safe(self) -> None:
        a = sensor_feature_relative_path("Pack_1/unsafe?sample", "A")
        b = sensor_feature_relative_path("Pack_1/unsafe?sample", "B")
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("cache/"))
        self.assertTrue(a.endswith("__A.pt"))
        self.assertTrue(b.endswith("__B.pt"))
        self.assertEqual(a, sensor_feature_relative_path("Pack_1/unsafe?sample", "A"))

    def test_manifest_round_trip_preserves_unicode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feature_manifest.csv"
            row = manifest_row()
            row["class_label"] = "Pack_1::Аналит_1"
            write_feature_manifest(path, [row])
            loaded = read_feature_manifest(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["class_label"], "Pack_1::Аналит_1")
            self.assertEqual(loaded[0]["feature_file_A"], row["feature_file_A"])

    def test_manifest_refuses_overwrite_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            write_feature_manifest(path, [manifest_row()])
            with self.assertRaises(FileExistsError):
                write_feature_manifest(path, [manifest_row("different")])

    def test_manifest_rejects_duplicate_ids_missing_fields_and_invalid_status(self) -> None:
        row = manifest_row()
        with self.assertRaises(ValueError):
            validate_feature_manifest_rows([row, dict(row)])
        missing = dict(row)
        missing.pop("feature_file_B")
        with self.assertRaises(ValueError):
            validate_feature_manifest_rows([missing])
        invalid_status = dict(row)
        invalid_status["status"] = "failed"
        with self.assertRaises(ValueError):
            validate_feature_manifest_rows([invalid_status])

    def test_manifest_rejects_unsafe_paths(self) -> None:
        for unsafe in ("../outside.pt", "/tmp/file.pt", "C:\\outside.pt", "cache\\file.pt"):
            row = manifest_row()
            row["feature_file_A"] = unsafe
            with self.subTest(path=unsafe):
                with self.assertRaises(ValueError):
                    validate_feature_manifest_rows([row])

    def test_manifest_rejects_reused_sensor_paths(self) -> None:
        row = manifest_row()
        row["feature_file_B"] = row["feature_file_A"]
        with self.assertRaises(ValueError):
            validate_feature_manifest_rows([row])

    def test_manifest_rejects_cross_pack_class_label(self) -> None:
        row = manifest_row()
        row["class_label"] = "Pack_2::Analyte_1"
        with self.assertRaises(ValueError):
            validate_feature_manifest_rows([row])

    def test_load_sensor_by_reference_is_label_free_and_path_safe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_id = "reference-only-sample"
            path = root / "cache" / "reference-only.pt"
            save_sensor_tensor(
                path,
                sample_id=sample_id,
                sensor="B",
                preprocessing_version=PREPROCESSING_VERSION,
                features=valid_features(),
            )

            loaded = load_sensor_by_reference(
                root,
                expected_sample_id=sample_id,
                relative_path="cache/reference-only.pt",
                expected_sensor="B",
                expected_preprocessing_version=PREPROCESSING_VERSION,
            )
            self.assertTrue(torch.equal(loaded, valid_features()))

            with self.assertRaisesRegex(ValueError, "unsafe path component"):
                load_sensor_by_reference(
                    root,
                    expected_sample_id=sample_id,
                    relative_path="../outside.pt",
                    expected_sensor="B",
                    expected_preprocessing_version=PREPROCESSING_VERSION,
                )

    def test_sensor_loader_does_not_require_the_other_sensor_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = manifest_row()
            a_path = root / row["feature_file_A"]
            save_sensor_tensor(
                a_path,
                sample_id=row["sample_id"],
                sensor="A",
                preprocessing_version=PREPROCESSING_VERSION,
                features=valid_features(),
            )
            # No B file is written. Loading A must not stat or open B.
            self.assertFalse((root / row["feature_file_B"]).exists())
            loaded = load_sensor_from_manifest(root, row, "A")
            self.assertTrue(torch.equal(loaded, valid_features()))

    def test_sensor_loader_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = manifest_row()
            row["feature_file_A"] = "../outside.pt"
            with self.assertRaises(ValueError):
                load_sensor_from_manifest(root, row, "A")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
    def test_saving_cuda_tensor_writes_cpu_tensor_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pt"
            save_sensor_tensor(
                path,
                sample_id="cuda-sample",
                sensor="B",
                preprocessing_version=PREPROCESSING_VERSION,
                features=valid_features().to("cuda"),
            )
            loaded = load_sensor_tensor(
                path,
                expected_sample_id="cuda-sample",
                expected_sensor="B",
                expected_preprocessing_version=PREPROCESSING_VERSION,
            )
            self.assertEqual(loaded.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
