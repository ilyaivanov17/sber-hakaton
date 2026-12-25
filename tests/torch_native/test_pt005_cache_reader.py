from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.contracts import CLASS_NAMES, MASK_ROWS, SIGNAL_ROWS, pack_class_order
from src.torch_native.preprocessing.pt005_cache_reader import (
    PT005CacheReadError,
    load_pt005_source_train_batch,
)
from src.torch_native.preprocessing.pt005_source_cache import (
    sha256_file,
    task_key,
    tensor_sha256,
)
from src.torch_native.source_plan import SourceTrainPlan


PACK = "Pack_1"
FINGERPRINT = "pt005-reader-fixture-fingerprint"
PREPROCESSING_VERSION = "pt005-fixture-config-fingerprint"


def _features(class_index: int, sensor: str) -> torch.Tensor:
    result = torch.zeros((36, 100), dtype=torch.float32)
    offset = 0.0 if sensor == "A" else 0.25
    for row in SIGNAL_ROWS:
        result[row, :] = float(class_index + 1) + offset
    for row in MASK_ROWS:
        result[row, :] = 1.0
    return result


def _feature_mask() -> torch.Tensor:
    return torch.ones((2, 17, 100), dtype=torch.bool)


class TestPT005CacheReader(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.entries = self.cache / "entries"
        self.entries.mkdir(parents=True)
        self.audit_path = self.root / "integrity_audit.json"
        self.sample_ids = tuple(f"source-class-{index}" for index in range(7))
        self.class_labels = tuple(f"{PACK}::{name}" for name in CLASS_NAMES)
        self.plan = SourceTrainPlan(
            pack=PACK,
            plan_id="pt005_reader_test_plan",
            train_sample_ids=self.sample_ids,
            train_class_labels=self.class_labels,
        )
        self.records: list[dict] = []

        for class_index, (sample_id, class_label) in enumerate(
            zip(self.sample_ids, self.class_labels, strict=True)
        ):
            for sensor in ("A", "B"):
                key = task_key(PACK, sample_id, sensor)
                raw_sha = hashlib.sha256(f"raw::{sample_id}::{sensor}".encode()).hexdigest()
                features = _features(class_index, sensor)
                feature_mask = _feature_mask()
                entry_path = self.entries / f"{key}.pt"
                torch.save(
                    {
                        "schema_version": 1,
                        "run_fingerprint": FINGERPRINT,
                        "task_key": key,
                        "raw_sha256": raw_sha,
                        "pack": PACK,
                        "sample_id": sample_id,
                        "sensor": sensor,
                        "class_label": class_label,
                        "features": features,
                        "feature_mask": feature_mask,
                        "phase_sequence": ["purge", "analyte", "air"],
                        "cycle_sequence": ["1", "1", "1"],
                    },
                    entry_path,
                )
                self.records.append(
                    {
                        "schema_version": 1,
                        "run_fingerprint": FINGERPRINT,
                        "task_key": key,
                        "pack": PACK,
                        "sample_id": sample_id,
                        "sensor": sensor,
                        "class_label": class_label,
                        "raw_sha256": raw_sha,
                        "status": "feature_ready",
                        "feature_ready": True,
                        "classification_eligible": True,
                        "no_feature_support": False,
                        "entry_path": f"entries/{key}.pt",
                        "entry_file_sha256": sha256_file(entry_path),
                        "tensor_sha256": tensor_sha256(features) + ":" + tensor_sha256(feature_mask),
                        "feature_shape": [36, 100],
                        "feature_mask_shape": [2, 17, 100],
                    }
                )

        (self.cache / "run_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_fingerprint": FINGERPRINT,
                    "fingerprint_components": {
                        "pt005_config_fingerprint": PREPROCESSING_VERSION
                    },
                    "source_ids_by_pack": {PACK: 7},
                    "class_label_policy": (
                        "Pack::local_class; no cross-Pack chemical equivalence is assumed"
                    ),
                }
            ),
            encoding="utf-8",
        )
        (self.cache / "progress.json").write_text(
            json.dumps({"phase": "complete"}), encoding="utf-8"
        )
        (self.cache / "final_summary.json").write_text(
            json.dumps(
                {
                    "run_fingerprint": FINGERPRINT,
                    "planned_files": 14,
                    "completed_records": 14,
                    "feature_ready_files": 14,
                    "target_access": "none",
                    "training_performed": False,
                }
            ),
            encoding="utf-8",
        )
        (self.cache / "records.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.records),
            encoding="utf-8",
        )
        self.audit_path.write_text(
            json.dumps(
                {
                    "success": True,
                    "run_fingerprint": FINGERPRINT,
                    "reference_exact_parity": True,
                    "planned_source_files": 14,
                    "raw_file_hashes_checked": 14,
                    "tensor_entries_checked": 14,
                    "feature_ready_files": 14,
                }
            ),
            encoding="utf-8",
        )

    def _load(self, sensor: str = "A"):
        return load_pt005_source_train_batch(
            self.cache,
            self.plan,
            sensor=sensor,
            expected_run_fingerprint=FINGERPRINT,
            audit_report_path=self.audit_path,
        )

    def test_loads_one_pack_and_one_sensor_with_plan_labels(self) -> None:
        result = self._load("A")
        self.assertEqual(result.run_fingerprint, FINGERPRINT)
        self.assertEqual(result.preprocessing_version, PREPROCESSING_VERSION)
        self.assertEqual(result.batch.sample_ids, self.sample_ids)
        self.assertEqual(result.batch.class_labels, self.class_labels)
        self.assertEqual(result.batch.features.shape, (7, 36, 100))
        self.assertEqual(result.batch.feature_masks.shape, (7, 2, 17, 100))
        self.assertEqual(result.batch.labels.tolist(), list(range(7)))
        self.assertTrue(torch.equal(result.batch.features[0], _features(0, "A")))
        self.assertEqual(result.excluded_sample_ids, ())
        self.assertEqual(dict(result.excluded_status_counts), {})

    def test_loader_does_not_open_opposite_sensor_entries(self) -> None:
        opposite = next(row for row in self.records if row["sensor"] == "B")
        opposite_path = self.cache / opposite["entry_path"]
        opposite_path.write_bytes(b"not-a-valid-torch-entry")
        result = self._load("A")
        self.assertEqual(result.batch.features.shape[0], 7)
        self.assertTrue(torch.equal(result.batch.features[0], _features(0, "A")))

    def test_loader_rejects_corrupted_selected_sensor_entry(self) -> None:
        selected = next(row for row in self.records if row["sensor"] == "A")
        entry_path = self.cache / selected["entry_path"]
        entry_path.write_bytes(b"corrupted")
        with self.assertRaisesRegex(PT005CacheReadError, "SHA-256 mismatch"):
            self._load("A")

    def test_loader_rejects_wrong_expected_run_fingerprint(self) -> None:
        with self.assertRaisesRegex(PT005CacheReadError, "fingerprint"):
            load_pt005_source_train_batch(
                self.cache,
                self.plan,
                sensor="A",
                expected_run_fingerprint="wrong-fingerprint",
                audit_report_path=self.audit_path,
            )

    def test_loader_requires_successful_matching_integrity_audit(self) -> None:
        self.audit_path.write_text(
            json.dumps(
                {
                    "success": False,
                    "run_fingerprint": FINGERPRINT,
                    "reference_exact_parity": False,
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(PT005CacheReadError, "integrity audit"):
            self._load("A")

    def test_loader_refuses_cache_with_active_lock(self) -> None:
        (self.cache / ".build.lock").write_text("active", encoding="utf-8")
        with self.assertRaisesRegex(PT005CacheReadError, "build lock"):
            self._load("A")


if __name__ == "__main__":
    unittest.main()
