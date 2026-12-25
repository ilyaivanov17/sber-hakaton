from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.preprocessing.pt005_source_cache import (
    PT005SourceCacheError,
    canonical_sha256,
    read_jsonl_with_tail_repair,
    resolve_relative_under,
    select_balanced_benchmark_tasks,
    task_key,
    tensor_sha256,
)


class TestPT005SourceCacheUtilities(unittest.TestCase):
    def test_relative_path_resolves_under_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Pack_1").mkdir()
            resolved = resolve_relative_under(root, "Pack_1/sample.csv", "file_A")
            self.assertEqual(resolved, (root / "Pack_1" / "sample.csv").resolve())

    def test_relative_path_rejects_parent_escape_and_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for value in ("../outside.csv", "Pack_1/../../outside.csv", "C:\\temp\\outside.csv", "/tmp/outside.csv"):
                with self.subTest(value=value):
                    with self.assertRaises(PT005SourceCacheError):
                        resolve_relative_under(root, value, "file_A")

    def test_task_key_includes_pack_sample_and_sensor(self) -> None:
        first = task_key("Pack_1", "sample-001", "A")
        self.assertEqual(first, task_key("Pack_1", "sample-001", "A"))
        self.assertNotEqual(first, task_key("Pack_1", "sample-001", "B"))
        self.assertNotEqual(first, task_key("Pack_2", "sample-001", "A"))
        self.assertNotEqual(first, task_key("Pack_1", "sample-002", "A"))

    def test_tensor_hash_is_stable_and_sensitive_to_dtype_shape_or_values(self) -> None:
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self.assertEqual(tensor_sha256(tensor), tensor_sha256(tensor.clone()))
        self.assertNotEqual(tensor_sha256(tensor), tensor_sha256(tensor + 1))
        self.assertNotEqual(tensor_sha256(tensor), tensor_sha256(tensor.reshape(2, 6)))
        self.assertNotEqual(tensor_sha256(tensor), tensor_sha256(tensor.to(torch.float64)))

    def test_balanced_benchmark_selects_each_pack_class_and_both_sensors(self) -> None:
        tasks = []
        classes = ("air",) + tuple(f"Analyte_{i}" for i in range(1, 7))
        for pack_index in range(1, 5):
            pack = f"Pack_{pack_index}"
            for class_name in classes:
                for sample_number in range(2):
                    sample_id = f"{pack}-{class_name}-{sample_number}"
                    for sensor in ("A", "B"):
                        tasks.append({
                            "task_key": canonical_sha256([pack, sample_id, sensor]),
                            "pack": pack,
                            "sample_id": sample_id,
                            "class_label": f"{pack}::{class_name}",
                            "sensor": sensor,
                            "source_path": f"C:/data/{pack}/{sample_id}-{sensor}.csv",
                            "relative_path": f"{pack}/{sample_id}-{sensor}.csv",
                        })
        selected = select_balanced_benchmark_tasks(tasks, files_per_class_per_pack=1)
        self.assertEqual(len(selected), 4 * 7 * 2)
        self.assertEqual(
            len({(row["pack"], row["class_label"]) for row in selected}),
            4 * 7,
        )
        self.assertEqual(
            {row["sensor"] for row in selected},
            {"A", "B"},
        )

    def test_jsonl_reader_discards_only_partial_final_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            valid = json.dumps({"task_key": "one", "status": "feature_ready"}) + "\n"
            path.write_text(valid + '{"task_key": "partial"', encoding="utf-8")
            rows = read_jsonl_with_tail_repair(path)
            self.assertEqual(rows, [{"task_key": "one", "status": "feature_ready"}])
            self.assertEqual(path.read_text(encoding="utf-8"), valid)

    def test_jsonl_reader_fails_closed_on_corrupt_interior_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text('{"task_key":"one"}\n{bad}\n{"task_key":"three"}\n', encoding="utf-8")
            with self.assertRaises(PT005SourceCacheError):
                read_jsonl_with_tail_repair(path)


if __name__ == "__main__":
    unittest.main()
