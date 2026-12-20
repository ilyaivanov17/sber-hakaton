from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native import (
    CLASS_NAMES,
    FEATURE_MASK_SHAPE,
    MASK_ROWS,
    FoldPlan,
    MLPClassifier,
    NoFeatureSupportError,
    build_feature_cache,
    build_paired_transfer_plan,
    load_feature_pipeline_config,
    load_sensor_source_train_batch,
    pack_class_order,
    predict_classes,
    TrainingConfig,
    train_source_model,
    read_feature_manifest,
    read_sensor_feature_manifest,
    write_sensor_feature_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "pt004_provisional_pipeline.json"
PACK = "Pack_1"
CLASS_ORDER = pack_class_order(PACK)
TRAIN_DATE = "2026-10-19"
TEST_DATE = "2026-10-20"
TEMPERATURES = [
    190.0, 200.0, 210.0, 220.0, 230.0, 240.0,
    240.0, 230.0, 220.0, 210.0, 200.0, 190.0,
]
HEADER = (
    "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,"
    + ",".join(f"R{index}" for index in range(1, 18))
    + "\n"
)


def _csv_text(*, empty: bool = False, resistance: float = 1000.0) -> str:
    lines = [HEADER]
    timestamp = 1000.0
    for phase in ("purge", "analyte", "air"):
        for temperature in TEMPERATURES:
            values = [
                "" if empty or channel > 2 else str(resistance * channel)
                for channel in range(1, 18)
            ]
            lines.append(
                f'{int(timestamp)},"{phase}, cycle 1",'
                f"{temperature},{temperature}," + ",".join(values) + "\n"
            )
            timestamp += 1000.0
        timestamp += 5000.0
    return "".join(lines)


def _write_sensor_file(
    root: Path,
    sample_id: str,
    sensor: str,
    *,
    empty: bool = False,
    malformed: bool = False,
    resistance: float = 1000.0,
) -> str:
    pack_dir = root / PACK
    pack_dir.mkdir(parents=True, exist_ok=True)
    name = f"{sample_id}_{sensor}.csv"
    path = pack_dir / name
    if malformed:
        path.write_text("not,a,valid,measurement\n", encoding="utf-8")
    else:
        path.write_text(
            _csv_text(empty=empty, resistance=resistance),
            encoding="utf-8",
        )
    return f"{PACK}/{name}"


def _write_measurement_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "sample_id",
        "pack",
        "run_type",
        "class_label",
        "measurement_date",
        "file_A",
        "file_B",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class TestSensorLevelEligibility(unittest.TestCase):
    def test_sensor_cache_and_source_train_are_independent_of_opposite_sensor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            manifest_path = Path(directory) / "measurement_manifest.csv"
            cache_dir = Path(directory) / "cache"
            rows: list[dict[str, str]] = []
            train_ids: list[str] = []
            train_labels: list[str] = []
            test_ids: list[str] = []

            for class_index, class_name in enumerate(CLASS_NAMES):
                for replicate in range(2):
                    sample_id = f"train-{class_index}-{replicate}"
                    train_ids.append(sample_id)
                    train_labels.append(f"{PACK}::{class_name}")
                    file_a = _write_sensor_file(
                        root,
                        sample_id,
                        "A",
                        empty=(class_index == 0 and replicate == 0),
                        resistance=1000.0 + class_index * 100.0 + replicate,
                    )
                    file_b = _write_sensor_file(
                        root,
                        sample_id,
                        "B",
                        malformed=(class_index == 1 and replicate == 0),
                        resistance=1500.0 + class_index * 100.0 + replicate,
                    )
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "pack": PACK,
                            "run_type": class_name,
                            "class_label": f"{PACK}::{class_name}",
                            "measurement_date": TRAIN_DATE,
                            "file_A": file_a,
                            "file_B": file_b,
                        }
                    )

                sample_id = f"test-{class_index}"
                test_ids.append(sample_id)
                file_a = _write_sensor_file(
                    root,
                    sample_id,
                    "A",
                    resistance=1800.0 + class_index * 100.0,
                )
                file_b = _write_sensor_file(
                    root,
                    sample_id,
                    "B",
                    resistance=2200.0 + class_index * 100.0,
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": PACK,
                        "run_type": class_name,
                        "class_label": f"{PACK}::{class_name}",
                        "measurement_date": TEST_DATE,
                        "file_A": file_a,
                        "file_B": file_b,
                    }
                )

            _write_measurement_manifest(manifest_path, rows)
            metadata = build_feature_cache(
                data_root=root,
                manifest_path=manifest_path,
                out_dir=cache_dir,
                config=load_feature_pipeline_config(CONFIG_PATH),
                progress_every=0,
            )

            sensor_rows = read_sensor_feature_manifest(
                cache_dir / "sensor_feature_manifest.csv"
            )
            pair_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
            by_key = {(row["sample_id"], row["sensor"]): row for row in sensor_rows}
            failed_b_id = "train-1-0"
            empty_a_id = "train-0-0"

            # A is retained when B fails; B is retained when A has no feature support.
            self.assertIn((failed_b_id, "A"), by_key)
            self.assertNotIn((failed_b_id, "B"), by_key)
            self.assertEqual(by_key[(empty_a_id, "A")]["status"], "no_feature_support")
            self.assertEqual(by_key[(empty_a_id, "B")]["status"], "ok")
            self.assertTrue(all("class_label" not in row for row in sensor_rows))

            a_rows = [row for row in sensor_rows if row["sensor"] == "A"]
            b_rows = [row for row in sensor_rows if row["sensor"] == "B"]
            self.assertEqual(len(a_rows), 21)
            self.assertEqual(len(b_rows), 20)
            self.assertEqual(metadata["counts"]["sensor_feature_records"], 41)
            self.assertEqual(metadata["counts"]["pairs_cached"], 20)
            self.assertEqual(metadata["counts"]["pairs_cached_eligible"], 19)
            self.assertEqual(metadata["counts"]["pairs_no_feature_support"], 1)
            self.assertEqual(metadata["counts"]["pairs_skipped"], 1)

            # The paired path still uses only synchronized pairs eligible on both sensors.
            self.assertNotIn(failed_b_id, {row["sample_id"] for row in pair_rows})
            self.assertNotIn(empty_a_id, {row["sample_id"] for row in pair_rows})
            pair_plan = build_paired_transfer_plan(
                pair_rows,
                pack=PACK,
                source_sensor="A",
                target_sensor="B",
                expected_preprocessing_version=pair_rows[0]["preprocessing_version"],
            )
            self.assertEqual(set(pair_plan.sample_ids), {row["sample_id"] for row in pair_rows})
            self.assertEqual(set(CLASS_ORDER), set(pair_plan.source_class_labels))

            fold_plan = FoldPlan(
                fold_id=f"{PACK}_leave_date_{TEST_DATE}",
                pack=PACK,
                test_date=TEST_DATE,
                train_sample_ids=tuple(train_ids),
                train_class_labels=tuple(train_labels),
                test_sample_ids=tuple(test_ids),
            )
            version = metadata["pack_preprocessing_versions"][PACK]
            source_a = load_sensor_source_train_batch(
                cache_dir, sensor_rows, fold_plan, sensor="A",
                class_order=CLASS_ORDER, expected_preprocessing_version=version,
            )
            source_b = load_sensor_source_train_batch(
                cache_dir, sensor_rows, fold_plan, sensor="B",
                class_order=CLASS_ORDER, expected_preprocessing_version=version,
            )
            self.assertEqual(len(source_a.sample_ids), 13)
            self.assertEqual(len(source_b.sample_ids), 13)
            self.assertIn(failed_b_id, source_a.sample_ids)
            self.assertNotIn(failed_b_id, source_b.sample_ids)
            self.assertNotIn(empty_a_id, source_a.sample_ids)
            self.assertIn(empty_a_id, source_b.sample_ids)
            self.assertEqual(set(source_a.class_labels), set(CLASS_ORDER))
            self.assertEqual(set(source_b.class_labels), set(CLASS_ORDER))

            trained = train_source_model(
                source_a.features,
                source_a.labels,
                pack=PACK,
                class_order=CLASS_ORDER,
                sensor="A",
                preprocessing_version=version,
                config=TrainingConfig(
                    max_epochs=1,
                    batch_size=len(source_a.sample_ids),
                    seed=17,
                ),
                feature_mask=source_a.feature_masks,
            )
            self.assertTrue(trained.model.use_feature_mask)
            self.assertEqual(trained.sensor, "A")


    def test_source_sensor_loader_rejects_empty_post_filter_training_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rows = []
            for class_name in CLASS_NAMES:
                sample_id = f"A-{class_name}"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": PACK,
                        "measurement_date": TRAIN_DATE,
                        "sensor": "A",
                        "feature_file": f"cache/{sample_id}.pt",
                        "feature_mask_file": f"cache_masks/{sample_id}.pt",
                        "preprocessing_version": "v1",
                        "status": "no_feature_support",
                    }
                )
            manifest_path = Path(directory) / "sensor_manifest.csv"
            write_sensor_feature_manifest(manifest_path, rows)
            sensor_rows = read_sensor_feature_manifest(manifest_path)
            fold_plan = FoldPlan(
                fold_id=f"{PACK}_leave_date_{TEST_DATE}",
                pack=PACK,
                test_date=TEST_DATE,
                train_sample_ids=tuple(f"A-{name}" for name in CLASS_NAMES),
                train_class_labels=CLASS_ORDER,
                test_sample_ids=("test-id",),
            )
            with self.assertRaises(NoFeatureSupportError):
                load_sensor_source_train_batch(
                    directory, sensor_rows, fold_plan, sensor="A",
                    class_order=CLASS_ORDER, expected_preprocessing_version="v1",
                )

    def test_mask_aware_public_model_and_predict_reject_empty_masks(self) -> None:
        features = torch.zeros((2, 36, 100), dtype=torch.float32)
        features[:, list(MASK_ROWS), :] = 1.0
        empty_masks = torch.zeros((2, *FEATURE_MASK_SHAPE), dtype=torch.bool)
        model = MLPClassifier(dropout=0.0, use_feature_mask=True)
        with self.assertRaises(NoFeatureSupportError):
            model(features, feature_mask=empty_masks)
        with self.assertRaises(NoFeatureSupportError):
            predict_classes(model, features, feature_mask=empty_masks)


if __name__ == "__main__":
    unittest.main()
