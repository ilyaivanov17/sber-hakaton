from __future__ import annotations

import csv
import tempfile
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from src.torch_native import (
    CLASS_NAMES,
    FEATURE_MASK_SHAPE,
    MASK_AWARE_MODEL_ARCHITECTURE,
    MASK_ROWS,
    SIGNAL_ROWS,
    FeaturePipelineConfig,
    MLPClassifier,
    PreprocessingSpec,
    TrainingConfig,
    apply_normalizer,
    build_feature_cache,
    feature_mask_relative_path,
    fit_normalizer,
    load_source_train_batch,
    load_target_test_batch,
    load_training_checkpoint,
    pack_class_order,
    predict_classes,
    read_feature_manifest,
    run_transfer_inference,
    save_training_checkpoint,
    train_source_model,
)
from src.torch_native.folds import FoldPlan


PACK = "Pack_1"
CLASS_ORDER = pack_class_order(PACK)
TRAIN_DATE = "2026-10-19"
TEST_DATE = "2026-10-20"
PREPROCESSING_VERSION = "mask-synthetic-v1"
TEMPERATURES = [190.0, 200.0, 210.0, 220.0, 230.0, 240.0, 240.0, 230.0, 220.0, 210.0, 200.0, 190.0]
HEADER = (
    "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,"
    + ",".join(f"R{index}" for index in range(1, 18))
    + "\n"
)


class LabelGuardRow(Mapping[str, Any]):
    """Manifest row that fails if ML loaders attempt to inspect class_label."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self._row = dict(row)

    def __getitem__(self, key: str) -> Any:
        if key == "class_label":
            raise AssertionError("ML loaders must not inspect manifest class_label.")
        return self._row[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key in self._row if key != "class_label")

    def __len__(self) -> int:
        return len(self._row) - 1


def _spec(**overrides) -> PreprocessingSpec:
    values = {
        "schema_version": 2,
        "identifier": "mask_pipeline_test_spec",
        "filter_application": "zero_phase_filtfilt",
        "short_filter_policy": "skip",
        "filter_min_samples": 20,
        "filter_edge_policy": "steady_state",
        "interpolation_domain": "resistance",
        "monotonicity_policy": "drop_non_increasing",
        "compensation_direction": "air_minus_cycle2",
        "csv_repair_policy": "reject_malformed",
        "channel_validity_policy": "per_channel_feature_mask",
    }
    values.update(overrides)
    return PreprocessingSpec(**values)


def _config(**overrides) -> FeaturePipelineConfig:
    values = {
        "spec": _spec(),
        "missing_resistance_policy": "exclude_points",
        "out_of_range_policy": "clip",
        "identifier": "mask_pipeline_test",
        "max_timestamp_gap_ms": 1000.0,
    }
    values.update(overrides)
    return FeaturePipelineConfig(**values)


def _csv_text(
    *,
    r_values: Mapping[int, float] | None = None,
    analyte_scale: float = 0.5,
    timestamp_step_ms: float = 1000.0,
) -> str:
    if r_values is None:
        r_values = {1: 1000.0, 2: 2000.0}
    lines = [HEADER]
    timestamp = 1000.0
    for phase in ("purge", "analyte", "air"):
        for temperature in TEMPERATURES:
            fields: list[str] = []
            for channel in range(1, 18):
                if channel not in r_values:
                    fields.append("")
                else:
                    scale = analyte_scale if phase == "analyte" else 1.0
                    fields.append(str(float(r_values[channel]) * scale))
            lines.append(
                f'{int(round(timestamp))},"{phase}, cycle 1",'
                f"{temperature},{temperature}," + ",".join(fields) + "\n"
            )
            timestamp += timestamp_step_ms
        timestamp += 5000.0
    return "".join(lines)


def _make_masked_normalizer_batch() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.zeros((4, 36, 100), dtype=torch.float32)
    mask = torch.zeros((4, 2, 17, 100), dtype=torch.bool)
    features[:, 17, :] = 1.0
    features[:, 35, :] = 1.0
    for sample in range(4):
        cooling = torch.tensor(
            [10.0 + sample * 20.0, 20.0 + sample * 20.0],
            dtype=torch.float32,
        )
        heating = cooling + 5.0
        features[sample, 0, :2] = cooling
        mask[sample, 0, 0, :2] = True
        features[sample, 18, :2] = heating
        mask[sample, 1, 0, :2] = True
    return features, mask


def _synthetic_training_batch(
    samples_per_class: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = samples_per_class * len(CLASS_NAMES)
    features = torch.zeros((count, 36, 100), dtype=torch.float32)
    labels = torch.arange(count, dtype=torch.int64) % len(CLASS_NAMES)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(404)
    for row in SIGNAL_ROWS:
        features[:, row, :] = torch.randn(count, 100, generator=generator)
    features[:, list(MASK_ROWS), :] = 1.0
    feature_masks = torch.ones((count, *FEATURE_MASK_SHAPE), dtype=torch.bool)
    return features, labels, feature_masks


class TestMaskAwareNormalization(unittest.TestCase):
    def test_fit_excludes_sentinel_zeros_and_allows_empty_channels(self) -> None:
        features, mask = _make_masked_normalizer_batch()
        state = fit_normalizer(features, feature_mask=mask)

        # Cooling R1 has 8 valid points: 10,20,30,40,50,60,70,80.
        self.assertAlmostEqual(float(state.means[0].item()), 45.0, places=6)
        self.assertEqual(int(state.valid_counts[0].item()), 8)
        self.assertAlmostEqual(float(state.means[18].item()), 50.0, places=6)
        self.assertEqual(int(state.valid_counts[18].item()), 8)
        # Canonical empty channels keep neutral statistics and zero counts.
        self.assertEqual(int(state.valid_counts[2].item()), 0)
        self.assertEqual(float(state.means[2].item()), 0.0)
        self.assertEqual(float(state.scales[2].item()), 1.0)
        self.assertTrue(torch.equal(state.valid_counts[list(MASK_ROWS)], torch.zeros(2, dtype=torch.int64)))

        # Without a mask, shared rows mark zero sentinel cells as "valid", which
        # is exactly why the mask-aware path must be used for PT-004F data.
        legacy_state = fit_normalizer(features)
        self.assertAlmostEqual(float(legacy_state.means[0].item()), 0.9, places=6)
        self.assertEqual(int(legacy_state.valid_counts[0].item()), 400)

    def test_apply_zeros_only_mask_invalid_positions_and_preserves_mask_rows(self) -> None:
        features, mask = _make_masked_normalizer_batch()
        state = fit_normalizer(features, feature_mask=mask)
        normalized = apply_normalizer(features, state, feature_mask=mask)

        self.assertAlmostEqual(
            float(normalized[0, 0, 0].item()),
            (10.0 - 45.0) / float(state.scales[0].item()),
            places=5,
        )
        self.assertTrue(bool((normalized[0, 0, 2:] == 0.0).all().item()))
        self.assertTrue(bool((normalized[:, 2, :] == 0.0).all().item()))
        self.assertTrue(bool((normalized[:, 18, 2:] == 0.0).all().item()))
        self.assertTrue(torch.equal(normalized[:, 17, :], features[:, 17, :]))
        self.assertTrue(torch.equal(normalized[:, 35, :], features[:, 35, :]))
        self.assertTrue(bool(torch.isfinite(normalized).all().item()))

        sample_normalized = apply_normalizer(features[1], state, feature_mask=mask[1])
        self.assertEqual(tuple(sample_normalized.shape), (36, 100))
        self.assertTrue(bool((sample_normalized[0, 2:] == 0.0).all().item()))

    def test_fit_rejects_mask_with_no_supported_signal_row(self) -> None:
        features, mask = _make_masked_normalizer_batch()
        empty_mask = torch.zeros_like(mask)
        empty_features = torch.zeros_like(features)
        empty_features[:, list(MASK_ROWS), :] = features[:, list(MASK_ROWS), :]
        with self.assertRaisesRegex(ValueError, "No valid source TRAIN values"):
            fit_normalizer(empty_features, feature_mask=empty_mask)


class TestMaskAwareModel(unittest.TestCase):
    def test_mask_aware_model_consumes_mask_and_legacy_rejects_it(self) -> None:
        torch.manual_seed(17)
        features = torch.zeros((4, 36, 100), dtype=torch.float32)
        features[:, list(SIGNAL_ROWS), :10] = torch.randn(4, len(SIGNAL_ROWS), 10)
        features[:, list(MASK_ROWS), :] = 1.0
        all_true = torch.ones((4, *FEATURE_MASK_SHAPE), dtype=torch.bool)
        alternate = all_true.clone()
        # These positions already hold the zero sentinel, so X is unchanged and
        # only M_feature differs between the two calls.
        alternate[0, 0, 0, 50:60] = False
        torch.manual_seed(31)
        model = MLPClassifier(dropout=0.0, use_feature_mask=True)
        model.eval()
        with torch.inference_mode():
            logits_true = model(features, feature_mask=all_true)
            logits_alternate = model(features, feature_mask=alternate)
        self.assertEqual(tuple(logits_true.shape), (4, len(CLASS_NAMES)))
        self.assertEqual(model.architecture, MASK_AWARE_MODEL_ARCHITECTURE)
        self.assertEqual(model.network[1].in_features, 7000)
        self.assertFalse(torch.equal(logits_true, logits_alternate))

        with self.assertRaisesRegex(ValueError, "feature_mask is required"):
            model(features)
        legacy = MLPClassifier(dropout=0.0)
        self.assertEqual(legacy.network[1].in_features, 3600)
        with self.assertRaisesRegex(ValueError, "Legacy MLPClassifier"):
            legacy(features, feature_mask=all_true)

        predictions = predict_classes(model, features, feature_mask=all_true)
        self.assertEqual(tuple(predictions.shape), (4,))
        self.assertEqual(predictions.dtype, torch.int64)

    def test_training_rejects_batch_containing_no_feature_support_sample(self) -> None:
        features, labels, masks = _synthetic_training_batch()
        masks[0] = False
        features[0, list(SIGNAL_ROWS), :] = 0.0
        with self.assertRaisesRegex(ValueError, "no feature support"):
            train_source_model(
                features,
                labels,
                pack=PACK,
                class_order=CLASS_ORDER,
                sensor="A",
                preprocessing_version=PREPROCESSING_VERSION,
                config=TrainingConfig(max_epochs=1, batch_size=7, seed=5),
                feature_mask=masks,
            )


class TestMaskAwareFullPath(unittest.TestCase):
    def test_cache_loader_normalizer_training_inference_checkpoint_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            pack_dir = root / PACK
            pack_dir.mkdir(parents=True)
            manifest_path = Path(directory) / "measurement_manifest.csv"
            out = Path(directory) / "cache"
            manifest_rows: list[dict[str, str]] = []

            for measurement_date in (TRAIN_DATE, TEST_DATE):
                for class_index, class_name in enumerate(CLASS_NAMES):
                    sample_id = f"{measurement_date}-class-{class_index + 1}"
                    base = 100.0 * (class_index + 1)
                    date_offset = 0.0 if measurement_date == TRAIN_DATE else 25.0
                    for sensor, sensor_offset in (("A", 0.0), ("B", 500.0)):
                        r_values = {
                            1: base + sensor_offset + date_offset,
                            2: 2.0 * base + sensor_offset + date_offset,
                        }
                        raw_path = pack_dir / f"{sample_id}_{sensor}.csv"
                        raw_path.write_text(
                            _csv_text(r_values=r_values),
                            encoding="utf-8",
                        )
                    manifest_rows.append(
                        {
                            "sample_id": sample_id,
                            "pack": PACK,
                            "run_type": class_name,
                            "class_label": f"{PACK}::{class_name}",
                            "measurement_date": measurement_date,
                            "file_A": f"{PACK}/{sample_id}_A.csv",
                            "file_B": f"{PACK}/{sample_id}_B.csv",
                        }
                    )

            with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "sample_id",
                        "pack",
                        "run_type",
                        "class_label",
                        "measurement_date",
                        "file_A",
                        "file_B",
                    ],
                )
                writer.writeheader()
                writer.writerows(manifest_rows)

            config = _config()
            metadata = build_feature_cache(
                data_root=root,
                manifest_path=manifest_path,
                out_dir=out,
                config=config,
                sample_ids=[row["sample_id"] for row in manifest_rows],
                progress_every=0,
            )
            self.assertEqual(metadata["counts"]["pairs_cached"], len(manifest_rows))
            self.assertEqual(metadata["counts"]["pairs_cached_eligible"], len(manifest_rows))
            self.assertEqual(metadata["counts"]["pairs_no_feature_support"], 0)

            rows = read_feature_manifest(out / "feature_manifest.csv")
            version = rows[0]["preprocessing_version"]
            self.assertEqual(len({row["preprocessing_version"] for row in rows}), 1)
            self.assertEqual(version, config.cache_identity)

            train_rows = sorted(
                [row for row in rows if row["measurement_date"] == TRAIN_DATE],
                key=lambda row: CLASS_NAMES.index(row["class_label"].split("::", 1)[1]),
            )
            test_rows = sorted(
                [row for row in rows if row["measurement_date"] == TEST_DATE],
                key=lambda row: CLASS_NAMES.index(row["class_label"].split("::", 1)[1]),
            )
            self.assertEqual(len(train_rows), len(CLASS_NAMES))
            self.assertEqual(len(test_rows), len(CLASS_NAMES))
            fold_plan = FoldPlan(
                fold_id=f"{PACK}_leave_date_{TEST_DATE}",
                pack=PACK,
                test_date=TEST_DATE,
                train_sample_ids=tuple(row["sample_id"] for row in train_rows),
                train_class_labels=tuple(row["class_label"] for row in train_rows),
                test_sample_ids=tuple(row["sample_id"] for row in test_rows),
            )
            guarded_rows = [LabelGuardRow(row) for row in rows]

            # Remove unused opposite-role artifacts: source TEST A and target
            # TRAIN B. Successful inference must not open any of them.
            for row in test_rows:
                (out / row["feature_file_A"]).unlink()
                (out / feature_mask_relative_path(row["sample_id"], "A")).unlink()
            for row in train_rows:
                (out / row["feature_file_B"]).unlink()
                (out / feature_mask_relative_path(row["sample_id"], "B")).unlink()

            source_batch = load_source_train_batch(
                out,
                guarded_rows,
                fold_plan,
                sensor="A",
                class_order=CLASS_ORDER,
                expected_preprocessing_version=version,
            )
            target_batch = load_target_test_batch(
                out,
                guarded_rows,
                fold_plan,
                sensor="B",
                expected_preprocessing_version=version,
            )
            self.assertEqual(
                tuple(source_batch.feature_masks.shape),
                (len(CLASS_NAMES), *FEATURE_MASK_SHAPE),
            )
            self.assertEqual(
                tuple(target_batch.feature_masks.shape),
                (len(CLASS_NAMES), *FEATURE_MASK_SHAPE),
            )
            # R1/R2 are active; R3 is canonically empty.
            self.assertTrue(bool(source_batch.feature_masks[:, :, 0, :].any().item()))
            self.assertTrue(bool(source_batch.feature_masks[:, :, 1, :].any().item()))
            self.assertFalse(bool(source_batch.feature_masks[:, :, 2, :].any().item()))
            self.assertFalse(bool(target_batch.feature_masks[:, :, 2, :].any().item()))

            training_config = TrainingConfig(max_epochs=1, batch_size=len(CLASS_NAMES), seed=2027)
            result = run_transfer_inference(
                out,
                guarded_rows,
                fold_plan,
                class_order=CLASS_ORDER,
                source_sensor="A",
                target_sensor="B",
                preprocessing_version=version,
                config=training_config,
                device="cpu",
            )
            self.assertEqual(tuple(result.predicted_class_indices.shape), (len(CLASS_NAMES),))
            self.assertFalse(hasattr(result, "target_labels"))
            self.assertTrue(result.training_result.model.use_feature_mask)
            self.assertEqual(
                result.training_result.model.architecture,
                MASK_AWARE_MODEL_ARCHITECTURE,
            )
            valid_counts = result.training_result.normalizer.valid_counts
            self.assertEqual(int(valid_counts[2].item()), 0)  # canonical empty R3
            self.assertEqual(int(valid_counts[16].item()), 0)  # canonical empty R17 not present
            self.assertGreater(int(valid_counts[0].item()), 0)
            self.assertGreater(int(valid_counts[1].item()), 0)

            checkpoint_path = Path(directory) / "mask_aware_model.pt"
            save_training_checkpoint(checkpoint_path, result.training_result)
            restored = load_training_checkpoint(
                checkpoint_path,
                expected_pack=PACK,
                expected_class_order=CLASS_ORDER,
                expected_sensor="A",
                expected_preprocessing_version=version,
                device="cpu",
            )
            self.assertTrue(restored.model.use_feature_mask)
            self.assertEqual(restored.model.architecture, MASK_AWARE_MODEL_ARCHITECTURE)
            target_features = target_batch.features
            target_masks = target_batch.feature_masks
            normalized_target = apply_normalizer(
                target_features,
                restored.normalizer,
                feature_mask=target_masks,
            )
            restored_predictions = predict_classes(
                restored.model,
                normalized_target,
                feature_mask=target_masks,
            )
            self.assertTrue(torch.equal(result.predicted_class_indices, restored_predictions))


if __name__ == "__main__":
    unittest.main()
