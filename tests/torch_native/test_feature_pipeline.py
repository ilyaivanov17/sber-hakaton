from __future__ import annotations

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from src.torch_native import (
    FeatureBuildStatus,
    FeatureCacheBuildError,
    FeaturePipelineConfig,
    FeaturePipelineConfigError,
    PreprocessingSpec,
    PreprocessingSpecError,
    build_feature_cache,
    build_feature_sample,
    build_feature_sample_from_csv,
    feature_mask_relative_path,
    load_feature_pipeline_config,
    load_sensor_feature_record,
    normalize_timestamp_groups_csv,
    read_feature_manifest,
    validate_feature_mask,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "pt004_provisional_pipeline.json"
ACTIVE_CHANNELS = {1: 1000.0, 2: 2000.0, 11: 3000.0, 12: 4000.0, 16: 5000.0, 17: 6000.0}
TEMPERATURES = [190.0, 200.0, 210.0, 220.0, 230.0, 240.0, 240.0, 230.0, 220.0, 210.0, 200.0, 190.0]
HEADER = (
    "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,"
    + ",".join(f"R{index}" for index in range(1, 18))
    + "\n"
)


def _spec(**overrides) -> PreprocessingSpec:
    values = {
        "schema_version": 2,
        "identifier": "pt004_test_spec",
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
        "max_timestamp_gap_ms": 1000.0,
        "missing_resistance_policy": "exclude_points",
        "out_of_range_policy": "clip",
        "identifier": "pt004_test_pipeline",
    }
    values.update(overrides)
    return FeaturePipelineConfig(**values)


def _csv_text(
    *,
    r2_override: str | None = None,
    r16_present_rows: set[int] | None = None,
    analyte_scale: float = 0.5,
) -> str:
    lines = [HEADER]
    timestamp = 1000
    for phase in ("purge", "analyte", "air"):
        for row_index, temperature in enumerate(TEMPERATURES):
            fields: list[str] = []
            for channel in range(1, 18):
                if channel not in ACTIVE_CHANNELS:
                    fields.append("")
                    continue
                if channel == 16 and r16_present_rows is not None and row_index not in r16_present_rows:
                    fields.append("")
                    continue
                if channel == 2 and r2_override is not None:
                    fields.append(r2_override)
                    continue
                scale = analyte_scale if phase == "analyte" else 1.0
                fields.append(str(ACTIVE_CHANNELS[channel] * scale))
            lines.append(
                f'{timestamp},"{phase}, cycle 1",'
                f"{temperature},{temperature}," + ",".join(fields) + "\n"
            )
            timestamp += 1000
        timestamp += 5000
    return "".join(lines)


class TestFeaturePipelineConfig(unittest.TestCase):
    def test_repo_config_loads_with_fingerprint_and_pack_specific_gap(self) -> None:
        config = load_feature_pipeline_config(CONFIG_PATH)
        self.assertTrue(config.spec.is_executable)
        self.assertEqual(config.spec.channel_validity_policy, "per_channel_feature_mask")
        self.assertEqual(len(config.fingerprint), 64)
        self.assertEqual(config.cache_identity, f"{config.identifier}:{config.fingerprint[:16]}")
        self.assertIsNone(config.max_timestamp_gap_ms)
        self.assertEqual(
            dict(config.max_timestamp_gap_ms_by_pack or ()),
            {"Pack_1": 1000.0, "Pack_2": 1000.0, "Pack_3": 1000.0, "Pack_4": 500.0},
        )
        self.assertEqual(config.gap_cutoff_policy, "provisional_diagnostic_10x_cadence")
        pack_1 = config.resolve_for_pack("Pack_1")
        pack_4 = config.resolve_for_pack("Pack_4")
        self.assertEqual(pack_1.max_timestamp_gap_ms, 1000.0)
        self.assertEqual(pack_4.max_timestamp_gap_ms, 500.0)
        self.assertNotEqual(pack_1.fingerprint, pack_4.fingerprint)
        with self.assertRaisesRegex(FeaturePipelineConfigError, "No Timestamp gap cutoff"):
            config.resolve_for_pack("Pack_9")
        changed_gap = config.with_max_timestamp_gap_ms(500.0)
        self.assertNotEqual(config.fingerprint, changed_gap.fingerprint)
        self.assertEqual(changed_gap.max_timestamp_gap_ms, 500.0)
        self.assertIsNone(changed_gap.max_timestamp_gap_ms_by_pack)
        self.assertEqual(changed_gap.gap_cutoff_policy, "explicit_override")

    def test_config_requires_executable_spec_and_per_channel_channel_policy(self) -> None:
        with self.assertRaises(PreprocessingSpecError):
            FeaturePipelineConfig(
                spec=PreprocessingSpec(),
                max_timestamp_gap_ms=1000.0,
                missing_resistance_policy="exclude_points",
                out_of_range_policy="clip",
                identifier="invalid",
            )
        shared_spec = _spec(channel_validity_policy="shared_temperature_mask")
        with self.assertRaises(FeaturePipelineConfigError):
            _config(spec=shared_spec)
        with self.assertRaises(FeaturePipelineConfigError):
            _config(missing_resistance_policy="silent_zero")

    def test_policy_changes_enter_fingerprint(self) -> None:
        base = _config()
        self.assertNotEqual(base.fingerprint, _config(missing_resistance_policy="fill_adc_max").fingerprint)
        self.assertNotEqual(base.fingerprint, _config(out_of_range_policy="exclude_points").fingerprint)


class TestFeaturePipeline(unittest.TestCase):
    def _build(self, text: str, **config_overrides):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurement.csv"
            path.write_text(text, encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(
                path,
                repair_policy=_config(**config_overrides).spec.csv_repair_policy,
            )
            result_from_csv = build_feature_sample_from_csv(path, _config(**config_overrides))
            result_from_grouped = build_feature_sample(grouped, _config(**config_overrides))
            return result_from_csv, result_from_grouped

    def test_three_phase_features_shapes_masks_and_sentinels(self) -> None:
        result, from_grouped = self._build(_csv_text())
        self.assertEqual(result.status, FeatureBuildStatus.FEATURE_READY)
        self.assertEqual(from_grouped.status, FeatureBuildStatus.FEATURE_READY)
        self.assertIsNotNone(result.features)
        self.assertIsNotNone(result.feature_mask)
        assert result.features is not None and result.feature_mask is not None
        assert from_grouped.features is not None
        self.assertTrue(torch.equal(result.features, from_grouped.features))

        features = result.features
        mask = result.feature_mask
        self.assertEqual(tuple(features.shape), (36, 100))
        self.assertEqual(features.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(features).all().item()))
        self.assertEqual(tuple(mask.shape), (2, 17, 100))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(tuple(result.temperature_support_mask.shape), (2, 100))
        self.assertEqual(result.phase_sequence, ("purge", "analyte", "air"))
        self.assertEqual(result.cycle_sequence, ("1", "1", "1"))
        validate_feature_mask(mask, features=features)

        for direction, mask_row in enumerate((17, 35)):
            self.assertTrue(
                torch.equal(features[mask_row], result.temperature_support_mask[direction].to(torch.float32))
            )
        active_indices = [channel - 1 for channel in ACTIVE_CHANNELS]
        for channel_index in range(17):
            counts = mask[:, channel_index, :].sum(dim=1)
            if channel_index in active_indices:
                self.assertGreater(int(counts[0].item()), 0)
                self.assertGreater(int(counts[1].item()), 0)
            else:
                self.assertEqual(int(counts.sum().item()), 0)
        self.assertTrue(bool((features[0:17][~mask[0]] == 0.0).all().item()))
        self.assertTrue(bool((features[18:35][~mask[1]] == 0.0).all().item()))

        bad_mask = mask.clone()
        bad_mask[0, 0, :] = False
        with self.assertRaises(ValueError):
            validate_feature_mask(bad_mask, features=features)

    def test_out_of_range_clip_versus_exclude_changes_mask(self) -> None:
        text = _csv_text(r2_override="20000000")
        clip_result, _ = self._build(text, out_of_range_policy="clip")
        exclude_result, _ = self._build(text, out_of_range_policy="exclude_points")
        assert clip_result.feature_mask is not None and exclude_result.feature_mask is not None
        r2_index = 1
        self.assertTrue(bool(clip_result.feature_mask[:, r2_index, :].any().item()))
        self.assertFalse(bool(exclude_result.feature_mask[:, r2_index, :].any().item()))
        self.assertFalse(bool(exclude_result.feature_mask[:, 2, :].any().item()))  # R3 empty channel

    def test_missing_fill_versus_exclude_changes_mask(self) -> None:
        present_rows = {0, 1, 2, 9, 10, 11}
        text = _csv_text(r16_present_rows=present_rows)
        exclude_result, _ = self._build(text, missing_resistance_policy="exclude_points")
        fill_result, _ = self._build(text, missing_resistance_policy="fill_adc_max")
        assert exclude_result.feature_mask is not None and fill_result.feature_mask is not None
        r16_index = 15
        self.assertFalse(bool(exclude_result.feature_mask[:, r16_index, :].any().item()))
        self.assertTrue(bool(fill_result.feature_mask[:, r16_index, :].any().item()))
        self.assertFalse(bool(fill_result.feature_mask[:, 2, :].any().item()))  # fully empty R3 stays masked


class TestFeatureCacheBuilder(unittest.TestCase):
    def _manifest(self, path: Path, data_root: Path) -> str:
        sample_id = "Pack_1__air__20261220_000000"
        a_path = data_root / "Pack_1" / "exp150_air.csv"
        b_path = data_root / "Pack_1" / "exp151_air.csv"
        a_path.parent.mkdir(parents=True, exist_ok=True)
        a_path.write_text(_csv_text(), encoding="utf-8")
        b_path.write_text(_csv_text(analyte_scale=0.25), encoding="utf-8")
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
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
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "pack": "Pack_1",
                    "run_type": "air",
                    "class_label": "",
                    "measurement_date": "2026-12-20",
                    "file_A": "Pack_1/exp150_air.csv",
                    "file_B": "Pack_1/exp151_air.csv",
                }
            )
        return sample_id

    def test_cache_reproducibility_sensor_isolation_and_air_class_derivation(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            manifest = Path(directory) / "manifest.csv"
            out1 = Path(directory) / "cache1"
            sample_id = self._manifest(manifest, root)
            metadata1 = build_feature_cache(
                data_root=root,
                manifest_path=manifest,
                out_dir=out1,
                config=config,
                sample_ids=[sample_id],
                progress_every=0,
            )
            self.assertEqual(metadata1["counts"]["pairs_cached"], 1)
            self.assertEqual(metadata1["counts"]["sensor_status_counts"], {"feature_ready": 2})
            self.assertEqual(metadata1["preprocessing_fingerprint"], config.fingerprint)

            rows = read_feature_manifest(out1 / "feature_manifest.csv")
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["class_label"], "Pack_1::air")
            self.assertEqual(row["preprocessing_version"], config.cache_identity)
            self.assertTrue((out1 / row["feature_file_A"]).is_file())
            self.assertTrue((out1 / row["feature_file_B"]).is_file())

            features_a, mask_a = load_sensor_feature_record(out1, row, "A")
            features_b, mask_b = load_sensor_feature_record(out1, row, "B")
            self.assertEqual(tuple(features_a.shape), (36, 100))
            self.assertEqual(tuple(mask_b.shape), (2, 17, 100))
            self.assertFalse(torch.equal(features_a, features_b))
            validate_feature_mask(mask_a, features=features_a)
            validate_feature_mask(mask_b, features=features_b)

            diagnostics = [
                json.loads(line)
                for line in (out1 / "build_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(diagnostics), 2)
            self.assertTrue(all(item["status"] == "feature_ready" for item in diagnostics))

            out2 = Path(directory) / "cache2"
            metadata2 = build_feature_cache(
                data_root=root,
                manifest_path=manifest,
                out_dir=out2,
                config=config,
                sample_ids=[sample_id],
                progress_every=0,
            )
            row2 = read_feature_manifest(out2 / "feature_manifest.csv")[0]
            features_a2, mask_a2 = load_sensor_feature_record(out2, row2, "A")
            features_b2, mask_b2 = load_sensor_feature_record(out2, row2, "B")
            self.assertTrue(torch.equal(features_a, features_a2))
            self.assertTrue(torch.equal(mask_a, mask_a2))
            self.assertTrue(torch.equal(features_b, features_b2))
            self.assertTrue(torch.equal(mask_b, mask_b2))
            self.assertEqual(metadata1["preprocessing_fingerprint"], metadata2["preprocessing_fingerprint"])
            self.assertEqual(
                (out1 / "feature_manifest.csv").read_text(encoding="utf-8-sig"),
                (out2 / "feature_manifest.csv").read_text(encoding="utf-8-sig"),
            )
            for sensor in ("A", "B"):
                self.assertEqual(
                    (out1 / row[f"feature_file_{sensor}"]).read_bytes(),
                    (out2 / row2[f"feature_file_{sensor}"]).read_bytes(),
                )
                self.assertEqual(
                    (out1 / feature_mask_relative_path(sample_id, sensor)).read_bytes(),
                    (out2 / feature_mask_relative_path(sample_id, sensor)).read_bytes(),
                )

            with self.assertRaises(FeatureCacheBuildError):
                build_feature_cache(
                    data_root=root,
                    manifest_path=manifest,
                    out_dir=out1,
                    config=config,
                    sample_ids=[sample_id],
                    progress_every=0,
                )

            # Loading sensor A must not open or require sensor B artifacts.
            (out2 / row2["feature_file_B"]).unlink()
            (out2 / feature_mask_relative_path(sample_id, "B")).unlink()
            features_a3, mask_a3 = load_sensor_feature_record(out2, row2, "A")
            self.assertTrue(torch.equal(features_a, features_a3))
            self.assertTrue(torch.equal(mask_a, mask_a3))


if __name__ == "__main__":
    unittest.main()
