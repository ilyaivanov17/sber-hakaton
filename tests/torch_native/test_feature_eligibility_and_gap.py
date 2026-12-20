from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native import (
    CLASS_NAMES,
    NO_FEATURE_SUPPORT,
    FeatureBuildStatus,
    FeaturePipelineConfig,
    FoldPlan,
    NoFeatureSupportError,
    PreprocessingSpec,
    TrainingConfig,
    build_feature_cache,
    build_feature_sample_from_csv,
    build_paired_transfer_plan,
    feature_mask_relative_path,
    load_feature_pipeline_config,
    load_sensor_feature_record,
    load_sensor_from_manifest,
    load_source_train_batch,
    load_target_test_batch,
    pack_class_order,
    read_feature_manifest,
    train_source_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "pt004_provisional_pipeline.json"
PACK = "Pack_1"
CLASS_ORDER = pack_class_order(PACK)
TEMPERATURES = [190.0, 200.0, 210.0, 220.0, 230.0, 240.0, 240.0, 230.0, 220.0, 210.0, 200.0, 190.0]
HEADER = (
    "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C,"
    + ",".join(f"R{index}" for index in range(1, 18))
    + "\n"
)


def _spec(**overrides) -> PreprocessingSpec:
    values = {
        "schema_version": 2,
        "identifier": "eligibility_test_spec",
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
        "identifier": "eligibility_test_pipeline",
        "max_timestamp_gap_ms": 1000.0,
    }
    values.update(overrides)
    return FeaturePipelineConfig(**values)


def _csv_text(
    *,
    r_values: dict[int, float] | None = None,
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
                fields.append("" if channel not in r_values else str(r_values[channel]))
            lines.append(
                f'{int(round(timestamp))},"{phase}, cycle 1",'
                f"{temperature},{temperature}," + ",".join(fields) + "\n"
            )
            timestamp += timestamp_step_ms
        timestamp += 5000.0
    return "".join(lines)


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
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
        writer.writerows(rows)


def _write_sample_csvs(
    root: Path,
    pack: str,
    sample_id: str,
    *,
    r_values: dict[int, float] | None = None,
    timestamp_step_ms: float = 1000.0,
) -> tuple[str, str]:
    pack_dir = root / pack
    pack_dir.mkdir(parents=True, exist_ok=True)
    relative_a = f"{pack}/{sample_id}_A.csv"
    relative_b = f"{pack}/{sample_id}_B.csv"
    (root / relative_a).write_text(
        _csv_text(r_values=r_values, timestamp_step_ms=timestamp_step_ms),
        encoding="utf-8",
    )
    (root / relative_b).write_text(
        _csv_text(r_values=r_values, timestamp_step_ms=timestamp_step_ms),
        encoding="utf-8",
    )
    return relative_a, relative_b


def _disjoint_phase_temperature_csv() -> str:
    """Phases with valid R1/R2 and sweeps but no common temperature window."""
    ramp = [300.0 + 8.0 * index for index in range(12)]
    purge_temperatures = ramp + list(reversed(ramp[:-1]))
    analyte_temperatures = [180.0 + 8.0 * index for index in range(12)] + [
        180.0 + 8.0 * index for index in reversed(range(11))
    ]
    air_temperatures = list(purge_temperatures)
    lines = [HEADER]
    timestamp = 1000.0
    for phase, temperatures in (
        ("purge", purge_temperatures),
        ("analyte", analyte_temperatures),
        ("air", air_temperatures),
    ):
        for temperature in temperatures:
            resistance_fields = ["1000.0", "2000.0"] + [""] * 15
            lines.append(
                f'{int(round(timestamp))},"{phase}, cycle 1",'
                f"{temperature},{temperature}," + ",".join(resistance_fields) + "\n"
            )
            timestamp += 1000.0
        timestamp += 5000.0
    return "".join(lines)


class TestNoFeatureSupportEligibility(unittest.TestCase):
    def test_pipeline_marks_technical_success_without_support(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            path.write_text(_csv_text(r_values={}), encoding="utf-8")
            result = build_feature_sample_from_csv(path, _config())
            self.assertEqual(result.status, FeatureBuildStatus.FEATURE_READY)
            self.assertTrue(result.feature_ready)
            self.assertFalse(result.classification_eligible)
            self.assertTrue(result.no_feature_support)
            self.assertEqual(result.eligibility_status, NO_FEATURE_SUPPORT)
            self.assertEqual(result.diagnostic_codes, (NO_FEATURE_SUPPORT,))
            self.assertIn(NO_FEATURE_SUPPORT, result.diagnostic_detail)
            self.assertIsNotNone(result.feature_mask)
            assert result.feature_mask is not None
            self.assertFalse(bool(result.feature_mask.any().item()))
            self.assertGreater(int(result.temperature_support_mask.sum().item()), 0)

    def test_disjoint_phase_temperature_windows_yield_no_feature_support(self) -> None:
        """Regression for Pack_4 support loss at the common-temperature-mask stage.

        Each phase has valid cooling/heating sweeps and accepted R1/R2 points, but
        purge/air (300-388 C) and analyte (180-268 C) temperature windows do not
        intersect. With no extrapolation the compensated shared mask must be empty.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disjoint_phases.csv"
            path.write_text(_disjoint_phase_temperature_csv(), encoding="utf-8")
            result = build_feature_sample_from_csv(path, _config())
            self.assertEqual(result.status, FeatureBuildStatus.FEATURE_READY)
            self.assertTrue(result.feature_ready)
            self.assertFalse(result.classification_eligible)
            self.assertTrue(result.no_feature_support)
            self.assertEqual(result.eligibility_status, NO_FEATURE_SUPPORT)
            self.assertIsNotNone(result.temperature_support_mask)
            self.assertIsNotNone(result.feature_mask)
            assert result.temperature_support_mask is not None
            assert result.feature_mask is not None
            self.assertEqual(int(result.temperature_support_mask.sum().item()), 0)
            self.assertEqual(int(result.feature_mask.sum().item()), 0)

    def test_cache_builder_manifest_loader_and_training_regression(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            manifest_path = Path(directory) / "measurement_manifest.csv"
            out = Path(directory) / "cache"
            valid_id = "Pack_1__Analyte_1__20261219_000000"
            empty_id = "Pack_1__air__20261220_000000"
            valid_date = "2026-12-19"
            empty_date = "2026-12-20"
            valid_a, valid_b = _write_sample_csvs(
                root, PACK, "valid", r_values={1: 1000.0, 2: 2000.0}
            )
            empty_a, empty_b = _write_sample_csvs(root, PACK, "empty", r_values={})
            rows = [
                {
                    "sample_id": valid_id,
                    "pack": PACK,
                    "run_type": "Analyte_1",
                    "class_label": "Pack_1::Analyte_1",
                    "measurement_date": valid_date,
                    "file_A": valid_a,
                    "file_B": valid_b,
                },
                {
                    "sample_id": empty_id,
                    "pack": PACK,
                    "run_type": "air",
                    "class_label": "Pack_1::air",
                    "measurement_date": empty_date,
                    "file_A": empty_a,
                    "file_B": empty_b,
                },
            ]
            _write_manifest(manifest_path, rows)
            config = _config()
            metadata = build_feature_cache(
                data_root=root,
                manifest_path=manifest_path,
                out_dir=out,
                config=config,
                sample_ids=[valid_id, empty_id],
                progress_every=0,
            )
            counts = metadata["counts"]
            self.assertEqual(counts["pairs_cached"], 2)
            self.assertEqual(counts["pairs_cached_eligible"], 1)
            self.assertEqual(counts["pairs_no_feature_support"], 1)
            self.assertEqual(counts["sensors_with_empty_feature_mask"], 2)
            self.assertEqual(counts["pack_eligible_counts"], {PACK: 1})
            self.assertEqual(counts["pack_ineligible_counts"], {PACK: 1})

            diagnostics = [
                json.loads(line)
                for line in (out / "build_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            empty_diag = [
                item for item in diagnostics
                if item["sample_id"] == empty_id
            ]
            valid_diag = [
                item for item in diagnostics
                if item["sample_id"] == valid_id
            ]
            self.assertEqual(len(empty_diag), 2)
            self.assertTrue(all(item["status"] == NO_FEATURE_SUPPORT for item in empty_diag))
            self.assertTrue(all(item["technical_status"] == "feature_ready" for item in empty_diag))
            self.assertTrue(all(item["feature_ready"] for item in empty_diag))
            self.assertFalse(any(item["classification_eligible"] for item in empty_diag))
            self.assertTrue(all(item.get("warning") == NO_FEATURE_SUPPORT for item in empty_diag))
            self.assertTrue(all(item["pair_manifest"] == "feature_ineligible_manifest" for item in empty_diag))
            self.assertEqual(len(valid_diag), 2)
            self.assertTrue(all(item["status"] == "feature_ready" for item in valid_diag))
            self.assertTrue(all(item["classification_eligible"] for item in valid_diag))
            self.assertTrue(all(item["pair_manifest"] == "feature_manifest" for item in valid_diag))

            feature_manifest = read_feature_manifest(out / "feature_manifest.csv")
            ineligible_manifest = read_feature_manifest(
                out / "feature_ineligible_manifest.csv"
            )
            self.assertEqual([row["sample_id"] for row in feature_manifest], [valid_id])
            self.assertEqual([row["sample_id"] for row in ineligible_manifest], [empty_id])
            self.assertEqual(feature_manifest[0]["status"], "ok")
            self.assertEqual(ineligible_manifest[0]["status"], NO_FEATURE_SUPPORT)
            self.assertEqual(
                metadata["outputs"]["feature_ineligible_manifest"],
                "feature_ineligible_manifest.csv",
            )
            empty_row = ineligible_manifest[0]
            version = empty_row["preprocessing_version"]

            with self.assertRaises(NoFeatureSupportError):
                load_sensor_feature_record(out, empty_row, "A")
            with self.assertRaises(NoFeatureSupportError):
                load_sensor_from_manifest(out, empty_row, "A")

            empty_features, empty_mask = load_sensor_feature_record(
                out,
                empty_row,
                "A",
                require_feature_support=False,
            )
            self.assertEqual(tuple(empty_mask.shape), (2, 17, 100))
            self.assertFalse(bool(empty_mask.any().item()))
            self.assertTrue(bool(torch.isfinite(empty_features).all().item()))

            # Dataset target loader must refuse a no_feature_support row.
            target_plan = FoldPlan(
                fold_id=f"{PACK}_leave_date_{empty_date}",
                pack=PACK,
                test_date=empty_date,
                train_sample_ids=("dummy-train",),
                train_class_labels=("Pack_1::air",),
                test_sample_ids=(empty_id,),
            )
            with self.assertRaises(NoFeatureSupportError):
                load_target_test_batch(
                    out,
                    [empty_row],
                    target_plan,
                    sensor="A",
                    expected_preprocessing_version=version,
                )

            # Source TRAIN loader must also refuse a row marked no_feature_support.
            source_plan = FoldPlan(
                fold_id=f"{PACK}_leave_date_2026-12-21",
                pack=PACK,
                test_date="2026-12-21",
                train_sample_ids=(empty_id, "dummy-2", "dummy-3", "dummy-4", "dummy-5", "dummy-6", "dummy-7"),
                train_class_labels=CLASS_ORDER,
                test_sample_ids=(valid_id,),
            )
            with self.assertRaises(NoFeatureSupportError):
                load_source_train_batch(
                    out,
                    [empty_row],
                    source_plan,
                    sensor="A",
                    class_order=CLASS_ORDER,
                    expected_preprocessing_version=version,
                )

            # Training must reject a batched sample with no feature support even
            # if an audit path explicitly loaded its all-false mask.
            features_batch = empty_features.unsqueeze(0).repeat(len(CLASS_ORDER), 1, 1)
            mask_batch = empty_mask.unsqueeze(0).repeat(len(CLASS_ORDER), 1, 1, 1)
            labels = torch.arange(len(CLASS_ORDER), dtype=torch.int64)
            with self.assertRaises(NoFeatureSupportError):
                train_source_model(
                    features_batch,
                    labels,
                    pack=PACK,
                    class_order=CLASS_ORDER,
                    sensor="A",
                    preprocessing_version=version,
                    config=TrainingConfig(max_epochs=1, batch_size=len(CLASS_ORDER)),
                    feature_mask=mask_batch,
                )


    def test_paired_plan_skips_rows_marked_no_feature_support(self) -> None:
        rows: list[dict[str, str]] = []
        for class_index, class_name in enumerate(CLASS_NAMES):
            sample_id = f"valid-{class_index + 1}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "pack": PACK,
                    "class_label": f"{PACK}::{class_name}",
                    "measurement_date": "2026-12-19",
                    "feature_file_A": f"cache/{sample_id}__A.pt",
                    "feature_file_B": f"cache/{sample_id}__B.pt",
                    "preprocessing_version": "v1",
                    "status": "ok",
                }
            )
        rows.append(
            {
                "sample_id": "ineligible-extra",
                "pack": PACK,
                "class_label": f"{PACK}::Analyte_1",
                "measurement_date": "2026-12-19",
                "feature_file_A": "cache/ineligible__A.pt",
                "feature_file_B": "cache/ineligible__B.pt",
                "preprocessing_version": "v1",
                "status": NO_FEATURE_SUPPORT,
            }
        )
        plan = build_paired_transfer_plan(
            rows,
            pack=PACK,
            source_sensor="A",
            target_sensor="B",
            expected_preprocessing_version="v1",
        )
        self.assertEqual(len(plan.sample_ids), len(CLASS_NAMES))
        self.assertNotIn("ineligible-extra", plan.sample_ids)
        self.assertEqual(sorted(plan.source_class_labels), sorted(CLASS_ORDER))


class TestPackSpecificGapConfiguration(unittest.TestCase):
    def test_repo_config_pack_4_500ms_cutoff_is_applied(self) -> None:
        config = load_feature_pipeline_config(CONFIG_PATH)
        pack_1_config = config.resolve_for_pack("Pack_1")
        pack_4_config = config.resolve_for_pack("Pack_4")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gap_800ms.csv"
            # 800 ms between samples: accepted by Pack_1 (1000 ms), split by Pack_4 (500 ms).
            path.write_text(_csv_text(timestamp_step_ms=800.0), encoding="utf-8")
            pack_1_result = build_feature_sample_from_csv(path, pack_1_config)
            pack_4_result = build_feature_sample_from_csv(path, pack_4_config)
            self.assertTrue(pack_1_result.feature_ready)
            self.assertEqual(pack_4_result.status, FeatureBuildStatus.SEGMENTATION_NOT_READY)
            self.assertFalse(pack_4_result.feature_ready)

    def test_cache_builder_resolves_gap_and_versions_per_pack(self) -> None:
        config = _config(
            max_timestamp_gap_ms=None,
            max_timestamp_gap_ms_by_pack={"Pack_1": 1000.0, "Pack_4": 500.0},
            gap_cutoff_policy="test_diagnostic_map",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            manifest_path = Path(directory) / "measurement_manifest.csv"
            out = Path(directory) / "cache"
            rows: list[dict[str, str]] = []
            for pack in ("Pack_1", "Pack_4"):
                sample_id = f"{pack}__Analyte_1__20261219_000000"
                file_a, file_b = _write_sample_csvs(
                    root,
                    pack,
                    "sample",
                    r_values={1: 1000.0, 2: 2000.0},
                    timestamp_step_ms=400.0,
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": pack,
                        "run_type": "Analyte_1",
                        "class_label": f"{pack}::Analyte_1",
                        "measurement_date": "2026-12-19",
                        "file_A": file_a,
                        "file_B": file_b,
                    }
                )
            _write_manifest(manifest_path, rows)
            metadata = build_feature_cache(
                data_root=root,
                manifest_path=manifest_path,
                out_dir=out,
                config=config,
                progress_every=0,
            )
            self.assertEqual(metadata["counts"]["pairs_cached_eligible"], 2)
            self.assertEqual(
                metadata["resolved_gap_cutoffs_ms"],
                {"Pack_1": 1000.0, "Pack_4": 500.0},
            )
            self.assertEqual(
                metadata["pack_preprocessing_versions"]["Pack_1"],
                config.resolve_for_pack("Pack_1").cache_identity,
            )
            self.assertEqual(
                metadata["pack_preprocessing_versions"]["Pack_4"],
                config.resolve_for_pack("Pack_4").cache_identity,
            )
            self.assertNotEqual(
                metadata["pack_preprocessing_versions"]["Pack_1"],
                metadata["pack_preprocessing_versions"]["Pack_4"],
            )
            feature_manifest = read_feature_manifest(out / "feature_manifest.csv")
            by_pack = {row["pack"]: row for row in feature_manifest}
            self.assertEqual(
                by_pack["Pack_1"]["preprocessing_version"],
                config.resolve_for_pack("Pack_1").cache_identity,
            )
            self.assertEqual(
                by_pack["Pack_4"]["preprocessing_version"],
                config.resolve_for_pack("Pack_4").cache_identity,
            )
            diagnostics = [
                json.loads(line)
                for line in (out / "build_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            gaps = {item["pack"]: item["gap_cutoff_ms"] for item in diagnostics}
            self.assertEqual(gaps, {"Pack_1": 1000.0, "Pack_4": 500.0})


if __name__ == "__main__":
    unittest.main()
