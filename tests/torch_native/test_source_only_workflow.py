from __future__ import annotations

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from src.torch_native import (
    CLASS_NAMES,
    FoldPlan,
    SourcePlanError,
    SourceTrainPlan,
    TrainingConfig,
    build_lodo_source_train_plans,
    build_paired_transfer_plan,
    build_source_train_plan_from_measurements,
    build_source_train_plans,
    build_source_train_plans_from_fold_assignments,
    evaluate_paired_transfer_result,
    evaluate_source_only_paired_transfer_result,
    load_feature_pipeline_config,
    load_sensor_source_train_batch,
    pack_class_order,
    read_measurement_manifest,
    read_feature_manifest,
    read_sensor_feature_manifest,
    read_source_train_plans,
    run_source_only_paired_transfer_inference,
    train_source_model,
)
from src.torch_native.preprocessing.cache_builder import build_feature_cache


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "pt004_provisional_pipeline.json"
MEASUREMENT_MANIFEST_PATH = PROJECT_ROOT / "reports" / "baseline" / "measurement_manifest.csv"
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


def _write_fold_assignments(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["fold_id", "pack", "test_date", "sample_id", "class_label", "split"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class TestSourceOnlyTrainingWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp_dir.cleanup)
        base = Path(cls.temp_dir.name)
        cls.root = base / "raw"
        cls.manifest_path = base / "measurement_manifest.csv"
        cls.fold_path = base / "fold_assignments.csv"
        cls.cache_dir = base / "cache"
        cls.measurement_rows: list[dict[str, str]] = []
        cls.fold_rows: list[dict[str, str]] = []
        cls.ids_by_role: dict[str, list[str]] = {
            "paired_train": [],
            "a_only_train": [],
            "b_only_train": [],
            "paired_test": [],
        }

        for class_index, class_name in enumerate(CLASS_NAMES):
            class_label = f"{PACK}::{class_name}"
            for role, measurement_date in (
                ("paired_train", TRAIN_DATE),
                ("a_only_train", TRAIN_DATE),
                ("b_only_train", TRAIN_DATE),
                ("paired_test", TEST_DATE),
            ):
                sample_id = f"{role}-{class_index}"
                base_resistance = 1000.0 + class_index * 100.0
                file_a = _write_sensor_file(
                    cls.root,
                    sample_id,
                    "A",
                    empty=(role == "b_only_train"),
                    resistance=base_resistance + 10.0,
                )
                file_b = _write_sensor_file(
                    cls.root,
                    sample_id,
                    "B",
                    malformed=(role == "a_only_train"),
                    resistance=base_resistance + 500.0,
                )
                cls.measurement_rows.append(
                    {
                        "sample_id": sample_id,
                        "pack": PACK,
                        "run_type": class_name,
                        "class_label": class_label,
                        "measurement_date": measurement_date,
                        "file_A": file_a,
                        "file_B": file_b,
                    }
                )
                cls.ids_by_role[role].append(sample_id)

        _write_measurement_manifest(cls.manifest_path, cls.measurement_rows)
        for test_date in (TRAIN_DATE, TEST_DATE):
            fold_id = f"{PACK}_leave_date_{test_date}"
            for row in cls.measurement_rows:
                cls.fold_rows.append(
                    {
                        "fold_id": fold_id,
                        "pack": PACK,
                        "test_date": test_date,
                        "sample_id": row["sample_id"],
                        "class_label": row["class_label"],
                        "split": "TEST" if row["measurement_date"] == test_date else "TRAIN",
                    }
                )
        _write_fold_assignments(cls.fold_path, cls.fold_rows)

        cls.metadata = build_feature_cache(
            data_root=cls.root,
            manifest_path=cls.manifest_path,
            out_dir=cls.cache_dir,
            config=load_feature_pipeline_config(CONFIG_PATH),
            progress_every=0,
        )
        cls.version = cls.metadata["pack_preprocessing_versions"][PACK]
        cls.sensor_rows = read_sensor_feature_manifest(
            cls.cache_dir / "sensor_feature_manifest.csv"
        )
        cls.feature_rows = read_feature_manifest(cls.cache_dir / "feature_manifest.csv")
        cls.full_source_plan = build_source_train_plan_from_measurements(
            cls.measurement_rows,
            pack=PACK,
        )
        cls.fold_plans = read_source_train_plans(
            cls.fold_path,
            cls.measurement_rows,
            pack=PACK,
        )
        cls.fold_test_plan = next(
            plan for plan in cls.fold_plans if plan.test_date == TEST_DATE
        )

    def _target_plan(self, source_sensor: str, target_sensor: str, target_dates=()):
        return build_paired_transfer_plan(
            self.feature_rows,
            pack=PACK,
            source_sensor=source_sensor,
            target_sensor=target_sensor,
            expected_preprocessing_version=self.version,
            target_dates=target_dates,
        )

    def _load_source(self, plan: SourceTrainPlan | FoldPlan, sensor: str):
        return load_sensor_source_train_batch(
            self.cache_dir,
            self.sensor_rows,
            source_plan=plan,
            sensor=sensor,
            class_order=CLASS_ORDER,
            expected_preprocessing_version=self.version,
        )

    def _assert_models_equal(self, left, right) -> None:
        left_state = left.model.state_dict()
        right_state = right.model.state_dict()
        self.assertEqual(set(left_state), set(right_state))
        for name in left_state:
            self.assertTrue(torch.equal(left_state[name], right_state[name]), name)
        self.assertTrue(torch.equal(left.normalizer.means, right.normalizer.means))
        self.assertTrue(torch.equal(left.normalizer.scales, right.normalizer.scales))
        self.assertTrue(torch.equal(left.normalizer.valid_counts, right.normalizer.valid_counts))

    def test_source_plan_builders_include_unpaired_records_and_seven_classes(self) -> None:
        all_ids = {row["sample_id"] for row in self.measurement_rows}
        unpaired_ids = set(self.ids_by_role["a_only_train"]) | set(self.ids_by_role["b_only_train"])
        paired_ids = set(self.ids_by_role["paired_train"]) | set(self.ids_by_role["paired_test"])

        self.assertEqual(set(self.full_source_plan.train_sample_ids), all_ids)
        self.assertEqual(set(self.full_source_plan.train_class_labels), set(CLASS_ORDER))
        self.assertTrue(unpaired_ids.issubset(set(self.full_source_plan.train_sample_ids)))

        fold_plans = self.fold_plans
        self.assertEqual(len(fold_plans), 2)
        self.assertEqual(set(fold_plans[0].train_class_labels), set(CLASS_ORDER))
        test_fold_plan = self.fold_test_plan
        self.assertEqual(test_fold_plan.test_date, TEST_DATE)
        self.assertEqual(test_fold_plan.fold_id, f"{PACK}_leave_date_{TEST_DATE}")
        self.assertEqual(set(test_fold_plan.train_sample_ids), set(self.ids_by_role["paired_train"]) | set(self.ids_by_role["a_only_train"]) | set(self.ids_by_role["b_only_train"]))
        self.assertTrue(unpaired_ids.issubset(set(test_fold_plan.train_sample_ids)))
        self.assertTrue(paired_ids.isdisjoint(set(test_fold_plan.train_sample_ids) - set(self.ids_by_role["paired_train"])))

        unified_fold_plans = build_source_train_plans(
            self.measurement_rows,
            fold_assignment_rows=self.fold_path,
            pack=PACK,
        )
        self.assertEqual({plan.plan_id for plan in unified_fold_plans}, {plan.plan_id for plan in fold_plans})
        lodo_plans = build_lodo_source_train_plans(self.measurement_rows, packs=(PACK,))
        self.assertEqual({plan.test_date for plan in lodo_plans}, {TRAIN_DATE, TEST_DATE})
        for plan in lodo_plans:
            self.assertEqual(set(plan.train_class_labels), set(CLASS_ORDER))
            self.assertNotIn(plan.test_date, {
                row["measurement_date"]
                for row in self.measurement_rows
                if row["sample_id"] in set(plan.train_sample_ids)
            })
        unified_lodo_plans = build_source_train_plans(self.measurement_rows, pack=PACK)
        self.assertEqual({plan.test_date for plan in unified_lodo_plans}, {TRAIN_DATE, TEST_DATE})

        # Sensor manifest intentionally contains no class labels; labels come from
        # measurement/fold assignments, not from sensor_feature_manifest.csv.
        self.assertTrue(all("class_label" not in row for row in self.sensor_rows))

        # Target plans come strictly from the paired feature manifest.
        target_all = self._target_plan("A", "B")
        target_test_date = self._target_plan("A", "B", target_dates=(TEST_DATE,))
        self.assertEqual(set(target_all.sample_ids), paired_ids)
        self.assertEqual(set(target_test_date.sample_ids), set(self.ids_by_role["paired_test"]))
        self.assertEqual(set(target_all.source_class_labels), set(CLASS_ORDER))
        self.assertEqual(set(target_test_date.source_class_labels), set(CLASS_ORDER))
        self.assertTrue(unpaired_ids.isdisjoint(target_all.sample_ids))
        self.assertTrue(unpaired_ids.isdisjoint(target_test_date.sample_ids))
        self.assertTrue(set(target_test_date.sample_ids).issubset({row["sample_id"] for row in self.feature_rows}))

    def test_full_source_plan_workflow_uses_unpaired_source_without_target_leak(self) -> None:
        config = TrainingConfig(max_epochs=1, batch_size=32, seed=321)
        target_plan = self._target_plan("A", "B")
        expected_batch = self._load_source(self.full_source_plan, "A")
        expected = train_source_model(
            expected_batch.features,
            expected_batch.labels,
            pack=PACK,
            class_order=CLASS_ORDER,
            sensor="A",
            preprocessing_version=self.version,
            config=config,
            feature_mask=expected_batch.feature_masks,
        )

        import src.torch_native.paired_transfer as paired_transfer

        events: list[str] = []
        original_source = paired_transfer.load_sensor_source_train_batch
        original_train = paired_transfer.train_source_model
        original_target = paired_transfer.load_paired_target_test_batch

        def source_wrapper(*args, **kwargs):
            events.append("source_load")
            return original_source(*args, **kwargs)

        def train_wrapper(*args, **kwargs):
            events.append("fit_start")
            result = original_train(*args, **kwargs)
            events.append("fit_end")
            return result

        def target_wrapper(*args, **kwargs):
            events.append("target_load")
            return original_target(*args, **kwargs)

        with (
            patch.object(paired_transfer, "load_sensor_source_train_batch", side_effect=source_wrapper),
            patch.object(paired_transfer, "train_source_model", side_effect=train_wrapper),
            patch.object(paired_transfer, "load_paired_target_test_batch", side_effect=target_wrapper),
        ):
            result = run_source_only_paired_transfer_inference(
                self.cache_dir,
                self.sensor_rows,
                self.full_source_plan,
                self.feature_rows,
                target_plan,
                config=config,
                device="cpu",
            )

        # Source loader runs first; target features are opened only after fit.
        self.assertEqual(events, ["source_load", "fit_start", "fit_end", "target_load"])
        self.assertEqual(result.source_plan_id, self.full_source_plan.plan_id)
        self.assertEqual(result.source_sample_ids, expected_batch.sample_ids)
        self.assertEqual(set(result.source_sample_ids), set(self.ids_by_role["paired_train"]) | set(self.ids_by_role["paired_test"]) | set(self.ids_by_role["a_only_train"]))
        self.assertTrue(set(self.ids_by_role["a_only_train"]).issubset(result.source_sample_ids))
        self.assertTrue(set(self.ids_by_role["b_only_train"]).isdisjoint(result.source_sample_ids))
        self.assertEqual(set(expected_batch.class_labels), set(CLASS_ORDER))
        self.assertEqual(set(result.sample_ids), set(target_plan.sample_ids))
        self.assertTrue(set(self.ids_by_role["a_only_train"]).isdisjoint(result.sample_ids))
        self.assertTrue(set(self.ids_by_role["b_only_train"]).isdisjoint(result.sample_ids))
        self.assertEqual(tuple(result.predicted_class_indices.shape), (len(target_plan.sample_ids),))
        self.assertTrue(result.training_result.model.use_feature_mask)
        self._assert_models_equal(expected, result.training_result)

        metrics = evaluate_source_only_paired_transfer_result(target_plan, result)
        self.assertEqual(int(metrics.confusion_matrix.sum().item()), len(target_plan.sample_ids))
        self.assertTrue(bool(torch.isfinite(metrics.balanced_accuracy).item()))

        # B -> A: the mirror asymmetry must hold, with B-only source records entering source TRAIN.
        target_plan_ba = self._target_plan("B", "A")
        expected_batch_ba = self._load_source(self.full_source_plan, "B")
        expected_ba = train_source_model(
            expected_batch_ba.features,
            expected_batch_ba.labels,
            pack=PACK,
            class_order=CLASS_ORDER,
            sensor="B",
            preprocessing_version=self.version,
            config=config,
            feature_mask=expected_batch_ba.feature_masks,
        )
        result_ba = run_source_only_paired_transfer_inference(
            self.cache_dir,
            self.sensor_rows,
            self.full_source_plan,
            self.feature_rows,
            target_plan_ba,
            config=config,
            device="cpu",
        )
        self.assertTrue(set(self.ids_by_role["b_only_train"]).issubset(result_ba.source_sample_ids))
        self.assertTrue(set(self.ids_by_role["a_only_train"]).isdisjoint(result_ba.source_sample_ids))
        self.assertEqual(set(result_ba.sample_ids), set(target_plan_ba.sample_ids))
        self.assertTrue(set(self.ids_by_role["a_only_train"]).isdisjoint(result_ba.sample_ids))
        self.assertTrue(set(self.ids_by_role["b_only_train"]).isdisjoint(result_ba.sample_ids))
        self.assertEqual(set(expected_batch_ba.class_labels), set(CLASS_ORDER))
        self._assert_models_equal(expected_ba, result_ba.training_result)
        metrics_ba = evaluate_paired_transfer_result(target_plan_ba, result_ba)
        self.assertEqual(int(metrics_ba.confusion_matrix.sum().item()), len(target_plan_ba.sample_ids))

    def test_fold_source_plan_workflow_with_paired_target_date_subset(self) -> None:
        target_plan = self._target_plan("A", "B", target_dates=(TEST_DATE,))
        config = TrainingConfig(max_epochs=1, batch_size=32, seed=654)

        # A fold-specific source plan must be paired with exactly its held-out
        # target date. Reject omissions, another date, or a wider target cohort
        # before any source/target tensors are loaded.
        invalid_target_plans = (
            replace(target_plan, target_dates=()),
            replace(target_plan, target_dates=(TRAIN_DATE,)),
            replace(target_plan, target_dates=(TRAIN_DATE, TEST_DATE)),
        )
        import src.torch_native.paired_transfer as paired_transfer

        for invalid_plan in invalid_target_plans:
            with patch.object(
                paired_transfer,
                "load_sensor_source_train_batch",
                wraps=paired_transfer.load_sensor_source_train_batch,
            ) as source_loader:
                with self.assertRaisesRegex(
                    ValueError,
                    "target_dates to match source test_date exactly",
                ):
                    run_source_only_paired_transfer_inference(
                        self.cache_dir,
                        self.sensor_rows,
                        self.fold_test_plan,
                        self.feature_rows,
                        invalid_plan,
                        config=config,
                        device="cpu",
                    )
                source_loader.assert_not_called()
        expected_batch = self._load_source(self.fold_test_plan, "A")
        self.assertEqual(set(expected_batch.class_labels), set(CLASS_ORDER))
        self.assertEqual(len(expected_batch.sample_ids), 14)
        self.assertTrue(set(self.ids_by_role["a_only_train"]).issubset(expected_batch.sample_ids))
        self.assertTrue(set(self.ids_by_role["b_only_train"]).isdisjoint(expected_batch.sample_ids))
        self.assertTrue(set(self.ids_by_role["paired_test"]).isdisjoint(expected_batch.sample_ids))

        result = run_source_only_paired_transfer_inference(
            self.cache_dir,
            self.sensor_rows,
            self.fold_test_plan,
            self.feature_rows,
            target_plan,
            config=config,
            device="cpu",
        )
        self.assertEqual(result.source_sample_ids, expected_batch.sample_ids)
        self.assertEqual(result.source_plan_id, self.fold_test_plan.plan_id)
        self.assertEqual(set(result.sample_ids), set(self.ids_by_role["paired_test"]))
        self.assertTrue(set(self.ids_by_role["a_only_train"]).isdisjoint(result.sample_ids))
        self.assertTrue(set(self.ids_by_role["b_only_train"]).isdisjoint(result.sample_ids))
        self.assertEqual(set(self.ids_by_role["paired_test"]), set(target_plan.sample_ids))
        self.assertEqual(set(target_plan.source_class_labels), set(CLASS_ORDER))
        self.assertEqual(tuple(result.predicted_class_indices.shape), (len(target_plan.sample_ids),))
        metrics = evaluate_source_only_paired_transfer_result(target_plan, result)
        self.assertEqual(int(metrics.confusion_matrix.sum().item()), len(target_plan.sample_ids))
        self.assertTrue(bool(torch.isfinite(metrics.balanced_accuracy).item()))

    def test_fold_plan_rejects_missing_supervised_assignment_on_test_date(self) -> None:
        # The first canonical class is air in this fixture. Air controls may be
        # absent from historical six-class fold assignments, so select a
        # genuinely supervised held-out sample for this fail-closed check.
        missing_test_sample_id = next(
            row["sample_id"]
            for row in self.measurement_rows
            if row["measurement_date"] == TEST_DATE and row["run_type"] != "air"
        )
        test_fold_id = f"{PACK}_leave_date_{TEST_DATE}"
        incomplete_fold_rows = [
            row
            for row in self.fold_rows
            if not (
                row["fold_id"] == test_fold_id
                and row["sample_id"] == missing_test_sample_id
            )
        ]
        with self.assertRaisesRegex(
            SourcePlanError,
            "primary-eligible supervised sample .* is absent from fold assignments",
        ):
            build_source_train_plans_from_fold_assignments(
                self.measurement_rows,
                incomplete_fold_rows,
                pack=PACK,
            )

    def test_source_plan_fails_closed_on_ambiguous_exclusion_metadata(self) -> None:
        unknown_reason_rows = [dict(row) for row in self.measurement_rows]
        unknown_reason_rows[0]["primary_cv_eligible"] = "false"
        unknown_reason_rows[0]["excluded_reason"] = "unreviewed_exclusion_reason"
        with self.assertRaisesRegex(SourcePlanError, "unsupported primary-CV exclusion"):
            build_source_train_plan_from_measurements(
                unknown_reason_rows,
                pack=PACK,
            )

        empty_flag_rows = [dict(row) for row in self.measurement_rows]
        empty_flag_rows[0]["primary_cv_eligible"] = ""
        with self.assertRaisesRegex(SourcePlanError, "primary_cv_eligible is present but empty"):
            build_source_train_plan_from_measurements(
                empty_flag_rows,
                pack=PACK,
            )

    def test_real_measurement_manifest_builds_seven_class_source_plans(self) -> None:
        if not MEASUREMENT_MANIFEST_PATH.is_file():
            self.skipTest("Tracked baseline measurement manifest is unavailable.")
        measurement_rows = read_measurement_manifest(MEASUREMENT_MANIFEST_PATH)
        measured_dates = {
            row["sample_id"]: row["measurement_date"] for row in measurement_rows
        }
        fold_assignments_path = PROJECT_ROOT / "reports" / "baseline" / "fold_assignments.csv"

        for selected_pack in ("Pack_1", "Pack_4"):
            pack_rows = [row for row in measurement_rows if row["pack"] == selected_pack]
            sparse_ids = {
                row["sample_id"]
                for row in pack_rows
                if row.get("excluded_reason") == "sparse_acquisition_date_excluded_from_primary_cv"
            }
            sparse_dates = {
                row["measurement_date"]
                for row in pack_rows
                if row.get("excluded_reason") == "sparse_acquisition_date_excluded_from_primary_cv"
            }
            sparse_date_ids = {
                row["sample_id"]
                for row in pack_rows
                if row["measurement_date"] in sparse_dates
            }
            air_control_ids = {
                row["sample_id"]
                for row in pack_rows
                if row.get("run_type") == "air"
                and row.get("excluded_reason") == "control_only_not_supervised_class"
            }
            primary_ids = {
                row["sample_id"]
                for row in pack_rows
                if str(row.get("primary_cv_eligible", "")).strip().lower() == "true"
            }
            expected_source_ids = {
                row["sample_id"]
                for row in pack_rows
                if (
                    str(row.get("primary_cv_eligible", "")).strip().lower() == "true"
                    or (
                        row.get("run_type") == "air"
                        and row.get("excluded_reason") == "control_only_not_supervised_class"
                    )
                )
                and row["measurement_date"] not in sparse_dates
            }
            self.assertTrue(sparse_ids.issubset(sparse_date_ids))
            self.assertTrue((air_control_ids & sparse_date_ids).issubset(sparse_date_ids))
            if selected_pack == "Pack_4":
                self.assertEqual(len(air_control_ids & sparse_date_ids), 1)

            full_plan = build_source_train_plan_from_measurements(
                measurement_rows,
                pack=selected_pack,
            )
            self.assertEqual(set(full_plan.train_sample_ids), expected_source_ids)
            self.assertTrue(sparse_date_ids.isdisjoint(full_plan.train_sample_ids))
            self.assertTrue((air_control_ids - sparse_date_ids).issubset(full_plan.train_sample_ids))
            self.assertTrue((air_control_ids & sparse_date_ids).isdisjoint(full_plan.train_sample_ids))
            self.assertEqual(
                set(full_plan.train_class_labels),
                set(pack_class_order(selected_pack)),
            )
            self.assertEqual(
                len(full_plan.train_sample_ids),
                len(set(full_plan.train_sample_ids)),
            )

            lodo_plans = build_lodo_source_train_plans(
                measurement_rows,
                packs=(selected_pack,),
            )
            self.assertGreaterEqual(len(lodo_plans), 2)
            for plan in lodo_plans:
                expected_lodo_ids = {
                    sample_id
                    for sample_id in expected_source_ids
                    if measured_dates[sample_id] != plan.test_date
                }
                self.assertEqual(set(plan.train_sample_ids), expected_lodo_ids)
                self.assertNotIn(plan.test_date, sparse_dates)
                self.assertTrue(sparse_date_ids.isdisjoint(plan.train_sample_ids))
                self.assertEqual(
                    set(plan.train_class_labels),
                    set(pack_class_order(selected_pack)),
                )

            if fold_assignments_path.is_file():
                historical_fold_plans = read_source_train_plans(
                    fold_assignments_path,
                    measurement_rows,
                    pack=selected_pack,
                    excluded_dates=("2026-10-22",),
                )
                self.assertGreaterEqual(len(historical_fold_plans), 2)
                for plan in historical_fold_plans:
                    self.assertNotIn(plan.test_date, sparse_dates)
                    self.assertTrue(sparse_date_ids.isdisjoint(plan.train_sample_ids))
                    self.assertIn(
                        f"{selected_pack}::air",
                        set(plan.train_class_labels),
                    )
                    self.assertTrue(
                        all(
                            measured_dates[sample_id] != plan.test_date
                            for sample_id in plan.train_sample_ids
                        )
                    )


if __name__ == "__main__":
    unittest.main()
