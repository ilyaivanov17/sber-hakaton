from __future__ import annotations

import unittest

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from scripts import mox_exp011_model_development as exp011


class Exp011ModelDevelopmentTests(unittest.TestCase):
    def test_measurement_date_from_sample_id(self):
        sample_id = "Pack_1__Analyte_2__20261006_121046"
        self.assertEqual(exp011.measurement_date_from_id(sample_id), "2026-10-06")

    def test_measurement_date_rejects_unknown_id_format(self):
        with self.assertRaises(ValueError):
            exp011.measurement_date_from_id("sample_without_timestamp")

    def test_date_group_splits_are_disjoint_by_date(self):
        sample_ids = [
            f"Pack_1__Analyte_{class_id}__{date}_120000"
            for date in ("20261006", "20261007", "20261008")
            for class_id in range(1, 7)
        ]
        splits, n_groups = exp011.date_group_splits(sample_ids)
        self.assertEqual(n_groups, 3)
        self.assertEqual(len(splits), 3)
        for train_idx, valid_idx in splits:
            train_dates = {
                exp011.measurement_date_from_id(sample_ids[int(i)]) for i in train_idx
            }
            valid_dates = {
                exp011.measurement_date_from_id(sample_ids[int(i)]) for i in valid_idx
            }
            self.assertTrue(train_dates.isdisjoint(valid_dates))
            self.assertEqual(len(valid_dates), 1)

    def test_single_train_date_disables_inner_cv(self):
        sample_ids = [
            f"Pack_1__Analyte_{class_id}__20261006_120000"
            for class_id in range(1, 7)
        ]
        splits, n_groups = exp011.date_group_splits(sample_ids)
        self.assertEqual(n_groups, 1)
        self.assertEqual(splits, [])

    def test_inner_data_uses_all_dates_for_baseline_variant(self):
        classes = [f"Pack_1::Analyte_{i}" for i in range(1, 7)]
        items = []
        for date in ("20261006", "20261007", "20261008"):
            for class_id, label in enumerate(classes, start=1):
                sample_id = f"Pack_1__Analyte_{class_id}__{date}_120000"
                xa = np.full((36, 100), float(class_id), dtype=np.float32)
                xb = xa.copy()
                items.append((sample_id, label, xa, xb))
        inner, n_groups, status = exp011.build_inner_data(
            items, "A", classes, "baseline_full"
        )
        self.assertEqual(n_groups, 3)
        self.assertEqual(len(inner), 3)
        self.assertEqual(status, "ok")
        for split in inner:
            self.assertEqual(split["x_train"].shape[1], 3600)
            self.assertEqual(split["x_valid"].shape[1], 3600)
            self.assertEqual(set(split["y_train"]), set(classes))
            self.assertEqual(set(split["y_valid"]), set(classes))
            self.assertEqual(len(split["inner_train_dates"]), 2)
            self.assertEqual(len(split["inner_validation_dates"]), 1)

    def test_candidate_grids_include_baseline_parameters(self):
        config = {"baseline_model": {"C": 2.0, "gamma": "scale"}}
        rbf = exp011.candidate_grid("SVC_RBF_tuned", config)
        self.assertIn({"C": 2.0, "gamma": "scale"}, rbf)
        self.assertEqual(len(rbf), len({(x["C"], x["gamma"]) for x in rbf}))
        with self.assertRaises(ValueError):
            exp011.candidate_grid("LinearSVC_fixed", config)

    def test_estimator_factories_return_expected_pipelines(self):
        config = {"baseline_model": {"C": 1.0, "gamma": "scale"}}
        self.assertIsInstance(
            exp011.make_estimator("SVC_RBF_baseline", {}, config), Pipeline
        )
        self.assertIsInstance(
            exp011.make_estimator("SVC_RBF_tuned", {"C": 10, "gamma": 0.001}, config),
            Pipeline,
        )
        linear = exp011.make_estimator("LinearSVC_fixed", {"C": 1.0}, config)
        self.assertIsInstance(linear, Pipeline)
        self.assertIsInstance(linear.named_steps["classifier"], LinearSVC)
        self.assertEqual(linear.named_steps["classifier"].max_iter, 20000)
        self.assertEqual(linear.named_steps["classifier"].tol, 1e-3)
        forest = exp011.make_estimator("ExtraTrees", {}, config)
        self.assertIsInstance(forest, ExtraTreesClassifier)

    def test_macro_recall_metric_row_preserves_metadata(self):
        y_true = np.asarray(["A", "B", "C", "A", "B", "C"])
        y_pred = np.asarray(["A", "B", "A", "A", "C", "C"])
        row = exp011.metric_row(
            "Pack_X", "fold_1", "2026-10-06", "A_to_B", "baseline_full",
            "SVC_RBF_baseline", y_true, y_pred, 30, 3600,
            {"C": 1.0, "gamma": "scale"}, "fixed_exp001_reference",
        )
        self.assertEqual(row["pack"], "Pack_X")
        self.assertEqual(row["n_features"], 3600)
        self.assertEqual(row["tuning_status"], "fixed_exp001_reference")
        self.assertAlmostEqual(row["balanced_accuracy"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
