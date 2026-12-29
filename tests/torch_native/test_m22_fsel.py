from __future__ import annotations

import copy
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import torch

from src.torch_native.m22_fsel import (
    SIGNAL_CELL_COUNT,
    apply_selection,
    apply_selection_support,
    cell_positions,
    compute_fsel_scores,
    k_grid_for_universe,
    select_fsel_indices,
    selection_support_grid,
)
import team6_w0099_m22_fsel as w0099


def _toy_signal() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    n = 14
    y = torch.arange(7, dtype=torch.long).repeat(2)
    x_source = torch.randn(n, 36, 100, generator=generator) * 0.05
    x_source[:, 17, :] = 1.0
    x_source[:, 35, :] = 1.0
    for class_id in range(7):
        x_source[y == class_id, 0, :] += float(class_id + 1)
        x_source[y == class_id, 1, :] += float(class_id + 1)
    x_opposite = x_source.clone()
    # Row 1 has a large class-independent sensor shift; row 0 does not.
    x_opposite[:, 1, :] += 5.0
    mask = torch.ones((n, 2, 17, 100), dtype=torch.bool)
    return x_source, x_opposite, y, mask


class TestM22FSELCore(unittest.TestCase):
    def test_fsel_prefers_stable_discriminative_cells_over_shifted_cells(self) -> None:
        x_source, x_opposite, y, mask = _toy_signal()
        scores, eligible = compute_fsel_scores(x_source, mask, y, x_opposite, mask)
        self.assertEqual(tuple(scores.shape), (SIGNAL_CELL_COUNT,))
        self.assertEqual(tuple(eligible.shape), (SIGNAL_CELL_COUNT,))
        selected = select_fsel_indices(scores, eligible, 10)
        rows = {item["feature_row"] for item in cell_positions(selected)}
        self.assertEqual(rows, {0})
        self.assertGreater(
            float(scores[:100][eligible[:100]].mean().item()),
            float(scores[100:200][eligible[100:200]].mean().item()),
        )
        row0_best = float(scores[:100].max().item())
        row1_best = float(scores[100:200].max().item())
        self.assertGreater(row0_best, row1_best)

    def test_opposite_sensor_labels_are_not_part_of_the_api(self) -> None:
        parameters = inspect.signature(compute_fsel_scores).parameters
        self.assertNotIn("y_opposite", parameters)
        self.assertNotIn("y_target", parameters)
        self.assertIn("y_source", parameters)

    def test_selection_support_only_removes_selected_signal_cells(self) -> None:
        mask = torch.ones((2, 2, 17, 100), dtype=torch.bool)
        selected = torch.tensor([0, 101, SIGNAL_CELL_COUNT - 1], dtype=torch.long)
        grid = selection_support_grid(selected)
        self.assertEqual(tuple(grid.shape), (2, 17, 100))
        self.assertEqual(int(grid.sum().item()), len(selected))
        restricted = apply_selection_support(mask, selected)
        self.assertEqual(int(restricted.sum().item()), 2 * len(selected))
        # Every non-selected direction/channel/grid cell is removed.
        self.assertFalse(bool(restricted[0, 0, 2].any().item()))
        self.assertTrue(bool(restricted[0, 0, 0, 0].item()))

    def test_apply_selection_zeroes_unselected_signal_values(self) -> None:
        generator = torch.Generator().manual_seed(3)
        x = torch.randn(3, 36, 100, generator=generator)
        x[:, 17, :] = 1.0
        x[:, 35, :] = 1.0
        mask = torch.ones((3, 2, 17, 100), dtype=torch.bool)
        selected = torch.tensor([0, 101], dtype=torch.long)
        restricted_x, restricted_mask = apply_selection(x, mask, selected)
        self.assertEqual(int(restricted_mask.sum().item()), 3 * 2)
        self.assertTrue(bool((restricted_x[:, 2, :] == 0.0).all().item()))
        self.assertTrue(bool((restricted_x[:, 3, :] == 0.0).all().item()))
        self.assertTrue(bool((restricted_x[:, 0, 0].abs() > 1e-6).any().item()))
        self.assertTrue(bool(torch.equal(restricted_x[:, 17, :], x[:, 17, :])))

    def test_k_grid_and_selection_fail_closed(self) -> None:
        self.assertEqual(k_grid_for_universe(), (340, 680, 1360))
        scores = torch.arange(SIGNAL_CELL_COUNT, dtype=torch.float64)
        eligible = torch.zeros(SIGNAL_CELL_COUNT, dtype=torch.bool)
        eligible[:10] = True
        selected = select_fsel_indices(scores, eligible, 10)
        self.assertEqual(selected.tolist(), list(range(10)))
        with self.assertRaises(ValueError):
            select_fsel_indices(scores, eligible, 11)
        with self.assertRaises(ValueError):
            select_fsel_indices(scores, eligible, 0)
        with self.assertRaises(ValueError):
            selection_support_grid(torch.tensor([0, 0]))


class TestW0099Protocol(unittest.TestCase):
    def test_date_folds_are_disjoint_and_complete(self) -> None:
        dates = ["d1", "d1", "d2", "d2", "d3", "d3"]
        folds = w0099.make_date_folds(dates)
        self.assertEqual([fold[0] for fold in folds], ["d1", "d2", "d3"])
        for held_out, train, test in folds:
            self.assertEqual(set(train) & set(test), set())
            self.assertEqual(set(train) | set(test), set(range(len(dates))))
            self.assertTrue(all(dates[index] != held_out for index in train))
            self.assertTrue(all(dates[index] == held_out for index in test))
        outer_train = [index for index, date in enumerate(dates) if date != "d3"]
        inner = w0099.make_inner_folds(dates, outer_train)
        self.assertEqual(len(inner), 2)
        for held_out, train, val in inner:
            self.assertEqual(set(train) & set(val), set())
            self.assertEqual(set(train) | set(val), set(outer_train))
            self.assertTrue(all(dates[index] != held_out for index in train))
            self.assertTrue(all(dates[index] == held_out for index in val))

    def test_p2_uses_fixed_fallback_and_no_inner_selection(self) -> None:
        data = w0099.build_synthetic_data("Pack_2", n_dates=2, repeats=2, seed=11)
        payload = w0099.evaluate_dataset(
            data,
            "Pack_2",
            k_grid=(2, 4),
            p2_fallback_k=4,
            outer_seeds=(42,),
            directions=("A_to_B",),
            epochs=1,
        )
        self.assertEqual(payload["inner_rows"], [])
        self.assertTrue(payload["selections"])
        self.assertTrue(all(row["k"] == 4 for row in payload["selections"]))
        self.assertTrue(all(row["selected_k"] == 4 for row in payload["rows"] if row["arm"] == "candidate"))
        self.assertTrue(all(row["selected_k"] is None for row in payload["rows"] if row["arm"] == "control"))
        self.assertEqual(len(payload["fold_metrics"]), len(payload["rows"]))
        for row in payload["rows"]:
            self.assertEqual(row["status"], "VALID")
            self.assertTrue(0.0 <= row["bacc"] <= 1.0)
        for fold in payload["fold_metrics"]:
            self.assertEqual(len(fold["confusion_matrix"]), 7)
            self.assertEqual(len(fold["per_class"]), 7)
            self.assertEqual(
                sum(item["support"] for item in fold["per_class"]),
                sum(sum(row) for row in fold["confusion_matrix"]),
            )
        self.assertEqual(len(payload["predictions"]), sum(1 for _ in payload["rows"]) * (len(data["common_ids"]) // 2))

    def test_outer_test_rows_do_not_change_inner_k_selection(self) -> None:
        data = w0099.build_synthetic_data("Pack_1", n_dates=3, repeats=2, seed=12)
        outer_train = [index for index, date in enumerate(data["dates"]) if date != "syn-02"]
        held_out_test = [index for index, date in enumerate(data["dates"]) if date == "syn-02"]
        chosen_a, means_a, rows_a = w0099.select_k_nested(
            data, "Pack_1", "A_to_B", outer_train, k_grid=(2, 4), epochs=1
        )
        perturbed = copy.copy(data)
        perturbed["x_by_sensor"] = {
            sensor: value.clone() for sensor, value in data["x_by_sensor"].items()
        }
        perturbed["y"] = data["y"].clone()
        for sensor in ("A", "B"):
            perturbed["x_by_sensor"][sensor][held_out_test] = -99.0
        perturbed["y"][held_out_test] = 0
        chosen_b, means_b, rows_b = w0099.select_k_nested(
            perturbed, "Pack_1", "A_to_B", outer_train, k_grid=(2, 4), epochs=1
        )
        self.assertEqual(chosen_a, chosen_b)
        self.assertEqual(means_a, means_b)
        self.assertEqual(rows_a, rows_b)

    def test_real_authorization_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "authorization.json"
            path.write_text(json.dumps({"protocol_version": "w0099-v1"}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                w0099.validate_authorization_manifest(path)
            valid = {
                "protocol_version": "w0099-v1",
                "preregistration_sha256": w0099._sha256_file(w0099.PREREG),
                "owner_authorization": True,
                "w0036_gates": {"4": "PASS", "5": "PASS"},
                "w0036_overall": "PASS",
                "authorized_utc": "2026-12-29T00:00:00+00:00",
            }
            path.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(w0099.validate_authorization_manifest(path), valid)

    def test_preregistration_source_matches_runner_constants(self) -> None:
        prereg = json.loads(w0099.PREREG.read_text(encoding="utf-8"))
        self.assertEqual(prereg["run_plan"]["w0036_overall"], "ACTIVE / NOT PASSED")
        self.assertEqual(prereg["candidate_control_parity"]["feature_selection"]["k_grid"], [340, 680, 1360])
        self.assertEqual(prereg["outer_folds"]["p2_fallback"]["fixed_k"], 680)
        self.assertEqual(list(w0099.K_GRID), [340, 680, 1360])
        self.assertEqual(w0099.P2_FALLBACK_K, 680)


if __name__ == "__main__":
    unittest.main()
