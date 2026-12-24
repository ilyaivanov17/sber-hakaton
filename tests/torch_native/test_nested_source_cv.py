from __future__ import annotations

import unittest

from src.torch_native.nested_source_cv import (
    FIXED_EPOCH_FALLBACK,
    NESTED_SOURCE_CV_PROTOCOL,
    build_nested_source_cv_plan,
    select_refit_epoch,
)


def make_grouped_samples(group_specs):
    sample_ids = []
    labels = []
    group_keys = []
    for pack, measurement_date, class_indices in group_specs:
        for class_index in class_indices:
            sample_ids.append(f"{pack}__{measurement_date}__class_{class_index}")
            labels.append(class_index)
            group_keys.append((pack, measurement_date))
    return sample_ids, labels, group_keys


class NestedSourceCVTests(unittest.TestCase):
    def test_three_group_folds_keep_dates_intact_and_exclude_outer_test(self):
        dates = {
            "Pack_1": ("2026-10-06", "2026-10-07", "2026-10-08"),
            "Pack_2": ("2026-10-12", "2026-10-13"),
            "Pack_3": ("2026-10-16", "2026-10-17", "2026-10-18", "2026-10-19"),
            "Pack_4": ("2026-10-19", "2026-10-20", "2026-10-21"),
        }
        groups = [
            (pack, date, range(7))
            for pack, pack_dates in dates.items()
            for date in pack_dates
        ]
        sample_ids, labels, group_keys = make_grouped_samples(groups)
        outer_test_group = ("Pack_1", "2026-10-06")
        outer_test = tuple(i for i, key in enumerate(group_keys) if key == outer_test_group)
        outer_train = tuple(i for i, key in enumerate(group_keys) if key != outer_test_group)

        plan = build_nested_source_cv_plan(
            sample_ids, labels, group_keys, outer_train, outer_test
        )

        self.assertEqual(NESTED_SOURCE_CV_PROTOCOL, "nested_pack_date_grouped_3fold_v1")
        self.assertTrue(plan.uses_inner_cv)
        self.assertEqual(len(plan.folds), 3)
        self.assertEqual(plan.candidate_group_count, 11)
        outer_train_ids = {sample_ids[i] for i in outer_train}
        outer_test_ids = {sample_ids[i] for i in outer_test}
        for fold in plan.folds:
            inner_train_ids = {sample_ids[i] for i in fold.train_indices}
            inner_validation_ids = {sample_ids[i] for i in fold.validation_indices}
            self.assertTrue(inner_train_ids.isdisjoint(inner_validation_ids))
            self.assertEqual(inner_train_ids | inner_validation_ids, outer_train_ids)
            self.assertTrue(inner_train_ids.isdisjoint(outer_test_ids))
            self.assertTrue(inner_validation_ids.isdisjoint(outer_test_ids))
            self.assertTrue(inner_train_ids.issubset(outer_train_ids))
            self.assertTrue(inner_validation_ids.issubset(outer_train_ids))
            train_groups = {group_keys[i] for i in fold.train_indices}
            validation_groups = {group_keys[i] for i in fold.validation_indices}
            self.assertTrue(train_groups.isdisjoint(validation_groups))
            self.assertEqual(
                {labels[i] for i in fold.train_indices}, set(range(7))
            )
            self.assertEqual(
                {labels[i] for i in fold.validation_indices}, set(range(7))
            )

    def test_plan_is_deterministic(self):
        specs = [
            (f"Pack_{pack}", f"2026-10-{day:02d}", range(7))
            for pack in range(1, 5)
            for day in range(6 + pack, 9 + pack)
        ]
        sample_ids, labels, group_keys = make_grouped_samples(specs)
        outer_test_group = group_keys[0]
        outer_test = tuple(i for i, key in enumerate(group_keys) if key == outer_test_group)
        outer_train = tuple(i for i, key in enumerate(group_keys) if key != outer_test_group)
        first = build_nested_source_cv_plan(sample_ids, labels, group_keys, outer_train, outer_test)
        second = build_nested_source_cv_plan(sample_ids, labels, group_keys, outer_train, outer_test)
        self.assertEqual(first, second)

    def test_incomplete_inner_validation_uses_fixed_fallback(self):
        specs = [
            ("Pack_1", "2026-10-06", range(6)),
            ("Pack_1", "2026-10-07", range(7)),
            ("Pack_2", "2026-10-12", range(7)),
            ("Pack_3", "2026-10-16", range(7)),
        ]
        sample_ids, labels, group_keys = make_grouped_samples(specs)
        outer_test = tuple(i for i, key in enumerate(group_keys) if key == ("Pack_3", "2026-10-16"))
        outer_train = tuple(i for i, key in enumerate(group_keys) if key != ("Pack_3", "2026-10-16"))
        plan = build_nested_source_cv_plan(
            sample_ids, labels, group_keys, outer_train, outer_test, fold_count=3
        )
        self.assertFalse(plan.uses_inner_cv)
        self.assertEqual(plan.folds, ())
        self.assertIn("validation_missing_classes", plan.fallback_reason)

    def test_epoch_selection_uses_lower_median(self):
        self.assertEqual(
            select_refit_epoch([8, 13, 10, 9]), (9, "lower_median_inner_best_epoch")
        )
        self.assertEqual(
            select_refit_epoch([], fallback_epochs=FIXED_EPOCH_FALLBACK),
            (FIXED_EPOCH_FALLBACK, "fixed_epoch_fallback"),
        )

    def test_rejects_outer_train_test_overlap_and_duplicate_ids(self):
        sample_ids, labels, group_keys = make_grouped_samples([
            ("Pack_1", "2026-10-06", range(7)),
            ("Pack_2", "2026-10-12", range(7)),
            ("Pack_3", "2026-10-16", range(7)),
        ])
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_nested_source_cv_plan(
                sample_ids, labels, group_keys,
                tuple(range(14)), tuple(range(7, 21)),
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            build_nested_source_cv_plan(
                sample_ids + [sample_ids[0]], labels + [0], group_keys + [group_keys[0]],
                tuple(range(21)), (21,),
            )


if __name__ == "__main__":
    unittest.main()
