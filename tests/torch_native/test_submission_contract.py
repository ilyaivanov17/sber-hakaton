from __future__ import annotations

import unittest

from src.torch_native.submission_contract import (
    OnePackSubmissionRequest,
    required_transfer_directions,
    validate_one_pack_submission,
)


def make_request(**overrides):
    values = {
        "mode_key": "fewshot",
        "pack_id": "Pack_2",
        "source_sensor": "A",
        "target_sensor": "B",
        "sample_ids": ("s1", "s2", "s3"),
        "calibration_ids": ("s1",),
        "evaluation_ids": ("s2", "s3"),
        "sample_pack_by_id": {"s1": "Pack_2", "s2": "Pack_2", "s3": "Pack_2"},
    }
    values.update(overrides)
    return OnePackSubmissionRequest(**values)


class TestOnePackSubmissionContract(unittest.TestCase):
    def test_valid_request_preserves_explicit_mode_and_scoring_complement(self):
        result = validate_one_pack_submission(make_request())
        self.assertEqual(result.mode_key, "fewshot")
        self.assertEqual(result.scoring_ids, ("s2", "s3"))
        self.assertEqual(result.direction.source_sensor, "A")
        self.assertEqual(result.direction.target_sensor, "B")

    def test_mode_key_is_explicit_and_not_trimmed(self):
        with self.assertRaisesRegex(ValueError, "supplied explicitly"):
            validate_one_pack_submission(make_request(mode_key=""))
        with self.assertRaisesRegex(ValueError, "leading or trailing"):
            validate_one_pack_submission(make_request(mode_key=" fewshot"))

    def test_both_transfer_directions_are_required(self):
        directions = required_transfer_directions()
        self.assertEqual(
            tuple((d.source_sensor, d.target_sensor) for d in directions),
            (("A", "B"), ("B", "A")),
        )
        reverse = validate_one_pack_submission(
            make_request(source_sensor="B", target_sensor="A")
        )
        self.assertEqual(reverse.direction.source_sensor, "B")

    def test_rejects_same_or_unknown_sensor(self):
        with self.assertRaisesRegex(ValueError, "opposite chips"):
            validate_one_pack_submission(make_request(source_sensor="A", target_sensor="A"))
        with self.assertRaisesRegex(ValueError, "must be in"):
            validate_one_pack_submission(make_request(source_sensor="C"))

    def test_rejects_foreign_pack_samples(self):
        roster = {"s1": "Pack_2", "s2": "Pack_3", "s3": "Pack_2"}
        with self.assertRaisesRegex(ValueError, "foreign-Pack"):
            validate_one_pack_submission(make_request(sample_pack_by_id=roster))

    def test_pack_roster_must_exactly_match_sample_ids(self):
        with self.assertRaisesRegex(ValueError, "keys must exactly match"):
            validate_one_pack_submission(
                make_request(sample_pack_by_id={"s1": "Pack_2", "s2": "Pack_2"})
            )
        with self.assertRaisesRegex(ValueError, "keys must exactly match"):
            validate_one_pack_submission(
                make_request(sample_pack_by_id={
                    "s1": "Pack_2", "s2": "Pack_2", "s3": "Pack_2", "s4": "Pack_2"
                })
            )

    def test_calibration_and_evaluation_must_be_disjoint_and_complete(self):
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            validate_one_pack_submission(make_request(calibration_ids=("s1", "s2")))
        with self.assertRaisesRegex(ValueError, "must partition"):
            validate_one_pack_submission(
                make_request(calibration_ids=("s1",), evaluation_ids=("s2",))
            )

    def test_rejects_duplicate_ids_and_empty_evaluation(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_one_pack_submission(make_request(sample_ids=("s1", "s1", "s3")))
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_one_pack_submission(
                make_request(calibration_ids=("s1", "s2", "s3"), evaluation_ids=())
            )

    def test_official_adapter_rejects_cross_pack_pair_matrix(self):
        with self.assertRaisesRegex(ValueError, "not accepted by the official"):
            validate_one_pack_submission(
                make_request(cross_pack_pair_ids=("pair-001",))
            )

    def test_rejects_unknown_pack(self):
        with self.assertRaisesRegex(ValueError, "pack_id must be one of"):
            validate_one_pack_submission(make_request(pack_id="Pack_9"))


if __name__ == "__main__":
    unittest.main()
