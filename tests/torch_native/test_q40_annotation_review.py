from __future__ import annotations

from dataclasses import replace
import unittest

import torch

from src.torch_native.q40_eligibility import (
    Q40AnnotationSet,
    Q40EventKind,
    Q40TimestampEventInterval,
)
from src.torch_native.q40_annotation_review import (
    Q40AdjudicationRecord,
    canonical_q40_annotation_json,
    compare_q40_annotation_sets,
    q40_annotation_set_sha256,
    validate_q40_adjudication_record,
)


RAW_SHA256 = "a" * 64
TIMESTAMPS = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0], dtype=torch.float64)


def make_set(
    reviewer: str,
    intervals: tuple[Q40TimestampEventInterval, ...] | None = None,
    *,
    reviewed: bool = True,
    complete: bool = True,
    pack: str = "Pack_1",
) -> Q40AnnotationSet:
    return Q40AnnotationSet(
        schema_version=1,
        pack=pack,
        sensor="A",
        measurement_id="Pack_1__Analyte_1__synthetic-001",
        phase="analyte",
        raw_file_sha256=RAW_SHA256,
        annotation_source=f"synthetic-{reviewer}",
        reviewed_by=reviewer,
        reviewed=reviewed,
        complete=complete,
        intervals=(
            (
                Q40TimestampEventInterval(
                    10.0, 50.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            )
            if intervals is None
            else intervals
        ),
    )


class TestQ40AnnotationCanonicalIdentity(unittest.TestCase):
    def test_canonical_json_and_digest_are_deterministic(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-A")
        self.assertEqual(
            canonical_q40_annotation_json(first),
            canonical_q40_annotation_json(second),
        )
        self.assertEqual(q40_annotation_set_sha256(first), q40_annotation_set_sha256(second))
        self.assertEqual(len(q40_annotation_set_sha256(first)), 64)

    def test_digest_changes_when_manifest_content_changes(self) -> None:
        first = make_set("reviewer-A")
        changed = make_set(
            "reviewer-A",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 50.0, Q40EventKind.GAS_REPLACEMENT
                ),
            ),
        )
        self.assertNotEqual(q40_annotation_set_sha256(first), q40_annotation_set_sha256(changed))

    def test_raw_file_digest_is_not_confused_with_annotation_digest(self) -> None:
        first = make_set("reviewer-A")
        self.assertNotEqual(q40_annotation_set_sha256(first), RAW_SHA256)


class TestQ40IndependentAnnotationComparison(unittest.TestCase):
    def compare(self, first: Q40AnnotationSet, second: Q40AnnotationSet):
        return compare_q40_annotation_sets(TIMESTAMPS, first, second)

    def test_identical_full_reviews_are_unanimous(self) -> None:
        result = self.compare(make_set("reviewer-A"), make_set("reviewer-B"))
        self.assertTrue(result.unanimous)
        self.assertTrue(result.both_full_coverage)
        self.assertEqual(result.sample_count, 5)
        self.assertEqual(result.first_covered_samples, 5)
        self.assertEqual(result.second_covered_samples, 5)
        self.assertEqual(result.both_covered_samples, 5)
        self.assertEqual(result.exact_agreement_samples, 5)
        self.assertEqual(result.sample_level_exact_agreement, 1.0)
        self.assertEqual(result.comparable_label_agreement, 1.0)
        self.assertEqual(result.disagreement_spans, ())

    def test_different_interval_segmentation_with_same_sample_labels_agrees(self) -> None:
        first = make_set("reviewer-A")
        second = make_set(
            "reviewer-B",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 30.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
                Q40TimestampEventInterval(
                    40.0, 50.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            ),
        )
        result = self.compare(first, second)
        self.assertTrue(result.unanimous)
        self.assertEqual(result.exact_agreement_samples, 5)

    def test_event_kind_disagreement_is_timestamp_localized(self) -> None:
        first = make_set("reviewer-A")
        second = make_set(
            "reviewer-B",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 30.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
                Q40TimestampEventInterval(
                    40.0, 50.0, Q40EventKind.GAS_REPLACEMENT
                ),
            ),
        )
        result = self.compare(first, second)
        self.assertFalse(result.unanimous)
        self.assertEqual(result.exact_agreement_samples, 3)
        self.assertEqual(result.event_label_disagreement_samples, 2)
        self.assertAlmostEqual(result.sample_level_exact_agreement, 0.6)
        self.assertEqual(len(result.disagreement_spans), 1)
        span = result.disagreement_spans[0]
        self.assertEqual((span.start_timestamp_ms, span.end_timestamp_ms), (40.0, 50.0))
        self.assertEqual(span.reason_code, "event_label_mismatch")
        self.assertEqual(span.first_label, "informative_v_sweep:cooling")
        self.assertEqual(span.second_label, "gas_replacement")

    def test_coverage_gap_is_not_mistaken_for_agreement(self) -> None:
        first = make_set("reviewer-A")
        second = make_set(
            "reviewer-B",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 30.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            ),
        )
        result = self.compare(first, second)
        self.assertFalse(result.unanimous)
        self.assertFalse(result.both_full_coverage)
        self.assertEqual(result.second_gap_samples, 2)
        self.assertEqual(result.coverage_disagreement_samples, 2)
        self.assertEqual(result.exact_agreement_samples, 3)
        self.assertEqual(result.disagreement_spans[0].reason_code, "coverage_mismatch")
        self.assertEqual(
            (
                result.disagreement_spans[0].start_timestamp_ms,
                result.disagreement_spans[0].end_timestamp_ms,
            ),
            (40.0, 50.0),
        )

    def test_overlapping_annotations_are_not_counted_as_covered(self) -> None:
        first = make_set(
            "reviewer-A",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 30.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
                Q40TimestampEventInterval(
                    30.0, 50.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            ),
        )
        second = make_set("reviewer-B")
        result = self.compare(first, second)
        self.assertEqual(result.first_overlap_samples, 1)
        self.assertEqual(result.first_covered_samples, 4)
        self.assertEqual(result.coverage_disagreement_samples, 1)
        self.assertFalse(result.unanimous)
        self.assertEqual(result.disagreement_spans[0].reason_code, "overlap_first")
        self.assertEqual(result.disagreement_spans[0].start_timestamp_ms, 30.0)

    def test_both_shared_gaps_are_reported_separately_from_conditional_label_agreement(self) -> None:
        partial = (
            Q40TimestampEventInterval(
                10.0, 30.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
            ),
        )
        result = self.compare(make_set("reviewer-A", partial), make_set("reviewer-B", partial))
        self.assertFalse(result.unanimous)
        self.assertEqual(result.exact_agreement_samples, 3)
        self.assertEqual(result.first_gap_samples, 2)
        self.assertEqual(result.second_gap_samples, 2)
        self.assertEqual(result.comparable_label_agreement, 1.0)
        self.assertAlmostEqual(result.sample_level_exact_agreement, 0.6)

    def test_full_label_match_does_not_override_unreviewed_or_incomplete_flags(self) -> None:
        first = make_set("reviewer-A", reviewed=False)
        second = make_set("reviewer-B")
        result = self.compare(first, second)
        self.assertFalse(result.both_reviewed_complete)
        self.assertFalse(result.unanimous)
        self.assertEqual(result.exact_agreement_samples, 5)

    def test_same_reviewer_cannot_be_counted_as_independent(self) -> None:
        with self.assertRaisesRegex(ValueError, "distinct reviewer IDs"):
            self.compare(make_set("reviewer-A"), make_set("REVIEWER-a"))

    def test_file_identity_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "identical raw-file identity"):
            self.compare(make_set("reviewer-A"), make_set("reviewer-B", pack="Pack_2"))

    def test_unmapped_timestamp_boundary_is_rejected(self) -> None:
        second = make_set(
            "reviewer-B",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 45.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "boundaries unresolved"):
            self.compare(make_set("reviewer-A"), second)

    def test_timestamp_axis_must_be_strictly_increasing(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            compare_q40_annotation_sets(
                torch.tensor([10.0, 20.0, 20.0, 40.0, 50.0], dtype=torch.float64),
                make_set("reviewer-A"),
                make_set("reviewer-B"),
            )


class TestQ40AdjudicationRecord(unittest.TestCase):
    def record(
        self,
        first: Q40AnnotationSet,
        second: Q40AnnotationSet,
        final: Q40AnnotationSet | None = None,
        *,
        adjudicator: str = "reviewer-C",
        decision: str = "resolved",
    ) -> Q40AdjudicationRecord:
        return Q40AdjudicationRecord(
            schema_version=1,
            first_annotation_sha256=q40_annotation_set_sha256(first),
            second_annotation_sha256=q40_annotation_set_sha256(second),
            adjudicator_id=adjudicator,
            decision=decision,
            rationale="Synthetic fixture: reviewed source evidence and explicit boundaries.",
            final_annotation=make_set(adjudicator) if final is None else final,
        )

    def validate(
        self,
        record: Q40AdjudicationRecord,
        first: Q40AnnotationSet,
        second: Q40AnnotationSet,
    ) -> None:
        validate_q40_adjudication_record(record, first, second)

    def test_valid_independent_adjudication_record_passes(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        self.validate(self.record(first, second), first, second)

    def test_adjudicator_must_be_distinct_from_both_reviewers(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        record = self.record(first, second, adjudicator="Reviewer-a")
        with self.assertRaisesRegex(ValueError, "independent of both"):
            self.validate(record, first, second)

    def test_both_source_reviewer_ids_must_be_distinct(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("REVIEWER-a")
        record = self.record(first, second)
        with self.assertRaisesRegex(ValueError, "distinct reviewer IDs"):
            self.validate(record, first, second)

    def test_source_manifest_hash_mismatch_is_rejected(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        record = replace(self.record(first, second), first_annotation_sha256="b" * 64)
        with self.assertRaisesRegex(ValueError, "First source annotation SHA-256 mismatch"):
            self.validate(record, first, second)

    def test_final_annotation_must_match_raw_file_identity(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        wrong_final = replace(make_set("reviewer-C"), pack="Pack_2")
        record = self.record(first, second, final=wrong_final)
        with self.assertRaisesRegex(ValueError, "different raw-file identity"):
            self.validate(record, first, second)

    def test_final_annotation_must_be_reviewed_and_complete(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        incomplete_final = make_set("reviewer-C", complete=False)
        record = self.record(first, second, final=incomplete_final)
        with self.assertRaisesRegex(ValueError, "reviewed and complete"):
            self.validate(record, first, second)

    def test_final_reviewer_must_match_adjudicator(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        record = self.record(first, second, final=make_set("someone-else"))
        with self.assertRaisesRegex(ValueError, "must match adjudicator_id"):
            self.validate(record, first, second)

    def test_resolved_decision_cannot_retain_ambiguous_boundary(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        final = make_set(
            "reviewer-C",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 30.0, Q40EventKind.AMBIGUOUS_BOUNDARY
                ),
                Q40TimestampEventInterval(
                    40.0, 50.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            ),
        )
        record = self.record(first, second, final=final)
        with self.assertRaisesRegex(ValueError, "cannot retain AMBIGUOUS_BOUNDARY"):
            self.validate(record, first, second)

    def test_unresolved_decision_preserves_explicit_ambiguity(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        final = make_set(
            "reviewer-C",
            intervals=(
                Q40TimestampEventInterval(
                    10.0, 30.0, Q40EventKind.AMBIGUOUS_BOUNDARY
                ),
                Q40TimestampEventInterval(
                    40.0, 50.0, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
                ),
            ),
        )
        record = self.record(first, second, final=final, decision="unresolved")
        self.validate(record, first, second)

    def test_non_string_decision_is_rejected(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        record = replace(self.record(first, second), decision=[])
        with self.assertRaisesRegex(ValueError, "Adjudication decision"):
            self.validate(record, first, second)
    def test_missing_rationale_is_rejected(self) -> None:
        first = make_set("reviewer-A")
        second = make_set("reviewer-B")
        record = replace(self.record(first, second), rationale=" ")
        with self.assertRaisesRegex(ValueError, "rationale"):
            self.validate(record, first, second)


if __name__ == "__main__":
    unittest.main()
