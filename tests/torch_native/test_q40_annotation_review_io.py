from __future__ import annotations

import json
from pathlib import Path
import unittest

from src.torch_native.q40_eligibility import (
    Q40AnnotationSet,
    Q40EventKind,
    Q40TimestampEventInterval,
)
from src.torch_native.q40_annotation_review import (
    Q40AdjudicationRecord,
    q40_adjudication_record_from_dict,
    q40_adjudication_record_to_dict,
    q40_annotation_set_from_dict,
    q40_annotation_set_sha256,
    q40_annotation_set_to_dict,
    validate_q40_adjudication_record,
)


RAW_SHA256 = "d" * 64


def manifest(reviewer: str) -> Q40AnnotationSet:
    return Q40AnnotationSet(
        schema_version=1,
        pack="Pack_2",
        sensor="B",
        measurement_id="Pack_2__Analyte_2__synthetic-IO-01",
        phase="purge",
        raw_file_sha256=RAW_SHA256,
        annotation_source="synthetic-json-roundtrip",
        reviewed_by=reviewer,
        reviewed=True,
        complete=True,
        intervals=(
            Q40TimestampEventInterval(
                100.0, 200.0, Q40EventKind.INFORMATIVE_V_SWEEP, "heating"
            ),
            Q40TimestampEventInterval(
                201.0, 250.0, Q40EventKind.GAS_REPLACEMENT
            ),
        ),
    )


class TestQ40AnnotationManifestJsonIO(unittest.TestCase):
    def test_manifest_roundtrip_preserves_identity_and_digest(self) -> None:
        original = manifest("reviewer-A")
        payload = q40_annotation_set_to_dict(original)
        self.assertIsInstance(json.dumps(payload), str)
        restored = q40_annotation_set_from_dict(payload)
        self.assertEqual(restored, original)
        self.assertEqual(q40_annotation_set_sha256(restored), q40_annotation_set_sha256(original))

    def test_extra_manifest_field_is_rejected(self) -> None:
        payload = q40_annotation_set_to_dict(manifest("reviewer-A"))
        payload["unreviewed_free_text"] = "not in the schema"
        with self.assertRaisesRegex(ValueError, "extra"):
            q40_annotation_set_from_dict(payload)

    def test_missing_interval_key_is_rejected(self) -> None:
        payload = q40_annotation_set_to_dict(manifest("reviewer-A"))
        payload["intervals"][0].pop("direction")
        with self.assertRaisesRegex(ValueError, "keys mismatch"):
            q40_annotation_set_from_dict(payload)

    def test_non_informative_event_cannot_carry_direction(self) -> None:
        payload = q40_annotation_set_to_dict(manifest("reviewer-A"))
        payload["intervals"][1]["direction"] = "cooling"
        with self.assertRaisesRegex(ValueError, "must not declare a direction"):
            q40_annotation_set_from_dict(payload)

    def test_boolean_timestamp_is_rejected_as_non_numeric_timestamp(self) -> None:
        payload = q40_annotation_set_to_dict(manifest("reviewer-A"))
        payload["intervals"][0]["start_timestamp_ms"] = True
        with self.assertRaisesRegex(TypeError, "finite numeric timestamp"):
            q40_annotation_set_from_dict(payload)

    def test_malformed_sha256_is_rejected(self) -> None:
        payload = q40_annotation_set_to_dict(manifest("reviewer-A"))
        payload["raw_file_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
            q40_annotation_set_from_dict(payload)


class TestQ40AdjudicationJsonIO(unittest.TestCase):
    def test_record_roundtrip_preserves_bound_manifest_hashes(self) -> None:
        first = manifest("reviewer-A")
        second = manifest("reviewer-B")
        final = manifest("reviewer-C")
        original = Q40AdjudicationRecord(
            schema_version=1,
            first_annotation_sha256=q40_annotation_set_sha256(first),
            second_annotation_sha256=q40_annotation_set_sha256(second),
            adjudicator_id="reviewer-C",
            decision="resolved",
            rationale="Synthetic test-only adjudication rationale.",
            final_annotation=final,
        )
        payload = q40_adjudication_record_to_dict(original)
        self.assertIsInstance(json.dumps(payload), str)
        restored = q40_adjudication_record_from_dict(payload)
        self.assertEqual(restored, original)
        validate_q40_adjudication_record(restored, first, second)

    def test_unknown_record_field_is_rejected(self) -> None:
        first = manifest("reviewer-A")
        second = manifest("reviewer-B")
        record = Q40AdjudicationRecord(
            schema_version=1,
            first_annotation_sha256=q40_annotation_set_sha256(first),
            second_annotation_sha256=q40_annotation_set_sha256(second),
            adjudicator_id="reviewer-C",
            decision="resolved",
            rationale="Synthetic test-only adjudication rationale.",
            final_annotation=manifest("reviewer-C"),
        )
        payload = q40_adjudication_record_to_dict(record)
        payload["extra"] = "disallowed"
        with self.assertRaisesRegex(ValueError, "extra"):
            q40_adjudication_record_from_dict(payload)


class TestQ40JsonSchemaContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[2]
        cls.manifest_schema = json.loads(
            (cls.root / "configs" / "q40_annotation_manifest.schema.json").read_text(
                encoding="utf-8"
            )
        )
        cls.adjudication_schema = json.loads(
            (cls.root / "configs" / "q40_adjudication_record.schema.json").read_text(
                encoding="utf-8"
            )
        )

    def test_schema_requires_complete_raw_file_identity_and_review_state(self) -> None:
        required = set(self.manifest_schema["required"])
        self.assertTrue(
            {
                "pack",
                "sensor",
                "measurement_id",
                "phase",
                "raw_file_sha256",
                "reviewed_by",
                "reviewed",
                "complete",
                "intervals",
            }.issubset(required)
        )
        self.assertFalse(self.manifest_schema["additionalProperties"])

    def test_schema_event_vocabulary_matches_python_enum(self) -> None:
        allowed = set(
            self.manifest_schema["$defs"]["eventInterval"]["properties"]["kind"]["enum"]
        )
        self.assertEqual(allowed, {kind.value for kind in Q40EventKind})

    def test_adjudication_schema_references_annotation_manifest_schema(self) -> None:
        self.assertEqual(
            self.adjudication_schema["properties"]["final_annotation"]["$ref"],
            "q40_annotation_manifest.schema.json",
        )
        self.assertIn("first_annotation_sha256", self.adjudication_schema["required"])
        self.assertIn("second_annotation_sha256", self.adjudication_schema["required"])


if __name__ == "__main__":
    unittest.main()
