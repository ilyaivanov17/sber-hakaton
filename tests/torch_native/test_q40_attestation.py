from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from src.torch_native.phase_residual_builder import PhaseResidualBuildResult
from src.torch_native.preprocessing.pipeline import FeatureBuildStatus
from src.torch_native.q40_annotation_review import (
    Q40AdjudicationRecord,
    Q40AnnotationSet,
    Q40TimestampEventInterval,
    q40_annotation_set_sha256,
)
from src.torch_native.q40_eligibility import Q40EventKind
from src.torch_native.q40_attestation import (
    ADJUDICATION_HASH_MISMATCH,
    ADJUDICATOR_ID_COLLISION,
    AGGREGATE_DIGEST_MISMATCH,
    ANNOTATION_COVERAGE_GAP,
    ANNOTATION_IDENTITY_MISMATCH,
    ATTESTATION_INPUT_MISMATCH,
    CHANNEL_VALIDITY_MISMATCH,
    EXTREMA_ANNOTATION_MISMATCH,
    GOVERNANCE_EVIDENCE_MISSING,
    INVALID_EXTREMA,
    MISSING_PHASE,
    PHASE_GRID_MISMATCH,
    PHASE_RESIDUAL_BUILD_NOT_READY,
    PHASE_RESIDUAL_TENSOR_INVALID,
    PACK_MISMATCH,
    PATH_TRAVERSAL,
    POLICY_VERSION_MISMATCH,
    RAW_FILE_HASH_MISMATCH,
    REVIEWER_ID_COLLISION,
    REVIEW_INCOMPLETE,
    REVIEW_NOT_REVIEWED,
    SENSOR_MISMATCH,
    SERVICE_ZONE_NOT_EXCLUDED,
    SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION,
    SOURCE_PATH_MISMATCH,
    TIMESTAMP_AXIS_MISMATCH,
    UNRESOLVED_ADJUDICATION,
    Q40AggregateAttestation,
    Q40EligibilityResult,
    Q40FileIdentity,
    Q40GovernanceEvidence,
    Q40PhaseInput,
    Q40ReviewEvidence,
    Q40_STATUS_ANNOTATION_CONSISTENT,
    Q40_STATUS_UNVERIFIED,
    build_q40_aggregate_attestation,
    build_q40_eligible_phase_residual_sample,
    check_q40_aggregate_phases,
    compute_q40_aggregate_digest,
    q40_aggregate_canonical_json,
    q40_combined_timestamp_axis_sha256,
    q40_timestamp_axis_sha256,
    validate_q40_aggregate_attestation,
    verify_q40_aggregate_digest,
)

PACK = "Pack_1"
MEASUREMENT = "Pack_1__Analyte_1__synthetic"
RAW_HASH = "b" * 64
P, M, Q = 4, 10, 16
N = 20
TS = torch.arange(N, dtype=torch.float64)


def make_temperatures() -> torch.Tensor:
    values = [380.0] * N
    for index in range(P, M + 1):
        values[index] = 380.0 - (200.0 * (index - P) / (M - P))
    for index in range(M + 1, Q + 1):
        values[index] = 180.0 + (200.0 * (index - M) / (Q - M))
    return torch.tensor(values, dtype=torch.float64)


TEMPS = make_temperatures()


def make_identity(*, pack: str = PACK, sensor: str = "A", raw_hash: str = RAW_HASH, path: str = "Pack_1/raw/synthetic.csv", timestamp_hash: str | None = None, policy: str = "q40_policy_v1") -> Q40FileIdentity:
    return Q40FileIdentity(
        schema_version=1,
        pack=pack,
        measurement_id=MEASUREMENT,
        sensor=sensor,
        raw_file_relative_path=path,
        raw_file_sha256=raw_hash,
        timestamp_axis_sha256=timestamp_hash or q40_combined_timestamp_axis_sha256({phase: TS for phase in ("purge", "analyte", "air")}),
        q40_policy_version=policy,
    )


def make_governance(*, reviewers=("rev-a", "rev-b", "rev-aa", "rev-bb"), adjudicators=("adj-x",), path: str = "governance/registry.json") -> Q40GovernanceEvidence:
    return Q40GovernanceEvidence(
        schema_version=1,
        policy_version="q40_policy_v1",
        registry_id="synthetic-governance",
        registry_relative_path=path,
        registry_sha256="c" * 64,
        authorized_reviewers=tuple(reviewers),
        authorized_adjudicators=tuple(adjudicators),
    )


def make_annotation(
    phase: str,
    *,
    reviewer: str = "rev-a",
    raw_hash: str = RAW_HASH,
    pack: str = PACK,
    sensor: str = "A",
    measurement: str = MEASUREMENT,
    annotation_source: str = "synthetic-review",
    reviewed: bool = True,
    complete: bool = True,
    intervals: tuple[tuple[int, int, str, str | None], ...] | None = None,
) -> Q40AnnotationSet:
    if intervals is None:
        intervals = (
            (0, 3, "service_hold", None),
            (4, 10, "informative_v_sweep", "cooling"),
            (11, 16, "informative_v_sweep", "heating"),
            (17, 19, "service_hold", None),
        )
    return Q40AnnotationSet(
        schema_version=1,
        pack=pack,
        sensor=sensor,
        measurement_id=measurement,
        phase=phase,
        raw_file_sha256=raw_hash,
        annotation_source=annotation_source,
        reviewed_by=reviewer,
        reviewed=reviewed,
        complete=complete,
        intervals=tuple(
            Q40TimestampEventInterval(
                start_timestamp_ms=float(TS[start]),
                end_timestamp_ms=float(TS[end]),
                kind=Q40EventKind(kind),
                direction=direction,
            )
            for start, end, kind, direction in intervals
        ),
    )


def make_phase(
    phase: str,
    *,
    review: Q40ReviewEvidence | None = None,
    service: torch.Tensor | None = None,
    extrema: tuple[int, int, int] = (P, M, Q),
    channel_validity: dict[str, torch.Tensor] | None = None,
    grid: tuple[float, ...] = (180.0, 220.0, 300.0, 380.0),
    grid_policy: str = "synthetic_grid_v1",
    temperatures: torch.Tensor | None = None,
) -> Q40PhaseInput:
    if review is None:
        review = Q40ReviewEvidence(first=make_annotation(phase, reviewer="rev-a"), second=make_annotation(phase, reviewer="rev-b"))
    if service is None:
        service = torch.tensor([True, True, True, True] + [False] * 13 + [True, True, True], dtype=torch.bool)
    if channel_validity is None:
        channel_validity = {
            "mox:R1": torch.ones(N, dtype=torch.bool),
            "mox:R2": torch.ones(N, dtype=torch.bool),
            "bme688_h": torch.ones(N, dtype=torch.bool),
        }
    return Q40PhaseInput(
        phase=phase,
        timestamps_ms=TS.clone(),
        temperatures_c=(TEMPS.clone() if temperatures is None else temperatures),
        service_zone_mask=service,
        extrema_indices=extrema,
        channel_validity=channel_validity,
        temperature_grid_c=grid,
        grid_policy_version=grid_policy,
        review=review,
    )


def make_phases(**kwargs: object) -> tuple[Q40PhaseInput, ...]:
    return tuple(make_phase(phase, **kwargs) for phase in ("purge", "analyte", "air"))


def valid_build(**kwargs: object) -> Q40EligibilityResult:
    return build_q40_aggregate_attestation(make_identity(**{k: v for k, v in kwargs.items() if k in {"pack", "sensor", "raw_hash", "path", "timestamp_hash", "policy"}}), make_phases(), make_governance())


def valid_attestation(**kwargs: object) -> Q40AggregateAttestation:
    result = valid_build(**kwargs)
    assert result.attestation is not None, result.reason_codes
    return result.attestation


def adjudicated_review(phase: str) -> Q40ReviewEvidence:
    first = make_annotation(phase, reviewer="rev-a")
    second_intervals = (
        (0, 3, "unstable", None),
        (4, 10, "informative_v_sweep", "cooling"),
        (11, 16, "informative_v_sweep", "heating"),
        (17, 19, "service_hold", None),
    )
    second = make_annotation(phase, reviewer="rev-b", intervals=second_intervals)
    final = make_annotation(phase, reviewer="adj-x", annotation_source="adjudicated-final")
    record = Q40AdjudicationRecord(
        schema_version=1,
        first_annotation_sha256=q40_annotation_set_sha256(first),
        second_annotation_sha256=q40_annotation_set_sha256(second),
        adjudicator_id="adj-x",
        decision="resolved",
        rationale="synthetic adjudication",
        final_annotation=final,
    )
    return Q40ReviewEvidence(first=first, second=second, adjudication=record)


def build_result(path: str = "Pack_1/raw/synthetic.csv", *, ready: bool = True) -> PhaseResidualBuildResult:
    feature = torch.zeros((3, 2, 17, 100), dtype=torch.float32)
    mask = torch.ones((3, 2, 17, 100), dtype=torch.bool)
    return PhaseResidualBuildResult(
        source_path=path,
        status=FeatureBuildStatus.FEATURE_READY if ready else FeatureBuildStatus.INPUT_ERROR,
        diagnostic_detail="synthetic",
        phase_curves=feature.clone(),
        phase_masks=mask.clone(),
        phase_temperature_masks=torch.ones((3, 2, 100), dtype=torch.bool),
        residual_features=feature.clone(),
        residual_masks=mask.clone(),
        control_features=torch.zeros((36, 100), dtype=torch.float32),
        control_feature_mask=torch.ones((2, 17, 100), dtype=torch.bool),
        control_temperature_mask=torch.ones((2, 100), dtype=torch.bool),
    )


class TestQ40AggregateAttestation(unittest.TestCase):
    def test_valid_unanimous_path(self) -> None:
        result = valid_build()
        self.assertTrue(result.annotation_consistent)
        self.assertEqual(result.status, Q40_STATUS_ANNOTATION_CONSISTENT)
        self.assertFalse(result.target_feature_eligible)
        self.assertTrue(result.phase_residual_input_eligible)
        self.assertEqual(result.reason_codes, ())
        att = result.attestation
        assert att is not None
        self.assertEqual([phase.phase for phase in att.phases], ["purge", "analyte", "air"])
        self.assertTrue(all(phase.review_mode == "unanimous" for phase in att.phases))
        self.assertEqual(verify_q40_aggregate_digest(att).reason_codes, ())
        self.assertEqual(validate_q40_aggregate_attestation(att).reason_codes, ())
        self.assertEqual(check_q40_aggregate_phases(att).reason_codes, ())

    def test_valid_adjudicated_path(self) -> None:
        phases = tuple(make_phase(phase, review=adjudicated_review(phase)) for phase in ("purge", "analyte", "air"))
        result = build_q40_aggregate_attestation(make_identity(), phases, make_governance())
        self.assertTrue(result.annotation_consistent, result.reason_codes)
        assert result.attestation is not None
        self.assertTrue(all(phase.review_mode == "adjudicated" for phase in result.attestation.phases))
        self.assertTrue(all(phase.adjudicator_id == "adj-x" for phase in result.attestation.phases))
        self.assertEqual(validate_q40_aggregate_attestation(result.attestation).reason_codes, ())

    def test_missing_and_duplicate_phase(self) -> None:
        phases = make_phases()
        missing = build_q40_aggregate_attestation(make_identity(), phases[:2], make_governance())
        self.assertIn(MISSING_PHASE, missing.reason_codes)
        duplicate = build_q40_aggregate_attestation(make_identity(), (phases[0], phases[0], phases[1]), make_governance())
        self.assertIn("DUPLICATE_PHASE", duplicate.reason_codes)

    def test_raw_hash_mismatch(self) -> None:
        phases = make_phases()
        first = phases[0]
        bad = replace(first, review=Q40ReviewEvidence(
            first=make_annotation("purge", reviewer="rev-a", raw_hash="d" * 64),
            second=make_annotation("purge", reviewer="rev-b", raw_hash="d" * 64),
        ))
        result = build_q40_aggregate_attestation(make_identity(), (bad, phases[1], phases[2]), make_governance())
        self.assertIn(RAW_FILE_HASH_MISMATCH, result.reason_codes)

    def test_reviewers_with_different_raw_file_hashes(self) -> None:
        phases = make_phases()
        first = replace(phases[0], review=Q40ReviewEvidence(
            first=make_annotation("purge", reviewer="rev-a", raw_hash=RAW_HASH),
            second=make_annotation("purge", reviewer="rev-b", raw_hash="f" * 64),
        ))
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(RAW_FILE_HASH_MISMATCH, result.reason_codes)

    def test_phase_order_mismatch(self) -> None:
        phases = make_phases()
        result = build_q40_aggregate_attestation(make_identity(), (phases[0], phases[2], phases[1]), make_governance())
        self.assertIn("PHASE_ORDER_MISMATCH", result.reason_codes)

    def test_no_channel_support(self) -> None:
        phases = make_phases()
        channels = {"mox:R1": torch.zeros(N, dtype=torch.bool)}
        first = replace(phases[0], channel_validity=channels)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn("NO_ELIGIBLE_SUPPORT", result.reason_codes)

    def test_timestamp_axis_mismatch(self) -> None:
        identity = make_identity(timestamp_hash="a" * 64)
        result = build_q40_aggregate_attestation(identity, make_phases(), make_governance())
        self.assertIn(TIMESTAMP_AXIS_MISMATCH, result.reason_codes)
        phases = make_phases()
        shifted = replace(phases[0], timestamps_ms=phases[0].timestamps_ms + 1.0)
        result = build_q40_aggregate_attestation(make_identity(), (shifted, phases[1], phases[2]), make_governance())
        self.assertIn(TIMESTAMP_AXIS_MISMATCH, result.reason_codes)
        self.assertEqual(result.status, Q40_STATUS_UNVERIFIED)
        self.assertIsNone(result.attestation)

    def test_incomplete_annotation_coverage(self) -> None:
        phases = make_phases()
        first = replace(phases[0], review=Q40ReviewEvidence(
            first=make_annotation("purge", reviewer="rev-a", intervals=((4, 10, "informative_v_sweep", "cooling"), (11, 16, "informative_v_sweep", "heating"), (17, 19, "service_hold", None))),
            second=make_annotation("purge", reviewer="rev-b", intervals=((4, 10, "informative_v_sweep", "cooling"), (11, 16, "informative_v_sweep", "heating"), (17, 19, "service_hold", None))),
        ))
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(ANNOTATION_COVERAGE_GAP, result.reason_codes)

    def test_reviewer_and_adjudicator_collision(self) -> None:
        phases = make_phases()
        review = Q40ReviewEvidence(first=make_annotation("purge", reviewer="rev-a"), second=make_annotation("purge", reviewer="rev-a"))
        first = replace(phases[0], review=review)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(REVIEWER_ID_COLLISION, result.reason_codes)
        adjudicated = adjudicated_review("purge")
        record = replace(adjudicated.adjudication, adjudicator_id="rev-a")
        bad_review = replace(adjudicated, adjudication=record)
        first = replace(phases[0], review=bad_review)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(ADJUDICATOR_ID_COLLISION, result.reason_codes)

    def test_review_flags_reviewed_and_complete(self) -> None:
        phases = make_phases()
        not_reviewed = Q40ReviewEvidence(first=make_annotation("purge", reviewer="rev-a", reviewed=False), second=make_annotation("purge", reviewer="rev-b"))
        incomplete = Q40ReviewEvidence(first=make_annotation("purge", reviewer="rev-a", complete=False), second=make_annotation("purge", reviewer="rev-b"))
        for review, expected in ((not_reviewed, REVIEW_NOT_REVIEWED), (incomplete, REVIEW_INCOMPLETE)):
            first = replace(phases[0], review=review)
            result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
            self.assertIn(expected, result.reason_codes)

    def test_unresolved_adjudication_and_bad_hashes(self) -> None:
        phases = make_phases()
        review = adjudicated_review("purge")
        unresolved = replace(review, adjudication=replace(review.adjudication, decision="unresolved"))
        first = replace(phases[0], review=unresolved)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(UNRESOLVED_ADJUDICATION, result.reason_codes)
        bad_hash = replace(review, adjudication=replace(review.adjudication, first_annotation_sha256="0" * 64))
        first = replace(phases[0], review=bad_hash)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(ADJUDICATION_HASH_MISMATCH, result.reason_codes)

    def test_service_zone_overlap_and_missing_exclusion(self) -> None:
        phases = make_phases()
        overlap = torch.tensor([True, True, True, True] + [False] * 2 + [True] + [False] * 7 + [False] * 3 + [True, True, True], dtype=torch.bool)
        first = replace(phases[0], service_zone_mask=overlap)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION, result.reason_codes)
        missing = torch.tensor([False] + [True] * 3 + [False] * 13 + [True] * 3, dtype=torch.bool)
        first = replace(phases[0], service_zone_mask=missing)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(SERVICE_ZONE_NOT_EXCLUDED, result.reason_codes)

    def test_service_samples_never_in_final_masks(self) -> None:
        att = valid_attestation()
        for phase in att.phases:
            self.assertFalse(bool((phase.service_zone_mask & phase.temperature_eligibility_mask).any().item()))
            self.assertTrue(bool(phase.service_zone_mask[:4].all().item()))
            self.assertTrue(bool(phase.service_zone_mask[17:].all().item()))
            self.assertFalse(bool(phase.temperature_eligibility_mask[:4].any().item()))
            self.assertFalse(bool(phase.temperature_eligibility_mask[17:].any().item()))
            self.assertTrue(bool(phase.temperature_eligibility_mask[4:17].all().item()))

    def test_adc_channel_censoring_keeps_temperature_and_other_channels(self) -> None:
        phases = make_phases()
        r1 = torch.ones(N, dtype=torch.bool); r1[6] = False
        channels = {"mox:R1": r1, "mox:R2": torch.ones(N, dtype=torch.bool), "bme688_h": torch.ones(N, dtype=torch.bool)}
        first = replace(phases[0], channel_validity=channels)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertTrue(result.annotation_consistent, result.reason_codes)
        phase = result.attestation.phases[0]
        self.assertTrue(bool(phase.temperature_eligibility_mask[6].item()))
        masks = dict(phase.channel_eligibility_masks)
        self.assertFalse(bool(masks["mox:R1"][6].item()))
        self.assertTrue(bool(masks["mox:R2"][6].item()))
        self.assertTrue(bool(masks["bme688_h"][6].item()))

    def test_missing_bme_is_allowed(self) -> None:
        phases = make_phases()
        channels = {"mox:R1": torch.ones(N, dtype=torch.bool), "mox:R2": torch.ones(N, dtype=torch.bool)}
        first = replace(phases[0], channel_validity=channels)
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertTrue(result.annotation_consistent, result.reason_codes)

    def test_invalid_extrema_and_grid_mismatch(self) -> None:
        phases = make_phases()
        first = replace(phases[0], extrema_indices=(P, P, Q))
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(INVALID_EXTREMA, result.reason_codes)
        first = replace(phases[0], extrema_indices=(P, M, Q))
        second = replace(phases[1], temperature_grid_c=(180.0, 220.0, 300.0, 381.0))
        result = build_q40_aggregate_attestation(make_identity(), (first, second, phases[2]), make_governance())
        self.assertIn(PHASE_GRID_MISMATCH, result.reason_codes)

    def test_extrema_annotation_mismatch(self) -> None:
        phases = make_phases()
        first = replace(phases[0], extrema_indices=(5, M, Q))
        result = build_q40_aggregate_attestation(make_identity(), (first, phases[1], phases[2]), make_governance())
        self.assertIn(EXTREMA_ANNOTATION_MISMATCH, result.reason_codes)

    def test_policy_governance_and_path_fail_closed(self) -> None:
        phases = make_phases()
        bad_policy = build_q40_aggregate_attestation(make_identity(policy="bad"), phases, make_governance())
        self.assertIn(POLICY_VERSION_MISMATCH, bad_policy.reason_codes)
        missing_gov = build_q40_aggregate_attestation(make_identity(), phases, None)
        self.assertIn(GOVERNANCE_EVIDENCE_MISSING, missing_gov.reason_codes)
        traversal = build_q40_aggregate_attestation(make_identity(path="../evil.csv"), phases, make_governance())
        self.assertIn(PATH_TRAVERSAL, traversal.reason_codes)
        root = Path(tempfile.mkdtemp())
        within = build_q40_aggregate_attestation(make_identity(), phases, make_governance(), allowed_root=root)
        self.assertTrue(within.annotation_consistent, within.reason_codes)
        bad_gov_path = build_q40_aggregate_attestation(make_identity(), phases, make_governance(path="../registry.json"))
        self.assertIn(PATH_TRAVERSAL, bad_gov_path.reason_codes)
        # An absolute source path outside the allowed root is rejected by the opt-in boundary.
        att = valid_attestation()
        escaped = build_q40_eligible_phase_residual_sample(
            build_result(path=str(root / "elsewhere" / "Pack_1" / "raw" / "synthetic.csv")), att, allowed_root=root
        )
        self.assertIn(SOURCE_PATH_MISMATCH, escaped.reason_codes)

    def test_reuse_for_other_pack_sensor_and_measurement(self) -> None:
        att = valid_attestation()
        other_pack = replace(make_identity(), pack="Pack_2")
        result = validate_q40_aggregate_attestation(att, expected_identity=other_pack)
        self.assertIn(PACK_MISMATCH, result.reason_codes)
        other_sensor = replace(make_identity(), sensor="B")
        result = validate_q40_aggregate_attestation(att, expected_identity=other_sensor)
        self.assertIn(SENSOR_MISMATCH, result.reason_codes)
        other_measurement = replace(make_identity(), measurement_id="Pack_1__Analyte_2__other")
        result = validate_q40_aggregate_attestation(att, expected_identity=other_measurement)
        self.assertIn("MEASUREMENT_ID_MISMATCH", result.reason_codes)

    def test_digest_is_deterministic_and_sensitive_to_critical_components(self) -> None:
        base = valid_attestation()
        again = valid_attestation()
        self.assertEqual(base.aggregate_digest, again.aggregate_digest)
        self.assertEqual(q40_aggregate_canonical_json(base), q40_aggregate_canonical_json(again))
        # annotation change
        phases = make_phases()
        changed_review = Q40ReviewEvidence(
            first=make_annotation("purge", reviewer="rev-a", annotation_source="source-alt"),
            second=make_annotation("purge", reviewer="rev-b", annotation_source="source-alt"),
        )
        changed = build_q40_aggregate_attestation(make_identity(), (replace(phases[0], review=changed_review), phases[1], phases[2]), make_governance())
        self.assertTrue(changed.annotation_consistent, changed.reason_codes)
        self.assertNotEqual(base.aggregate_digest, changed.attestation.aggregate_digest)
        # raw-file hash change
        raw2 = "e" * 64
        phases2 = tuple(
            replace(phase, review=Q40ReviewEvidence(
                first=make_annotation(phase.phase, reviewer="rev-a", raw_hash=raw2),
                second=make_annotation(phase.phase, reviewer="rev-b", raw_hash=raw2),
            )) for phase in make_phases()
        )
        changed_raw = build_q40_aggregate_attestation(make_identity(raw_hash=raw2), phases2, make_governance())
        self.assertTrue(changed_raw.annotation_consistent, changed_raw.reason_codes)
        self.assertNotEqual(base.aggregate_digest, changed_raw.attestation.aggregate_digest)
        # reviewer evidence change
        changed_reviewers = tuple(
            replace(phase, review=Q40ReviewEvidence(
                first=make_annotation(phase.phase, reviewer="rev-aa"),
                second=make_annotation(phase.phase, reviewer="rev-bb"),
            )) for phase in make_phases()
        )
        changed_rev = build_q40_aggregate_attestation(make_identity(), changed_reviewers, make_governance())
        self.assertTrue(changed_rev.annotation_consistent, changed_rev.reason_codes)
        self.assertNotEqual(base.aggregate_digest, changed_rev.attestation.aggregate_digest)
        # channel-mask change
        phases3 = make_phases()
        r2 = torch.ones(N, dtype=torch.bool); r2[6] = False
        channels = {"mox:R1": torch.ones(N, dtype=torch.bool), "mox:R2": r2, "bme688_h": torch.ones(N, dtype=torch.bool)}
        changed_mask = build_q40_aggregate_attestation(make_identity(), (replace(phases3[0], channel_validity=channels), phases3[1], phases3[2]), make_governance())
        self.assertTrue(changed_mask.annotation_consistent, changed_mask.reason_codes)
        self.assertNotEqual(base.aggregate_digest, changed_mask.attestation.aggregate_digest)

    def test_digest_changes_after_adjudication_evidence_change(self) -> None:
        phases = tuple(make_phase(phase, review=adjudicated_review(phase)) for phase in ("purge", "analyte", "air"))
        base = build_q40_aggregate_attestation(make_identity(), phases, make_governance())
        self.assertTrue(base.annotation_consistent, base.reason_codes)
        altered = []
        for phase in phases:
            record = phase.review.adjudication
            assert record is not None
            altered.append(replace(phase, review=replace(phase.review, adjudication=replace(record, rationale="alternative synthetic rationale"))))
        changed = build_q40_aggregate_attestation(make_identity(), tuple(altered), make_governance())
        self.assertTrue(changed.annotation_consistent, changed.reason_codes)
        self.assertNotEqual(base.attestation.aggregate_digest, changed.attestation.aggregate_digest)

    def test_channel_validity_tamper_and_unauthorized_reviewer(self) -> None:
        att = valid_attestation()
        phase = att.phases[0]
        changed = []
        for name, mask in phase.channel_eligibility_masks:
            updated = mask.clone()
            if name == "mox:R1":
                updated[4] = False
            changed.append((name, updated))
        bad_phase = replace(phase, channel_eligibility_masks=tuple(changed))
        result = validate_q40_aggregate_attestation(replace(att, phases=(bad_phase, att.phases[1], att.phases[2])))
        self.assertIn(CHANNEL_VALIDITY_MISMATCH, result.reason_codes)
        missing_gov = make_governance(reviewers=("rev-a",))
        unauthorized = build_q40_aggregate_attestation(make_identity(), make_phases(), missing_gov)
        self.assertIn("REVIEWER_NOT_AUTHORIZED", unauthorized.reason_codes)

    def test_legacy_builder_remains_unverified(self) -> None:
        from src.torch_native.phase_residual_builder import Q40_EVENT_MASK_STATUS
        built = build_result()
        self.assertEqual(Q40_EVENT_MASK_STATUS, "Q40_UNVERIFIED")
        self.assertFalse(built.target_feature_eligible)
        self.assertTrue(built.q40_event_mask_status == "Q40_UNVERIFIED")

    def test_foreign_attestation_cannot_enter_opt_in_boundary(self) -> None:
        att = valid_attestation()
        foreign = build_result(path="Pack_2/raw/synthetic.csv")
        result = build_q40_eligible_phase_residual_sample(foreign, att)
        self.assertIn(SOURCE_PATH_MISMATCH, result.reason_codes)
        self.assertFalse(result.annotation_consistent)

    def test_tampered_digest_and_tampered_phase_are_rejected(self) -> None:
        att = valid_attestation()
        tampered = replace(att, aggregate_digest="0" * 64)
        result = validate_q40_aggregate_attestation(tampered)
        self.assertIn(AGGREGATE_DIGEST_MISMATCH, result.reason_codes)
        phase = att.phases[0]
        bad_phase = replace(phase, temperature_eligibility_mask=torch.zeros(N, dtype=torch.bool))
        tampered_phase = replace(att, phases=(bad_phase, att.phases[1], att.phases[2]))
        result = validate_q40_aggregate_attestation(tampered_phase)
        self.assertFalse(result.annotation_consistent)
        self.assertIn("INVALID_PHASE_INPUT", result.reason_codes)

    def test_phase_input_rederivation(self) -> None:
        att = valid_attestation()
        phases = make_phases()
        self.assertEqual(validate_q40_aggregate_attestation(att, phase_inputs=phases).reason_codes, ())
        modified = tuple(replace(phase, service_zone_mask=torch.tensor([False] + [True] * 3 + [False] * 13 + [True] * 3, dtype=torch.bool)) for phase in phases)
        result = validate_q40_aggregate_attestation(att, phase_inputs=modified)
        self.assertFalse(result.annotation_consistent)
        self.assertTrue(ATTESTATION_INPUT_MISMATCH in result.reason_codes or SERVICE_ZONE_NOT_EXCLUDED in result.reason_codes)
        r2 = torch.ones(N, dtype=torch.bool); r2[6] = False
        channels = {"mox:R1": torch.ones(N, dtype=torch.bool), "mox:R2": r2, "bme688_h": torch.ones(N, dtype=torch.bool)}
        valid_but_different = tuple(replace(phase, channel_validity=channels) for phase in phases)
        mismatch = validate_q40_aggregate_attestation(att, phase_inputs=valid_but_different)
        self.assertFalse(mismatch.annotation_consistent)
        self.assertIn(ATTESTATION_INPUT_MISMATCH, mismatch.reason_codes)

    def test_opt_in_phase_residual_boundary(self) -> None:
        att = valid_attestation()
        result = build_q40_eligible_phase_residual_sample(build_result(), att)
        self.assertTrue(result.annotation_consistent, result.reason_codes)
        self.assertIsNotNone(result.attested_sample)
        self.assertFalse(result.target_feature_eligible)
        self.assertFalse(result.attested_sample.target_feature_eligible)
        self.assertEqual(result.attested_sample.q40_status, Q40_STATUS_ANNOTATION_CONSISTENT)
        not_ready = build_q40_eligible_phase_residual_sample(build_result(ready=False), att)
        self.assertIn(PHASE_RESIDUAL_BUILD_NOT_READY, not_ready.reason_codes)
        wrong_path = build_q40_eligible_phase_residual_sample(build_result(path="Pack_1/raw/other.csv"), att)
        self.assertIn(SOURCE_PATH_MISMATCH, wrong_path.reason_codes)
        tampered = replace(att, aggregate_digest="0" * 64)
        bad_att = build_q40_eligible_phase_residual_sample(build_result(), tampered)
        self.assertIn(AGGREGATE_DIGEST_MISMATCH, bad_att.reason_codes)
        bad_tensor = build_result()
        bad_tensor = replace(bad_tensor, residual_features=torch.full((3, 2, 17, 100), float("nan")))
        bad = build_q40_eligible_phase_residual_sample(bad_tensor, att)
        self.assertIn(PHASE_RESIDUAL_TENSOR_INVALID, bad.reason_codes)


if __name__ == "__main__":
    unittest.main()
