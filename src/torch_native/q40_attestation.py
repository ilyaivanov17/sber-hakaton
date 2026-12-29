"""W0078 — provenance-bound Q40 aggregate attestation for Phase-Residual input.

This module composes the existing W0048/W0049 annotation/review/adjudication
validators with the W0074 V-sweep/service/channel-mask primitives. It is a
fail-closed software contract only: it cannot authenticate reviewers, create
real annotations, read raw sensor files, prove real-world event truth, or
close W0036/H1. Synthetic-fixture validity is not real-data Q40 validity.

Public result semantics:
- ``Q40_UNVERIFIED``: evidence incomplete/inconsistent; no attestation returned.
- ``Q40_ANNOTATION_CONSISTENT``: all supplied evidence and masks are internally
  consistent for this exact synthetic/authorized record. This is NOT official
  Q40 approval and NOT permission for Target/competition use.
- ``Q40_POLICY_VALIDATED`` is reserved for a future project-level gate and is
  never emitted here.

``target_feature_eligible`` is always False in this module: project-level
policy validation and an authorized independent evaluation path are separate
external decisions. A Phase-Residual opt-in boundary may accept only an
annotation-consistent aggregate plus matching builder output.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

import torch

from src.torch_native.q40_annotation_review import (
    Q40AdjudicationRecord,
    Q40AnnotationAgreementResult,
    Q40AnnotationLabelView,
    Q40AnnotationSet,
    compare_q40_annotation_sets,
    q40_adjudication_record_sha256,
    q40_annotation_label_view,
    q40_annotation_set_sha256,
    validate_q40_adjudication_record,
)
from src.torch_native.q40_eligibility import (
    Q40EventInterval,
    Q40EventKind,
    validate_q40_leg,
)
from src.torch_native.q40_protocol import ALLOWED_SEGMENTS, build_v_sweep_mask

PHASE_ORDER = ("purge", "analyte", "air")

Q40_STATUS_UNVERIFIED = "Q40_UNVERIFIED"
Q40_STATUS_ANNOTATION_CONSISTENT = "Q40_ANNOTATION_CONSISTENT"
Q40_STATUS_POLICY_VALIDATED = "Q40_POLICY_VALIDATED"  # reserved; never emitted

Q40_POLICY_VERSION = "q40_policy_v1"
Q40_VALIDATOR_VERSION = "w0078_q40_aggregate_attestation_v1"
Q40_AGGREGATE_SCHEMA_VERSION = 1
Q40_CONTRACT_VERSION = "q40_phase_residual_contract_v1"
Q40_FEATURE_CONTRACT_VERSION = "phase_residual_three_block_v1"
Q40_RAW_SCHEMA_VERSION = "mox_raw_csv_v1"

# Fail-closed reason codes. A result may carry more than one; order is stable.
RAW_FILE_HASH_MISMATCH = "RAW_FILE_HASH_MISMATCH"
TIMESTAMP_AXIS_MISMATCH = "TIMESTAMP_AXIS_MISMATCH"
MISSING_PHASE = "MISSING_PHASE"
DUPLICATE_PHASE = "DUPLICATE_PHASE"
UNKNOWN_PHASE = "UNKNOWN_PHASE"
PHASE_ORDER_MISMATCH = "PHASE_ORDER_MISMATCH"
REVIEWER_ID_COLLISION = "REVIEWER_ID_COLLISION"
REVIEW_NOT_REVIEWED = "REVIEW_NOT_REVIEWED"
REVIEW_INCOMPLETE = "REVIEW_INCOMPLETE"
ANNOTATION_COVERAGE_GAP = "ANNOTATION_COVERAGE_GAP"
ANNOTATION_OVERLAP = "ANNOTATION_OVERLAP"
UNRESOLVED_ADJUDICATION = "UNRESOLVED_ADJUDICATION"
ADJUDICATION_HASH_MISMATCH = "ADJUDICATION_HASH_MISMATCH"
ADJUDICATOR_ID_COLLISION = "ADJUDICATOR_ID_COLLISION"
ADJUDICATION_INVALID = "ADJUDICATION_INVALID"
SERVICE_ZONE_NOT_EXCLUDED = "SERVICE_ZONE_NOT_EXCLUDED"
SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION = "SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION"
CHANNEL_VALIDITY_MISMATCH = "CHANNEL_VALIDITY_MISMATCH"
PHASE_GRID_MISMATCH = "PHASE_GRID_MISMATCH"
AGGREGATE_DIGEST_MISMATCH = "AGGREGATE_DIGEST_MISMATCH"
ATTESTATION_INPUT_MISMATCH = "ATTESTATION_INPUT_MISMATCH"
GOVERNANCE_EVIDENCE_MISSING = "GOVERNANCE_EVIDENCE_MISSING"
GOVERNANCE_EVIDENCE_INVALID = "GOVERNANCE_EVIDENCE_INVALID"
REVIEWER_NOT_AUTHORIZED = "REVIEWER_NOT_AUTHORIZED"
ADJUDICATOR_NOT_AUTHORIZED = "ADJUDICATOR_NOT_AUTHORIZED"
INVALID_EXTREMA = "INVALID_EXTREMA"
EXTREMA_ANNOTATION_MISMATCH = "EXTREMA_ANNOTATION_MISMATCH"
V_SWEEP_LEG_INVALID = "V_SWEEP_LEG_INVALID"
ANNOTATION_IDENTITY_MISMATCH = "ANNOTATION_IDENTITY_MISMATCH"
PATH_TRAVERSAL = "PATH_TRAVERSAL"
POLICY_VERSION_MISMATCH = "POLICY_VERSION_MISMATCH"
CONTRACT_VERSION_MISMATCH = "CONTRACT_VERSION_MISMATCH"
RAW_SCHEMA_VERSION_MISMATCH = "RAW_SCHEMA_VERSION_MISMATCH"
INVALID_CHANNEL_MASKS = "INVALID_CHANNEL_MASKS"
NO_ELIGIBLE_SUPPORT = "NO_ELIGIBLE_SUPPORT"
INVALID_PHASE_INPUT = "INVALID_PHASE_INPUT"
ANNOTATION_REVIEW_INVALID = "ANNOTATION_REVIEW_INVALID"
PACK_MISMATCH = "PACK_MISMATCH"
SENSOR_MISMATCH = "SENSOR_MISMATCH"
MEASUREMENT_ID_MISMATCH = "MEASUREMENT_ID_MISMATCH"
ATTESTATION_SCHEMA_MISMATCH = "ATTESTATION_SCHEMA_MISMATCH"
PHASE_RESIDUAL_BUILD_NOT_READY = "PHASE_RESIDUAL_BUILD_NOT_READY"
PHASE_RESIDUAL_TENSOR_INVALID = "PHASE_RESIDUAL_TENSOR_INVALID"
SOURCE_PATH_MISMATCH = "SOURCE_PATH_MISMATCH"


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(payload: object) -> str:
    return _sha256_text(_canonical_json(payload))


def _sha256_tensor(tensor: torch.Tensor, *, tag: str) -> str:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("digest input must be a torch.Tensor.")
    value = tensor.detach().cpu().contiguous()
    header = f"q40_digest_v1|{tag}|{value.dtype}|{tuple(value.shape)}|".encode("utf-8")
    # Torch-only canonical payload: the runtime package must not use NumPy bridges.
    values = [int(item) for item in value.reshape(-1).tolist()] if value.dtype is torch.bool else value.reshape(-1).tolist()
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=False, allow_nan=True).encode("utf-8")
    return hashlib.sha256(header + payload).hexdigest()


def q40_tensor_sha256(tensor: torch.Tensor, *, tag: str) -> str:
    """Public version of the deterministic tensor/mask digest helper."""
    return _sha256_tensor(tensor, tag=tag)


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _reason_list(reasons: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            ordered.append(reason)
    return tuple(ordered)


def q40_timestamp_axis_sha256(timestamps_ms: torch.Tensor) -> str:
    """Deterministic digest of one exact float Timestamp axis (milliseconds)."""
    if not isinstance(timestamps_ms, torch.Tensor):
        raise TypeError("timestamps_ms must be a torch.Tensor.")
    if timestamps_ms.ndim != 1 or not timestamps_ms.dtype.is_floating_point:
        raise ValueError("timestamps_ms must be a 1D floating-point tensor.")
    return _sha256_tensor(timestamps_ms, tag="q40_timestamp_axis_ms")


def q40_temperature_grid_sha256(grid_c: Sequence[float]) -> str:
    """Deterministic digest of the declared common temperature grid."""
    values = [float(value) for value in grid_c]
    return _sha256_json({"grid_c": values, "unit": "C"})


def q40_combined_timestamp_axis_sha256(
    phase_timestamps_ms: Mapping[str, torch.Tensor],
) -> str:
    """Canonical combined digest of all three phase-local Timestamp axes."""
    if set(phase_timestamps_ms) != set(PHASE_ORDER):
        raise ValueError("phase_timestamps_ms must contain exactly purge, analyte and air.")
    return _sha256_json(
        {
            "phase_order": list(PHASE_ORDER),
            "phase_timestamp_sha256": {
                phase: q40_timestamp_axis_sha256(phase_timestamps_ms[phase])
                for phase in PHASE_ORDER
            },
        }
    )


def _channel_mask_payload(channel_masks: Mapping[str, torch.Tensor]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for name in sorted(channel_masks):
        payload[name] = _sha256_tensor(channel_masks[name], tag="q40_channel_mask")
    return {"channels": payload, "count": len(payload)}


def q40_channel_mask_sha256(channel_masks: Mapping[str, torch.Tensor]) -> str:
    """Digest of a named per-channel mask mapping (names and exact mask bytes)."""
    return _sha256_json(_channel_mask_payload(channel_masks))


def _path_reason(raw_path: str, *, allowed_root: str | Path | None, allow_empty: bool = False) -> str | None:
    """Validate a canonical relative path; never read or resolve symlinks."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return INVALID_PHASE_INPUT if not allow_empty else PATH_TRAVERSAL
    if "\x00" in raw_path:
        return PATH_TRAVERSAL
    normalized = raw_path.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        return PATH_TRAVERSAL
    parts = PurePosixPath(normalized).parts
    if not parts or any(part in {"..", "."} for part in parts):
        return PATH_TRAVERSAL
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        target = (root / Path(*parts)).resolve(strict=False)
        try:
            target.relative_to(root)
        except ValueError:
            return PATH_TRAVERSAL
    return None


@dataclass(frozen=True)
class Q40FileIdentity:
    """Immutable identity of one raw Pack/sensor/measurement file."""

    schema_version: int
    pack: str
    measurement_id: str
    sensor: str
    raw_file_relative_path: str
    raw_file_sha256: str
    timestamp_axis_sha256: str
    timestamp_unit: str = "ms"
    raw_schema_version: str = Q40_RAW_SCHEMA_VERSION
    q40_policy_version: str = Q40_POLICY_VERSION
    contract_version: str = Q40_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Q40 file identity schema_version must be 1.")
        for name in ("pack", "measurement_id", "raw_file_relative_path"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if self.sensor not in {"A", "B"}:
            raise ValueError("sensor must be 'A' or 'B'.")
        if self.timestamp_unit != "ms":
            raise ValueError("timestamp_unit must be 'ms'.")
        for name in ("raw_file_sha256", "timestamp_axis_sha256"):
            if not _is_hex64(getattr(self, name)):
                raise ValueError(f"{name} must be a 64-character SHA-256 hex digest.")
        for name in ("raw_schema_version", "q40_policy_version", "contract_version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string.")


@dataclass(frozen=True)
class Q40GovernanceEvidence:
    """External review-authority registry reference; never self-authenticating.

    The attestation verifies that reviewer/adjudicator IDs are listed in this
    supplied registry and that its structure/hash fields are well-formed. It
    cannot prove that the registry or people are genuine. Synthetic fixtures
    must not be presented as real governance evidence.
    """

    schema_version: int
    policy_version: str
    registry_id: str
    registry_relative_path: str
    registry_sha256: str
    authorized_reviewers: tuple[str, ...]
    authorized_adjudicators: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Q40 governance schema_version must be 1.")
        for name in ("policy_version", "registry_id", "registry_relative_path"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if not _is_hex64(self.registry_sha256):
            raise ValueError("registry_sha256 must be a 64-character SHA-256 hex digest.")
        for name in ("authorized_reviewers", "authorized_adjudicators"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"{name} must be a tuple of non-empty strings.")
            if len({value.strip().casefold() for value in values}) != len(values):
                raise ValueError(f"{name} must contain unique IDs.")


Q40AdjudicationEvidence = Q40AdjudicationRecord


@dataclass(frozen=True)
class Q40ReviewEvidence:
    """Two independent source annotation manifests plus optional adjudication."""

    first: Q40AnnotationSet
    second: Q40AnnotationSet
    adjudication: Q40AdjudicationRecord | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.first, Q40AnnotationSet) or not isinstance(self.second, Q40AnnotationSet):
            raise TypeError("Q40ReviewEvidence requires two Q40AnnotationSet objects.")
        if self.adjudication is not None and not isinstance(self.adjudication, Q40AdjudicationRecord):
            raise TypeError("Q40ReviewEvidence.adjudication must be a Q40AdjudicationRecord or None.")


@dataclass(frozen=True)
class Q40PhaseInput:
    """One semantic phase's exact observed axis, masks and review evidence."""

    phase: str
    timestamps_ms: torch.Tensor
    temperatures_c: torch.Tensor
    service_zone_mask: torch.Tensor
    extrema_indices: tuple[int, int, int]
    channel_validity: Mapping[str, torch.Tensor]
    temperature_grid_c: tuple[float, ...]
    grid_policy_version: str
    review: Q40ReviewEvidence


@dataclass(frozen=True)
class Q40PhaseAttestation:
    """Provenance-bound attestation for one semantic phase."""

    phase: str
    policy_version: str
    timestamp_axis_sha256: str
    review_mode: str
    first_reviewer: str
    second_reviewer: str
    adjudicator_id: str | None
    final_annotation: Q40AnnotationSet
    review_evidence: Q40ReviewEvidence
    first_annotation_sha256: str
    second_annotation_sha256: str
    final_annotation_sha256: str
    adjudication_sha256: str | None
    extrema_indices: tuple[int, int, int]
    v_sweep_mask: torch.Tensor
    service_zone_mask: torch.Tensor
    temperature_eligibility_mask: torch.Tensor
    channel_validity_masks: tuple[tuple[str, torch.Tensor], ...]
    channel_eligibility_masks: tuple[tuple[str, torch.Tensor], ...]
    temperature_grid_c: tuple[float, ...]
    grid_policy_version: str
    v_sweep_mask_sha256: str
    service_zone_exclusion_sha256: str
    temperature_eligibility_sha256: str
    channel_validity_sha256: str
    channel_eligibility_sha256: str
    grid_sha256: str


@dataclass(frozen=True)
class Q40AggregateAttestation:
    """Three-phase aggregate; valid only as ``Q40_ANNOTATION_CONSISTENT``."""

    schema_version: int
    identity: Q40FileIdentity
    phases: tuple[Q40PhaseAttestation, ...]
    governance_evidence: Q40GovernanceEvidence
    governance_evidence_sha256: str
    q40_policy_version: str
    validator_version: str
    feature_contract_version: str
    aggregate_digest: str
    status: str = Q40_STATUS_ANNOTATION_CONSISTENT

    @property
    def target_feature_eligible(self) -> bool:
        """Always False: policy/independent-evaluation gate is external."""
        return False


@dataclass(frozen=True)
class Q40EligiblePhaseResidualSample:
    """Opt-in typed Phase-Residual sample accepted through a valid attestation."""

    identity: Q40FileIdentity
    attestation: Q40AggregateAttestation
    phase_curves: torch.Tensor
    phase_masks: torch.Tensor
    phase_temperature_masks: torch.Tensor
    residual_features: torch.Tensor
    residual_masks: torch.Tensor
    q40_status: str = Q40_STATUS_ANNOTATION_CONSISTENT
    target_feature_eligible: bool = False


@dataclass(frozen=True)
class Q40EligibilityResult:
    """Fail-closed result with detailed reasons and optional attestation."""

    status: str
    annotation_consistent: bool
    phase_residual_input_eligible: bool
    target_feature_eligible: bool
    reason_codes: tuple[str, ...]
    attestation: Q40AggregateAttestation | None = None
    attested_sample: Q40EligiblePhaseResidualSample | None = None
    identity: Q40FileIdentity | None = None

    @property
    def eligible(self) -> bool:
        return self.annotation_consistent and not self.reason_codes


def _failure(
    reasons: Sequence[str],
    *,
    identity: Q40FileIdentity | None = None,
    attestation: Q40AggregateAttestation | None = None,
) -> Q40EligibilityResult:
    return Q40EligibilityResult(
        status=Q40_STATUS_UNVERIFIED,
        annotation_consistent=False,
        phase_residual_input_eligible=False,
        target_feature_eligible=False,
        reason_codes=_reason_list(reasons),
        attestation=attestation,
        identity=identity,
    )


def _success(
    attestation: Q40AggregateAttestation,
    *,
    attributed_sample: Q40EligiblePhaseResidualSample | None = None,
    phase_residual_input_eligible: bool = True,
) -> Q40EligibilityResult:
    return Q40EligibilityResult(
        status=Q40_STATUS_ANNOTATION_CONSISTENT,
        annotation_consistent=True,
        phase_residual_input_eligible=phase_residual_input_eligible,
        target_feature_eligible=False,
        reason_codes=(),
        attestation=attestation,
        attested_sample=attributed_sample,
        identity=attestation.identity,
    )


def _governance_payload(governance: Q40GovernanceEvidence) -> dict[str, object]:
    return {
        "schema_version": governance.schema_version,
        "policy_version": governance.policy_version,
        "registry_id": governance.registry_id,
        "registry_relative_path": governance.registry_relative_path,
        "registry_sha256": governance.registry_sha256.lower(),
        "authorized_reviewers": list(governance.authorized_reviewers),
        "authorized_adjudicators": list(governance.authorized_adjudicators),
    }


def q40_governance_evidence_sha256(governance: Q40GovernanceEvidence) -> str:
    if not isinstance(governance, Q40GovernanceEvidence):
        raise TypeError("governance must be Q40GovernanceEvidence.")
    return _sha256_json(_governance_payload(governance))


def _validate_governance(
    governance: Q40GovernanceEvidence | None,
    *,
    reviewer_ids: Sequence[str],
    adjudicator_id: str | None,
    allowed_root: str | Path | None,
) -> tuple[Q40GovernanceEvidence | None, str | None, list[str]]:
    reasons: list[str] = []
    if governance is None:
        return None, None, [GOVERNANCE_EVIDENCE_MISSING]
    if not isinstance(governance, Q40GovernanceEvidence):
        return None, None, [GOVERNANCE_EVIDENCE_INVALID]
    if governance.policy_version != Q40_POLICY_VERSION:
        reasons.append(GOVERNANCE_EVIDENCE_INVALID)
    path_reason = _path_reason(governance.registry_relative_path, allowed_root=allowed_root)
    if path_reason:
        reasons.append(PATH_TRAVERSAL if path_reason == PATH_TRAVERSAL else GOVERNANCE_EVIDENCE_INVALID)
    reviewers = {value.strip().casefold() for value in governance.authorized_reviewers}
    adjudicators = {value.strip().casefold() for value in governance.authorized_adjudicators}
    for reviewer in reviewer_ids:
        if reviewer.strip().casefold() not in reviewers:
            reasons.append(REVIEWER_NOT_AUTHORIZED)
    if adjudicator_id is not None and adjudicator_id.strip().casefold() not in adjudicators:
        reasons.append(ADJUDICATOR_NOT_AUTHORIZED)
    digest = q40_governance_evidence_sha256(governance)
    return governance, digest, reasons


def _annotation_identity_reasons(
    annotation: Q40AnnotationSet,
    identity: Q40FileIdentity,
    phase: str,
) -> list[str]:
    reasons: list[str] = []
    if annotation.raw_file_sha256.lower() != identity.raw_file_sha256.lower():
        reasons.append(RAW_FILE_HASH_MISMATCH)
    if (
        annotation.pack != identity.pack
        or annotation.sensor != identity.sensor
        or annotation.measurement_id != identity.measurement_id
        or annotation.phase != phase
    ):
        reasons.append(ANNOTATION_IDENTITY_MISMATCH)
    return reasons


def _annotation_review_flags(annotation: Q40AnnotationSet) -> list[str]:
    reasons: list[str] = []
    if not annotation.reviewed:
        reasons.append(REVIEW_NOT_REVIEWED)
    if not annotation.complete:
        reasons.append(REVIEW_INCOMPLETE)
    return reasons


def _annotation_has_ambiguous(annotation: Q40AnnotationSet) -> bool:
    return any(interval.kind is Q40EventKind.AMBIGUOUS_BOUNDARY for interval in annotation.intervals)


def _map_review_exception(exc: Exception, *, context: str) -> list[str]:
    text = str(exc)
    if "distinct reviewer IDs" in text:
        return [REVIEWER_ID_COLLISION]
    if "Adjudicator must be independent" in text:
        return [ADJUDICATOR_ID_COLLISION]
    if "SHA-256 mismatch" in text:
        return [ADJUDICATION_HASH_MISMATCH]
    if "different raw-file identity" in text:
        return [ANNOTATION_IDENTITY_MISMATCH]
    if "decision" in text:
        return [UNRESOLVED_ADJUDICATION]
    if "identity" in text.lower():
        return [ANNOTATION_IDENTITY_MISMATCH]
    if "timestamp" in text.lower() or "boundary" in text.lower():
        return [TIMESTAMP_AXIS_MISMATCH]
    return [ANNOTATION_REVIEW_INVALID if context == "compare" else ADJUDICATION_INVALID]


def _resolve_review(
    *,
    phase: str,
    timestamps_ms: torch.Tensor,
    review: Q40ReviewEvidence,
    identity: Q40FileIdentity,
    governance: Q40GovernanceEvidence | None,
    allowed_root: str | Path | None,
) -> tuple[Q40PhaseAttestation | None, list[str]]:
    reasons: list[str] = []
    if not isinstance(review, Q40ReviewEvidence):
        return None, [INVALID_PHASE_INPUT]
    first, second = review.first, review.second
    reasons.extend(_annotation_identity_reasons(first, identity, phase))
    reasons.extend(_annotation_identity_reasons(second, identity, phase))
    reasons.extend(_annotation_review_flags(first))
    reasons.extend(_annotation_review_flags(second))
    if first.reviewed_by.strip().casefold() == second.reviewed_by.strip().casefold():
        reasons.append(REVIEWER_ID_COLLISION)
    reviewer_ids = (first.reviewed_by.strip(), second.reviewed_by.strip())
    adjudicator_id: str | None = None
    if review.adjudication is not None:
        adjudicator_id = review.adjudication.adjudicator_id.strip() if isinstance(review.adjudication.adjudicator_id, str) else ""
        if adjudicator_id.casefold() in {value.casefold() for value in reviewer_ids}:
            reasons.append(ADJUDICATOR_ID_COLLISION)
    _, _, governance_reasons = _validate_governance(
        governance, reviewer_ids=reviewer_ids, adjudicator_id=adjudicator_id, allowed_root=allowed_root
    )
    reasons.extend(governance_reasons)
    if reasons:
        return None, reasons

    try:
        agreement: Q40AnnotationAgreementResult = compare_q40_annotation_sets(timestamps_ms, first, second)
    except (TypeError, ValueError) as exc:
        return None, _map_review_exception(exc, context="compare")

    if agreement.first_gap_samples or agreement.second_gap_samples:
        reasons.append(ANNOTATION_COVERAGE_GAP)
    if agreement.first_overlap_samples or agreement.second_overlap_samples:
        reasons.append(ANNOTATION_OVERLAP)

    if agreement.unanimous:
        if review.adjudication is not None:
            reasons.append(ADJUDICATION_INVALID)
        final_annotation = first
        review_mode = "unanimous"
        adjudication_hash = None
    else:
        if review.adjudication is None:
            reasons.append(UNRESOLVED_ADJUDICATION)
            return None, reasons
        record = review.adjudication
        final = record.final_annotation
        if record.decision != "resolved":
            reasons.append(UNRESOLVED_ADJUDICATION)
        if final.reviewed_by.strip().casefold() != record.adjudicator_id.strip().casefold():
            reasons.append(ADJUDICATION_INVALID)
        reasons.extend(_annotation_identity_reasons(final, identity, phase))
        reasons.extend(_annotation_review_flags(final))
        if _annotation_has_ambiguous(final):
            reasons.append(UNRESOLVED_ADJUDICATION)
        if record.first_annotation_sha256.lower() != q40_annotation_set_sha256(first):
            reasons.append(ADJUDICATION_HASH_MISMATCH)
        if record.second_annotation_sha256.lower() != q40_annotation_set_sha256(second):
            reasons.append(ADJUDICATION_HASH_MISMATCH)
        try:
            validate_q40_adjudication_record(record, first, second)
        except (TypeError, ValueError) as exc:
            reasons.extend(_map_review_exception(exc, context="adjudication"))
        if reasons:
            return None, reasons
        final_annotation = final
        review_mode = "adjudicated"
        adjudication_hash = q40_adjudication_record_sha256(record)

    if _annotation_has_ambiguous(final_annotation):
        reasons.append(UNRESOLVED_ADJUDICATION)
    if not final_annotation.reviewed:
        reasons.append(REVIEW_NOT_REVIEWED)
    if not final_annotation.complete:
        reasons.append(REVIEW_INCOMPLETE)
    if final_annotation.raw_file_sha256.lower() != identity.raw_file_sha256.lower():
        reasons.append(RAW_FILE_HASH_MISMATCH)
    if (
        final_annotation.pack != identity.pack
        or final_annotation.sensor != identity.sensor
        or final_annotation.measurement_id != identity.measurement_id
        or final_annotation.phase != phase
    ):
        reasons.append(ANNOTATION_IDENTITY_MISMATCH)
    if reasons:
        return None, reasons

    final_hash = q40_annotation_set_sha256(final_annotation)
    return (
        Q40PhaseAttestation(
            phase=phase,
            policy_version=Q40_POLICY_VERSION,
            timestamp_axis_sha256=q40_timestamp_axis_sha256(timestamps_ms),
            review_mode=review_mode,
            first_reviewer=first.reviewed_by.strip(),
            second_reviewer=second.reviewed_by.strip(),
            adjudicator_id=adjudicator_id,
            final_annotation=final_annotation,
            review_evidence=review,
            first_annotation_sha256=q40_annotation_set_sha256(first),
            second_annotation_sha256=q40_annotation_set_sha256(second),
            final_annotation_sha256=final_hash,
            adjudication_sha256=adjudication_hash,
            extrema_indices=(-1, -1, -1),
            v_sweep_mask=torch.zeros(0, dtype=torch.bool),
            service_zone_mask=torch.zeros(0, dtype=torch.bool),
            temperature_eligibility_mask=torch.zeros(0, dtype=torch.bool),
            channel_validity_masks=(),
            channel_eligibility_masks=(),
            temperature_grid_c=(),
            grid_policy_version="",
            v_sweep_mask_sha256="",
            service_zone_exclusion_sha256="",
            temperature_eligibility_sha256="",
            channel_validity_sha256="",
            channel_eligibility_sha256="",
            grid_sha256="",
        ),
        reasons,
    )


def _sample_label_for_leg(label: str | None, direction: str) -> bool:
    if label is None:
        return False
    return label == f"informative_v_sweep:{direction}"


def _validate_leg_annotation(
    *,
    phase: str,
    timestamps_ms: torch.Tensor,
    temperatures_c: torch.Tensor,
    labels: tuple[str | None, ...],
    start: int,
    stop: int,
    direction: str,
    annotation_source: str,
) -> list[str]:
    """Run W0048 leg validation on one annotated sub-leg (indices [start, stop))."""
    if stop - start < 2:
        return [V_SWEEP_LEG_INVALID]
    leg_t = timestamps_ms[start:stop]
    leg_temp = temperatures_c[start:stop]
    leg_labels = labels[start:stop]
    if any(not _sample_label_for_leg(label, direction) for label in leg_labels):
        return [V_SWEEP_LEG_INVALID]
    try:
        result = validate_q40_leg(
            leg_t,
            leg_temp,
            phase=phase,
            direction=direction,
            event_intervals=(
                Q40EventInterval(
                    start=0,
                    stop=stop - start,
                    kind=Q40EventKind.INFORMATIVE_V_SWEEP,
                    direction=direction,
                ),
            ),
            annotations_complete=True,
            annotation_source=annotation_source,
        )
    except (TypeError, ValueError):
        return [V_SWEEP_LEG_INVALID]
    return [] if result.structurally_eligible else [V_SWEEP_LEG_INVALID]


def _evaluate_phase(
    phase_input: Q40PhaseInput,
    *,
    phase: str,
    identity: Q40FileIdentity,
    governance: Q40GovernanceEvidence | None,
    allowed_root: str | Path | None,
) -> tuple[Q40PhaseAttestation | None, list[str]]:
    reasons: list[str] = []
    if not isinstance(phase_input, Q40PhaseInput):
        return None, [INVALID_PHASE_INPUT]
    if phase_input.phase != phase:
        reasons.append(PHASE_ORDER_MISMATCH)
    timestamps = phase_input.timestamps_ms
    temperatures = phase_input.temperatures_c
    service = phase_input.service_zone_mask
    if not isinstance(timestamps, torch.Tensor) or timestamps.ndim != 1 or not timestamps.dtype.is_floating_point:
        return None, reasons + [TIMESTAMP_AXIS_MISMATCH]
    if not isinstance(temperatures, torch.Tensor) or temperatures.ndim != 1 or not temperatures.dtype.is_floating_point:
        return None, reasons + [INVALID_PHASE_INPUT]
    if timestamps.numel() == 0 or temperatures.numel() != timestamps.numel():
        return None, reasons + [TIMESTAMP_AXIS_MISMATCH]
    if not bool(torch.isfinite(timestamps).all().item()) or not bool(torch.isfinite(temperatures).all().item()):
        return None, reasons + [TIMESTAMP_AXIS_MISMATCH]
    if timestamps.numel() > 1 and not bool(((timestamps[1:] - timestamps[:-1]) > 0).all().item()):
        return None, reasons + [TIMESTAMP_AXIS_MISMATCH]
    if not isinstance(service, torch.Tensor) or service.dtype is not torch.bool or service.ndim != 1 or service.numel() != timestamps.numel():
        reasons.append(INVALID_PHASE_INPUT)
        return None, reasons

    phase_att, review_reasons = _resolve_review(
        phase=phase,
        timestamps_ms=timestamps,
        review=phase_input.review,
        identity=identity,
        governance=governance,
        allowed_root=allowed_root,
    )
    reasons.extend(review_reasons)
    if phase_att is None:
        return None, reasons

    try:
        labels_view: Q40AnnotationLabelView = q40_annotation_label_view(timestamps, phase_att.final_annotation)
    except (TypeError, ValueError):
        return None, reasons + [ANNOTATION_COVERAGE_GAP]
    if labels_view.gap_samples:
        reasons.append(ANNOTATION_COVERAGE_GAP)
    if labels_view.overlap_samples:
        reasons.append(ANNOTATION_OVERLAP)
    labels = labels_view.labels
    if any(label is None for label in labels):
        reasons.append(ANNOTATION_COVERAGE_GAP)
        return None, reasons

    extrema = phase_input.extrema_indices
    if (
        not isinstance(extrema, tuple)
        or len(extrema) != 3
        or any(isinstance(i, bool) or not isinstance(i, int) for i in extrema)
    ):
        return None, reasons + [INVALID_EXTREMA]
    n = int(timestamps.numel())
    p, m, q = extrema
    if not (0 <= p < m < q < n):
        return None, reasons + [INVALID_EXTREMA]

    # W0074 extrema/V-sweep primitive (caller supplies validated extrema).
    try:
        v_mask = torch.tensor(
            build_v_sweep_mask(
                temperatures.tolist(),
                peak_before_minimum_index=p,
                minimum_index=m,
                next_peak_index=q,
                service_zone_mask=service.tolist(),
            ),
            dtype=torch.bool,
        )
    except (TypeError, ValueError):
        return None, reasons + [INVALID_EXTREMA]
    if v_mask.numel() != n or not bool(v_mask.any().item()):
        return None, reasons + [INVALID_EXTREMA]

    # Extrema/annotation consistency: [p,q] is one informative V-sweep.
    if any(not (_sample_label_for_leg(labels[i], "cooling") or _sample_label_for_leg(labels[i], "heating")) for i in range(p, q + 1)):
        reasons.append(EXTREMA_ANNOTATION_MISMATCH)
    if any(_sample_label_for_leg(labels[i], "cooling") or _sample_label_for_leg(labels[i], "heating") for i in list(range(0, p)) + list(range(q + 1, n))):
        reasons.append(EXTREMA_ANNOTATION_MISMATCH)
    if labels[p] != "informative_v_sweep:cooling" or labels[q] != "informative_v_sweep:heating":
        reasons.append(EXTREMA_ANNOTATION_MISMATCH)
    if any(not _sample_label_for_leg(labels[i], "cooling") for i in range(p, m)):
        reasons.append(EXTREMA_ANNOTATION_MISMATCH)
    if any(not _sample_label_for_leg(labels[i], "heating") for i in range(m + 1, q + 1)):
        reasons.append(EXTREMA_ANNOTATION_MISMATCH)
    trough_label = labels[m]
    if trough_label == "informative_v_sweep:cooling":
        cooling_start, cooling_stop = p, m + 1
        heating_start, heating_stop = m + 1, q + 1
    elif trough_label == "informative_v_sweep:heating":
        cooling_start, cooling_stop = p, m
        heating_start, heating_stop = m, q + 1
    else:
        reasons.append(EXTREMA_ANNOTATION_MISMATCH)
        cooling_start = cooling_stop = heating_start = heating_stop = 0
    if reasons:
        return None, reasons

    # Service-zone mask must equal annotated exclusions and never cover valid
    # annotated informative samples. In this strict contract the whole [p,q]
    # interval is informative and all outside samples are service/excluded.
    expected_service = [not (p <= i <= q) for i in range(n)]
    supplied_service = [bool(value) for value in service.tolist()]
    if any(supplied_service[i] and expected_service[i] is False for i in range(n)):
        reasons.append(SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION)
    if any(expected_service[i] and not supplied_service[i] for i in range(n)):
        reasons.append(SERVICE_ZONE_NOT_EXCLUDED)
    temperature_eligibility = [bool(v_mask[i]) and not supplied_service[i] for i in range(n)]
    if any(temperature_eligibility[i] and supplied_service[i] for i in range(n)):
        reasons.append(SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION)

    reasons.extend(
        _validate_leg_annotation(
            phase=phase,
            timestamps_ms=timestamps,
            temperatures_c=temperatures,
            labels=labels,
            start=cooling_start,
            stop=cooling_stop,
            direction="cooling",
            annotation_source=phase_att.final_annotation.annotation_source,
        )
    )
    reasons.extend(
        _validate_leg_annotation(
            phase=phase,
            timestamps_ms=timestamps,
            temperatures_c=temperatures,
            labels=labels,
            start=heating_start,
            stop=heating_stop,
            direction="heating",
            annotation_source=phase_att.final_annotation.annotation_source,
        )
    )

    # Channel validity is independent of temperature eligibility.
    channel_inputs = phase_input.channel_validity
    if not isinstance(channel_inputs, Mapping) or not channel_inputs:
        reasons.append(INVALID_CHANNEL_MASKS)
        channel_inputs = {}
    canonical_validity: list[tuple[str, torch.Tensor]] = []
    for name in sorted(channel_inputs):
        mask = channel_inputs[name]
        if not isinstance(name, str) or not name.strip() or not isinstance(mask, torch.Tensor) or mask.dtype is not torch.bool or mask.ndim != 1 or mask.numel() != n:
            reasons.append(INVALID_CHANNEL_MASKS)
            continue
        canonical_validity.append((name, mask.clone()))
    if len({name for name, _ in canonical_validity}) != len(canonical_validity):
        reasons.append(INVALID_CHANNEL_MASKS)
    if not canonical_validity:
        reasons.append(INVALID_CHANNEL_MASKS)

    temp_mask = torch.tensor(temperature_eligibility, dtype=torch.bool)
    combined_masks: list[tuple[str, torch.Tensor]] = []
    for name, mask in canonical_validity:
        combined = temp_mask & mask
        combined_masks.append((name, combined))
    if combined_masks and not any(bool(mask.any().item()) for _, mask in combined_masks):
        reasons.append(NO_ELIGIBLE_SUPPORT)
    if not bool(temp_mask.any().item()):
        reasons.append(NO_ELIGIBLE_SUPPORT)

    grid = phase_input.temperature_grid_c
    if (
        not isinstance(grid, tuple)
        or len(grid) < 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in grid)
        or any(float(grid[i]) >= float(grid[i + 1]) for i in range(len(grid) - 1))
    ):
        reasons.append(PHASE_GRID_MISMATCH)
        grid = None
    if not isinstance(phase_input.grid_policy_version, str) or not phase_input.grid_policy_version.strip():
        reasons.append(PHASE_GRID_MISMATCH)
    if reasons:
        return None, reasons

    assert grid is not None
    v_sha = _sha256_tensor(v_mask, tag="q40_v_sweep_mask")
    service_sha = _sha256_tensor(service.to(torch.bool), tag="q40_service_zone_mask")
    temp_sha = _sha256_tensor(temp_mask, tag="q40_temperature_eligibility_mask")
    validity_map = {name: mask for name, mask in canonical_validity}
    eligibility_map = {name: mask for name, mask in combined_masks}
    channel_validity_sha = q40_channel_mask_sha256(validity_map)
    channel_eligibility_sha = q40_channel_mask_sha256(eligibility_map)
    grid_sha = q40_temperature_grid_sha256(grid)
    final_att = replace(
        phase_att,
        extrema_indices=(p, m, q),
        v_sweep_mask=v_mask,
        service_zone_mask=service.to(torch.bool).clone(),
        temperature_eligibility_mask=temp_mask,
        channel_validity_masks=tuple(canonical_validity),
        channel_eligibility_masks=tuple(combined_masks),
        temperature_grid_c=tuple(float(v) for v in grid),
        grid_policy_version=phase_input.grid_policy_version.strip(),
        v_sweep_mask_sha256=v_sha,
        service_zone_exclusion_sha256=service_sha,
        temperature_eligibility_sha256=temp_sha,
        channel_validity_sha256=channel_validity_sha,
        channel_eligibility_sha256=channel_eligibility_sha,
        grid_sha256=grid_sha,
    )
    return final_att, reasons


def _identity_payload(identity: Q40FileIdentity) -> dict[str, object]:
    return {
        "schema_version": identity.schema_version,
        "pack": identity.pack,
        "measurement_id": identity.measurement_id,
        "sensor": identity.sensor,
        "raw_file_relative_path": identity.raw_file_relative_path,
        "raw_file_sha256": identity.raw_file_sha256.lower(),
        "timestamp_axis_sha256": identity.timestamp_axis_sha256.lower(),
        "timestamp_unit": identity.timestamp_unit,
        "raw_schema_version": identity.raw_schema_version,
        "q40_policy_version": identity.q40_policy_version,
        "contract_version": identity.contract_version,
    }


def _phase_digest_payload(phase: Q40PhaseAttestation) -> dict[str, object]:
    return {
        "phase": phase.phase,
        "policy_version": phase.policy_version,
        "timestamp_axis_sha256": phase.timestamp_axis_sha256.lower(),
        "review_mode": phase.review_mode,
        "first_reviewer": phase.first_reviewer,
        "second_reviewer": phase.second_reviewer,
        "adjudicator_id": phase.adjudicator_id,
        "first_annotation_sha256": phase.first_annotation_sha256.lower(),
        "second_annotation_sha256": phase.second_annotation_sha256.lower(),
        "final_annotation_sha256": phase.final_annotation_sha256.lower(),
        "adjudication_sha256": (
            phase.adjudication_sha256.lower() if phase.adjudication_sha256 is not None else None
        ),
        "extrema_indices": list(phase.extrema_indices),
        "v_sweep_mask_sha256": phase.v_sweep_mask_sha256.lower(),
        "service_zone_exclusion_sha256": phase.service_zone_exclusion_sha256.lower(),
        "temperature_eligibility_sha256": phase.temperature_eligibility_sha256.lower(),
        "channel_validity_sha256": phase.channel_validity_sha256.lower(),
        "channel_eligibility_sha256": phase.channel_eligibility_sha256.lower(),
        "temperature_grid_sha256": phase.grid_sha256.lower(),
        "grid_policy_version": phase.grid_policy_version,
    }


def _aggregate_payload(attestation: Q40AggregateAttestation) -> dict[str, object]:
    return {
        "schema_version": attestation.schema_version,
        "identity": _identity_payload(attestation.identity),
        "phases": [_phase_digest_payload(phase) for phase in attestation.phases],
        "governance_evidence_sha256": attestation.governance_evidence_sha256.lower(),
        "q40_policy_version": attestation.q40_policy_version,
        "validator_version": attestation.validator_version,
        "feature_contract_version": attestation.feature_contract_version,
        "status": attestation.status,
    }


def q40_aggregate_canonical_json(attestation: Q40AggregateAttestation) -> str:
    """Deterministic JSON for an attestation (includes its aggregate digest)."""
    if not isinstance(attestation, Q40AggregateAttestation):
        raise TypeError("attestation must be Q40AggregateAttestation.")
    payload = _aggregate_payload(attestation)
    payload["aggregate_digest"] = attestation.aggregate_digest.lower()
    return _canonical_json(payload)


def compute_q40_aggregate_digest(attestation: Q40AggregateAttestation) -> str:
    """Recompute the digest from stable attestation fields only."""
    return _sha256_json(_aggregate_payload(attestation))


def _expected_identity_reasons(
    actual: Q40FileIdentity,
    expected: Q40FileIdentity | None,
) -> list[str]:
    if expected is None:
        return []
    if not isinstance(expected, Q40FileIdentity):
        return [INVALID_PHASE_INPUT]
    reasons: list[str] = []
    if actual.pack != expected.pack:
        reasons.append(PACK_MISMATCH)
    if actual.sensor != expected.sensor:
        reasons.append(SENSOR_MISMATCH)
    if actual.measurement_id != expected.measurement_id:
        reasons.append(MEASUREMENT_ID_MISMATCH)
    if actual.raw_file_sha256.lower() != expected.raw_file_sha256.lower():
        reasons.append(RAW_FILE_HASH_MISMATCH)
    if actual.timestamp_axis_sha256.lower() != expected.timestamp_axis_sha256.lower():
        reasons.append(TIMESTAMP_AXIS_MISMATCH)
    if actual.raw_file_relative_path != expected.raw_file_relative_path:
        reasons.append(PATH_TRAVERSAL)
    return reasons


def build_q40_aggregate_attestation(
    identity: Q40FileIdentity,
    phases: Sequence[Q40PhaseInput],
    governance_evidence: Q40GovernanceEvidence | None,
    *,
    allowed_root: str | Path | None = None,
) -> Q40EligibilityResult:
    """Build a fail-closed three-phase aggregate attestation.

    No raw file is read. All evidence must be supplied; missing/ambiguous
    evidence returns Q40_UNVERIFIED with reason codes and no attestation.
    """
    reasons: list[str] = []
    if not isinstance(identity, Q40FileIdentity):
        return _failure([INVALID_PHASE_INPUT])
    if identity.schema_version != 1:
        reasons.append(ATTESTATION_SCHEMA_MISMATCH)
    if identity.q40_policy_version != Q40_POLICY_VERSION:
        reasons.append(POLICY_VERSION_MISMATCH)
    if identity.contract_version != Q40_CONTRACT_VERSION:
        reasons.append(CONTRACT_VERSION_MISMATCH)
    if identity.raw_schema_version != Q40_RAW_SCHEMA_VERSION:
        reasons.append(RAW_SCHEMA_VERSION_MISMATCH)
    path_reason = _path_reason(identity.raw_file_relative_path, allowed_root=allowed_root)
    if path_reason:
        reasons.append(PATH_TRAVERSAL if path_reason == PATH_TRAVERSAL else INVALID_PHASE_INPUT)
    if not isinstance(governance_evidence, Q40GovernanceEvidence):
        reasons.append(GOVERNANCE_EVIDENCE_MISSING)
    if not isinstance(phases, Sequence) or isinstance(phases, (str, bytes)):
        return _failure(reasons + [INVALID_PHASE_INPUT], identity=identity)
    phase_list = list(phases)
    names = [phase.phase if isinstance(phase, Q40PhaseInput) and isinstance(phase.phase, str) else None for phase in phase_list]
    if any(name is None or name not in PHASE_ORDER for name in names):
        reasons.append(UNKNOWN_PHASE)
    if len(names) != 3 or set(names) != set(PHASE_ORDER):
        reasons.append(MISSING_PHASE if len(names) < 3 or not set(PHASE_ORDER).issubset(set(names)) else PHASE_ORDER_MISMATCH)
    for name in set(names):
        if name is not None and names.count(name) > 1:
            reasons.append(DUPLICATE_PHASE)
    if len(names) == 3 and set(names) == set(PHASE_ORDER) and names != list(PHASE_ORDER):
        reasons.append(PHASE_ORDER_MISMATCH)
    by_name: dict[str, Q40PhaseInput] = {}
    for phase in phase_list:
        if isinstance(phase, Q40PhaseInput) and isinstance(phase.phase, str):
            by_name.setdefault(phase.phase, phase)

    # Combined Timestamp-axis identity and common temperature grid.
    timestamp_axes: dict[str, torch.Tensor] = {}
    for name in PHASE_ORDER:
        phase = by_name.get(name)
        if phase is None:
            continue
        timestamps = phase.timestamps_ms
        if isinstance(timestamps, torch.Tensor) and timestamps.ndim == 1 and timestamps.dtype.is_floating_point and timestamps.numel() > 0 and bool(torch.isfinite(timestamps).all().item()) and (timestamps.numel() == 1 or bool(((timestamps[1:] - timestamps[:-1]) > 0).all().item())):
            timestamp_axes[name] = timestamps
    if len(timestamp_axes) == 3:
        combined = q40_combined_timestamp_axis_sha256(timestamp_axes)
        if combined != identity.timestamp_axis_sha256.lower():
            reasons.append(TIMESTAMP_AXIS_MISMATCH)
    grids = {name: by_name[name].temperature_grid_c for name in PHASE_ORDER if name in by_name}
    grid_policy = {name: by_name[name].grid_policy_version for name in PHASE_ORDER if name in by_name}
    if len(grids) == 3:
        first_grid = grids[PHASE_ORDER[0]]
        if (
            any(grids[name] != first_grid for name in PHASE_ORDER)
            or any(grid_policy[name] != grid_policy[PHASE_ORDER[0]] for name in PHASE_ORDER)
            or not isinstance(first_grid, tuple)
            or len(first_grid) < 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in first_grid)
            or any(float(first_grid[i]) >= float(first_grid[i + 1]) for i in range(len(first_grid) - 1))
            or not isinstance(grid_policy[PHASE_ORDER[0]], str)
            or not grid_policy[PHASE_ORDER[0]].strip()
        ):
            reasons.append(PHASE_GRID_MISMATCH)

    phase_attestations: list[Q40PhaseAttestation] = []
    for name in PHASE_ORDER:
        phase = by_name.get(name)
        if phase is None:
            continue
        att, phase_reasons = _evaluate_phase(phase, phase=name, identity=identity, governance=governance_evidence, allowed_root=allowed_root)
        reasons.extend(phase_reasons)
        if att is not None:
            phase_attestations.append(att)
    if reasons:
        return _failure(reasons, identity=identity)

    assert isinstance(governance_evidence, Q40GovernanceEvidence)
    governance_sha = q40_governance_evidence_sha256(governance_evidence)
    ordered = tuple(sorted(phase_attestations, key=lambda item: PHASE_ORDER.index(item.phase)))
    # Build the digest from a temporary attestation; aggregate_digest is not in the payload.
    placeholder = Q40AggregateAttestation(
        schema_version=Q40_AGGREGATE_SCHEMA_VERSION,
        identity=identity,
        phases=ordered,
        governance_evidence=governance_evidence,
        governance_evidence_sha256=governance_sha,
        q40_policy_version=Q40_POLICY_VERSION,
        validator_version=Q40_VALIDATOR_VERSION,
        feature_contract_version=Q40_FEATURE_CONTRACT_VERSION,
        aggregate_digest="0" * 64,
    )
    digest = compute_q40_aggregate_digest(placeholder)
    attestation = replace(placeholder, aggregate_digest=digest)
    return _success(attestation)


def _phase_internal_reasons(phase: Q40PhaseAttestation) -> list[str]:
    reasons: list[str] = []
    if not isinstance(phase, Q40PhaseAttestation):
        return [INVALID_PHASE_INPUT]
    if phase.phase not in PHASE_ORDER:
        reasons.append(UNKNOWN_PHASE)
    if phase.policy_version != Q40_POLICY_VERSION:
        reasons.append(POLICY_VERSION_MISMATCH)
    if phase.review_mode not in {"unanimous", "adjudicated"}:
        reasons.append(ANNOTATION_REVIEW_INVALID)
    if phase.review_mode == "unanimous" and (phase.adjudication_sha256 is not None or phase.adjudicator_id is not None):
        reasons.append(ANNOTATION_REVIEW_INVALID)
    if phase.review_mode == "adjudicated" and (phase.adjudication_sha256 is None or not phase.adjudicator_id):
        reasons.append(UNRESOLVED_ADJUDICATION)
    if phase.first_reviewer.strip().casefold() == phase.second_reviewer.strip().casefold():
        reasons.append(REVIEWER_ID_COLLISION)
    if not isinstance(phase.review_evidence, Q40ReviewEvidence):
        reasons.append(ANNOTATION_REVIEW_INVALID)
        return reasons
    if phase.review_evidence.first.reviewed_by.strip() != phase.first_reviewer or phase.review_evidence.second.reviewed_by.strip() != phase.second_reviewer:
        reasons.append(ANNOTATION_REVIEW_INVALID)
    if q40_annotation_set_sha256(phase.review_evidence.first) != phase.first_annotation_sha256.lower():
        reasons.append(ANNOTATION_REVIEW_INVALID)
    if q40_annotation_set_sha256(phase.review_evidence.second) != phase.second_annotation_sha256.lower():
        reasons.append(ANNOTATION_REVIEW_INVALID)
    if q40_annotation_set_sha256(phase.final_annotation) != phase.final_annotation_sha256.lower():
        reasons.append(ANNOTATION_REVIEW_INVALID)
    if not phase.final_annotation.reviewed:
        reasons.append(REVIEW_NOT_REVIEWED)
    if not phase.final_annotation.complete:
        reasons.append(REVIEW_INCOMPLETE)
    if _annotation_has_ambiguous(phase.final_annotation):
        reasons.append(UNRESOLVED_ADJUDICATION)
    if phase.review_mode == "unanimous":
        if phase.final_annotation_sha256.lower() != phase.first_annotation_sha256.lower():
            reasons.append(ANNOTATION_REVIEW_INVALID)
    else:
        record = phase.review_evidence.adjudication
        if record is None:
            reasons.append(UNRESOLVED_ADJUDICATION)
        else:
            try:
                validate_q40_adjudication_record(record, phase.review_evidence.first, phase.review_evidence.second)
            except (TypeError, ValueError) as exc:
                reasons.extend(_map_review_exception(exc, context="adjudication"))
            if record.decision != "resolved":
                reasons.append(UNRESOLVED_ADJUDICATION)
            if q40_adjudication_record_sha256(record) != (phase.adjudication_sha256 or "").lower():
                reasons.append(ADJUDICATION_HASH_MISMATCH)
            if q40_annotation_set_sha256(record.final_annotation) != phase.final_annotation_sha256.lower():
                reasons.append(ADJUDICATION_HASH_MISMATCH)

    if not isinstance(phase.temperature_eligibility_mask, torch.Tensor) or phase.temperature_eligibility_mask.ndim != 1:
        reasons.append(INVALID_PHASE_INPUT)
        return reasons
    n = int(phase.temperature_eligibility_mask.numel())
    for name, tensor in (
        ("v_sweep_mask", phase.v_sweep_mask),
        ("service_zone_mask", phase.service_zone_mask),
        ("temperature_eligibility_mask", phase.temperature_eligibility_mask),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype is not torch.bool or tensor.ndim != 1 or tensor.numel() != n:
            reasons.append(INVALID_PHASE_INPUT)
            return reasons
    p, m, q = phase.extrema_indices
    if not (0 <= p < m < q < n):
        reasons.append(INVALID_EXTREMA)
    expected_v = torch.zeros(n, dtype=torch.bool)
    if 0 <= p < m < q < n:
        expected_v[p:q + 1] = True
    if not torch.equal(phase.v_sweep_mask, expected_v):
        reasons.append(INVALID_EXTREMA)
    if bool((phase.temperature_eligibility_mask & phase.service_zone_mask).any().item()):
        reasons.append(SERVICE_ZONE_OVERLAPS_VALID_ANNOTATION)
    if not torch.equal(phase.temperature_eligibility_mask, phase.v_sweep_mask & ~phase.service_zone_mask):
        reasons.append(SERVICE_ZONE_NOT_EXCLUDED)
    if not bool(phase.temperature_eligibility_mask.any().item()):
        reasons.append(NO_ELIGIBLE_SUPPORT)
    if _sha256_tensor(phase.v_sweep_mask, tag="q40_v_sweep_mask") != phase.v_sweep_mask_sha256.lower():
        reasons.append(INVALID_PHASE_INPUT)
    if _sha256_tensor(phase.service_zone_mask, tag="q40_service_zone_mask") != phase.service_zone_exclusion_sha256.lower():
        reasons.append(INVALID_PHASE_INPUT)
    if _sha256_tensor(phase.temperature_eligibility_mask, tag="q40_temperature_eligibility_mask") != phase.temperature_eligibility_sha256.lower():
        reasons.append(INVALID_PHASE_INPUT)
    validity_names = [name for name, _ in phase.channel_validity_masks]
    eligibility_names = [name for name, _ in phase.channel_eligibility_masks]
    if validity_names != eligibility_names or not validity_names:
        reasons.append(INVALID_CHANNEL_MASKS)
    else:
        for (name, validity), (_, eligibility) in zip(phase.channel_validity_masks, phase.channel_eligibility_masks):
            if not isinstance(validity, torch.Tensor) or validity.dtype is not torch.bool or validity.numel() != n or not isinstance(eligibility, torch.Tensor) or eligibility.dtype is not torch.bool or eligibility.numel() != n:
                reasons.append(INVALID_CHANNEL_MASKS)
                continue
            if not torch.equal(eligibility, phase.temperature_eligibility_mask & validity):
                reasons.append(CHANNEL_VALIDITY_MISMATCH)
        if q40_channel_mask_sha256({name: mask for name, mask in phase.channel_validity_masks}) != phase.channel_validity_sha256.lower():
            reasons.append(INVALID_CHANNEL_MASKS)
        if q40_channel_mask_sha256({name: mask for name, mask in phase.channel_eligibility_masks}) != phase.channel_eligibility_sha256.lower():
            reasons.append(INVALID_CHANNEL_MASKS)
        if not any(bool(mask.any().item()) for _, mask in phase.channel_eligibility_masks):
            reasons.append(NO_ELIGIBLE_SUPPORT)
    if q40_temperature_grid_sha256(phase.temperature_grid_c) != phase.grid_sha256.lower():
        reasons.append(PHASE_GRID_MISMATCH)
    return reasons


def _internal_attestation_reasons(
    attestation: Q40AggregateAttestation,
    *,
    allowed_root: str | Path | None = None,
) -> list[str]:
    reasons: list[str] = []
    if not isinstance(attestation, Q40AggregateAttestation):
        return [ATTESTATION_SCHEMA_MISMATCH]
    if attestation.schema_version != Q40_AGGREGATE_SCHEMA_VERSION:
        reasons.append(ATTESTATION_SCHEMA_MISMATCH)
    if attestation.status != Q40_STATUS_ANNOTATION_CONSISTENT:
        reasons.append(ATTESTATION_SCHEMA_MISMATCH)
    if attestation.q40_policy_version != Q40_POLICY_VERSION:
        reasons.append(POLICY_VERSION_MISMATCH)
    if attestation.validator_version != Q40_VALIDATOR_VERSION:
        reasons.append(ATTESTATION_SCHEMA_MISMATCH)
    if attestation.feature_contract_version != Q40_FEATURE_CONTRACT_VERSION:
        reasons.append(CONTRACT_VERSION_MISMATCH)
    if not isinstance(attestation.identity, Q40FileIdentity):
        reasons.append(INVALID_PHASE_INPUT)
    else:
        if attestation.identity.q40_policy_version != Q40_POLICY_VERSION:
            reasons.append(POLICY_VERSION_MISMATCH)
        if attestation.identity.contract_version != Q40_CONTRACT_VERSION:
            reasons.append(CONTRACT_VERSION_MISMATCH)
        if attestation.identity.raw_schema_version != Q40_RAW_SCHEMA_VERSION:
            reasons.append(RAW_SCHEMA_VERSION_MISMATCH)
        if _path_reason(attestation.identity.raw_file_relative_path, allowed_root=allowed_root):
            reasons.append(PATH_TRAVERSAL)
    phases = attestation.phases
    if not isinstance(phases, tuple) or len(phases) != 3:
        reasons.append(MISSING_PHASE)
        return reasons
    names = [phase.phase for phase in phases if isinstance(phase, Q40PhaseAttestation)]
    if len(names) != 3 or set(names) != set(PHASE_ORDER):
        reasons.append(MISSING_PHASE if not set(PHASE_ORDER).issubset(set(names)) else DUPLICATE_PHASE)
    if names != list(PHASE_ORDER):
        reasons.append(PHASE_ORDER_MISMATCH)
    for phase in phases:
        reasons.extend(_phase_internal_reasons(phase))
        if isinstance(phase, Q40PhaseAttestation) and isinstance(attestation.identity, Q40FileIdentity):
            for annotation in (
                phase.final_annotation,
                phase.review_evidence.first if isinstance(phase.review_evidence, Q40ReviewEvidence) else None,
                phase.review_evidence.second if isinstance(phase.review_evidence, Q40ReviewEvidence) else None,
            ):
                if annotation is not None:
                    reasons.extend(_annotation_identity_reasons(annotation, attestation.identity, phase.phase))
    governance = attestation.governance_evidence
    governance_sha = q40_governance_evidence_sha256(governance) if isinstance(governance, Q40GovernanceEvidence) else None
    if governance_sha is None or governance_sha != attestation.governance_evidence_sha256.lower():
        reasons.append(GOVERNANCE_EVIDENCE_INVALID)
    if isinstance(governance, Q40GovernanceEvidence):
        if governance.policy_version != Q40_POLICY_VERSION:
            reasons.append(GOVERNANCE_EVIDENCE_INVALID)
        if not _is_hex64(governance.registry_sha256):
            reasons.append(GOVERNANCE_EVIDENCE_INVALID)
        if _path_reason(governance.registry_relative_path, allowed_root=allowed_root):
            reasons.append(PATH_TRAVERSAL)
        reviewers = {value.strip().casefold() for value in governance.authorized_reviewers}
        adjudicators = {value.strip().casefold() for value in governance.authorized_adjudicators}
        for phase in phases:
            if isinstance(phase, Q40PhaseAttestation):
                if phase.first_reviewer.strip().casefold() not in reviewers or phase.second_reviewer.strip().casefold() not in reviewers:
                    reasons.append(REVIEWER_NOT_AUTHORIZED)
                if phase.adjudicator_id is not None and phase.adjudicator_id.strip().casefold() not in adjudicators:
                    reasons.append(ADJUDICATOR_NOT_AUTHORIZED)
    else:
        reasons.append(GOVERNANCE_EVIDENCE_MISSING)
    try:
        expected_digest = compute_q40_aggregate_digest(attestation)
    except (TypeError, ValueError):
        reasons.append(AGGREGATE_DIGEST_MISMATCH)
    else:
        if expected_digest != attestation.aggregate_digest.lower():
            reasons.append(AGGREGATE_DIGEST_MISMATCH)
    return reasons


def verify_q40_aggregate_digest(attestation: Q40AggregateAttestation) -> Q40EligibilityResult:
    """Recompute and verify only the canonical aggregate digest."""
    if not isinstance(attestation, Q40AggregateAttestation):
        return _failure([ATTESTATION_SCHEMA_MISMATCH])
    try:
        expected = compute_q40_aggregate_digest(attestation)
    except (TypeError, ValueError):
        return _failure([AGGREGATE_DIGEST_MISMATCH], identity=getattr(attestation, "identity", None))
    if expected != attestation.aggregate_digest.lower():
        return _failure([AGGREGATE_DIGEST_MISMATCH], identity=attestation.identity, attestation=attestation)
    return _success(attestation, phase_residual_input_eligible=False)


def check_q40_aggregate_phases(attestation: Q40AggregateAttestation) -> Q40EligibilityResult:
    """Validate three-phase structure, order, internal hashes and masks."""
    if not isinstance(attestation, Q40AggregateAttestation):
        return _failure([ATTESTATION_SCHEMA_MISMATCH])
    reasons = [reason for reason in _internal_attestation_reasons(attestation) if reason not in {GOVERNANCE_EVIDENCE_INVALID, GOVERNANCE_EVIDENCE_MISSING, REVIEWER_NOT_AUTHORIZED, ADJUDICATOR_NOT_AUTHORIZED, AGGREGATE_DIGEST_MISMATCH, ATTESTATION_SCHEMA_MISMATCH, POLICY_VERSION_MISMATCH, CONTRACT_VERSION_MISMATCH, RAW_SCHEMA_VERSION_MISMATCH}]
    if reasons:
        return _failure(reasons, identity=attestation.identity, attestation=attestation)
    return _success(attestation, phase_residual_input_eligible=False)


def validate_q40_aggregate_attestation(
    attestation: Q40AggregateAttestation,
    *,
    expected_identity: Q40FileIdentity | None = None,
    phase_inputs: Sequence[Q40PhaseInput] | None = None,
    allowed_root: str | Path | None = None,
) -> Q40EligibilityResult:
    """Verify an existing attestation; optionally re-derive from phase inputs.

    Standalone verification checks structure, identities, annotation/mask
    hashes, governance references and the canonical digest. Full semantic
    revalidation against raw Timestamp/temperature axes requires phase_inputs.
    """
    if not isinstance(attestation, Q40AggregateAttestation):
        return _failure([ATTESTATION_SCHEMA_MISMATCH])
    reasons = _internal_attestation_reasons(attestation, allowed_root=allowed_root)
    reasons.extend(_expected_identity_reasons(attestation.identity, expected_identity))
    if phase_inputs is not None:
        rederived = build_q40_aggregate_attestation(
            attestation.identity,
            phase_inputs,
            attestation.governance_evidence,
            allowed_root=allowed_root,
        )
        if not rederived.annotation_consistent or rederived.attestation is None:
            reasons.extend(rederived.reason_codes)
        elif rederived.attestation.aggregate_digest != attestation.aggregate_digest.lower():
            reasons.append(ATTESTATION_INPUT_MISMATCH)
    if reasons:
        return _failure(reasons, identity=attestation.identity, attestation=attestation)
    return _success(attestation)


def _path_matches_identity(source_path: str, identity: Q40FileIdentity, allowed_root: str | Path | None) -> bool:
    if not isinstance(source_path, str) or not source_path.strip():
        return False
    normalized = source_path.replace("\\", "/")
    expected = PurePosixPath(identity.raw_file_relative_path)
    is_absolute = normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized) is not None
    if not is_absolute:
        return PurePosixPath(normalized) == expected
    if allowed_root is None:
        return False
    root = Path(allowed_root).resolve()
    target = Path(normalized).resolve(strict=False)
    try:
        target.relative_to(root)
    except ValueError:
        return False
    return target == (root / expected).resolve(strict=False)


def match_q40_source_path(
    source_path: str,
    identity: Q40FileIdentity,
    allowed_root: str | Path | None = None,
) -> bool:
    """Public path-to-identity check used by provenance binders."""
    if not isinstance(identity, Q40FileIdentity):
        raise TypeError("identity must be Q40FileIdentity.")
    return _path_matches_identity(source_path, identity, allowed_root)


def build_q40_eligible_phase_residual_sample(
    build_result: object,
    attestation: Q40AggregateAttestation,
    *,
    allowed_root: str | Path | None = None,
) -> Q40EligibilityResult:
    """Opt-in gate: accept builder output only with a verified attestation.

    Existing ``PhaseResidualBuildResult`` objects remain Q40_UNVERIFIED; this
    wrapper does not modify or promote the legacy builder. It returns an
    attestation-consistent sample with target_feature_eligible=False.
    """
    base = validate_q40_aggregate_attestation(attestation, allowed_root=allowed_root)
    if not base.annotation_consistent or base.attestation is None:
        return base
    if not getattr(build_result, "feature_ready", False):
        return _failure([PHASE_RESIDUAL_BUILD_NOT_READY], identity=attestation.identity, attestation=attestation)
    source_path = getattr(build_result, "source_path", None)
    if not _path_matches_identity(source_path, attestation.identity, allowed_root):
        return _failure([SOURCE_PATH_MISMATCH], identity=attestation.identity, attestation=attestation)
    tensors = (
        getattr(build_result, "phase_curves", None),
        getattr(build_result, "phase_masks", None),
        getattr(build_result, "phase_temperature_masks", None),
        getattr(build_result, "residual_features", None),
        getattr(build_result, "residual_masks", None),
    )
    phase_curves, phase_masks, phase_temperature_masks, residual_features, residual_masks = tensors
    try:
        if not all(isinstance(value, torch.Tensor) for value in tensors):
            raise ValueError("missing tensors")
        if tuple(phase_curves.shape) != (3, 2, 17, 100) or tuple(phase_masks.shape) != (3, 2, 17, 100) or tuple(phase_temperature_masks.shape) != (3, 2, 100) or tuple(residual_features.shape) != (3, 2, 17, 100) or tuple(residual_masks.shape) != (3, 2, 17, 100):
            raise ValueError("phase tensor shape mismatch")
        if phase_curves.dtype != torch.float32 or residual_features.dtype != torch.float32 or phase_masks.dtype is not torch.bool or residual_masks.dtype is not torch.bool or phase_temperature_masks.dtype is not torch.bool:
            raise ValueError("phase tensor dtype mismatch")
        if not bool(torch.isfinite(phase_curves).all().item()) or not bool(torch.isfinite(residual_features).all().item()):
            raise ValueError("non-finite phase tensors")
        validate_phase_residual_batch(residual_features.unsqueeze(0), residual_masks.unsqueeze(0))
        if not bool(phase_masks.flatten(start_dim=1).any(dim=1).all().item()) or not bool(phase_temperature_masks.flatten(start_dim=1).any(dim=1).all().item()):
            raise ValueError("empty phase support")
    except (TypeError, ValueError, FloatingPointError):
        return _failure([PHASE_RESIDUAL_TENSOR_INVALID], identity=attestation.identity, attestation=attestation)
    sample = Q40EligiblePhaseResidualSample(
        identity=attestation.identity,
        attestation=base.attestation,
        phase_curves=phase_curves,
        phase_masks=phase_masks,
        phase_temperature_masks=phase_temperature_masks,
        residual_features=residual_features,
        residual_masks=residual_masks,
        q40_status=Q40_STATUS_ANNOTATION_CONSISTENT,
        target_feature_eligible=False,
    )
    return _success(base.attestation, attributed_sample=sample)


# Imported late to keep the public dataclass section readable; avoids an
# import cycle with the typed builder module.
from src.torch_native.phase_residual import validate_phase_residual_batch  # noqa: E402


__all__ = [
    "ALLOWED_SEGMENTS",
    "PHASE_ORDER",
    "Q40AdjudicationEvidence",
    "Q40AggregateAttestation",
    "Q40EligibilityResult",
    "Q40EligiblePhaseResidualSample",
    "Q40FileIdentity",
    "Q40GovernanceEvidence",
    "Q40PhaseAttestation",
    "Q40PhaseInput",
    "Q40ReviewEvidence",
    "Q40_STATUS_ANNOTATION_CONSISTENT",
    "Q40_STATUS_POLICY_VALIDATED",
    "Q40_STATUS_UNVERIFIED",
    "build_q40_aggregate_attestation",
    "build_q40_eligible_phase_residual_sample",
    "check_q40_aggregate_phases",
    "compute_q40_aggregate_digest",
    "q40_aggregate_canonical_json",
    "q40_channel_mask_sha256",
    "q40_combined_timestamp_axis_sha256",
    "q40_governance_evidence_sha256",
    "q40_tensor_sha256",
    "match_q40_source_path",
    "q40_temperature_grid_sha256",
    "q40_timestamp_axis_sha256",
    "validate_q40_aggregate_attestation",
    "verify_q40_aggregate_digest",
]
