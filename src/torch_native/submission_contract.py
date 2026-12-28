"""Strict one-Pack submission request contract.

Validates the official within-Pack inference boundary only. It does not infer a
run mode from input contents and does not execute model inference. The separate
cross-Pack bonus scenario is deliberately not accepted here.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")


@dataclass(frozen=True)
class TransferDirection:
    source_sensor: str
    target_sensor: str


@dataclass(frozen=True)
class OnePackSubmissionRequest:
    """Caller-supplied one-Pack request; no mode is inferred from its contents."""
    mode_key: str
    pack_id: str
    source_sensor: str
    target_sensor: str
    sample_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
    sample_pack_by_id: Mapping[str, str]
    cross_pack_pair_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidatedOnePackSubmission:
    mode_key: str
    pack_id: str
    direction: TransferDirection
    sample_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]

    @property
    def scoring_ids(self) -> tuple[str, ...]:
        """Only the evaluation complement is eligible for BA scoring."""
        return self.evaluation_ids


def required_transfer_directions() -> tuple[TransferDirection, TransferDirection]:
    """Both chip directions are required for every Pack."""
    return (
        TransferDirection(source_sensor="A", target_sensor="B"),
        TransferDirection(source_sensor="B", target_sensor="A"),
    )


def validate_one_pack_submission(
    request: OnePackSubmissionRequest,
) -> ValidatedOnePackSubmission:
    """Fail closed unless the request is a disjoint, single-Pack official run."""
    if not isinstance(request, OnePackSubmissionRequest):
        raise TypeError("request must be a OnePackSubmissionRequest.")
    if not isinstance(request.mode_key, str) or not request.mode_key.strip():
        raise ValueError("mode_key must be supplied explicitly and cannot be empty.")
    if request.mode_key != request.mode_key.strip():
        raise ValueError("mode_key cannot contain leading or trailing whitespace.")
    if request.pack_id not in PACKS:
        raise ValueError(f"pack_id must be one of {PACKS}; got {request.pack_id!r}.")
    if request.source_sensor not in SENSORS or request.target_sensor not in SENSORS:
        raise ValueError(f"source_sensor and target_sensor must be in {SENSORS}.")
    if request.source_sensor == request.target_sensor:
        raise ValueError("source_sensor and target_sensor must identify opposite chips.")

    sample_ids = tuple(request.sample_ids)
    calibration_ids = tuple(request.calibration_ids)
    evaluation_ids = tuple(request.evaluation_ids)
    for name, ids in (
        ("sample_ids", sample_ids),
        ("calibration_ids", calibration_ids),
        ("evaluation_ids", evaluation_ids),
    ):
        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError(f"{name} must contain only non-empty strings.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} must not contain duplicate IDs.")
    if not sample_ids:
        raise ValueError("sample_ids must contain at least one measurement.")
    if not evaluation_ids:
        raise ValueError("evaluation_ids must contain at least one measurement.")

    sample_set, calibration_set, evaluation_set = (
        set(sample_ids), set(calibration_ids), set(evaluation_ids)
    )
    if calibration_set & evaluation_set:
        raise ValueError("calibration_ids and evaluation_ids must be disjoint.")
    if calibration_set | evaluation_set != sample_set:
        missing = sorted(sample_set - (calibration_set | evaluation_set))
        unknown = sorted((calibration_set | evaluation_set) - sample_set)
        raise ValueError(
            "calibration_ids and evaluation_ids must partition sample_ids "
            f"(unassigned={missing}, unknown={unknown})."
        )

    if not isinstance(request.sample_pack_by_id, Mapping):
        raise TypeError("sample_pack_by_id must map every sample ID to its Pack.")
    pack_roster = dict(request.sample_pack_by_id)
    if set(pack_roster) != sample_set:
        missing = sorted(sample_set - set(pack_roster))
        extra = sorted(set(pack_roster) - sample_set)
        raise ValueError(
            "sample_pack_by_id keys must exactly match sample_ids "
            f"(missing={missing}, extra={extra})."
        )
    foreign = sorted(
        sample_id for sample_id, pack_id in pack_roster.items()
        if pack_id != request.pack_id
    )
    if foreign:
        raise ValueError(
            f"official one-Pack request contains foreign-Pack samples: {foreign}."
        )
    if request.cross_pack_pair_ids:
        raise ValueError(
            "cross-Pack synchronized pairs are not accepted by the official "
            "one-Pack adapter; use a separately authorized bonus workflow."
        )

    return ValidatedOnePackSubmission(
        mode_key=request.mode_key,
        pack_id=request.pack_id,
        direction=TransferDirection(request.source_sensor, request.target_sensor),
        sample_ids=sample_ids,
        calibration_ids=calibration_ids,
        evaluation_ids=evaluation_ids,
    )


__all__ = [
    "OnePackSubmissionRequest", "TransferDirection",
    "ValidatedOnePackSubmission", "required_transfer_directions",
    "validate_one_pack_submission",
]
