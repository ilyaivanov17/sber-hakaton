"""Independent-review comparison and adjudication for Q40 annotations.

This module compares two human annotation manifests against the exact same
phase-local Timestamp axis. It does not infer events, authenticate reviewers,
or certify that a human annotation is factually correct. Disagreements are
reported for human adjudication; no tolerance or automatic boundary repair is
introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

import torch

from src.torch_native.q40_eligibility import (
    Q40AnnotationSet,
    Q40EventInterval,
    Q40EventKind,
    Q40TimestampEventInterval,
    map_q40_annotation_set_to_indices,
)


@dataclass(frozen=True)
class Q40AnnotationDisagreementSpan:
    """Inclusive observed-Timestamp span that needs human review."""

    start_timestamp_ms: float
    end_timestamp_ms: float
    first_label: str
    second_label: str
    reason_code: str


@dataclass(frozen=True)
class Q40AnnotationAgreementResult:
    """Sample-level agreement and coverage report for two independent reviews."""

    sample_count: int
    first_reviewer: str
    second_reviewer: str
    first_covered_samples: int
    second_covered_samples: int
    first_gap_samples: int
    second_gap_samples: int
    first_overlap_samples: int
    second_overlap_samples: int
    both_covered_samples: int
    exact_agreement_samples: int
    event_label_disagreement_samples: int
    coverage_disagreement_samples: int
    disagreement_spans: tuple[Q40AnnotationDisagreementSpan, ...]
    both_reviewed_complete: bool
    first_annotation_sha256: str
    second_annotation_sha256: str

    @property
    def both_full_coverage(self) -> bool:
        return (
            self.first_gap_samples == 0
            and self.second_gap_samples == 0
            and self.first_overlap_samples == 0
            and self.second_overlap_samples == 0
        )

    @property
    def sample_level_exact_agreement(self) -> float:
        """Exact matches divided by every observed sample in the phase."""
        if self.sample_count == 0:
            return 0.0
        return self.exact_agreement_samples / self.sample_count

    @property
    def comparable_label_agreement(self) -> float | None:
        """Exact matches divided by samples uniquely covered by both reviewers."""
        if self.both_covered_samples == 0:
            return None
        return self.exact_agreement_samples / self.both_covered_samples

    @property
    def unanimous(self) -> bool:
        """True only for reviewed, complete, full-coverage exact unanimity."""
        return (
            self.both_reviewed_complete
            and self.both_full_coverage
            and self.exact_agreement_samples == self.sample_count
        )


@dataclass(frozen=True)
class Q40AdjudicationRecord:
    """Human adjudication bound to the exact two input annotation documents."""

    schema_version: int
    first_annotation_sha256: str
    second_annotation_sha256: str
    adjudicator_id: str
    decision: str
    rationale: str
    final_annotation: Q40AnnotationSet


def q40_annotation_set_to_dict(annotation_set: Q40AnnotationSet) -> dict[str, object]:
    """Return a JSON-compatible representation of one annotation manifest."""
    if not isinstance(annotation_set, Q40AnnotationSet):
        raise TypeError("annotation_set must be a Q40AnnotationSet.")
    return {
        "schema_version": annotation_set.schema_version,
        "pack": annotation_set.pack,
        "sensor": annotation_set.sensor,
        "measurement_id": annotation_set.measurement_id,
        "phase": annotation_set.phase,
        "raw_file_sha256": annotation_set.raw_file_sha256.lower(),
        "annotation_source": annotation_set.annotation_source,
        "reviewed_by": annotation_set.reviewed_by,
        "reviewed": annotation_set.reviewed,
        "complete": annotation_set.complete,
        "timestamp_unit": annotation_set.timestamp_unit,
        "intervals": [
            {
                "start_timestamp_ms": float(interval.start_timestamp_ms),
                "end_timestamp_ms": float(interval.end_timestamp_ms),
                "kind": interval.kind.value,
                "direction": interval.direction,
            }
            for interval in annotation_set.intervals
        ],
    }


def canonical_q40_annotation_json(annotation_set: Q40AnnotationSet) -> str:
    """Serialize a manifest deterministically for integrity hashing."""
    payload = q40_annotation_set_to_dict(annotation_set)
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def q40_annotation_set_sha256(annotation_set: Q40AnnotationSet) -> str:
    """SHA-256 of the canonical manifest payload (not of the raw CSV)."""
    encoded = canonical_q40_annotation_json(annotation_set).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _identity(annotation_set: Q40AnnotationSet) -> tuple[str, str, str, str, str]:
    return (
        annotation_set.pack,
        annotation_set.sensor,
        annotation_set.measurement_id,
        annotation_set.phase,
        annotation_set.raw_file_sha256.lower(),
    )


def _event_label(interval: Q40EventInterval) -> str:
    if interval.kind is Q40EventKind.INFORMATIVE_V_SWEEP:
        return f"{interval.kind.value}:{interval.direction}"
    return interval.kind.value


def _expand_intervals(
    intervals: tuple[Q40EventInterval, ...],
    sample_count: int,
) -> tuple[list[str | None], int, int]:
    """Return unique event labels, gap count and overlap count per sample."""
    assigned: list[list[Q40EventInterval]] = [[] for _ in range(sample_count)]
    for interval in intervals:
        if interval.stop > sample_count:
            raise ValueError("Mapped annotation interval exceeds Timestamp axis.")
        for index in range(interval.start, interval.stop):
            assigned[index].append(interval)

    labels: list[str | None] = []
    gaps = 0
    overlaps = 0
    for sample_intervals in assigned:
        if not sample_intervals:
            labels.append(None)
            gaps += 1
        elif len(sample_intervals) > 1:
            labels.append("<OVERLAP>")
            overlaps += 1
        else:
            labels.append(_event_label(sample_intervals[0]))
    return labels, gaps, overlaps


def _span_reason(first: str | None, second: str | None) -> str:
    if first == "<OVERLAP>" and second == "<OVERLAP>":
        return "overlap_both"
    if first == "<OVERLAP>":
        return "overlap_first"
    if second == "<OVERLAP>":
        return "overlap_second"
    if first is None and second is None:
        return "gap_both"
    if first is None or second is None:
        return "coverage_mismatch"
    return "event_label_mismatch"


def compare_q40_annotation_sets(
    timestamps_ms: torch.Tensor,
    first: Q40AnnotationSet,
    second: Q40AnnotationSet,
) -> Q40AnnotationAgreementResult:
    """Compare two independently authored manifests on exact observed samples.

    Both manifests must identify the same Pack, sensor, measurement, phase and
    raw-file SHA-256. Timestamp boundaries are mapped using the strict W0048
    exact-match mapper. The agreement denominator is the entire supplied
    phase-local Timestamp axis, not only the intersection of reviewer spans.

    A sample counts as an exact agreement only if each reviewer assigned
    exactly one interval and both event-kind/direction labels are identical.
    Gaps and overlaps are measured separately and can never produce unanimity.
    """
    if not isinstance(first, Q40AnnotationSet) or not isinstance(second, Q40AnnotationSet):
        raise TypeError("first and second must be Q40AnnotationSet objects.")
    if _identity(first) != _identity(second):
        raise ValueError("The two Q40 annotations do not share an identical raw-file identity.")
    if first.reviewed_by.strip().casefold() == second.reviewed_by.strip().casefold():
        raise ValueError("Independent Q40 reviews must have distinct reviewer IDs.")
    if not isinstance(timestamps_ms, torch.Tensor):
        raise TypeError("timestamps_ms must be a torch.Tensor.")
    if timestamps_ms.ndim != 1 or not timestamps_ms.dtype.is_floating_point:
        raise ValueError("timestamps_ms must be a 1D floating-point tensor.")
    if timestamps_ms.numel() == 0:
        raise ValueError("Cannot compare annotations against an empty Timestamp axis.")
    if not bool(torch.isfinite(timestamps_ms).all().item()):
        raise ValueError("Timestamp axis contains non-finite values.")
    if timestamps_ms.numel() > 1 and not bool(
        ((timestamps_ms[1:] - timestamps_ms[:-1]) > 0).all().item()
    ):
        raise ValueError("Timestamp axis must be strictly increasing.")

    expected = {
        "expected_pack": first.pack,
        "expected_sensor": first.sensor,
        "expected_measurement_id": first.measurement_id,
        "expected_phase": first.phase,
        "expected_raw_file_sha256": first.raw_file_sha256,
    }
    mapped_first = map_q40_annotation_set_to_indices(timestamps_ms, first, **expected)
    mapped_second = map_q40_annotation_set_to_indices(timestamps_ms, second, **expected)
    if not mapped_first.boundary_resolved:
        raise ValueError(f"First annotation boundaries unresolved: {mapped_first.reason_code}.")
    if not mapped_second.boundary_resolved:
        raise ValueError(f"Second annotation boundaries unresolved: {mapped_second.reason_code}.")

    count = int(timestamps_ms.numel())
    first_labels, first_gaps, first_overlaps = _expand_intervals(
        mapped_first.event_intervals, count
    )
    second_labels, second_gaps, second_overlaps = _expand_intervals(
        mapped_second.event_intervals, count
    )

    first_covered = count - first_gaps - first_overlaps
    second_covered = count - second_gaps - second_overlaps
    both_covered = 0
    exact = 0
    label_disagreements = 0
    coverage_disagreements = 0
    raw_spans: list[tuple[int, int, str, str, str]] = []

    for index, (first_label, second_label) in enumerate(zip(first_labels, second_labels)):
        if first_label not in (None, "<OVERLAP>") and second_label not in (None, "<OVERLAP>"):
            both_covered += 1
            if first_label == second_label:
                exact += 1
            else:
                label_disagreements += 1
        elif (first_label in (None, "<OVERLAP>")) != (
            second_label in (None, "<OVERLAP>")
        ):
            coverage_disagreements += 1

        # A gap shared by both reviewers is a coverage failure, not a label
        # disagreement; it is still surfaced as an explicit review span.
        if first_label == second_label and first_label not in (None, "<OVERLAP>"):
            continue
        if first_label is None and second_label is None:
            continue
        if first_label == "<OVERLAP>" and second_label == "<OVERLAP>":
            reason = "overlap_both"
        else:
            reason = _span_reason(first_label, second_label)
        first_display = "<UNANNOTATED>" if first_label is None else first_label
        second_display = "<UNANNOTATED>" if second_label is None else second_label
        raw_spans.append(
            (index, index, first_display, second_display, reason)
        )

    merged: list[Q40AnnotationDisagreementSpan] = []
    for start, stop, first_label, second_label, reason in raw_spans:
        if (
            merged
            and start == _index_after_timestamp_span(
                timestamps_ms, merged[-1].end_timestamp_ms
            )
            and first_label == merged[-1].first_label
            and second_label == merged[-1].second_label
            and reason == merged[-1].reason_code
        ):
            previous = merged[-1]
            merged[-1] = Q40AnnotationDisagreementSpan(
                start_timestamp_ms=previous.start_timestamp_ms,
                end_timestamp_ms=float(timestamps_ms[stop].item()),
                first_label=first_label,
                second_label=second_label,
                reason_code=reason,
            )
        else:
            merged.append(
                Q40AnnotationDisagreementSpan(
                    start_timestamp_ms=float(timestamps_ms[start].item()),
                    end_timestamp_ms=float(timestamps_ms[stop].item()),
                    first_label=first_label,
                    second_label=second_label,
                    reason_code=reason,
                )
            )

    return Q40AnnotationAgreementResult(
        sample_count=count,
        first_reviewer=first.reviewed_by,
        second_reviewer=second.reviewed_by,
        first_covered_samples=first_covered,
        second_covered_samples=second_covered,
        first_gap_samples=first_gaps,
        second_gap_samples=second_gaps,
        first_overlap_samples=first_overlaps,
        second_overlap_samples=second_overlaps,
        both_covered_samples=both_covered,
        exact_agreement_samples=exact,
        event_label_disagreement_samples=label_disagreements,
        coverage_disagreement_samples=coverage_disagreements,
        disagreement_spans=tuple(merged),
        both_reviewed_complete=mapped_first.annotations_complete
        and mapped_second.annotations_complete,
        first_annotation_sha256=q40_annotation_set_sha256(first),
        second_annotation_sha256=q40_annotation_set_sha256(second),
    )


def _index_after_timestamp_span(
    timestamps_ms: torch.Tensor,
    end_timestamp_ms: float,
) -> int:
    """Resolve a previously emitted exact endpoint without tolerance."""
    matches = torch.nonzero(timestamps_ms == end_timestamp_ms, as_tuple=False)
    if matches.numel() != 1:
        return -1
    return int(matches[0, 0].item()) + 1


def validate_q40_adjudication_record(
    record: Q40AdjudicationRecord,
    first: Q40AnnotationSet,
    second: Q40AnnotationSet,
) -> None:
    """Validate reviewer independence, input hashes and final decision binding.

    This checks record integrity and role separation. It cannot verify a
    person's real-world identity or the factual correctness of the adjudication.
    """
    if not isinstance(record, Q40AdjudicationRecord):
        raise TypeError("record must be a Q40AdjudicationRecord.")
    if not isinstance(first, Q40AnnotationSet) or not isinstance(second, Q40AnnotationSet):
        raise TypeError("first and second must be Q40AnnotationSet objects.")
    if type(record.schema_version) is not int or record.schema_version != 1:
        raise ValueError("Q40 adjudication schema_version must be 1.")
    if _identity(first) != _identity(second):
        raise ValueError("The two source annotations do not share identical file identity.")
    first_reviewer = first.reviewed_by.strip()
    second_reviewer = second.reviewed_by.strip()
    adjudicator = record.adjudicator_id.strip() if isinstance(record.adjudicator_id, str) else ""
    if not adjudicator:
        raise ValueError("adjudicator_id must be a non-empty string.")
    reviewer_ids = {first_reviewer.casefold(), second_reviewer.casefold()}
    if len(reviewer_ids) != 2:
        raise ValueError("Independent source annotations must have distinct reviewer IDs.")
    if adjudicator.casefold() in reviewer_ids:
        raise ValueError("Adjudicator must be independent of both source reviewers.")
    if not isinstance(record.rationale, str) or not record.rationale.strip():
        raise ValueError("Adjudication rationale must be non-empty.")
    if not isinstance(record.decision, str) or record.decision not in {"resolved", "unresolved"}:
        raise ValueError("Adjudication decision must be 'resolved' or 'unresolved'.")
    for field_name, digest in (
        ("first_annotation_sha256", record.first_annotation_sha256),
        ("second_annotation_sha256", record.second_annotation_sha256),
    ):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"{field_name} must be a 64-character SHA-256 hex digest.")
    if record.first_annotation_sha256.lower() != q40_annotation_set_sha256(first):
        raise ValueError("First source annotation SHA-256 mismatch.")
    if record.second_annotation_sha256.lower() != q40_annotation_set_sha256(second):
        raise ValueError("Second source annotation SHA-256 mismatch.")

    final = record.final_annotation
    if not isinstance(final, Q40AnnotationSet):
        raise TypeError("final_annotation must be a Q40AnnotationSet.")
    if _identity(final) != _identity(first):
        raise ValueError("Final adjudication annotation has a different raw-file identity.")
    if final.reviewed_by.strip().casefold() != adjudicator.casefold():
        raise ValueError("Final annotation reviewer must match adjudicator_id.")
    if not final.reviewed or not final.complete:
        raise ValueError("Final adjudication annotation must be reviewed and complete.")
    has_ambiguous_boundary = any(
        item.kind is Q40EventKind.AMBIGUOUS_BOUNDARY for item in final.intervals
    )
    if record.decision == "resolved" and has_ambiguous_boundary:
        raise ValueError(
            "A resolved adjudication cannot retain AMBIGUOUS_BOUNDARY intervals."
        )


@dataclass(frozen=True)
class Q40AnnotationLabelView:
    """Per-sample event labels derived from one exact annotation manifest."""

    labels: tuple[str | None, ...]
    gap_samples: int
    overlap_samples: int
    sample_count: int
    annotation_sha256: str


def q40_annotation_label_view(
    timestamps_ms: torch.Tensor,
    annotation_set: Q40AnnotationSet,
) -> Q40AnnotationLabelView:
    """Expand one manifest to exact per-sample labels over an observed axis.

    Raises if the annotation identity does not match its own fields or if a
    Timestamp boundary cannot be mapped exactly. Gaps/overlaps are returned,
    not repaired. This is a read-only projection over a supplied axis.
    """
    if not isinstance(annotation_set, Q40AnnotationSet):
        raise TypeError("annotation_set must be a Q40AnnotationSet.")
    if not isinstance(timestamps_ms, torch.Tensor):
        raise TypeError("timestamps_ms must be a torch.Tensor.")
    if timestamps_ms.ndim != 1 or not timestamps_ms.dtype.is_floating_point:
        raise ValueError("timestamps_ms must be a 1D floating-point tensor.")
    if timestamps_ms.numel() == 0:
        raise ValueError("Cannot map annotations against an empty Timestamp axis.")
    if not bool(torch.isfinite(timestamps_ms).all().item()):
        raise ValueError("Timestamp axis contains non-finite values.")
    if timestamps_ms.numel() > 1 and not bool(
        ((timestamps_ms[1:] - timestamps_ms[:-1]) > 0).all().item()
    ):
        raise ValueError("Timestamp axis must be strictly increasing.")
    mapped = map_q40_annotation_set_to_indices(
        timestamps_ms,
        annotation_set,
        expected_pack=annotation_set.pack,
        expected_sensor=annotation_set.sensor,
        expected_measurement_id=annotation_set.measurement_id,
        expected_phase=annotation_set.phase,
        expected_raw_file_sha256=annotation_set.raw_file_sha256,
    )
    if not mapped.boundary_resolved:
        raise ValueError(f"Q40 annotation boundaries unresolved: {mapped.reason_code}.")
    labels, gaps, overlaps = _expand_intervals(
        mapped.event_intervals, int(timestamps_ms.numel())
    )
    return Q40AnnotationLabelView(
        labels=tuple(labels),
        gap_samples=gaps,
        overlap_samples=overlaps,
        sample_count=int(timestamps_ms.numel()),
        annotation_sha256=q40_annotation_set_sha256(annotation_set),
    )


def q40_adjudication_record_to_dict(
    record: Q40AdjudicationRecord,
) -> dict[str, object]:
    """Return a JSON-compatible adjudication record for audit storage."""
    if not isinstance(record, Q40AdjudicationRecord):
        raise TypeError("record must be a Q40AdjudicationRecord.")
    return {
        "schema_version": record.schema_version,
        "first_annotation_sha256": record.first_annotation_sha256.lower(),
        "second_annotation_sha256": record.second_annotation_sha256.lower(),
        "adjudicator_id": record.adjudicator_id,
        "decision": record.decision,
        "rationale": record.rationale,
        "final_annotation": q40_annotation_set_to_dict(record.final_annotation),
    }


def canonical_q40_adjudication_json(record: Q40AdjudicationRecord) -> str:
    """Serialize an adjudication record deterministically for integrity hashing."""
    if not isinstance(record, Q40AdjudicationRecord):
        raise TypeError("record must be a Q40AdjudicationRecord.")
    return json.dumps(
        q40_adjudication_record_to_dict(record),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def q40_adjudication_record_sha256(record: Q40AdjudicationRecord) -> str:
    """SHA-256 of the canonical adjudication document."""
    return hashlib.sha256(
        canonical_q40_adjudication_json(record).encode("utf-8")
    ).hexdigest()


def _require_exact_keys(
    payload: object,
    expected_keys: set[str],
    *,
    label: str,
) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise TypeError(f"{label} must be a JSON object.")
    actual_keys = set(payload.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"{label} keys mismatch; missing={missing}, extra={extra}.")
    return payload


def q40_annotation_set_from_dict(payload: object) -> Q40AnnotationSet:
    """Parse a JSON-decoded annotation manifest using a strict field allowlist."""
    manifest_keys = {
        "schema_version",
        "pack",
        "sensor",
        "measurement_id",
        "phase",
        "raw_file_sha256",
        "annotation_source",
        "reviewed_by",
        "reviewed",
        "complete",
        "timestamp_unit",
        "intervals",
    }
    interval_keys = {
        "start_timestamp_ms",
        "end_timestamp_ms",
        "kind",
        "direction",
    }
    value = _require_exact_keys(payload, manifest_keys, label="Q40 annotation manifest")
    raw_intervals = value["intervals"]
    if not isinstance(raw_intervals, list):
        raise TypeError("Q40 annotation intervals must be a JSON array.")

    intervals = []
    for index, raw_interval in enumerate(raw_intervals):
        item = _require_exact_keys(
            raw_interval,
            interval_keys,
            label=f"Q40 annotation interval {index}",
        )
        try:
            kind = Q40EventKind(item["kind"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Q40 annotation interval {index} has an unknown event kind.") from exc
        intervals.append(
            Q40TimestampEventInterval(
                start_timestamp_ms=item["start_timestamp_ms"],
                end_timestamp_ms=item["end_timestamp_ms"],
                kind=kind,
                direction=item["direction"],
            )
        )

    return Q40AnnotationSet(
        schema_version=value["schema_version"],
        pack=value["pack"],
        sensor=value["sensor"],
        measurement_id=value["measurement_id"],
        phase=value["phase"],
        raw_file_sha256=value["raw_file_sha256"],
        annotation_source=value["annotation_source"],
        reviewed_by=value["reviewed_by"],
        reviewed=value["reviewed"],
        complete=value["complete"],
        intervals=tuple(intervals),
        timestamp_unit=value["timestamp_unit"],
    )


def q40_adjudication_record_from_dict(payload: object) -> Q40AdjudicationRecord:
    """Parse a JSON-decoded adjudication object; call validate after loading."""
    expected_keys = {
        "schema_version",
        "first_annotation_sha256",
        "second_annotation_sha256",
        "adjudicator_id",
        "decision",
        "rationale",
        "final_annotation",
    }
    value = _require_exact_keys(
        payload,
        expected_keys,
        label="Q40 adjudication record",
    )
    return Q40AdjudicationRecord(
        schema_version=value["schema_version"],
        first_annotation_sha256=value["first_annotation_sha256"],
        second_annotation_sha256=value["second_annotation_sha256"],
        adjudicator_id=value["adjudicator_id"],
        decision=value["decision"],
        rationale=value["rationale"],
        final_annotation=q40_annotation_set_from_dict(value["final_annotation"]),
    )
