# PT-004 P2.3 exact Timestamp-gap inspection (20.12.2026)

**Branch:** `exp011-model-development`  
**Type:** read-only diagnosis of the measurements newly ineligible under cadence-relative Timestamp gap policies.

## Verification

The user confirmed the updated `tests\\torch_native` suite after the direct-CLI import-path fix:

- **245 tests, OK** (9.591 s).

The user then reran `scripts/inspect_feature_ready_gap_cases.py` against the local full-data inventory and P2.3 gap-policy audit JSON. Console result:

| Check | Result |
|---|---:|
| Affected files inspected | 24 / 24 |
| Unique same-phase/Cycle Timestamp-gap events | 30 |
| Consistency mismatches | 0 |
| File errors | 0 |

The number of independently recovered same-phase/Cycle gap splits, grouped by phase, matched `added_segments_by_phase` for every affected file and each inspected policy. This confirms that the readiness losses reported by the differential audit are explained by the strict Timestamp gap boundaries in the current segmentation implementation.

## Gap-event counts by relative cadence threshold

Counts are cumulative: an event appears for every policy whose threshold it strictly exceeds.

| Relative threshold | Events strictly above threshold |
|---|---:|
| 3× cadence | 30 |
| 4× cadence | 20 |
| 5× cadence | 17 |
| 10× cadence | 5 |

Therefore the 30 events fall into these relative bands (using each affected file's Pack-specific median cadence):
- 10 events in `(3×, 4×]`;
- 3 events in `(4×, 5×]`;
- 12 events in `(5×, 10×]`;
- 5 events in `(10×, +∞)`.

The 30 events occur across 24 files; several files contain more than one gap event. These are cadence-relative bands, not common millisecond intervals: Pack_1–3 use 100 ms median cadence, Pack_4 uses 50 ms, and UNMAPPED uses 51 ms.

## Relationship to the readiness audit

- At 3×, the differential audit reported 24 newly ineligible files and 23 newly ineligible pairs.
- At 4×, it reported 16 files / 16 pairs.
- At 5×, it reported 13 files / 13 pairs.
- At 10×, it reported 1 file / 1 pair.

The inspection found 30 distinct timestamp gaps across the union of affected files. The zero-mismatch check confirms the phase-wise segmentation deltas in the audit. Gap-event counts and counts of newly ineligible files/pairs are different quantities: multiple gaps can occur in one file, and a paired record is lost when either sensor file becomes non-ready.

The 10× cases consist of five gap events in the single remaining Pack_4 sensor-A measurement. The previously identified file is `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv`; the audit reports two added `air` segments and three added `analyte` segments at 10×, consistent with five strictly over-threshold same-phase/Cycle boundaries.

## Guardrails and remaining question

1. **No production cutoff is selected.** 10× remains diagnostic-only. Zero consistency mismatches establish implementation/audit agreement, not that a physical pause of a particular duration is legitimate or illegitimate.
2. The exact UTC boundary timestamps, gap durations in milliseconds and source CSV line numbers are present in the user's local Markdown/JSON inspection outputs under `%TEMP%`; they were not included in the console summary supplied for this repository update, so this tracked aggregate report does not invent or reproduce them.
3. Next review those local event rows and compare the pauses with acquisition/device protocol or organizer clarification. Continue to keep feature-cache creation and training blocked until all P2 preprocessing policies are resolved.
4. This inspection exports timestamps/metadata only. No raw resistance/temperature readings, feature tensors, cache, training or inference were created. Official preprocessing parity is not claimed.

## Source scripts and tests

- `scripts/inspect_feature_ready_gap_cases.py`
- `tests/torch_native/test_inspect_feature_ready_gap_cases.py`
- `scripts/audit_feature_ready_gap_policies.py`
- [Full P2.3 gap-policy differential report](PT004D_GAP_POLICY_AUDIT_2026-12-20.md)
