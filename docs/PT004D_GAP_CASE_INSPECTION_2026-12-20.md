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


## Review of the exact event rows supplied by the user (20.12.2026)

The user supplied the complete 30-row output from the local JSON inspector. This section records that output as metadata only; it is not a second parse of raw CSV values.

**Coverage and distribution**
- 30 unique adjacent same-phase/Cycle events across 24 files; every listed event is in normalized Cycle `1`.
- By metadata Pack: Pack_4 — 28 events; Pack_1 — 1 event; UNMAPPED — 1 event. The UNMAPPED event's relative path begins with `Pack_1/`, but its inspector Pack/sensor/class fields are all UNMAPPED; it is not reclassified as Pack_1.
- By sensor for mapped records: Pack_4/A — 25 events; Pack_4/B — 3; Pack_1/B — 1; UNMAPPED — 1.
- By phase: `purge` — 10; `analyte` — 8; `air` — 12.
- Exact duration range: **199–7,600 ms**.
- Relative bands remain: `(3×,4×]` — 10; `(4×,5×]` — 3; `(5×,10×]` — 12; `>10×` — 5.

**Concentration of the five >10× events.** All five occur in one file: `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv`, Pack_4 sensor A, Cycle 1. Three are within the `analyte` phase (901, 7,600, 7,501 ms; source-line pairs 1846–1847, 1998–1999, 2097–2098); two are within `air` (4,050 and 5,700 ms; 2196–2197 and 2557–2558). Using the Pack_4 median cadence of 50 ms, these are approximately 18.02×, 152×, 150.02×, 81× and 114×, respectively. The same file has one additional 200 ms `air` gap (lines 2643–2644), which is in the `(3×,4×]` band, not >10×.

**Pattern, not causal conclusion.** Most Pack_4 gaps from 199 to 450 ms are close to 4–9 nominal 50 ms intervals (199 ms is close to 4×; 200/250/300/350/400/450 ms correspond to 4×/5×/6×/7×/8×/9×). The large gaps also lie close to multiples of 50 ms, with 1 ms offsets in two cases. This is consistent with missing acquisition intervals or pauses on the nominal sampling grid, but timestamps alone cannot distinguish device pause, deliberate protocol hold, dropped/exported rows, or another cause. It is not evidence that these gaps are physically acceptable or unacceptable.

**Decision remains unchanged.** No production gap cutoff is selected; 10× stays diagnostic-only. The implementation/audit agreement (0 mismatches) and exact timestamps establish where the current segmentation boundary is applied, not the physical semantics of the pause. The next decision input must be the acquisition/device protocol or explicit organizer clarification. Feature cache, training and inference remain blocked by unresolved P2 policies.

**Exact event rows (timestamps UTC; source line numbers are 1-based CSV lines):**

| # | Pack / sensor / class | Relative file | Phase | Previous UTC → current UTC | Gap, ms | CSV lines | Relative band |
|---:|---|---|---|---|---:|---:|---|
| 1 | UNMAPPED / UNMAPPED / UNMAPPED | `Pack_1/exp151_Analyte_3_2026-10-09_09-45-09.csv` | analyte | 2026-10-09T06:47:00.809Z → 2026-10-09T06:47:01.013Z | 204 | 2225–2226 | (3×,4×] |
| 2 | Pack_1 / B / air | `Pack_1/exp151_air_2026-10-07_19-40-11.csv` | purge | 2026-10-07T16:41:02.502Z → 2026-10-07T16:41:02.851Z | 349 | 510–511 | (3×,4×] |
| 3 | Pack_4 / A / Analyte_1 | `Pack_4/exp171_Analyte_1_2026-10-19_19-30-10.csv` | purge | 2026-10-19T16:30:30.023Z → 2026-10-19T16:30:30.222Z | 199 | 393–394 | (3×,4×] |
| 4 | Pack_4 / A / Analyte_1 | `Pack_4/exp171_Analyte_1_2026-10-19_21-11-11.csv` | purge | 2026-10-19T18:12:05.059Z → 2026-10-19T18:12:05.509Z | 450 | 1069–1070 | (5×,10×] |
| 5 | Pack_4 / A / Analyte_1 | `Pack_4/exp171_Analyte_1_2026-10-20_10-33-07.csv` | air | 2026-10-20T07:35:45.199Z → 2026-10-20T07:35:45.499Z | 300 | 3148–3149 | (5×,10×] |
| 6 | Pack_4 / A / Analyte_1 | `Pack_4/exp171_Analyte_1_2026-10-21_08-48-10.csv` | air | 2026-10-21T05:50:15.882Z → 2026-10-21T05:50:16.132Z | 250 | 2508–2509 | (4×,5×] |
| 7 | Pack_4 / A / Analyte_1 | `Pack_4/exp171_Analyte_1_2026-10-21_16-03-29.csv` | air | 2026-10-21T13:05:50.641Z → 2026-10-21T13:05:50.991Z | 350 | 2826–2827 | (5×,10×] |
| 8 | Pack_4 / A / Analyte_2 | `Pack_4/exp171_Analyte_2_2026-10-21_12-07-37.csv` | purge | 2026-10-21T09:07:50.911Z → 2026-10-21T09:07:51.261Z | 350 | 270–271 | (5×,10×] |
| 9 | Pack_4 / A / Analyte_3 | `Pack_4/exp171_Analyte_3_2026-10-21_19-47-35.csv` | air | 2026-10-21T16:50:02.515Z → 2026-10-21T16:50:02.865Z | 350 | 2935–2936 | (5×,10×] |
| 10 | Pack_4 / A / Analyte_3 | `Pack_4/exp171_Analyte_3_2026-10-21_20-18-42.csv` | air | 2026-10-21T17:20:51.224Z → 2026-10-21T17:20:51.574Z | 350 | 2567–2568 | (5×,10×] |
| 11 | Pack_4 / A / Analyte_4 | `Pack_4/exp171_Analyte_4_2026-10-20_18-02-04.csv` | analyte | 2026-10-20T15:03:48.134Z → 2026-10-20T15:03:48.384Z | 250 | 2066–2067 | (4×,5×] |
| 12 | Pack_4 / A / Analyte_5 | `Pack_4/exp171_Analyte_5_2026-10-20_06-20-11.csv` | purge | 2026-10-20T03:21:04.665Z → 2026-10-20T03:21:05.015Z | 350 | 1056–1057 | (5×,10×] |
| 13 | Pack_4 / A / Analyte_5 | `Pack_4/exp171_Analyte_5_2026-10-20_11-48-41.csv` | air | 2026-10-20T08:51:00.718Z → 2026-10-20T08:51:01.018Z | 300 | 2789–2790 | (5×,10×] |
| 14 | Pack_4 / A / Analyte_5 | `Pack_4/exp171_Analyte_5_2026-10-21_13-19-59.csv` | purge | 2026-10-21T10:20:41.959Z → 2026-10-21T10:20:42.259Z | 300 | 860–861 | (5×,10×] |
| 15 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-20_09-53-18.csv` | purge | 2026-10-20T06:54:16.489Z → 2026-10-20T06:54:16.689Z | 200 | 1165–1166 | (3×,4×] |
| 16 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-20_22-55-44.csv` | analyte | 2026-10-20T19:56:58.002Z → 2026-10-20T19:56:58.202Z | 200 | 1473–1474 | (3×,4×] |
| 17 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_14-48-17.csv` | analyte | 2026-10-21T11:49:37.072Z → 2026-10-21T11:49:37.272Z | 200 | 1588–1589 | (3×,4×] |
| 18 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` | analyte | 2026-10-21T12:54:11.588Z → 2026-10-21T12:54:12.489Z | 901 | 1846–1847 | >10× |
| 19 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` | analyte | 2026-10-21T12:54:20.039Z → 2026-10-21T12:54:27.639Z | 7600 | 1998–1999 | >10× |
| 20 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` | analyte | 2026-10-21T12:54:32.638Z → 2026-10-21T12:54:40.139Z | 7501 | 2097–2098 | >10× |
| 21 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` | air | 2026-10-21T12:54:45.139Z → 2026-10-21T12:54:49.189Z | 4050 | 2196–2197 | >10× |
| 22 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` | air | 2026-10-21T12:55:07.239Z → 2026-10-21T12:55:12.939Z | 5700 | 2557–2558 | >10× |
| 23 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` | air | 2026-10-21T12:55:17.239Z → 2026-10-21T12:55:17.439Z | 200 | 2643–2644 | (3×,4×] |
| 24 | Pack_4 / A / Analyte_6 | `Pack_4/exp171_Analyte_6_2026-10-21_17-02-43.csv` | air | 2026-10-21T14:05:17.743Z → 2026-10-21T14:05:17.943Z | 200 | 3079–3080 | (3×,4×] |
| 25 | Pack_4 / A / air | `Pack_4/exp171_air_2026-10-20_07-08-25.csv` | analyte | 2026-10-20T04:10:18.376Z → 2026-10-20T04:10:18.726Z | 350 | 2260–2261 | (5×,10×] |
| 26 | Pack_4 / A / air | `Pack_4/exp171_air_2026-10-21_10-14-26.csv` | air | 2026-10-21T07:16:49.342Z → 2026-10-21T07:16:49.742Z | 400 | 2863–2864 | (5×,10×] |
| 27 | Pack_4 / A / air | `Pack_4/exp171_air_2026-10-21_10-14-26.csv` | air | 2026-10-21T07:17:14.343Z → 2026-10-21T07:17:14.543Z | 200 | 3349–3350 | (3×,4×] |
| 28 | Pack_4 / B / Analyte_6 | `Pack_4/exp172_Analyte_6_2026-10-21_11-33-03.csv` | purge | 2026-10-21T08:33:22.519Z → 2026-10-21T08:33:22.819Z | 300 | 383–384 | (5×,10×] |
| 29 | Pack_4 / B / air | `Pack_4/exp172_air_2026-10-21_11-28-53.csv` | purge | 2026-10-21T08:29:43.117Z → 2026-10-21T08:29:43.367Z | 250 | 988–989 | (4×,5×] |
| 30 | Pack_4 / B / air | `Pack_4/exp172_air_2026-10-21_19-41-56.csv` | purge | 2026-10-21T16:42:00.139Z → 2026-10-21T16:42:00.339Z | 200 | 74–75 | (3×,4×] |
