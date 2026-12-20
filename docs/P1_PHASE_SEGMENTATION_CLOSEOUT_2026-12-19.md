# P1 closeout — grouped phase segmentation and timestamp-gap validation

**Date:** 19.12.2026  
**Branch:** `exp011-model-development`  
**Status:** **P1 DONE** — implementation, interval audit, candidate-policy comparison and full-data segmentation validation completed. The selected 10× cutoff is a conservative **project diagnostic policy**, not an organizer-confirmed production default.

## Scope completed

1. Dataset-wide read-only audit of intervals between adjacent `LABELED` Timestamp groups inside the same phase and Cycle. Results are split by Pack, sensor A/B, and phase.
2. Candidate gap thresholds compared by their effect on segmentation, feature readiness, and paired measurement retention.
3. Full-data segmentation readiness evaluated for all 6,021 accepted CSV files without creating a feature cache or training a model.
4. Numeric-record retention checked at the API/test level and supported by the independent full-data raw-numeric preservation audit.

## 1. Timestamp-gap observations

The interval audit processed **6,021/6,021** accepted CSV files, covering **13,855,216** unique Timestamp groups, with zero file errors.

- Pack_1–Pack_3: nominal median cadence **100 ms** for sensors A and B.
- Pack_4: nominal median cadence **50 ms** for sensors A and B.
- Unmapped files: observed median cadence **51 ms**; these remain explicitly UNMAPPED rather than being assigned a sensor or manifest pair.
- Overall phase-conditioned interval medians are 100 ms; Pack_4 medians are 50 ms.
- The largest observed interval was **7,600 ms**, in an analyte phase of Pack_4 sensor A.

The audit reports phase-specific distributions (min, p50, p90, p95, p99, p99.9, max), counts above candidate thresholds, segment counts after splitting, and Pack × sensor breakdowns. These empirical distributions describe acquisition timing; they do not by themselves prove a physically correct cutoff.

Detailed reports:
- [Phase timestamp-gap audit (Markdown)](../reports/pt004d_phase_timestamp_gap_audit_20261219.md)
- [Phase timestamp-gap audit (JSON)](../reports/pt004d_phase_timestamp_gap_audit_20261219.json)

## 2. Conservative diagnostic cutoff selected for the P1 full-data check

For the completed validation run, the selected candidate is **10× the observed Pack-specific median cadence**:

| Scope | Median cadence | 10× cutoff |
|---|---:|---:|
| Pack_1 | 100 ms | 1,000 ms |
| Pack_2 | 100 ms | 1,000 ms |
| Pack_3 | 100 ms | 1,000 ms |
| Pack_4 | 50 ms | 500 ms |
| Unmapped files | 51 ms | 510 ms |

A split occurs only when the adjacent same-phase/same-Cycle Timestamp delta is **strictly greater than** the cutoff. The factor 10 is deliberately conservative: lower thresholds fragment many otherwise complete measurements. It is not a claim that every pause shorter than the cutoff is physically continuous.

Candidate impact on paired manifest rows:

| Candidate | Newly ineligible pairs | Pair retention |
|---|---:|---:|
| 1.5× | 1,443 | 49.8261% |
| 2× | 646 | 77.5382% |
| 3× | 23 | 99.2003% |
| 4× | 16 | 99.4437% |
| 5× | 13 | 99.5480% |
| **10×** | **1** | **99.9652%** |

At 10×, **2,875/2,876** paired records remain feature-ready. The one affected pair is attributable to a clearly interrupted Pack_4 sensor-A measurement detailed below.

## 3. Full-data segmentation result at 10×

The audit evaluated **6,021/6,021** accepted files and **2,876/2,876** paired manifest records. There were **zero file errors** and **zero normalization-rejected rows**.

Baseline without a practical time cutoff:
- Sensor files feature-ready: **6,021/6,021**.
- Paired records feature-ready: **2,876/2,876**.

10× diagnostic policy:
- Sensor files feature-ready: **6,020/6,021** (**99.9834%**).
- Paired records feature-ready: **2,875/2,876** (**99.9652%**).
- Five extra phase segments were created across the full dataset.
- Readiness by Pack × sensor: Pack_1 A/B 793/793 each; Pack_2 A/B 415/415 each; Pack_3 A/B 1,025/1,025 each; Pack_4 A 642/643 and B 643/643. All 269 unmapped files were feature-ready under the diagnostic 510 ms rule.

The single flagged file is:

`Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv`

At the 500 ms cutoff it changes from 3 to 8 continuous segments: **+2 air** and **+3 analyte** segments. Its segmentation result is correctly marked not feature-ready because the expected three-segment/one-Cycle contract and one segment's sweep completeness no longer hold. The corresponding pair is therefore excluded from the paired-ready count; its sensor-B file remains ready.

Detailed policy report:
- [Feature-ready gap-policy audit (Markdown)](../reports/pt004d_feature_ready_gap_policy_audit_20261219.md)
- [Feature-ready gap-policy audit (JSON)](../reports/pt004d_feature_ready_gap_policy_audit_20261219.json)

## 4. Phase, Cycle, sweep and numeric-record checks

- The full grouped-data validation found the observed phase order `purge → analyte → air` and `Cycle=1` in all 6,021 accepted files.
- `segment_timestamp_groups` forms continuous LABELED blocks by `(phase, cycle)`; AMBIGUOUS/UNLABELED annotations, phase/Cycle changes and explicit time gaps close a block.
- `feature_ready` requires the expected phase order, exactly three segments sharing one Cycle, and both cooling and heating sweeps in every segment. Sweep direction uses the explicit 0.2 °C threshold and tie-break argument.
- Numeric records are not removed by segmentation: `PhaseSegmentationResult.groups` is constructed from the complete input `grouped.groups`, and `numeric_records` is a projection of those same groups. Synthetic tests explicitly assert equality of input/output groups and numeric records, including UNLABELED/AMBIGUOUS interruptions.
- Independently, the raw-numeric preservation audit compared all **13,855,216** normalized numeric groups (235,538,672 R cells and 27,710,432 temperature values) against an independent raw first-row parse and found **zero mismatches**.

Relevant tests:
- `tests/torch_native/test_phase_segmentation.py` — phase order, gaps, ambiguous/unlabeled boundaries, Cycle consistency, sweeps and numeric-record conservation.
- `tests/torch_native/test_feature_ready_gap_policies.py` — baseline, strict `>` cutoff behavior, equal-to-threshold behavior, pre-existing ineligibility and Pack-specific threshold scaling.

The feature-ready audit does not serialize a second full copy of all numeric records; conservation follows from the segmentation API's unchanged `groups` tuple and is covered by explicit equality tests. No raw sensor values are written to the reports.

## 5. Boundaries and next stage

- The 10× rule is **PROVISIONAL** as a project diagnostic policy. The sampling cadence came from observed dataset timestamps, not an organizer-provided acquisition specification. It must not be described as official preprocessing parity.
- No default was added to `PreprocessingSpec`; `max_timestamp_gap_ms` remains an explicit argument. No legacy preprocessing, feature cache, training or inference code was changed.
- P1 is closed for grouped phase segmentation and its timestamp-gap/full-data validation.
- P2 remains separate: resolve the outstanding filtering/interpolation/compensation/missing-channel policies, then design the end-to-end raw-to-feature pipeline. Do not build a feature cache until those decisions are explicitly recorded.
