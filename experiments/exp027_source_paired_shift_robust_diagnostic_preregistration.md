# EXP-027 — Pack-local paired Source feature-shift robustness diagnostic

**Status:** preregistered and executed on 2026-12-27; execution record is appended in §10. Core hypothesis, gates, thresholds and analysis protocol were not changed.
**Registration date:** 2026-12-27
**Protocol version:** exp027_source_paired_shift_robust_diagnostic_v1
**Purpose:** robust, date-stratified description of A/B file-side feature shift using the existing PT-005 v2 Source cache. This is not a model-training, calibration or Target-evaluation experiment.

## 1. Research question and hypotheses

### H1 — repeatable Pack-local shift
After restricting to sensor-common valid feature positions and using one summary per paired measurement, a non-zero A−B feature shift remains for R1/R2 and is repeatable across acquisition-date groups in a subset of Pack-local class × leg strata. Its sign and magnitude may differ between Packs/classes/legs.

### H2 — pooled affine sensitivity
The extreme pooled heating affine fits from EXP-026 are not sufficient evidence for a stable mapping. Robust per-measurement summaries and Theil–Sen slope estimates will be less sensitive to rare feature points than the original pooled grid-position OLS fits.

### H0 / NO-GO
The apparent shift is not sufficiently repeatable after common-mask, date and minimum-support restrictions, or the robust per-measurement effect is below the predeclared practical threshold.

This protocol tests descriptive Source evidence only. It cannot establish physical chip identity, identify a causal mechanism, justify a correction or demonstrate Target transfer.

## 2. Organizer constraints applied

- Q1: air is the seventh target class.
- Q2: strict zero-shot has the highest operational preference. No target-side calibration is used here.
- Q3/Q7: cross-sensor transfer diagnostics should use time-paired measurements; unpaired Source files are not cross-sensor test pairs.
- Q8: selected channels must be common to both sensor sides. This protocol uses only R1 and R2.
- Q13: UserLabel phases are ordered purge → analyte → air; Cycle=1 has no independent meaning.
- Q14: the Pack file pairings and synchronized timestamps are confirmed.
- Q23/Q31: ADC-saturated values may be missing; R11/R12 loss is related to ADC range.
- Q30: one common preprocessing and diagnostic-statistic definition is used across Packs. No Pack-specific thresholds or transformations are tuned.
- Q33: UserLabel is available; temperature is preferred for verifying phase boundaries.
- Q40: service/unstabilized zones, air/analyte replacement, ~300 °C dwell and associated transition subcycles may be studied but must not be used by a target model or demonstration. The analysis below uses only existing PT-005 selected V-sweep features; it does not reprocess service zones.
- Q58: Analyte suffixes may identify different chemicals across folders. All class stratification remains Pack-local. Downsampling to a common frequency is allowed, but not required; no resampling or cache modification is done here.
- Q61: the question whether the V-grid positions below 200 °C may be used was not answered in the supplied register. Therefore grid positions >=200 °C are primary; positions below 200 °C are source-only sensitivity diagnostics and are not treated as target-approved.

The consolidated Q&A table is multi-participant. No participant-specific question, proposed feature, reported score or calibration method is adopted by this protocol unless an explicit organizer answer above defines a general rule.

## 3. Data, cohort and immutable inputs

### 3.1 Source-only cohort

Use the existing independently audited PT-005 v2 cache only:

- Cache fingerprint: 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Paired feature-ready Source IDs from EXP-026 common intersection: 2,863 total.
- Pack counts: Pack_1=793; Pack_2=411; Pack_3=1,025; Pack_4=634.
- Expected date groups from the existing EXP-025/026 fold assignment: Pack_1=3 dates (2026-10-06 to 2026-10-08); Pack_2=2 dates (2026-10-12 to 2026-10-13); Pack_3=4 dates (2026-10-16 to 2026-10-19); Pack_4=3 dates (2026-10-19 to 2026-10-21).

The paired cohort is the intersection of A-side and B-side feature-ready records. Do not refill missing rows, impute, or replace a missing side with unpaired data. Verify the cache fingerprint and counts before analysis; on mismatch, stop and investigate rather than silently updating the cohort.

### 3.2 Inputs

- PT-005 v2 cached tensors and masks only; no raw CSV re-read and no feature-cache rebuild.
- Existing Source measurement manifest, paired roster and date/fold metadata for sample pairing, Pack-local class and acquisition date.
- No Target raw files, labels, features, predictions, statistics or evaluation results.
- No checkpoints, model fits, predictions, normalization fits or learned parameters are required.

### 3.3 Feature semantics and index mapping

The registered PT-005 feature tensor contract is X[36,100] with M_feature[2,17,100]:

- Cooling R1–R17: X rows 0–16; row 17 is the shared mask.
- Heating R1–R17: X rows 18–34; row 35 is the shared mask.
- R1/R2 row indices: cooling 0/1; heating 18/19.
- Temperature grid: the PT-005 base config defines 100 points linearly from 168 °C to 395 °C. Grid index 14 is the first position >=200 °C (200.101 °C); indices 0–13 are below 200 °C.

X contains the PT-005 compensated conductance feature: the analyte-phase conductance curve relative to the average of the two air-phase curves, using the frozen compensation direction. It is not raw resistance and its numeric scale must not be described as ohms.

For a pair, common validity is the intersection of the A- and B-side M_feature masks for the same leg/channel/grid position. The primary temperature domain additionally restricts this intersection to grid indices 14–99.

## 4. Primary analysis

### 4.1 Unit of analysis

The independent analysis unit is one synchronized Source measurement pair (A and B) within one Pack and one Pack-local class. Grid positions within a measurement are repeated points, not independent samples.

For each paired ID × Pack-local class × leg × channel (R1/R2):
1. Construct the common mask from the A/B feature masks.
2. Restrict to grid indices 14–99 (>=200 °C).
3. Compute paired pointwise differences d[t] = X_A[t] − X_B[t] on common positions.
4. Calculate one per-measurement signed summary: median_t(d[t]).
5. Calculate one per-measurement absolute summary: median_t(abs(d[t])).
6. Record A/B per-measurement medians, common-valid grid count, common-mask fraction and whether the pair passes the support gate.

No grid position is counted as a separate independent observation in group-level summaries.

### 4.2 Cell-level summaries

For each Pack × Pack-local class × date × leg × channel, report:
- expected paired IDs;
- feature-ready paired IDs;
- IDs passing the common-mask support gate;
- absolute denominators and coverage percentages;
- median of per-measurement signed deltas;
- median absolute per-measurement delta;
- median absolute deviation (MAD) and IQR of per-measurement signed deltas;
- robust standardized effect = median signed delta / (1.4826 × MAD of per-measurement signed deltas), undefined if MAD is zero or non-finite;
- sign counts and date-level support;
- robust A/B association and Theil–Sen slope using one per-measurement A/B median pair per ID. Theil–Sen estimates are descriptive only; no fitted mapping is applied.

The same metrics are also reported with dates pooled within each Pack, but date-stratified results remain primary. No statistical p-values are reported: there are only 2–4 acquisition dates per Pack, and paired grid positions are not independent replicates.

### 4.3 Support gates

- Within each paired measurement/cell, at least 50% of the 86 primary grid positions (>=200 °C) must be common-valid.
- A date stratum is evaluable only with at least 5 eligible paired measurements.
- A pooled Pack/class/leg/channel cell is evaluable only with at least 20 eligible paired measurements and at least two evaluable dates.
- If a gate fails, mark the cell insufficient-support / not-evaluable. Do not merge dates, relax the threshold or impute.
- Report all denominators, including rejected/insufficient-support counts. Do not calculate percentages without a verified denominator.

## 5. Predeclared practical interpretation

A Pack-local class × leg × channel cell is labelled **repeatable shift supported** only when all of the following hold:
1. The support gates in §4.3 pass.
2. Absolute robust standardized effect is >=0.5.
3. At least ceil(0.75 × number of evaluable dates) date-specific medians have the same non-zero sign as the pooled median. With two evaluable dates, both dates must agree.

A Pack-level pattern is labelled supported when at least 4 of its 7 Pack-local classes have repeatable shifts in at least 3 of the 4 R1/R2 × cooling/heating cells.

The cross-Pack heterogeneous-shift hypothesis is GO only if at least 3 of 4 Packs meet the Pack-level criterion and at least one supported median has a different sign between Packs. Otherwise the broad hypothesis is NO-GO or inconclusive; report any supported local cells without generalizing them.

These thresholds define a descriptive decision rule, not a significance test and not an official competition metric.

## 6. Outlier and temperature-edge sensitivity

### 6.1 Primary outlier handling

Retain every value that passes the original PT-005 feature mask in the primary analysis. No clipping, replacement, winsorization, file exclusion or correction is applied.

### 6.2 Outlier sensitivity-only analysis

The existing EXP-026 outlier census flags 13 B-side heating R1/R2 feature positions above 1e-5 among 502,159 valid positions. A separate sensitivity result may exclude only the flagged grid positions from both A and B for the corresponding paired measurement. Do not remove the whole measurement. Keep the primary analysis unchanged.

**Grid metadata correction:** the outlier census grid_temp_c values are inconsistent with the PT-005 v2 grid definition (168–395 °C). The sensitivity implementation must use each record's grid_index and recompute temperature from the actual config. For example, index 3=174.88 °C, index 87=367.48 °C and index 97=390.41 °C. Do not use the census grid_temp_c column. All 13 positions and their sample-level identifiers remain local.

Flag the result as outlier-sensitive if the sensitivity changes the sign of a cell's robust median, or changes its absolute robust effect by more than 2×. This is a diagnostic warning only; it does not establish that the point is erroneous.

### 6.3 Below-200 °C sensitivity

Repeat descriptive summaries on grid indices 0–13 separately. These values are not part of the primary decision rule and must be labelled source-only low-temperature diagnostics because Q61 has no recorded answer. Do not combine low-temperature and >=200 °C summaries into one effect estimate.

## 7. Leakage, reproducibility and stop rules

- Pack-local classes only; never pool Analyte_i suffixes across Packs.
- Use no target data or target-derived statistics.
- No target calibration/adaptation, pseudo-labeling, source/target normalization, model fitting, prediction, checkpoint inference or model selection.
- Do not use per-grid positions as independent sample counts.
- No changes to PT-005 config, PT-004/M0, model architecture, M23 or P8.
- Do not rebuild the cache, reload raw CSVs or apply decimation in this diagnostic.
- Verify cache fingerprint, manifest, pair-roster and expected cohort counts before opening tensors. Stop on mismatch.
- Keep sample IDs and per-measurement rows in local outputs. Publish only aggregate counts/statistics that cannot identify individual measurements.

## 8. Expected outputs

Local-only output directory (create only when execution is explicitly started): reports/exp027_source_paired_shift_robust_20261227/.

Expected artifacts:
- preflight report with cache/config/manifest hashes, cohort counts and date groups;
- per-pair detailed CSV with sample IDs (local only);
- aggregate CSV/JSON by Pack × local class × date × leg × channel;
- separate sensitivity summaries for outlier positions and below-200 °C;
- compact audit with formula/denominator checks and a no-Target-access statement.

No code runner or output file is part of this registration. The protocol is preregistered but not executed.

## 9. Decision boundary

A GO supports only the statement that a repeatable Pack-local A/B feature shift is present in the existing Source cohort. It does not justify:
- a universal affine correction;
- a calibration or feature transformation;
- Target-side adaptation;
- production promotion of PT-005;
- a claim about physical sensor A/B identity;
- official contest performance.

Q40 numeric boundary parity, Q61 low-temperature permission, Q58 physical experiment→sensor mapping, Q43/Q55/Q57 official scoring/calibration details remain unresolved. M23 remains frozen. The actual EXP-025 run-bound preregistration is restored at experiments/exp025_pack_local_cross_sensor_pt005_preregistration.md and reconciled in docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md. Publication is pending the current PR; the separate tracked 2,867-ID preflight-only preregistration remains unchanged.


## 10. Execution record — 2026-12-27 (append-only)

The registered diagnostic was executed once by scripts/run_exp027_source_paired_shift_robust_diagnostic.py. The main cohort, data boundary, support gates, robust-effect threshold, date consistency rule, GO/NO-GO logic and sensitivity design above were applied without changing their thresholds.

- Result: primary broad heterogeneous-shift hypothesis = NO-GO under the registered criterion (2/4 Packs pass; 3/4 required). Pack_3 and Pack_4 pass their Pack-level breadth gate; Pack_1 and Pack_2 do not.
- 2,863 common-ready pairs; SourcePlan/pair roster 2,868 IDs; per-Pack cohort counts and exact results are in docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md.
- Cache fingerprint remained 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743. Existing cache was read through the audited PT-005 source reader; no cache build or raw CSV read occurred.
- Output runtime: 154.62 s. py_compile PASS; execution exit code 0.
- No Target access, training, inference, calibration, transform fitting, production change or M0/PT-004/P8/M23 change.
- A source roster preflight initially found extra strict-sync rows outside the SourceTrainPlan (notably 643 raw Pack_4 roster rows vs 635 SourcePlan IDs). The runner was corrected to construct the SourceTrainPlan first and intersect the roster with that exact predeclared cohort; no sample was manually dropped.
- The first audit-report path was found to reference a similar but different PT-005 report schema. The runner was pointed to the canonical pt005_source_cache_integrity_audit.json (success=true, reference_exact_parity=true, fingerprint match). The diagnostic proceeded only after the canonical reader accepted this audited report.
- The output JSON's Pack-level signed-delta field was renamed after execution to accurately identify its units; the numeric values and result tables did not change.
- The exact first PT-005 grid point >=200 °C is 200.101010 °C. The registration text's earlier rounded 200.12 °C label was corrected after execution; the registered >=200 °C rule and selected indices 14–99 did not change.
- The EXP-026 outlier census grid_temp_c field was ignored because it disagrees for 13/13 flagged points with the PT-005 configuration. Temperature was reconstructed from grid_index and config. Seven flags map below 200 °C and six into the primary region.
- Sensitivity-only flag removal did not change any primary pooled median delta, median absolute pair delta, robust standardized effect, sign, repeatability decision or support count; no effect changed by >2×. One pooled Theil–Sen slope and one date-level dispersion summary changed slightly. The primary result retained all originally valid values.

Local outputs: reports/exp027_source_paired_shift_robust_20261227/. Sample-level output paired_measurement_summaries_local.csv remains local and must not be added to Git. Aggregate report: docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md.

This execution is a completed descriptive Source diagnostic. It does not authorize a feature correction, affine mapping, model-training experiment or Target evaluation. The broad preregistered hypothesis is NO-GO; do not loosen criteria or rerun this protocol to obtain a GO.
