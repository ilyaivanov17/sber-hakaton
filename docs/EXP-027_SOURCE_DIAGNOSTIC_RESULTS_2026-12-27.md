# EXP-027 — paired Source feature-shift robustness diagnostic results

**Date:** 2026-12-27
**Protocol:** experiments/exp027_source_paired_shift_robust_diagnostic_preregistration.md
**Runner:** scripts/run_exp027_source_paired_shift_robust_diagnostic.py
**Status:** executed successfully; read-only Source diagnostic; preregistered primary decision = NO-GO for the broad cross-Pack hypothesis.

## 1. Execution and data boundary

- PT-005 v2 cache fingerprint: 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Cache integrity report (pt005_source_cache_integrity_audit.json) passed and has exact reference parity; 5,736 raw Source-file hashes and 5,731 tensor entries were audited in the existing report.
- EXP-027 reloaded the existing 5,731 feature-ready tensors through load_pt005_source_train_batch, which validates the cache/audit fingerprint and tensor identities. It did not rebuild the cache.
- SourceTrainPlan and strict-sync paired roster counts matched at 2,868 IDs: Pack_1=793, Pack_2=415, Pack_3=1,025, Pack_4=635.
- Common feature-ready A/B pairs: 2,863 — Pack_1=793, Pack_2=411, Pack_3=1,025, Pack_4=634.
- Acquisition dates: Pack_1=3, Pack_2=2, Pack_3=4, Pack_4=3; 12 date groups total.
- Primary domain: PT-005 grid indices 14–99, 86 positions at >=200 °C. Exact first primary grid value is 200.101010 °C. Low-temperature sensitivity: indices 0–13, 14 positions below 200 °C.
- Output runtime: 154.62 s. Python py_compile passed.
- No Target raw/features/labels/predictions/statistics; no model training/inference; no calibration or transform fit; no raw CSV read; no PT-005 cache rebuild. M0/PT-004/P8/M23 unchanged.

The actual SourceTrainPlan was frozen before intersecting the strict-sync pair roster. The full strict-sync roster includes rows outside the project's SourceTrainPlan (Pack_4 has 643 raw roster rows but 635 eligible SourcePlan IDs). Only the predeclared SourceTrainPlan IDs were included; the remaining rows were not arbitrarily dropped from Source training or labelled as invalid.

## 2. Primary results — common grid >=200 °C

Unit of analysis is one synchronized measurement pair per Pack-local class, leg and channel, with one median of A−B pointwise differences per measurement. Grid positions are not treated as independent samples. R1/R2 only; cooling and heating reported separately.

- 22,904 local pair-summary rows = 2,863 common-ready pairs × 4 channel/leg cells × 2 temperature regions.
- 336 date-stratified primary cells (Pack × local class × date × leg × R1/R2).
- 112 pooled primary cells (Pack × local class × leg × R1/R2).
- 78/112 pooled cells pass the preregistered repeatable-shift criterion.
- The repeatability rule requires at least 20 eligible measurement pairs in a pooled cell, at least two evaluable dates, at least 50% common positions within each measurement, absolute robust standardized effect >=0.5, and same non-zero sign on at least 75% of evaluable dates.
- Pack-level support requires at least 4/7 Pack-local classes with repeatable shifts in at least 3/4 R1/R2 × cooling/heating cells.

| Pack | Repeatable cells / 28 | Classes meeting >=3 cells | Median absolute robust effect across cells | Median signed A−B delta across supported cells | Pack gate |
|---|---:|---:|---:|---:|---|
| Pack_1 | 14/28 | 2/7 | 0.646 | +2.857e−8 | NO-GO |
| Pack_2 | 13/28 | 1/7 | 0.470 | −2.319e−8 | NO-GO |
| Pack_3 | 25/28 | 6/7 | 1.003 | +5.779e−8 | GO |
| Pack_4 | 26/28 | 6/7 | 2.037 | −1.390e−7 | GO |

Median signed A−B delta is expressed in the numeric units of the PT-005 compensated conductance feature; it is **not resistance in ohms**.

The Pack/date/class/leg patterns are heterogeneous:
- Pack_3 has positive signed medians for its repeatable cells in most local classes and legs.
- Pack_4 has negative signed medians across six of seven local classes, with the largest robust effects.
- Pack_1 and Pack_2 do not pass the breadth-of-classes gate, despite some repeatable local cells.
- Pack-level median signed deltas have different signs across Packs; this is evidence against one universal shift direction.

**Predeclared decision:** only 2 of 4 Packs pass the Pack-level criterion, while the registered rule required at least 3 of 4. The broad heterogeneous Source-shift hypothesis is therefore **NO-GO under the preregistered rule**. This does not mean that no local shift exists: the P3/P4 Pack-local effects are repeatable and substantial. It means the predeclared cross-Pack breadth criterion was not met.

## 3. Coverage and date consistency

Median common-valid fraction across the date × class × leg × channel summaries in the primary >=200 °C region:

| Pack | Median common fraction | Range across date strata |
|---|---:|---:|
| Pack_1 | 84.9% | 80.2–86.0% |
| Pack_2 | 79.1% | 72.1–82.6% |
| Pack_3 | 96.5% | 94.2–96.5% |
| Pack_4 | 95.3% | 93.0–95.3% |

These are medians of aggregate date-stratum summaries, not percentages of the whole raw CSV. All cells retain absolute expected, feature-ready and eligible pair counts in the CSV outputs.

Across the 28 pooled cells in each Pack, date-sign consistency values are:
- Pack_1: 16 at 1.00, 9 at 0.667, 3 at 0.333.
- Pack_2: 23 at 1.00, 5 at 0.50.
- Pack_3: 23 at 1.00, 5 at 0.75.
- Pack_4: 26 at 1.00, 2 at 0.667.

Support was adequate for all 336 date strata under the >=5 eligible-pair rule (minimum eligible pairs per date stratum: P1=21, P2=18, P3=9, P4=7). The stricter pooled 20-pair/two-date gate still governs whether a cell may count as repeatable.

## 4. Outlier sensitivity and corrected grid metadata

EXP-026 census contained 13 B-side heating R1/R2 feature positions above 1e-5. Its grid_temp_c field is inconsistent with the PT-005 configuration for all 13 points. EXP-027 ignored that field and recomputed temperature from grid_index using the configured 168–395 °C, 100-point grid:

| Grid index | Correct PT-005 grid temperature | Census field (incorrect) | Region |
|---:|---:|---:|---|
| 3 | 174.879 °C | 157.576 °C | below 200 °C |
| 87 | 367.485 °C | 369.697 °C | >=200 °C |
| 97 | 390.414 °C | 394.949 °C | >=200 °C |

Seven flagged points are below 200 °C and six are in the primary region. The census labels, Pack IDs, channels and grid indices were checked against the Source manifest and paired roster.

The preregistered sensitivity removes each flagged grid position from both sensor sides at the same measurement/leg/channel/index. The primary analysis retains all original valid points.

Sensitivity outcome:
- 0 primary pooled median signed-delta changes;
- 0 primary pooled median absolute-delta changes;
- 0 primary pooled robust-standardized-effect changes;
- 0 sign flips;
- 0 primary cells lose repeatable status;
- 0 robust effects change by more than 2×;
- one pooled Theil–Sen slope changes slightly (Pack_1, air, heating R1: −0.869735 → −0.870423);
- one date-level dispersion summary changes slightly (Pack_1, air, 2026-10-08, heating R1: robust effect −0.399357 → −0.409383).

**Interpretation:** these flagged extremes do not explain the repeatable primary P3/P4 median shifts in this diagnostic. This does not establish their physical origin or authorize data cleanup; all points remain in the primary result.

## 5. Below-200 °C sensitivity — not target-approved

This region was analysed separately because Q61 has no recorded organizer answer on whether sub-200 °C points of the V-sweep are allowed in target features. It must not be combined with the primary estimate or treated as Q40 approval.

Repeatable cells under the same descriptive thresholds:
- Pack_1: 6/28;
- Pack_2: 0/28 (eligible pairs only 0–4 per cell, consistent with severe ADC-related mask loss);
- Pack_3: 23/28;
- Pack_4: 23/28.

These are Source-only sensitivity observations. No target-use authorization is inferred.

## 6. Scientific interpretation

**High confidence**
- Within the registered Source cohort, R1/R2 paired feature shifts are repeatable in many P3/P4 local class × leg cells on the common >=200 °C support.
- Pack-level breadth is heterogeneous: P3 and P4 pass, P1/P2 do not. The preregistered 3-of-4 Pack criterion fails.
- The 13 flagged outlier positions have negligible influence on primary robust medians and the Pack-level repeatability decision.

**Not established**
- Physical sensor/chip cause, gain/baseline cause, temperature alignment cause or acquisition process cause.
- A shared affine correction, production feature transform, improved classifier or Target performance gain.
- Whether grid points below 200 °C may legally be used by a target model (Q61 unanswered).
- Whether the same Pack-local Analyte_i suffix denotes the same chemical across Packs (Q58 says not to assume this).

Theil–Sen slopes are descriptive only. No mapping was applied. No cross-Pack analyte labels or numeric class results were pooled as shared chemicals.

## 7. Local outputs and reproducibility

Output directory: reports/exp027_source_paired_shift_robust_20261227/ (local only).

| Output | SHA-256 |
|---|---|
| diagnostic_summary.json | 0a59cd54c53695efb9d2b1364da27ef979f4c5dad796596972e9582e86c44f05 |
| aggregate_pooled_primary.csv | 9b326bf2027fc487c10173fee16663dd7d947c3a4e7d0abe225cfa4cfb37b728 |
| aggregate_pooled_outlier_sensitivity.csv | 1e81bec9598c7913f8b1e0058a3fdd7786606546f9ce074276f76a26e0dd42d3 |
| aggregate_by_date_primary.csv | bc35a7d5993b85b3800dbe18ad9af7d6f9077dccdbbefd311fb9551088407b51 |
| paired_measurement_summaries_local.csv | d5140152fc3a8781f7d1ec381647f92bcc52d466fa23c78700927c801a3aaaa4 |

paired_measurement_summaries_local.csv contains measurement IDs and remains local/untracked. The public documentation retains only aggregate values and digests. No outputs or cache entries have been staged or published.

## 8. Next action

1. Preserve this result as a completed diagnostic NO-GO for the broad cross-Pack hypothesis; do not rerun it or loosen the criteria.
2. EXP-025 run-bound provenance is reconciled locally and the original preregistration file has been restored at its original path; publish it only with the docs/protocol PR, without sample-level files.
3. Seek organizer clarification for Q61 (below-200 °C V-sweep use), Q75/Q58 physical experiment→sensor mapping, and Q43/Q55/Q57 official scoring/calibration mode.
4. Any future model/transform hypothesis requires a separate preregistration and cannot be inferred as a GO from this descriptive Source study.

No additional training or Target experiment is authorized by this result.
