# EXP-026 — read-only scientific audit of aggregate diagnostics

**Date:** 2026-12-27
**Repository checkpoint:** main / origin/main a04df4714ea844e38de31f34a296ab8f4c67b1e7; audit work branch research/exp026-aggregate-review-20261226
**Status:** aggregate review completed; no model training, Target access, cache rebuild, or production change.

## 1. Scope, evidence and execution boundary

Reviewed the five requested local aggregate JSON files and their two detailed CSV companions under reports/exp026_registered_20261225/. The files are local/untracked evidence and are not copied into Git or this document. Only aggregate values, counts, schemas and SHA-256 digests are retained.

The review also checked the actual EXP-025/026 preflight and run-manifest lineage because the five files describe common Source samples and refer to post-lock labels. All confusion labels are Source labels read after prediction locks. The EXP-026 integrity audit records 72/72 run IDs, 72/72 prediction CSVs and metadata files, exactly 17,193 prediction rows, 30 epochs in every run, zero invalid class indices, no outer TEST labels before lock, and no Target-label access. Its audit passed with zero errors.

No Target raw files, Target features or Target labels were read. No fitting, inference, calibration, clipping, feature transformation, or model selection was performed. The PT-005 cache was reused only as prior experiment lineage; it was not opened or rebuilt for this aggregate review. M0, PT-004, P8 and M23 were not changed.

### Artifact inventory and hashes

| Local artifact | Size, bytes | SHA-256 |
|---|---:|---|
| paired_feature_domain_shift_summary.json | 10,279 | aae18732fcf8a3e0981a498bdc84f6f3f7b4b03d34bface34779221b305af0e8 |
| paired_feature_standardized_shift_summary.json | 7,377 | f5d3b5d4e08d6b1a11dc4addf985d58c4ed8e01e5d84caed60a036fd4bd4c3cc |
| paired_affine_sensor_mapping_r1_r2.json | 79,403 | 151c184ca8d98c9f696bae8986092ec4768ea0ada12090783da6ed56e3229997 |
| heating_r1_r2_outlier_census.json | 41,829 | 3815437187e842a70c920f6b81045bbaa565b6e6c1baa347867c61ae42a6fe3d |
| per_class_sensor_shift_comparison.json | 35,738 | a40e88b66867e54fe0a74b3f3c218976d7d5c0b212b938d1651c6edc0b12260d |
| paired_feature_shift_by_pack_class_leg_channel.csv | 40,568 | 5e7793afd597176cdd5694c581316037c479230c11a89e832dd215bbff91e883 |
| paired_feature_standardized_shift.csv | 59,075 | f6b9b3b632eed5a09391380dc35939dbab9c2d75c30c41b6dd9b7084bacd1593 |

### Schemas and denominators

- Feature-domain shift: 2,863 synchronized Source A/B measurement IDs; Pack counts P1=793, P2=411, P3=1,025, P4=634. The detailed table has 196 Pack × local class × thermal leg × channel strata: 56 per Pack_1–3 and 28 for Pack_4. Pack_4 has R1/R2 rows only; R11/R12 are absent from this diagnostic, not measured zero.
- Standardized shift: the same 2,863 IDs and 196 strata. The reported paired standardized delta is mean paired A−B difference divided by the standard deviation of paired differences. It is descriptive, not a learned mapping.
- Affine mapping: 16 pooled Pack × leg × R1/R2 fits and 112 Pack-local class-specific fits. Per-class sample counts sum exactly to the corresponding pooled n in all 16 fits.
- Heating outlier census: 502,159 valid B-side heating R1/R2 points across the four Packs; it is scoped only to these channels and this side/leg.
- Per-class confusion: 2,863 common Source TEST IDs, 2,863 post-lock Source-label rows, eight Pack × source-side contexts. Each confusion aggregate contains three seed predictions per measurement. Matrix row sums equal the stored class supports and all stored recall values independently reproduce from the matrices (zero consistency errors).

## 2. Important correction: EXP-025 run-bound cohort provenance

A cross-check of the actual local run files found a documentation/provenance mismatch that must not be hidden:

1. The actual EXP-025 72-fit preflight and run manifest use input fingerprint 9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a. Their fingerprint component records preregistration SHA-256 3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684 and the path experiments/exp025_pack_local_cross_sensor_pt005_preregistration.md. That file is currently untracked/local-only and declares the 2,868-ID SourcePlan, including 1,025 Pack_3 IDs.
2. The tracked `docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md` is a different registration in cohort content: it explicitly excludes the disputed Pack_3 record and defines 2,867 IDs. Its LF-normalized SHA-256 is `174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0`, matching the canonical hash recorded in W0028. This Windows checkout stores CRLF line endings, so the raw local bytes hash as `c44fe71a4247b08d2238ec0c0acc59653d37b58065b4f6253ae7bea1e770a678`; that is a line-ending representation difference, not another preregistration version.
3. reports/exp025_pt005_pack_local_source_cv_20261225/preflight.json is marked preflight_only=true and training_performed=false. It refers to the committed docs registration and the older SHA-256 174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0; its Pack_3 cohort is 1,024. It is not the preflight that identifies the 72-fit training run used in the paired comparison.
4. The actual 72-fit EXP-025 run used the local-only 2,868-ID registration. EXP-026 also uses a 2,868-ID SourcePlan. Therefore the old statement that the *actual trained EXP-025 run* used 2,867 IDs is not supported by its run manifest. W0027–W0030 history is retained unchanged; this audit appends a correction rather than rewriting history.

The paired comparison still verifies exact TRAIN metadata parity in 72/72 Pack/date/source/seed keys. It reports 2,863 common feature-ready Source TEST IDs. Feature-ready paired coverage by Pack is 793/793, 411/415, 1,025/1,025, and 634/635 respectively. Twelve of 72 run pairs have different TEST sets because of side-specific feature readiness: Pack_2 contributes 3 seeds in each source direction (4 IDs on the one-sided side per run); Pack_4 contributes 3 seeds in each source direction (1 ID per run). Across all pairs this is 15 cross-only and 15 same-only rows; the common-ID BACC comparison uses the intersection.

**Interpretation:** the numerical paired penalty remains a valid Source-only comparison on the common intersection, but public preregistration traceability is incomplete. The run-bound EXP-025 registration is local/untracked and must not be silently replaced with the different tracked 2,867-ID document. Do not publish the local-only file or its sample-level identifiers. Reconcile this provenance discrepancy before claiming that the current committed preregistration fully reproduces the 72-fit run.

## 3. Stable Source file-side performance penalty

The matched EXP-025 cross-side versus EXP-026 same-side comparison has 72 paired runs, zero TRAIN metadata mismatches, and cross-side BACC below its same-side control in 71/72 pairs.

- All-run mean BACC: cross 0.283834; same 0.487901; cross-minus-same −0.204068.
- Common-ID mean BACC: cross 0.283977; same 0.487980; cross-minus-same −0.204003.
- Median paired delta: −0.209707; paired standard deviation 0.105207.
- The common-ID result is almost unchanged despite the 12 differing TEST sets.

| Pack | Direction | n paired runs | Cross BACC | Same BACC | Delta |
|---|---|---:|---:|---:|---:|
| Pack_1 | A→B | 9 | 0.3017 | 0.4637 | −0.1620 |
| Pack_1 | B→A | 9 | 0.3225 | 0.4498 | −0.1273 |
| Pack_2 | A→B | 6 | 0.3044 | 0.4662 | −0.1617 |
| Pack_2 | B→A | 6 | 0.2169 | 0.4425 | −0.2256 |
| Pack_3 | A→B | 12 | 0.3030 | 0.5222 | −0.2192 |
| Pack_3 | B→A | 12 | 0.2662 | 0.5472 | −0.2810 |
| Pack_4 | A→B | 9 | 0.3029 | 0.4876 | −0.1847 |
| Pack_4 | B→A | 9 | 0.2371 | 0.4705 | −0.2334 |

This is strong evidence for an A/B **file-side** penalty under the registered PT-005/MLP Source protocol. The 72 comparisons share folds and seeds and are not 72 independent devices; no p-value or causal physical-sensor effect is claimed. Experiment-to-physical-chip mapping is unresolved.

## 4. Coverage and common-mask support

The domain-shift CSV's paired_values_n is consistent with the number of paired measurement samples represented in each class/leg/channel stratum. To avoid a misleading conditional-only coverage number, the following calculations use unique per-class Source TEST support (confusion support divided by three seeds) as the denominator, then separate sample availability from the conditional grid overlap.

Definitions:
- Sample availability = represented paired measurement count / all eligible class measurement IDs in that Pack/stratum.
- Conditional mask overlap = reported common_valid_fraction among represented measurement pairs.
- Effective common-grid support = represented count × conditional mask overlap / all eligible class IDs. Each feature channel has 100 temperature-grid positions.
- These are Source A/B common-support calculations, not Target coverage.

| Pack | Channel group | Sample availability | Conditional common mask | Effective common-grid support |
|---|---|---:|---:|---:|
| Pack_1 | R1/R2 | 100.00% | 75.14% | 75.14% |
| Pack_1 | R11/R12 | 69.14% | 6.87% | 4.75% |
| Pack_2 | R1/R2 | 100.00% | 66.56% | 66.56% |
| Pack_2 | R11/R12 | 99.64% | 15.58% | 15.52% |
| Pack_3 | R1/R2 | 100.00% | 91.05% | 91.05% |
| Pack_3 | R11/R12 | 99.90% | 32.04% | 32.01% |
| Pack_4 | R1/R2 | 100.00% | 92.40% | 92.40% |
| Pack_4 | R11/R12 | not present | not present | not present |

Approximate common-valid grid-position counts reconstructed from the CSV fractions:
- Pack_1 R1/R2: 238,351 / 317,200; R11/R12: 15,056 / 317,200.
- Pack_2 R1/R2: 109,432 / 164,400; R11/R12: 25,522 / 164,400.
- Pack_3 R1/R2: 373,289 / 410,000; R11/R12: 131,240 / 410,000.
- Pack_4 R1/R2: 234,316 / 253,600.

Coverage is primarily a **channel-support** issue, not a large cross-class difference: per-class overall coverage is comparatively even within each Pack, while R11/R12 have severe low support in Packs_1–3. Pack_4's 92.4% applies only to R1/R2 and must not be compared as though it had all four channels. The simple unweighted per-stratum common-mask means reported in the JSON (P1 40.87%, P2 41.10%, P3 61.55%, P4 92.40%) are reproduced from the 196 CSV rows, but they are not pooled all-ID effective coverage; Pack_1's effective support falls to 39.94% when missing sample/channel strata are included.

## 5. Feature-domain and standardized shifts

The mean channel-level absolute A−B feature difference differs by orders of magnitude across Pack (P1 3.669×10⁻⁵; P2 4.947×10⁻⁸; P3 2.970×10⁻⁶; P4 4.025×10⁻⁶). This raw-scale mean is not a comparable cross-Pack effect size: feature scales differ and P1/P3/P4 summaries include sparse extreme values.

The report-defined absolute paired standardized delta and median coverage are:

| Pack | Strata | Mean absolute paired standardized delta | Median absolute paired standardized delta | Median relative abs delta | Median common mask |
|---|---:|---:|---:|---:|---:|
| Pack_1 | 56 | 1.142 | 1.349 | 1.331 | 39.2% |
| Pack_2 | 56 | 1.312 | 0.586 | 1.352 | 39.6% |
| Pack_3 | 56 | 1.342 | 1.439 | 1.077 | 61.0% |
| Pack_4 | 28 | 2.085 | 2.221 | 0.861 | 92.2% |

The unusually large P2 mean versus median indicates a skewed stratum distribution; do not summarize P2 by its mean alone. Twenty-eight of 56 strata in P1 and P2 have common mask below 25% (R11/R12); P3 has 28 strata below 50% (R11/R12); P4 has none below 50% among its 28 R1/R2 strata.

Median absolute standardized shifts on shared R1/R2 by Pack-local class (median over both legs and R1/R2):
- Pack_1: air 0.18; Analyte_1 0.94; Analyte_2 0.50; Analyte_3 1.33; Analyte_4 0.97; Analyte_5 0.76; Analyte_6 0.53.
- Pack_2: air 0.19; Analyte_1 0.34; Analyte_2 0.31; Analyte_3 0.52; Analyte_4 0.40; Analyte_5 0.42; Analyte_6 0.21.
- Pack_3: air 1.31; Analyte_1 1.29; Analyte_2 1.16; Analyte_3 1.57; Analyte_4 1.48; Analyte_5 1.19; Analyte_6 1.01.
- Pack_4: air 0.73; Analyte_1 2.17; Analyte_2 2.32; Analyte_3 2.65; Analyte_4 2.20; Analyte_5 2.16; Analyte_6 2.60.

Signed paired effects show **within-Pack directional consistency but cross-Pack sign reversals**:
- R1 median signed paired delta A−B: P1 +1.302 (13/14 strata positive); P2 −0.364 (13/14 negative); P3 +1.533 (14/14 positive); P4 −2.459 (13/14 negative).
- R2: P1 +0.212 (9/14 positive); P2 −0.324 (13/14 negative); P3 +0.928 (14/14 positive); P4 −2.067 (14/14 negative).
- R11/R12 are mostly negative in P1, positive in P2, and mostly negative in P3, but their effective support is only 4.75%, 15.52% and 32.01% respectively.

This supports a heterogeneous Pack-specific file-side response shift; it does not support one universal direction of correction. The per-class values remain Pack-local and are not a chemical mapping.

## 6. Affine R1/R2 relations and outlier sensitivity

Pooled ordinary affine fits are not stable enough to support calibration:

| Pack | Leg | R1 r / slope / R² | R2 r / slope / R² |
|---|---|---|---|
| Pack_1 | cooling | 0.804 / 0.493 / 0.646 | 0.795 / 0.632 / 0.632 |
| Pack_1 | heating | −0.007 / −135.96 / 0.000 | −0.006 / −131.78 / 0.000 |
| Pack_2 | cooling | 0.273 / 2.679 / 0.075 | 0.265 / 1.912 / 0.070 |
| Pack_2 | heating | 0.338 / 2.903 / 0.115 | 0.337 / 2.124 / 0.113 |
| Pack_3 | cooling | 0.645 / 0.253 / 0.416 | 0.664 / 0.342 / 0.441 |
| Pack_3 | heating | 0.844 / 0.457 / 0.712 | 0.004 / 128.25 / 0.000 |
| Pack_4 | cooling | 0.664 / 2.832 / 0.441 | 0.673 / 2.160 / 0.453 |
| Pack_4 | heating | 0.004 / 183.83 / 0.000 | 0.845 / 1.668 / 0.714 |

Per-class median correlations are materially less pathological for most Pack/leg/channel combinations: Pack_1 medians 0.774–0.886, Pack_3 0.666–0.855, Pack_4 0.784–0.892; Pack_2 is weak at 0.186–0.250. However, median per-class slope is not a shared physical calibration: for cooling R1 it ranges from 0.267 in P3 to 2.593 in P4, with class-specific negative/unstable fits in every Pack's cooling strata.

The outlier census reports 13 points above 1e-5 among 502,159 valid B-side heating R1/R2 points (0.002589%); 12 exceed 1e-4 and 1e-3. All 13 are within the defined heating R1/R2 scope:
- P1: 2 (air, R1/R2), maximum absolute value about 0.50.
- P2: 4 (Analyte_2 and Analyte_4, R1/R2), maximum about 1.00.
- P3: 6 (including two Analyte_3 R2 points), maximum about 1.00.
- P4: 1 (air, R1), maximum about 1.00.

These few extreme values coincide with the pathological pooled affine fits: P1 heating air slopes −7,361.5/−6,595.9; P3 heating Analyte_3 R2 slope +2,539.9; P4 heating air R1 slope −3,196.3. The census does not prove the physical cause of these values, and no separate robust fit excluding them was computed. They must be treated as potential outlier/sentinel or invalid-measurement effects, not automatically clipped or corrected. R11/R12 low common support is a separate issue from these R1/R2 heating outliers.

## 7. Per-class confusion heterogeneity

The class support in each context is three times the unique measurement count because each of the three seeds contributes a prediction. Unique per-Pack class support ranges from 46 (Pack_2 Analyte_5) to 173 (Pack_3 Analyte_2); the smallest class estimates are therefore less stable. Do not pool numeric class suffixes across Packs.

Cross/same recalls below are post-lock Source comparisons; each cell is cross / same:

| Pack / direction | air | Analyte_1 | Analyte_2 | Analyte_3 | Analyte_4 | Analyte_5 | Analyte_6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 A→B | .981 / 1.000 | .838 / .303 | .000 / .179 | .224 / .904 | .066 / .556 | .000 / .107 | .066 / .339 |
| P1 B→A | 1.000 / .981 | .095 / .562 | .140 / .218 | .021 / .648 | .111 / .205 | .337 / .450 | .598 / .165 |
| P2 A→B | .662 / 1.000 | .000 / .373 | .094 / .131 | .500 / .969 | .028 / .211 | .848 / .312 | .000 / .226 |
| P2 B→A | 1.000 / .861 | .000 / .105 | .000 / .061 | .000 / .747 | .000 / .617 | .014 / .152 | .435 / .473 |
| P3 A→B | 1.000 / 1.000 | .895 / .301 | .021 / .412 | .062 / .944 | .000 / .312 | .000 / .231 | .059 / .550 |
| P3 B→A | .551 / .996 | .074 / .723 | .087 / .220 | .005 / .736 | .019 / .279 | .366 / .550 | .715 / .534 |
| P4 A→B | .963 / 1.000 | .000 / .035 | .000 / .523 | .044 / .841 | .000 / .138 | .027 / .670 | .982 / .130 |
| P4 B→A | 1.000 / .990 | .000 / .253 | .000 / .012 | .826 / .811 | .000 / .396 | .000 / .269 | .000 / .930 |

The failure destinations are also Pack/direction-specific: P3 A→B sends much of Analyte_2/4/5/6 to the Analyte_1 output; P4 B→A collapses most analyte classes into Analyte_3; P2 B→A sends many Analyte_1/2/3/5 cases to air. Conversely, selected classes transfer better cross-side than their same-side control in some contexts (e.g. P1 A→B Analyte_1; P2 A→B Analyte_5; P3 A→B Analyte_1; P4 A→B Analyte_6). The class response is therefore not a uniform shift or a single confusion permutation.

## 8. Scientific conclusions and confidence

**High confidence**
- A large Source file-side performance penalty persists after common-ID restriction: approximately −0.204 BACC, cross lower in 71/72 matched runs.
- The paired feature support is strongly channel-dependent. R1/R2 have materially more common support than R11/R12; missing strata must not be treated as zero-valued measurements.
- Pack/direction/class confusion patterns differ substantially; no universal classwise correction is evidenced.

**Moderate confidence**
- R1/R2 paired shifts are substantial on common support but their sign reverses across Packs. Their magnitude/class dependence differs by Pack.
- Most pooled affine pathologies in P1/P3/P4 heating align with a very small number of extreme B-side heating points. The per-class summaries suggest pooled OLS is outlier-sensitive.

**Low / not established**
- Exact physical cause (sensor gain, baseline, chip, bench, acquisition process, temperature-cycle alignment) is not identified.
- A single affine mapping, robust calibration, clipping policy or cross-Pack correction is not supported.
- The effect of removing extreme points cannot be quantified from aggregate tables alone; no robust refit or raw-pair sensitivity analysis was performed.

## 9. EXP-027 decision

**A single Source-only diagnostic is justified; a new model-training or calibration experiment is not justified yet.**

Proposed hypothesis: after restricting to valid common positions and using robust per-measurement summaries, R1/R2 retain Pack-local and class/leg-dependent A/B shifts with opposite signs in different Packs; the most extreme pooled heating affine fits are disproportionately influenced by the 13 rare B-side points. R11/R12 are primarily coverage-limited in P1–P3.

Proposed diagnostic-only design:
1. Reuse the exact PT-005 v2 cache fingerprint and 2,863 paired Source IDs. Do not rebuild raw features. Keep all labels Pack-local; never pool Analyte suffixes across Packs.
2. Primary analysis: R1/R2 only; calculate per-measurement median paired A−B, median absolute paired difference, paired standardized delta and robust slope/correlation by Pack × class × cooling/heating. Report every date fold separately.
3. Secondary analysis: R11/R12 only as low-support diagnostics; mark strata below 50% effective common-grid support as non-evaluable for any mapping claim.
4. Keep every observation in the primary report. Add a separate, explicitly sensitivity-only table showing how the aggregate statistics change when the already-flagged >1e-5 points are omitted. This is not a proposed data-cleaning rule.
5. Freeze acquisition-date groups, Pack-local class order, masks, channels, formulas, output schema and stop rules before the diagnostic. Do not compute Target metrics, train a classifier, tune calibration, or select a production transform.

Proposed GO/NO-GO logic:
- A Pack-local response-shift finding is GO only when effective common-grid support is at least 50%, the robust median standardized shift has absolute value at least 0.5, and its sign is consistent in at least 75% of that Pack's acquisition-date groups.
- An affine mapping claim is NO-GO if per-class robust slopes change sign across classes/dates or the outlier sensitivity changes the slope by more than 2×; in that case retain only descriptive shifts.
- No cross-Pack pooled estimate, no target use and no production promotion are allowed even on GO.

This is a proposal, not an executed or yet registered EXP-027. Before preregistration, resolve the EXP-025 run-registration provenance discrepancy above. Q40 still lacks the organizer's exact numeric boundaries and physical UserLabel-to-cycle mapping; PT-005 v2's broad Source V-cycle checks are not official approval. Q58 still forbids cross-Pack chemical pooling. M23 remains frozen.

## 10. Exact next step

Resolve and document the EXP-025 run-bound preregistration mismatch using the local manifests as evidence, without adding the untracked preregistration file or sample-level artifacts to Git. Then create one formal EXP-027 diagnostic-only preregistration using the design in §9. Do not start a new model fit or Target evaluation.


## W0032 addendum — consolidated Q&A applicability and outlier-grid metadata

The large organizer question table supplied on 2026-12-27 is a **shared register of questions from multiple participants**. A question's proposed method, score, feature, split or assumption must not be attributed to this project without an explicit organizer answer and independent project evidence. The applicability review is recorded in `docs/ORGANIZER_QA_APPLICABILITY_2026-12-27.md`.

Two clarifications change how the earlier W0031 narrative should be read:
- Q13 explicitly answers the semantic phase order: three sequential thermal cycles correspond to UserLabel purge → analyte → air; Cycle=1 has historical/no independent meaning. The phase semantics are therefore answered, not unknown.
- Q40 says service/unstabilized zones (air/analyte replacement, ~300 °C dwell and transition subcycles) may be researched but must not be used by the target model/demo. PT-005 v2 selects the main high→low→high V inside each UserLabel phase and is aligned with that general direction, but its source-derived thresholds are not official numeric organizer bounds. Q61's question whether positions below 200 °C are allowed has no recorded answer. Treat >=200 °C as primary in EXP-027 and <200 °C as Source-only sensitivity.

**Outlier census metadata correction:** the EXP-026 heating outlier census contains 13 grid_temp_c values that all disagree with the PT-005 v2 grid configured as 100 points from 168 to 395 °C. The actual grid temperature must be reconstructed from grid_index and the config, not read from grid_temp_c. Correct positions include index 3 = 174.879 °C, index 87 = 367.485 °C and index 97 = 390.414 °C. Seven of the 13 flags are below 200 °C; six are >=200 °C. EXP-027 explicitly used grid_index + config and reports 13/13 metadata mismatches. Do not infer the physical cause of the wrong census column from the current evidence.

A further semantic distinction: PT-005 X is the compensated conductance feature for the analyte phase relative to the average of the two air-phase curves (using the frozen compensation direction). The X tensor values are not raw resistance in ohms. The flagged values must not be described as resistance outliers.

The Q&A review and EXP-027 do not alter any earlier EXP-026 metric, Source/Target boundary, PT-005 cache or production path.
