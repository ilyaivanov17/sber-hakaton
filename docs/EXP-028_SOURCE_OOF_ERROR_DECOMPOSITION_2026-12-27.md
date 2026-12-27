# EXP-028 — run-bound Source OOF error decomposition (2026-12-27)

Status: COMPLETED — corrected, read-only, run-bound aggregate analysis
Scope: EXP-025 actual 72-fit Source OOF metrics + EXP-026 matched common-ID confusion comparison + EXP-027 aggregate feature-shift overlay. No new model evaluation.

## 1. Purpose and correction of the first exploratory attempt

The objective was to identify which Pack-local classes and transfer directions account for the Source cross-sensor error, while separating full direction-specific OOF cohorts from the EXP-026 matched common-ID subset.

The first exploratory implementation selected reports/exp025_pt005_pack_local_source_cv_20261225/summary.json. A provenance check found that file belongs to a different 2,867-ID lineage: run fingerprint 5cd08018603edace5d1a8b761ab57c06c9cf6c911156d2897cda81e6a0c34c61 and preregistration SHA 174b8b80... . Its companion preflight.json declares preflight_only=true and training_performed=false, while summary.json reports training_performed=true, 72 completed fits and 144 OOF prediction sets. That internal disagreement is unresolved, and this lineage does not match the actual 2,868-ID run manifest (fingerprint 9cd68e...). Those metrics cannot be attributed to the actual registered run. Its output folder reports/exp028_source_oof_error_decomposition_20261227/ is superseded and is not used in this report.

The corrected analysis uses the actual EXP-025 run-bound artifacts: input fingerprint 9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a and the restored 2,868-ID preregistration SHA 3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684. The correction is explicitly recorded in Amendment 1 of experiments/exp028_source_oof_error_decomposition_preregistration.md. The corrected output is local at reports/exp028_source_oof_error_decomposition_final_20261227/.

## 2. Run-bound provenance and validation

Actual EXP-025 aggregate input files:
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_run_metrics.csv — 72 run rows with 7x7 confusion matrix per fit; SHA-256 711272491b6dd52a0a439cb4793721108c7a6f46dd53d1b029750fb493fe00cd.
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_per_class_metrics.csv — 504 run x Pack-local class rows; SHA-256 69826e59fdd24eb763ab01fc7e296c5bd4c1c607f44bfaffd740cb22125b6b8e.
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_summary.json — actual 8-context summary; SHA-256 21931658a9bd6fc36c397037e77a590d06944563dc15cd597cd99aed949f44f3.
- Actual run manifest SHA-256 84083bbd0bd19f7dcbc788513000090ddbf2ecf1892914b541410eeb79acf0fa; actual preflight SHA-256 37bafeada636ee6e547f33d9d75b28d212225e751b9d52c4cc04387b7a254a23; actual prediction lock SHA-256 28a464eabbf278db464e78d24ef9d24784c4e21ab2f100101f8c36eeb3a14e5e.
- Actual prediction-integrity audit reports PASS: 72 runs, 17,193 prediction rows, Target labels not accessed, zero errors; audit SHA-256 491687fa33b7b6ca8191ac3bdb9a1d194ae07391177db73ea88f254736d67e61.

Checks performed:
- 72 run metrics and 504 per-class rows present; 12 date folds x 2 directions x 3 seeds.
- Every run confusion matrix is 7x7, sums to n_test, and its row supports equal class_support.
- Per-class support and recall reproduce from the corresponding run confusion matrix for all 504 rows.
- Every date/direction fold has exactly seeds 42, 43 and 44; the run TEST count equals actual run-bound preflight feature-ready count.
- Recomputed equal-weight mean of the eight Pack x direction run-BACC contexts is 0.28184102501179037; this exactly matches actual exp025_summary.json. Recomputed mean across 72 run rows is 0.2838335859676762; it also matches the actual summary exactly.
- The 8 EXP-026 class-confusion contexts have correct 7-class order, support and matrix totals. Cross matrices are verified subsets of the actual EXP-025 full-cohort cross matrices.
- All 112 EXP-027 primary feature-shift cells were validated before overlay.

## 3. Cohort definitions — do not mix the denominators

The actual EXP-025 full cross-sensor OOF cohorts are direction-specific:

| Pack | A→B measurements | B→A measurements |
|---|---:|---:|
| Pack_1 | 793 | 793 |
| Pack_2 | 415 | 411 |
| Pack_3 | 1,025 | 1,025 |
| Pack_4 | 635 | 634 |
| **Total** | **2,868** | **2,863** |

The EXP-026 cross-vs-same class-confusion comparison uses the matched 2,863-ID intersection: Pack_1 793, Pack_2 411, Pack_3 1,025, Pack_4 634. Matrix-level reconciliation confirms that its cross matrix is the actual EXP-025 full-cross matrix minus only:
- four A-side-not-ready records in Pack_2 A→B (12 prediction rows over 3 seeds);
- one A-side-not-ready record in Pack_4 A→B (3 prediction rows over 3 seeds).

The other six Pack/direction contexts match exactly. Therefore this report keeps the full EXP-025 date-fold cross results and the EXP-026 matched common-ID cross-vs-same results in separate tables. EXP-025 is not described as having identical A→B and B→A TEST IDs.

## 4. EXP-025 actual full-cohort Source OOF results

The table shows two distinct BACC aggregations. “Mean run BACC” averages the actual run-level BACC values across the three seeds and date folds; it reproduces the organizer-style equal-weight context summary recorded in the actual EXP-025 summary. “Pooled confusion BACC” is calculated after summing integer confusion counts across folds and seeds, then computing class recalls. They answer different weighting questions and must not be interchanged.

| Pack | Direction | Mean run BACC | Pooled confusion BACC | Unique measurements |
|---|---|---:|---:|---:|
| Pack_1 | A→B | 0.301664 | 0.310722 | 793 |
| Pack_1 | B→A | 0.322498 | 0.328848 | 793 |
| Pack_2 | A→B | 0.304448 | 0.302906 | 415 |
| Pack_2 | B→A | 0.216931 | 0.207140 | 411 |
| Pack_3 | A→B | 0.302990 | 0.290957 | 1,025 |
| Pack_3 | B→A | 0.266211 | 0.259448 | 1,025 |
| Pack_4 | A→B | 0.302923 | 0.288233 | 635 |
| Pack_4 | B→A | 0.237063 | 0.260847 | 634 |

Global actual-run references: equal-weight mean of the eight Pack/direction contexts = **0.281841**; mean across 72 run rows = **0.283834**. These remain Source diagnostics, not Target BACC.

The 24 date-fold/direction aggregates have cross BACC between 0.143 and 0.395; none exceeds 0.5. The lowest observed fold is Pack_2 B→A on 2026-10-13 (0.143), followed by Pack_4 B→A on 2026-10-19 (0.164).

## 5. Pack-local error structure

The dominant failure is not one uniform confusion pattern. It changes with Pack and transfer direction:

- **Pack_1 A→B:** Analyte_2 and Analyte_5 have zero pooled recall; Analyte_6 recall is 0.066. These classes are most often predicted as Analyte_1. Analyte_2 and Analyte_5 have zero recall in all three date folds.
- **Pack_1 B→A:** Analyte_3 recall is 0.021 and Analyte_1 is 0.095; dominant error destinations are Analyte_1 and Analyte_6.
- **Pack_2 A→B:** Analyte_1 and Analyte_6 have zero pooled recall; Analyte_4 recall is 0.027. These errors are concentrated toward Analyte_5.
- **Pack_2 B→A:** Analyte_1, Analyte_2 and Analyte_3 all have zero recall in both date folds and are most often predicted as air. This is a strong direction-specific collapse; pooled air recall is 1.000, while class recall for the three affected analytes is zero.
- **Pack_3 A→B:** Analyte_4 and Analyte_5 have zero recall in all four date folds; Analyte_2 recall is 0.021. These classes are predominantly mapped to Analyte_1.
- **Pack_3 B→A:** Analyte_3 recall is 0.005, Analyte_4 0.019 and Analyte_1 0.074. Their dominant destinations are Analyte_5 or Analyte_6.
- **Pack_4 A→B:** Analyte_1, Analyte_2 and Analyte_4 have zero recall in all three date folds; their dominant destination is Analyte_6.
- **Pack_4 B→A:** Analyte_1, Analyte_2, Analyte_4, Analyte_5 and Analyte_6 have zero pooled recall across all three date folds; their dominant destination is Analyte_3.

Air recall remains high in most contexts, but not uniformly: Pack_2 A→B is 0.662 and Pack_3 B→A is 0.551. Thus the poor BACC cannot be attributed solely to air/analyte separation.

The largest accumulated error destinations (counts across date folds and 3 seeds, not unique measurements) include Pack_3 A→B Analyte_2→Analyte_1 (419), Analyte_6→Analyte_1 (378), Analyte_5→Analyte_1 (339), Analyte_3→Analyte_1 (326) and Analyte_4→Analyte_1 (311). Pack_4 B→A Analyte_5→Analyte_3 contributes 294.

## 6. EXP-026 matched common-ID cross-vs-same comparison

This table is computed from the eight 2,863-ID common-cohort confusion contexts, not from EXP-025 full direction-specific cohorts.

| Pack | Direction | Cross BACC | Same-sensor BACC | Difference |
|---|---|---:|---:|---:|
| Pack_1 | A→B | 0.310722 | 0.483800 | -0.173078 |
| Pack_1 | B→A | 0.328848 | 0.461410 | -0.132563 |
| Pack_2 | A→B | 0.304456 | 0.460236 | -0.155780 |
| Pack_2 | B→A | 0.207140 | 0.430740 | -0.223600 |
| Pack_3 | A→B | 0.290957 | 0.535778 | -0.244821 |
| Pack_3 | B→A | 0.259448 | 0.576806 | -0.317358 |
| Pack_4 | A→B | 0.288206 | 0.476590 | -0.188384 |
| Pack_4 | B→A | 0.260847 | 0.522882 | -0.262036 |

Cross BACC is lower than same-sensor BACC in **all 8/8** matched Pack/direction contexts. Pack_3 B→A has the largest paired context penalty (-0.317358), followed by Pack_4 B→A (-0.262036) and Pack_3 A→B (-0.244821).

## 7. Relationship to EXP-027 feature-shift evidence

For 28 Pack-local Pack/class groups, the four EXP-027 primary feature cells are counted once per Pack/class (R1/R2 x heating/cooling). Repeatability distribution: 12 groups have 4/4 repeatable cells, 9 have 2/4, 3 have 3/4, 3 have 1/4 and 1 has 0/4.

The descriptive Spearman rank correlation (average ranks for ties) between repeatable-cell count and the mean EXP-026 cross-minus-same class recall across both directions is **-0.4049**. Mean class-recall difference by repeatability count is: 0/4 -0.132; 1/4 -0.113; 2/4 -0.108; 3/4 -0.280; 4/4 -0.305. This is descriptive only: 28 Pack-local groups, no inferential test, no causal claim and no model selection.

Two counterexamples show why feature-shift repeatability is not a direct measure of harm:
- Pack_3 A→B Analyte_3: all four feature cells repeatable, but matched cross recall is 0.062 vs same-sensor 0.944 (delta -0.882).
- Pack_4 A→B Analyte_6: all four feature cells repeatable, yet matched cross recall is 0.982 vs same-sensor 0.130 (delta +0.853).

Pack_2 A→B Analyte_3 also has 4/4 repeatable feature cells and a negative class-recall delta (-0.469), while Analyte_5 has only 2/4 repeatable cells and a positive delta (+0.536). This heterogeneity means EXP-027 does not identify a universal correction or explain all classification errors.

## 8. Conclusions and decision

1. The actual EXP-025 cross-sensor error is severe and highly Pack-/direction-/class-dependent. Some direction/Pack contexts collapse several analytes into one destination class or into air.
2. The EXP-026 matched common-ID comparison independently confirms a cross-sensor penalty in all eight Pack/direction contexts.
3. The worst class failures recur across held-out dates, not just one anomalous fold. This makes them useful candidates for targeted follow-up diagnostics.
4. EXP-027 feature-shift repeatability is heterogeneous and cannot be treated as a direct proxy for classification harm. The broad heterogeneous-shift GO gate remains NO-GO (2/4 Packs passed; 3/4 required).
5. This analysis identifies error structure; it does not demonstrate a causal sensor mechanism, a corrective transformation, a model improvement or competition Target performance.

**Decision:** EXP-028 corrected run-bound aggregate decomposition is complete. Do not rerun EXP-025/026/027, rebuild PT-005, or start a model sweep on this evidence alone. The next research hypothesis must separately preregister which Pack-local failure modes it targets and what source-only validation would falsify it.

## 9. Outputs and integrity

Corrected local output directory: reports/exp028_source_oof_error_decomposition_final_20261227/

| Output | Rows | SHA-256 |
|---|---:|---|
| fold_direction_metrics.csv | 24 | 986e40793c4694f5b18aa7e072e49022275f424c92e348fba6361c084e36080b |
| fold_direction_class_metrics.csv | 168 | 1ba393fc20908b00a7f9af232a066901a0bce80d0041d783b2512500d5f15eda |
| pack_direction_class_summary.csv | 56 | e43241ad548835722e442fe7eb12d756e8a7d4c343bd395931b7ab2ba6a1c26c |
| pack_direction_confusion_destinations.csv | 1,176 | f38c394af81f3704a808b40f69c993927e2e407dcbc955659c34f814e026929b |
| pack_direction_bacc_summary.csv | 8 | 9277f4b4f8467c6ff491d593fdf38a7e2194336b0caf4131363a33e7ab30b527 |
| exp026_common_id_class_metrics.csv | 56 | cef1037120ed5e1c3712bd7e217935f994b05045385228c5cd5351e158071440 |
| exp026_cohort_reconciliation.csv | 8 | ce01f126dcff78da604fc0d400f8f2b04e17f2973c42333bbd1102177ec47a71 |
| exp027_shift_overlay.csv | 224 | e5e05339d33157e76a34a60758920d7c339adea572adee22b20a91e14abca853 |
| integrity_summary.json | - | `01b4d66039d0e19e3900fba315fd8e8a373cde5d2dd33b057138706296fb94ab` |

Corrected preregistration: `experiments/exp028_source_oof_error_decomposition_preregistration.md`, SHA-256 `f2c6648f4a406330112f121d5508de05f42e30bbea489a4ec166414b7940166a`. Corrected runner: `scripts/run_exp028_source_oof_error_decomposition_runbound.py`, SHA-256 `d9572b33ac4847bfe7f5cd9d138a7e75fad2acd5c3d662186e5d1b8cd3bde01a`; py_compile PASS. Corrected integrity summary SHA-256 `01b4d66039d0e19e3900fba315fd8e8a373cde5d2dd33b057138706296fb94ab`.

The first exploratory output directory remains local with a superseded marker; it is not used. No sample IDs, sample-level prediction files, raw CSVs, cache tensors, checkpoints or local output tables are included in Git.

Scope: no Target data/labels, training, inference, calibration, transform fitting, threshold tuning, pseudo-labeling, raw CSV read, cache read/rebuild, checkpoint access or production changes. The analysis consumed aggregate run-level/per-class metrics, lock/manifest/preflight metadata, and the already validated EXP-026/EXP-027 aggregate reports only.
