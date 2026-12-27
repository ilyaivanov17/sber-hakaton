# EXP-028 - read-only Source OOF error decomposition

Status: PREREGISTERED BEFORE EXECUTION
Registration date: 2026-12-27
Scope: Source-only, aggregate-artifact analysis; no new model evaluation.

## 1. Research question

Describe where the existing PT-005 Source OOF classifier fails, at the resolution already available in the verified summaries: Pack x transfer direction x held-out date x Pack-local class. Compare cross-sensor class errors against same-sensor controls, then place the class-level results next to the independently audited EXP-026 common-ID confusion comparison and EXP-027 paired feature-shift summaries.

The purpose is diagnostic prioritization, not model selection. No causal interpretation of feature shift is allowed.

## 2. Frozen input artifacts and integrity anchors

Only the following already-produced aggregate outputs may be read:

| Artifact | Role | SHA-256 |
|---|---|---|
| `reports/exp025_pt005_pack_local_source_cv_20261225/summary.json` | 144 date-fold metric/confusion rows and 48 aggregate rows | `96761b840f9656022e69e7b38392a3528e0c8f7c300c170e0e8884cf78ee3082` |
| `reports/exp025_pt005_pack_local_source_cv_20261225/integrity_audit.json` | Independent 72-fit / 144-prediction OOF audit | `7460c6efd963722a335c7243619534e3e7aab1fefcf7addb74ca9c34afec1290` |
| `reports/exp026_registered_20261225/per_class_sensor_shift_comparison.json` | Eight Pack/direction contexts with cross/same confusion matrices on 2,863 common Source IDs | `a40e88b66867e54fe0a74b3f3c218976d7d5c0b212b938d1651c6edc0b12260d` |
| `reports/exp026_registered_20261225/prediction_integrity_audit.json` | EXP-026 prediction lock and integrity audit | `43f7ba743def3fac07ef012130a2a3376939fd8c319349f1e41317ef553b282d` |
| `reports/exp027_source_paired_shift_robust_20261227/aggregate_pooled_primary.csv` | Pack-local class x R1/R2 x heating/cooling robust shift cells | `9b326bf2027fc487c10173fee16663dd7d947c3a4e7d0abe225cfa4cfb37b728` |
| `reports/exp027_source_paired_shift_robust_20261227/aggregate_by_date_primary.csv` | Date-level paired shift summaries | `bc35a7d5993b85b3800dbe18ad9af7d6f9077dccdbbefd311fb9551088407b51` |
| `reports/exp027_source_paired_shift_robust_20261227/diagnostic_summary.json` | EXP-027 cohort, primary decision and scope boundary | `0a59cd54c53695efb9d2b1364da27ef979f4c5dad796596972e9582e86c44f05` |

Do not read local prediction CSVs, sample-level identifiers, raw Source CSVs, cache tensors, checkpoints, Target files or any files under the hidden run output directories. The EXP-025 summary JSON contains the necessary 144 confusion matrices and class supports; EXP-026 and EXP-027 aggregate summaries are sufficient for the registered comparisons.

## 3. Analysis contract

### 3.1 EXP-025 date-fold reconstruction

- Canonical class order is `air`, `Analyte_1`, ..., `Analyte_6`, Pack-local within each Pack.
- There must be exactly 144 `fold_metric_rows`: 12 unique Pack/date folds x 2 training-source directions x 2 modes (`cross_sensor`, `same_sensor`) x 3 seeds (42, 43, 44).
- For every Pack/fold/training-source/mode group, all three seeds must be present once.
- Every confusion matrix must be 7x7, non-negative integer counts, and sum to its `sample_count`. Its row sums must equal `class_support`.
- Within each Pack/fold/training-source, cross and same modes must have identical per-class support. Seed-level support must be identical across the three seeds. Any mismatch is a hard stop, not a row to drop silently.
- Sum the three seed confusion matrices within each Pack/fold/direction/mode. Derive per-class recall from diagonal / true-class support. Also derive seven-class BACC from the summed matrix; do not average rounded CSV metrics.
- A date-fold prediction count contains three predictions per unique Source measurement (one per seed). Report unique-measurement support separately from seed-repeated prediction support.

### 3.2 Pack/direction/class aggregation

Produce both (a) support-weighted pooled recall from summed integer confusion counts across date folds and (b) the unweighted mean of the per-date-fold recalls. Report how many date folds have cross recall below same-sensor recall. Keep each Pack separate; never pool local `Analyte_i` labels across Packs.

For every Pack/direction/true-class/predicted-class cell, retain cross and same off-diagonal counts. The dominant failure destination is the most frequent incorrect predicted class; ties are broken by canonical class order. Do not treat the diagonal as an error destination.

### 3.3 EXP-026 common-ID comparison

- Validate exactly eight contexts (`Pack_1`..`Pack_4` x `source_A`/`source_B`).
- Validate that each 7x7 cross and same confusion matrix sums to its declared scored-row count and that cross/same true-class row supports match.
- Derive per-class cross recall, same recall, their difference, support, and top cross-sensor error destination. This context is aggregated across three seeds and uses 2,863 common Source IDs; it is a separate common-ID control, not a replacement for the EXP-025 date-fold breakdown.

### 3.4 EXP-027 shift overlay

Join by the exact `(pack, class_label)` key, with the Pack-local prefix preserved. Carry through the four primary R1/R2 x heating/cooling cells per class: signed A-minus-B median delta, robust standardized effect, eligible pair count, common-mask coverage and repeatability flag. No pooled class-index inference and no correlation/causality claim.

## 4. Outputs

Write only aggregate reports under the local, ignored directory `reports/exp028_source_oof_error_decomposition_20261227/`:

- `fold_direction_metrics.csv` - one row per Pack/date/direction with cross and same BACC/accuracy, prediction counts and unique measurement count.
- `fold_direction_class_metrics.csv` - one row per Pack/date/direction/local class with support and cross/same recall/error counts.
- `pack_direction_class_summary.csv` - one row per Pack/direction/local class with pooled and date-mean recall, paired delta, date consistency and dominant error destination.
- `pack_direction_confusion_destinations.csv` - long-form cross/same counts for each true/predicted Pack-local class pair.
- `exp026_common_id_class_metrics.csv` - the eight matched contexts x seven local classes.
- `exp027_shift_overlay.csv` - EXP-025/026 error metrics joined to the four EXP-027 primary shift cells per Pack/direction/class.
- `integrity_summary.json` - input hashes, row counts, all validations, scope boundaries and output hashes.

Write `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md` only after the output validation passes. No sample-level tables are permitted.

## 5. Stop / acceptance criteria

Proceed only if every integrity check in sections 3.1-3.4 passes. Acceptance is a complete, reproducible aggregate decomposition with all 4 Packs, both directions, 12 folds, 7 Pack-local classes and the expected 3 seeds. There is no model GO/NO-GO and no Target-performance claim in this experiment.

If support, confusion shapes, hashes or run cardinalities differ from these registered inputs, stop and document the discrepancy. Do not repair by dropping rows, changing class order, or reconstructing missing data from raw files.

## 6. Explicit exclusions

No training, inference, calibration, transform fitting, threshold tuning, pseudo-labeling, raw CSV processing, cache access/rebuild, checkpoint access, Target data or Target labels. Do not alter M0, PT-004, P8, PT-005 or M23. Do not rerun EXP-025, EXP-026 or EXP-027. Do not publish sample IDs or sample-level predictions.
## 7. Amendment 1 — actual run-bound EXP-025 aggregate sources (2026-12-27)

### 7.1 Why this amendment is required

The initial EXP-028 exploratory runner used reports/exp025_pt005_pack_local_source_cv_20261225/summary.json. A hash/provenance check established that this file has run fingerprint 5cd08018603edace5d1a8b761ab57c06c9cf6c911156d2897cda81e6a0c34c61 and preregistration SHA 174b8b80...; it belongs to a distinct 2,867-ID lineage, not the actual 2,868-ID trained EXP-025 run. Its companion preflight.json says preflight_only=true and training_performed=false, while the summary itself says training_performed=true, completed_fits=72 and OOF prediction sets=144. This internal conflict is unresolved. Its metrics are therefore **not attributed to the actual run-bound EXP-025**. The first exploratory output directory reports/exp028_source_oof_error_decomposition_20261227/ is superseded and must not be used in the results report.

The actual 72-fit EXP-025 is bound by:
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/run_manifest.json, SHA-256 84083bbd0bd19f7dcbc788513000090ddbf2ecf1892914b541410eeb79acf0fa;
- input fingerprint 9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a;
- preregistration SHA-256 3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684;
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/preflight_report.json, SHA-256 37bafeada636ee6e547f33d9d75b28d212225e751b9d52c4cc04387b7a254a23;
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/predictions_lock.json, SHA-256 28a464eabbf278db464e78d24ef9d24784c4e21ab2f100101f8c36eeb3a14e5e;
- reports/exp025_registered_20261225/prediction_integrity_audit.json, SHA-256 491687fa33b7b6ca8191ac3bdb9a1d194ae07391177db73ea88f254736d67e61.

The prediction lock and integrity audit agree: 72 locked prediction files, 17,193 prediction rows, 72 runs, target labels not accessed, and zero audit errors.

### 7.2 Correct run-bound aggregate inputs

The valid EXP-025 OOF inputs for this decomposition are the actual aggregate metric files:
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_run_metrics.csv, SHA-256 711272491b6dd52a0a439cb4793721108c7a6f46dd53d1b029750fb493fe00cd (72 run-level rows with 7x7 confusion matrix and class support per run);
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_per_class_metrics.csv, SHA-256 69826e59fdd24eb763ab01fc7e296c5bd4c1c607f44bfaffd740cb22125b6b8e (504 run x Pack-local class rows);
- artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_summary.json, SHA-256 21931658a9bd6fc36c397037e77a590d06944563dc15cd597cd99aed949f44f3 (actual run-bound 8-context summary).

These aggregate files contain no sample IDs or sample-level predictions. The runner must verify that the 72 confusion matrices are 7x7, that matrix totals equal n_test, that row supports equal class_support, and that every per-class recall reproduces from its run matrix. Cardinality is 72 run rows / 504 class rows, with 12 date folds x 2 directions x 3 seeds. This actual run is cross-sensor only; **do not invent a date-fold same-sensor metric from the old preflight-only summary**.

### 7.3 Cohort and common-ID alignment

The actual run-bound preflight establishes the full feature-ready cross TEST cohorts:
- Pack_1: A→B 793; B→A 793.
- Pack_2: A→B 415; B→A 411 (four A-side records were not feature-ready).
- Pack_3: A→B 1,025; B→A 1,025.
- Pack_4: A→B 635; B→A 634 (one A-side record was not feature-ready).

Thus the actual cross-sensor OOF full cohort contains 2,868 A→B and 2,863 B→A measurements, with side-specific TEST sets as already documented in EXP-026.

The EXP-026 class confusion file reports/exp026_registered_20261225/per_class_sensor_shift_comparison.json is a separate **matched common-ID comparison**, 2,863 synchronized Source IDs. Its eight cross/same confusion matrices are valid for their declared common-ID intersection. A direct matrix comparison to actual EXP-025 full-cross run metrics confirms:
- Pack_1 A→B and B→A: exact matrix equality;
- Pack_2 B→A: exact matrix equality; Pack_2 A→B: common matrix excludes four A-side-not-ready records (12 prediction rows over 3 seeds);
- Pack_3 A→B and B→A: exact matrix equality;
- Pack_4 B→A: exact matrix equality; Pack_4 A→B: common matrix excludes one A-side-not-ready record (3 prediction rows over 3 seeds).

No other confusion-cell discrepancies were found. Preserve this distinction in all tables: EXP-025 date-fold results use the actual full direction-specific feature-ready cross cohorts; EXP-026 cross-vs-same class comparisons use the 2,863-ID intersection. Do not label the full EXP-025 cohort itself as fully paired across both directions.

### 7.4 Revised valid execution contract

Amend sections 2–4 as follows for the corrected execution:
1. Read the actual run-bound manifest/preflight/lock and prediction integrity audit above.
2. Build the date-fold cross-sensor decomposition from the three actual EXP-025 aggregate metrics files above. There are 72 run rows, 24 Pack x date x direction groups and 168 Pack x date x direction x class rows.
3. Build the EXP-026 class-level cross-vs-same comparison separately from its 8 context matrices (56 class rows), explicitly marked as the 2,863-ID common cohort.
4. Join EXP-027 only on exact Pack-local (pack, class_label) keys and retain its primary R1/R2 x heating/cooling cell measures. This is descriptive only.
5. The corrected output path is reports/exp028_source_oof_error_decomposition_runbound_20261227/. The prior reports/exp028_source_oof_error_decomposition_20261227/ directory is superseded because it consumed the stale preflight-only EXP-025 summary.

This amendment records the discovered source-selection issue transparently. The corrected run is not claimed to have been preregistered before the initial exploratory attempt; it is a corrected, hash-bound read-only analysis with the amendment fixed before the corrected run. No model or Target evaluation is authorized.
