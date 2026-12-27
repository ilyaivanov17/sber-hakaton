# EXP-025 run-bound preregistration provenance correction

**Date:** 2026-12-27
**Scope:** provenance-only correction; no experiment, metric, split or cohort has been changed.

## 1. Actual registered run

The completed EXP-025 72-fit run is identified by its run manifest and preflight:

- Experiment ID: `exp025_pack_local_cross_sensor_date_holdout_pt005_v1`
- Input fingerprint: `9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a`
- Preregistration SHA-256 bound into `fingerprint_components.preregistration_sha256`: `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`
- Run-bound preregistration path: `experiments/exp025_pack_local_cross_sensor_pt005_preregistration.md`

The exact file was present in the local repository and its raw SHA-256 was independently recomputed as `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`. It is 104 lines / 8,621 bytes, contains no per-measurement sample IDs or absolute Windows user paths, and declares the 2,868-ID SourcePlan cohort. This file is now retained at its original path so the actual run-bound protocol can be recovered and verified from the repository.

The registered protocol defines Pack-local class spaces, 12 acquisition-date outer folds (3/2/4/3 by Pack), two independent training directions, three seeds and 72 total fits. The local run manifests and OOF audit remain the authoritative evidence that the registered run completed.

## 2. Separate 2,867-ID preflight-only registration

The tracked document `docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md` is a distinct 2,867-ID protocol version that excludes one disputed Pack_3 record. Its LF-normalized SHA-256 is `174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0`, matching the hash recorded in the earlier W0028 handoff. Its associated `reports/exp025_pt005_pack_local_source_cv_20261225/preflight.json` explicitly states `preflight_only=true` and `training_performed=false`. It is not the preflight or preregistration bound to the completed 72-fit run.

The Windows working copy stores CRLF line endings; its raw-byte SHA differs from the LF-normalized hash, but this is only a line-ending representation difference. The document's normalized content matches the original hash.

Both registration files are therefore retained with their distinct roles:
- `experiments/exp025_pack_local_cross_sensor_pt005_preregistration.md`: actual run-bound 2,868-ID EXP-025 registration.
- `docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md`: separate 2,867-ID preflight-only protocol; not a substitute for the actual run-bound record.

## 3. What this correction does and does not change

- It restores exact public traceability from the completed EXP-025 run manifest to the preregistration used before the prediction run.
- It does not change any EXP-025 or EXP-026 cohort, prediction, score, integrity result or interpretation.
- It does not change the SourceTrainPlan, PT-005 cache fingerprint, M0, PT-004, P8, M23 or Target protocol.
- It does not publish raw Source CSVs, PT-005 tensors/cache, checkpoints, sample-level predictions or measurement IDs.
- The 2,867-ID preflight-only protocol remains intact as a separate record; it is not deleted or retroactively relabelled as the training protocol.

The EXP-026 aggregate audit and W0031/W0032 worklog entries retain the chronology of when the discrepancy was discovered. This file is the subsequent provenance closure; earlier history is not rewritten.

## 4. Actual run-bound aggregate metrics and W0035 erratum (2026-12-27)

W0035 inspected the actual trained run's metric outputs and compared them with the older summary in `reports/exp025_pt005_pack_local_source_cv_20261225/`. The actual run-bound metric files are:

| Actual run-bound artifact | Content | SHA-256 |
|---|---|---|
| `artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_run_metrics.csv` | 72 fit-level cross-sensor metric rows; each row includes a 7x7 confusion matrix and class support | `711272491b6dd52a0a439cb4793721108c7a6f46dd53d1b029750fb493fe00cd` |
| `artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_per_class_metrics.csv` | 504 run x Pack-local class rows | `69826e59fdd24eb763ab01fc7e296c5bd4c1c607f44bfaffd740cb22125b6b8e` |
| `artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_summary.json` | Actual 8 Pack x direction run-BACC contexts and global summaries | `21931658a9bd6fc36c397037e77a590d06944563dc15cd597cd99aed949f44f3` |

The actual run is cross-sensor only: 72 fits, 12 date folds, 72 prediction files and 17,193 prediction rows. The independent audit reports PASS, no Target-label access and zero errors. Recomputed metrics from the actual run-bound files:

- Equal-weight mean of the eight Pack/direction run-BACC contexts: **0.281841025**.
- Mean across the 72 run-level BACC rows: **0.283833586**.
- Mean context BACC over four Packs: A->B **0.303006164**; B->A **0.260675887**.
- Pack/direction context means: Pack_1 A->B 0.301664 / B->A 0.322498; Pack_2 0.304448 / 0.216931; Pack_3 0.302990 / 0.266211; Pack_4 0.302923 / 0.237063.

**Important: the older report summary is a different lineage, not the actual run-bound summary.** `reports/exp025_pt005_pack_local_source_cv_20261225/summary.json` has SHA-256 `96761b840f9656022e69e7b38392a3528e0c8f7c300c170e0e8884cf78ee3082`, run fingerprint `5cd08018603edace5d1a8b761ab57c06c9cf6c911156d2897cda81e6a0c34c61`, preregistration SHA `174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0`, and records 72 completed fits / 144 OOF prediction sets / training_performed=true. Its referenced `reports/exp025_pt005_pack_local_source_cv_20261225/preflight.json` has SHA-256 `8e46bdc5f3189d11fdcbacb8149ff873eb73e30cf1a454570ef2c8fb435c3921` and declares `preflight_only=true` / `training_performed=false`. The summary's `run_components` and the preflight metadata do not agree on the training status and belong to the separate 2,867-ID lineage, not the actual run manifest in section 1. This internal conflict is unresolved. The old summary's same-sensor values (A->A 0.490973 / B->B 0.504948 / mean 0.497961) and 144 prediction-set count must therefore **not** be attributed to the actual 2,868-ID run.

The actual trained EXP-025 registration has one cross-sensor evaluation direction pair per fit, not a same-sensor control. Use EXP-026 as the separate matched common-ID cross-vs-same control: 2,863 IDs, cross BACC 0.283834, same-sensor BACC 0.487901, paired difference -0.204068. Keep these estimands distinct in all future documentation and analysis.

W0035 does not change any experiment, split, fit, prediction or score. It corrects metric attribution and links the actual run-bound aggregate files to the restored preregistration and integrity audit. The chronological W0026 worklog is retained; the W0035 erratum supersedes its misattributed EXP-025 summary metrics.
