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