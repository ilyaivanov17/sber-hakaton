# W0091 — Real Source-Only Training Pilots (2026-12-28)

## Authorization and boundary

On 2026-12-28 the project owner explicitly authorized bounded real Source-only training.

This iteration used Source measurements only. No Target raw files, Target feature caches, Target labels, Target predictions, Target calibration, Target adaptation, or Target evaluation were accessed. The historical M18 humidity CSV was deliberately not reused because its builder traverses the broader measurement manifest. Humidity features for M24 were rebuilt directly from the selected Pack's Source raw CSVs only.

All experiments below are research diagnostics. They are **not competition-eligible** because the legacy M13/PT-004 and PT-005 preprocessing paths remain `Q40_UNVERIFIED`; no real Q40 annotation/review/adjudication evidence was attached.

## M23 — Phase-Residual pilot

Runner: `scripts/run_m23_pack3_phase_residual_source_pilot.py`

- Pack: Pack_3 only; Pack-local seven-class labels.
- Source split: train dates 2026-10-16 through 2026-10-18; outer Source test date 2026-10-19.
- Direction: A→B and B→A.
- Seed: 42; 30 fixed epochs; batch size 128.
- Same paired cohort for both directions: 805 train / 220 outer-test measurements.
- Feature path: legacy PT-005 Phase-Residual builder, explicitly `Q40_UNVERIFIED`.
- Matched PT-005 control was trained on the same IDs and split.

| Direction | Phase-Residual BACC | PT-005 control BACC | Delta |
|---|---:|---:|---:|
| A→B | 0.142857 | 0.281106 | -0.138249 |
| B→A | 0.267060 | 0.173616 | +0.093445 |

Interpretation: the Phase-Residual model collapsed to one dominant prediction in A→B and was better in B→A. This single-date/single-seed pilot does not establish a general gain. Phase-Residual is not promoted.

## M24 — Pack-local M22 Source CV

Runner: `scripts/run_m24_packlocal_m22_source_cv.py`

Protocol:
- Each Pack was trained and evaluated independently; no cross-Pack label pooling.
- Both transfer directions were evaluated.
- Outer folds hold out a complete Source measurement date.
- Where at least two dates remained in outer TRAIN, inner leave-one-date-out validation selected the lower-median refit epoch. Pack_2 has only two eligible dates, so it used the preregistered fixed-epoch fallback (30 epochs).
- Three seeds: 42, 43, 44.
- M13 control uses the existing M13 PT-004 Source feature cache. M22 adds humidity features rebuilt from Source raw files for the same Pack and uses the frozen alpha=0.5 training objective.
- The one-Pack M22 weights reduce to class balancing within that Pack; they do not imply cross-Pack pooling.
- No Target data or historical mixed-cohort M18 humidity CSV was used.

### Results

| Pack | Paired Source measurements | Outer runs per model | M13 control BACC | M22 BACC | Delta |
|---|---:|---:|---:|---:|---:|
| Pack_1 | 793 | 18 | 0.300212 | 0.316464 | +0.016252 |
| Pack_2 | 415 | 12 | 0.267392 | 0.272044 | +0.004652 |
| Pack_3 | 1,024 | 24 | 0.300937 | 0.369682 | +0.068745 |
| Pack_4 | 485 | 18 | 0.190543 | 0.182643 | -0.007900 |

Equal-Pack mean (not pooled sample-weighted BACC):
- M13 control: **0.264771**
- M22: **0.285208**
- Difference: **+0.020437**

M22's strongest signal is Pack_3. Pack_1 and Pack_2 gains are small; Pack_4 does not improve. Do not claim a uniform all-Pack gain.

### Cohort caveat

The Pack_4 Source manifest contains 635 primary-CV-eligible measurements, but only 485 IDs intersected with both M13 A/B Source feature caches. The 150-ID discrepancy is unresolved. Pack_4 M24 metrics are therefore incomplete-cohort diagnostics and must not be used as a full-Pack estimate until the missing feature-cache coverage is audited.

Pack_3's Source manifest has 1,025 rows; 1,024 paired IDs intersected with both M13 A/B Source caches. This is the cohort used for M24 Pack_3.

### Runtime and artifacts

Measured end-to-end runtimes:
- M23 Pack_3 Phase-Residual pilot: approximately 740 seconds.
- M24 Pack_3: 513.13 seconds.
- M24 Pack_1: 147.18 seconds.
- M24 Pack_2: 81.09 seconds.
- M24 Pack_4: 110.95 seconds.

Artifacts:
- `artifacts/m23_pack3_phase_residual_source_pilot_20261228/`
- `artifacts/m24_pack3_m22_packlocal_source_cv_20261228/`
- `artifacts/m24_pack_1_m22_packlocal_source_cv_20261228/`
- `artifacts/m24_pack_2_m22_packlocal_source_cv_20261228/`
- `artifacts/m24_pack_4_m22_packlocal_source_cv_20261228/`

M24 writes per-run metrics, inner epoch diagnostics, outer predictions, Source-only humidity features, and SHA-256 hashes for the Source raw inputs. The Pack_3, Pack_1, Pack_2, and Pack_4 summaries all declare `target_data_used=false` and `q40_status=Q40_UNVERIFIED`.

## W0036 gate update

- Owner authorization for bounded real Source-only training: **RECEIVED**.
- Source-only training and date-held-out Source evaluation: **EXECUTED**.
- H1 real Q40 evidence/review/adjudication: **OPEN**.
- H2 independent authorized Target evaluation: **NOT TOUCHED / OPEN**.
- H3 final frozen preregistration: **OPEN**; these pilots do not replace the required freeze.
- H4 compute pilot: preliminary runtimes measured; full budget/cap still requires owner review.
- Official WASS/BA1/BA2 aggregation and calibration protocol: **not resolved by these Source BACC results**.

## Decision and next work

1. Keep M22 as a research candidate, with Pack_3 the strongest current result. Do not promote it to a final model.
2. Audit why Pack_4 has 150 missing paired Source feature-cache IDs; reconcile manifest, source plan, sensor manifests, and feature-support exclusions.
3. Produce per-class recall/confusion analysis for Pack_3 M22, especially the weak B→A held-out 2026-10-19 context, and for Pack_4.
4. Re-run the Pack-local M22 comparison only after the Pack_4 cohort discrepancy is explained; do not silently substitute the 485-row cohort.
5. Build real Q40 annotation/review/adjudication evidence and validate the W0084 exact mapping on real Source files before any protected Phase-Residual run.
6. Continue to keep Target completely isolated. No Target access is implied by this Source-only authorization.

## Verification and Git handling

- Both new runners passed Python 3.12.1 `py_compile`.
- The W0085 full suite result (717 passed, 11 skipped) predates these runner-only additions; the full suite was not rerun in W0091.
- No Git add, commit, push, merge, rebase, reset, clean, or force-push was performed.
- Existing dirty working tree and untracked files were preserved.

## Verification addendum

- M23 completed in 739.86 seconds; 1,025 paired Pack_3 Source measurements were feature-ready; zero sensor-file build failures.
- Both runners passed Python 3.12.1 py_compile after the Pack parameterization/rename.
- Focused synthetic regression tests: **33 passed, 16 subtests passed** across M18 humidity, M22 loss, nested Source CV, and Phase-Residual training.
- The W0085 full suite result (717 passed, 11 skipped) was not rerun after these runner-only additions.
- git diff --check still reports the previously known trailing whitespace in docs/ORGANIZER_QA_APPLICABILITY_2026-12-27.md and a line-ending warning for .gitignore; no new tracked source changes were staged.

### Pack_4 feature-support audit detail

The existing M13 Source exclusion report resolves the 150-pair discrepancy:
- Source plan: 635 Pack_4 measurements.
- Sensor A: 497 loaded; 137 have status no_feature_support; 1 is absent from the sensor manifest.
- Sensor B: 617 loaded; 18 have status no_feature_support.
- The A/B intersection is 485 paired measurements, which is the M24 Pack_4 cohort.
- Sensor-A failures occur on all three dates (25 / 69 / 43 for 2026-10-19 / 20 / 21) and across all seven classes; they are not a single-class exclusion.

This points to a systematic sensor-A feature-support problem in the legacy PT-004 cache, not a random row-count discrepancy. It must be diagnosed before Pack_4 model comparisons are treated as representative.
