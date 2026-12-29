# W0093 — M41/M42 read-only integrity audit (29.12.2026)

**Status:** static audit completed; no experiment, test, training, inference, cache build, or Target operation was performed. Historical artifacts and scripts were not changed.

## 1. Decision question and scope

Close the next item in Section 11 of `PROJECT_WORKING_PROTOCOL_2026-12-29.md`: inspect M41/M42 code and recorded outputs for disabled checks, output overwrite hazards, fold/metric integrity, nested-selection status, and exact information-regime classification.

Reviewed:
- `scripts/team6_m41_lda_variants.py`
- `scripts/team6_m41_nested_p123_lda.py`
- `scripts/team6_m41_nested_p4_lda.py`
- `scripts/team6_m41_same_cross.py`
- `scripts/team6_m42_dg_lda.py`
- `scripts/team6_m42_nested_p4_fsel.py`
- aggregate summaries and metrics under `artifacts/team6_m41_*` and `artifacts/team6_m42_*`
- M43 read-only report, W0092 iteration report and W0092 validation/engineering reports.

No raw CSV, cache tensor, prediction CSV, Target artifact, or Target-derived information was opened. Only aggregate Source metrics/summaries and source code were reviewed. No tests or scripts were executed.

## 2. Current repository state

Read-only Git inspection:
- Branch: `research/exp026-aggregate-review-20261226`
- HEAD: `c3b1653c1c74f6542f1866409dcc88d1e810daae`
- Upstream: 46 commits ahead of local branch
- Worktree: 531 modified/untracked status entries at audit start
- Staged entries: 0

No fetch, checkout, pull, reset, clean, rebase, merge, stage, commit, push or deletion was performed. Existing dirty files were treated as user-owned.

## 3. M41 findings

### 3.1 Disabled assertion

`scripts/team6_m41_same_cross.py` contains:

```python
assert sorted(data["unique_dates"]) == sorted(dates.tolist()) or True
```

The `or True` makes this assertion vacuous. In addition, the left side is a unique-date list while the right side contains one date per row, so the intended comparison is not correctly expressed.

This does **not** disable the two distinct fold-level assertions later in the same script:
- train and test sample IDs are disjoint;
- train and test dates are disjoint.

The recorded same/cross summary reports 36 folds, zero ID overlap and date-disjoint status. The vacuous assertion should be removed or replaced in a separately authorized code-maintenance task; it is not a reason to rerun or rewrite historical M41 metrics.

### 3.2 Fold construction and nested selection

- M41 diagnostic variants use leave-one-date-out outer splits. Standardization is fit on outer-train data; raw PCA is fit on outer-train only. The script reports all variants; selecting the best row after inspecting outer results would be post-hoc selection.
- M41 nested P1/P3 uses outer date holdout and inner leave-one-date-out selection. Its saved audit reports 18 folds, zero train/test ID overlap and disjoint dates.
- M41 nested P4 uses outer date holdout and inner leave-one-date-out selection over 11 feature/humidity configurations. Six outer direction/date folds are reported; no separate persisted ID-overlap audit was found in the reviewed summary.
- P2 has only two dates. Once one date is held out, there is only one inner date, so the script deliberately uses fixed `C2_REGIME_DYNAMIC|v` as fallback. P2's 0.238334 is therefore **not** a nested-selected result.
- The nested candidate set is not fully uniform across scripts: P1–P4 nested scripts use compact feature/humidity variants plus RAW PCA 50/100; the broad M41 variant diagnostic also includes RAW PCA 200 and additional configurations. Do not describe the nested and exploratory grids as identical.

Recorded M41 results (Source-side BACC diagnostics, Q40_UNVERIFIED):

| Pack | M41 nested / fallback | A→B | B→A | Qualification |
|---|---:|---:|---:|---|
| P1 | 0.32535 | 0.28464 | 0.36606 | Nested selection |
| P2 | 0.23833 | 0.33343 | 0.14324 | Fixed C2+V fallback; not nested-selected |
| P3 | 0.33733 | 0.28203 | 0.39262 | Nested selection |
| P4 | 0.42235 | 0.38456 | 0.46015 | Nested selection |

### 3.3 Metric implementation cross-check

The broad M41 variants script uses a custom macro-recall calculation over the Pack's declared class list. A class with zero test support would be assigned recall zero; the script does not emit a per-fold class-support table alongside its aggregate metrics.

The `C2+V` fold BACC values in the M41 variants `metrics.csv` match the corresponding A→B/B→A fold values in the independent same/cross metrics file for P1–P3. This is a useful parity spot-check against the latter script's `sklearn.balanced_accuracy_score`.

**Disposition:** no specific incorrect M41 BACC value was established from the reviewed aggregate evidence. Full class-support verification for every M41 variant/fold remains **NOT VERIFIED** because prediction-level files were intentionally not opened in this audit.

### 3.4 Same-sensor vs cross-sensor semantics

M41 same-sensor A→A/B→B results are diagnostic controls only. They are not cross-sensor transfer scores and must not be used as evidence of transfer performance.

The recorded gap is large and direction/Pack-dependent:
- P1: cross A→B 0.15868 / B→A 0.36701; same A→A 0.68017 / B→B 0.67855.
- P2: cross 0.33343 / 0.14324; same 0.62524 / 0.35843.
- P3: cross 0.26867 / 0.37502; same 0.81185 / 0.77268.

These are legacy Source diagnostics and remain Q40_UNVERIFIED.

## 4. M42 findings

### 4.1 Regime classification and data boundary

M42 is **Source-DG**:
- labels are used from one logical Source sensor;
- the opposite logical Source sensor is used without labels for source-domain feature-selection/normalization calculations;
- Target is not used.

It is neither strict single-sensor zero-shot nor non-strict training with labels from both Source sensors. Its score must remain in a separate Source-DG column/regime.

Static inspection shows the FSEL score is computed using labeled Source TRAIN rows and unlabeled opposite-Source TRAIN rows. Date holdout rows are not passed into feature selection. SNORM statistics are estimated from outer-train rows. No Target access was found in the reviewed scripts or recorded summaries.

The M42 summary does not persist an explicit fold-level ID-overlap audit. Date-based train/test masks are visible in code, but an independent ID-manifest proof for every M42 fold was not available in the reviewed artifacts.

### 4.2 Exploratory vs nested results

M42 outer-sweep maxima are exploratory because choosing the best variant after inspecting outer-fold scores is not nested selection.

| Pack | Outer BASE | Best reported outer variant | Best outer BACC | Qualification |
|---|---:|---|---:|---|
| P1 | 0.26285 | SNORM_FSEL50 | 0.31386 | Exploratory |
| P2 | 0.23833 | SNORM_FSEL50 | 0.27933 | Exploratory; marginally above FSEL100 0.27842 |
| P3 | 0.32185 | FSEL200 | 0.31441 | No gain over BASE |
| P4 | 0.41373 | FSEL200 | 0.44156 | Exploratory; nested check exists |

The P4 nested follow-up reports 0.41405 against fixed BASE 0.41373, with A→B 0.38456 and B→A 0.44354. The exploratory FSEL200 value 0.44156 is therefore **not confirmed** by nested selection. The nested result is effectively at baseline.

No P1/P2/P3 nested M42 confirmation was found. Do not generalize P4's exploratory result or promote M42 FSEL as a universal candidate. SNORM alone was negative across the reviewed Packs.

## 5. Output integrity / overwrite hazard

All six reviewed M41/M42 runner scripts use fixed output locations and create directories with `exist_ok=True`; they then write summaries/metrics/predictions using write mode or `write_text`. No run-bound no-overwrite guard was found in these scripts.

This creates a concrete risk: rerunning a script can overwrite historical artifacts in its existing output directory. No script was rerun and no output was overwritten during W0093.

**Required operational rule:** do not rerun M41/M42 in-place. Any future, separately authorized diagnostic must use a new unique output directory and a frozen runner/input/config hash manifest. This is not authorization for a repeat experiment.

## 6. Status matrix

| Check | Result | Interpretation |
|---|---|---|
| Vacuous M41 assertion | CONFIRMED DEFECT | `or True` disables the date-list check |
| M41 same/cross fold ID/date assertions | PRESENT | Distinct per-fold assertions remain active |
| M41 nested P1/P3/P4 | PRESENT | P2 is fixed C2+V fallback |
| M42 regime classification | CONFIRMED | Source-DG, not strict zero-shot |
| M42 P4 nested selection | PRESENT | Does not confirm exploratory FSEL200 |
| M42 per-fold ID-overlap audit | NOT VERIFIED | Not persisted in reviewed output |
| M41 per-fold class support | NOT VERIFIED | Aggregate parity check found no concrete BACC mismatch |
| M41/M42 output overwrite guards | ABSENT | Fixed output paths are unsafe to rerun |
| Target isolation | NO TARGET ACCESS FOUND | Based on reviewed code/reports; not a new Target audit |
| Q40 eligibility | NOT ESTABLISHED | All M41/M42 features remain Q40_UNVERIFIED |

## 7. Decision and next step

**W0093 disposition: PARTIAL CLOSE / READ-ONLY AUDIT COMPLETE.**

The requested code/metric/regime review is complete enough to preserve the historical M41/M42 results with explicit qualifications. It is not a production-quality certification:
- one vacuous assertion remains in historical M41 code;
- M41 class-support details and M42 ID-overlap proof are not independently persisted;
- no overwrite guard exists;
- M41/M42 rely on legacy Q40_UNVERIFIED features.

No M41/M42 experiment should be repeated to resolve these gaps. Any source-code hardening is a separate maintenance task and must not rewrite historical results.

**Next protocol item:** move to the already planned read-only reconciliation of H1/Q40 real evidence, physical A/B/chip/channel identity and Pack-local chemistry crosswalk, and R1 scoring/calibration rules. M43 already documents the current high-level blockers; the next review should target only genuinely new evidence and unanswered items. No new training or Target access follows from this audit.

## 8. Verification record

- Read-only protocol, worklog, M43 and W0092 documentation review: completed.
- Six M41/M42 scripts and six aggregate summaries reviewed.
- Two aggregate metric files reviewed for C2+V parity; prediction CSVs were not opened.
- No raw CSV, cache tensors, Target or Target-derived artifact opened.
- No tests, scripts, training, inference, OOF, calibration, cache rebuild or preprocessing operation performed.
- No Git mutation and no historical experiment artifact changed.
- New document: `docs/W0093_M41_M42_READ_ONLY_INTEGRITY_AUDIT_2026-12-29.md`.
