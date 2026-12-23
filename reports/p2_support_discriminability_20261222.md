# P2 — Pack_4 Support Recovery & A2/A5/A6 Class Separability

**Date:** 22.12.2026
**Repo:** `C:\Users\User\Desktop\гит хакатон\sber-hakaton-git`
**Branch / HEAD:** `exp014-domain-shift` / `45a76d2712d475ab8249d7e0d8b1f876c7c4efe9`
**Status:** read-only research audit, `COMPLETE`; no production preprocessing, raw data, caches, configs, checkpoints or models changed; no commit/push.
**Script:** [scripts/audit_p2_support_discriminability.py](../scripts/audit_p2_support_discriminability.py) — PyTorch + standard library only, no NumPy/SciPy/sklearn.
**Artifacts:** `artifacts/p2_support_discriminability_20261222/` (`pack4_support/`, `class_separability/`, `diagnostics/`, `audit_summary.json`, `experiment_manifest.json`). First attempt preserved as `artifacts/p2_support_discriminability_20261222_failed1/`.
**Protocol:** strict zero-shot context; source-only date folds; target labels/features were never used for fitting, selection or preprocessing choice; no neural training; existing M10 LDA reference retained.

## Executive summary

**Track A — Pack_4 support recovery: NO-GO for production/preprocessing change.**
All 155 no-support sensor records (149 pairs: 137 A, 18 B; 6 pairs both sensors, 143 one sensor) are segmentation-feature-ready with three phases, one cycle, valid R1/R2, and no missing phase. Failure occurs **before channel masking**: the production longest-sweep selection puts the three phases at non-overlapping temperature sub-ranges, so `purge ∩ analyte ∩ air` is empty on the canonical grid. 154/155 sensor directions have at least one pairwise temperature overlap; 1 has none. Adaptive common support on the current selected sweeps recovers **0** records. A bounded nearest-grid matching (no extrapolation, real grid support only) at 4.59 °C (2 grid steps) recovers **33 sensor records / 28 pairs** only in the partial “at least one direction” mode; strict both-direction recovery is **1 sensor / 0 pairs** at 4.59 °C, and 59 sensors / 53 pairs any-direction at 6.88 °C (strict 5 sensors / 2 pairs). On Pack_4 source-only OOF, the old 485 pairs are not degraded (A .293→.302, B .384→.386 under expanded training at 4.59 °C), expanded all is .342 vs .338 baseline, but **recovered-only BACC is only .179 (A) / .226 (B)**. Partial support is technically recoverable but is not a reliable signal source and requires a different support/representation contract; **no production change is justified**.

**Track B — A2/A5/A6 separability: NO-GO for a new representation from existing features.**
No M10 feature group improves on the full 255-feature reference (.5901); the best group is all features. R1/R2-only is .5772, R11/R12-only .3282, all-four-channel .5880, contrast-only .5370, residual-only .3315, masks-only .2041. The A2/A5/A6 confusion persists in every group (all: A2→A5 .249, A5→A2 .185, A5→A6 .176, A6→A5 .222). A5 is strongly date-unstable (P1 A recall .81/.98/.24; P1 B .81/.48/.06; P2 B .78/.07); date drift is largest in absolute-phase, contrast, temperature and mask features. R3–R10 and R13–R17 have **zero mask support and zero values** in all existing X caches; X_R3_R10 is exactly chance (.143) and X_all_17 equals the active four channels (.444). A5/A6 are best separated by cooling R11/R12 `delta_analyte_norm_mean` and R1/R2 delta means; A2/A5 by heating R1/R2 delta absmax/mean/std. These are existing M10 features, not unused signal. No new verified source of information was found.

**Answer to the 0.80 question: NO.** There is no new, checked source of signal that brings mean strict zero-shot BACC realistically close to 0.80. Same-sensor reference remains .5901; cross-sensor best remains .2832; source-only pack drill was not extended to target.

---

## Track A — Pack_4 support recovery

### A1. Exact failure taxonomy

Source: existing `reports/p6_pack4_no_support_census_20261221.json` plus bounded raw extraction of only the 155 no-support sensor records.

| Property | Result |
|---|---|
| No-support sensor records | 155 (137 A, 18 B) |
| No-support pairs | 149 (6 both sensors, 143 one sensor) |
| Segmentation feature-ready | 155/155 |
| Phases present | 155/155 exactly `purge → analyte → air`; one cycle |
| Missing phase | 0 |
| Channel/mask failure before temperature intersection | 0 |
| Triple temperature intersection empty | 155/155 sensor directions |
| At least one pairwise grid overlap | 154/155 sensor directions |
| No pairwise overlap at all | 1 (B heating) |
| A no-support directions | 274 (137 cooling + 137 heating) |
| B no-support directions | 36 (18 cooling + 18 heating) |

**Mechanism.** `segment_timestamp_groups` selects the longest directional sweep in each phase/direction (`_build_phase_curve` uses `find_longest_directional_sweep`). Because selected sweeps can sit at different temperature sub-ranges, their canonical-grid masks do not share a common point. Example Pack_4 A (`Pack_4__Analyte_1__20261019_191139`): cooling purge kept 300.1–349.6 °C, analyte 213.0–272.8 °C, air 306.5–372.9 °C; heating purge 303.3–369.6 °C, analyte 202.9–277.7 °C, air 219.7–277.6 °C. All phases exist; R1/R2 are valid in all phases; the intersection is already empty at the temperature-mask level, so channel-specific support or a different channel-mask rule cannot recover it.

**A vs B asymmetry.** Same failure mode, but A is affected 137 times and B 18. A selected phase supports are wider (median 28–32 grid points per phase) than B (16–17); A temperature gaps are larger for analyte–air (median 14.8 °C vs 4.8 °C) and purge–analyte (8.0 °C vs 0.0 °C), while purge–air gaps are similar (8.0 vs 8.3 °C). This is a sensor/sweep-selection trajectory difference, not a missing-data or channel difference; the census does not establish a single physical root cause beyond selected-sweep disjointness.

Categories requested by the task:
1. **Full missing phase:** 0.
2. **Phase present but disjoint ranges:** 155/155 (empty triple intersection); 154/155 with at least one pairwise overlap, 1 with none.
3. **Intersection exists but below threshold:** not applicable for no-support; the intersection is exactly 0 before any feature threshold. The separate `coverage_below_threshold` pair (`Pack_4__Analyte_6__20261021_155239`) is a different, single case excluded by coverage QA; it is not one of the 149 no-support pairs.
4. **Channel mask insufficient:** 0; R1/R2 valid and per-phase grid-supported; failure is upstream of channel masking.
5. **Temperature coordinate / grid issue:** the selected sweeps are in the real temperature range; the issue is sweep selection creating disjoint temperature sub-ranges, not a temperature-scale bug.
6. **Other:** 1 B heating direction has no pairwise overlap; same empty triple intersection.

### A2. Recoverability and candidates (no extrapolation)

Allowed methods evaluated:

| Method | No extrapolation? | Recovered sensor records | Recovered pairs | Notes |
|---|---|---:|---:|---|
| Adaptive support on current selected sweeps | yes | 0 | 0 | Triple intersection is already empty; adaptive range cannot create overlap. |
| Bounded nearest grid matching, 1 step (2.29 °C) | yes | 10 A + 3 B any-direction; 0 strict both-direction | 11 any; 0 strict | Values come only from existing grid support points; masks track matched cells. |
| Bounded nearest grid matching, 2 steps (4.59 °C, primary) | yes | 22 A + 11 B any-direction; 0 A + 1 B strict | **28 any; 0 strict** | Primary tolerance predeclared; any-direction is partial support. |
| Bounded nearest grid matching, 3 steps (6.88 °C) | yes | 44 A + 15 B any-direction; 1 A + 4 B strict | 53 any; 2 strict | Coverage increases, but expanded OOF degrades (see below). |
| Phase-specific representation | technically yes for all phases | 155 phase-ready sensor records / 149 pairs | 149 technically | Not equivalent to compensated two-direction features; no classifier evidence; M8 phase-view pilot was negative. |
| Channel-specific valid support | yes | 0 | 0 | R1/R2 are valid; failure is temperature-intersection, not channel support. |
| Compatible alternative sweep selection | would require a new selection rule | not evaluated | not evaluated | No predeclared physically justified selection rule; would be a new preprocessing hypothesis, not a recovery of current sweeps. |

Any-direction means at least one of cooling/heating has a matched common support; strict both-directions requires both. **No full two-direction nearest-grid recovery at 4.59 °C (0 pairs); 2 pairs at 6.88 °C.**

### A3. Source-only classifier impact (Pack_4, M10 255 features, fixed date folds, LDA; diagnostic)

| Candidate | Cohort | A n / B n | A BACC | B BACC | Mean |
|---|---|---:|---:|---:|---:|
| Old fixed contract | old 485/485 | 485 / 485 | .2927 | .3837 | **.3382** |
| tol=2, any-direction | old under expanded train | 485 / 485 | .3022 | .3859 | .3440 |
| tol=2, any-direction | expanded all | 507 / 496 | .2974 | .3865 | **.3419** |
| tol=2, any-direction | recovered only | 22 / 11 | .1786 | .2262 | .2024 |
| tol=1, any-direction | expanded all / recovered only | 495 / 488 / 13 | — | — | .3312 / .0357 |
| tol=3, any-direction | expanded all / recovered only | 529 / 500 / 59 | — | — | .3319 / .2369 |

Exact rows, per-class recall, A2/A5/A6 recall and old-under-expanded results are in `pack4_support/evaluation/source_only_oof_recovery.csv` and `source_only_oof_recovery_summary.csv`.

- **Old 485 supported pairs were not degraded** at tol=2 (old A .293→.302, old B .384→.386 under expanded training); the fixed old contract is exactly .3382.
- Expanded all is +.0038 mean at tol=2 (33 sensor rows / 28 pairs added), but recovered-only is near/below useful quality and only one direction is matched for many recovered sensors.
- tol=3 expands more but **lowers** expanded-all BACC (.3319) and recovered-only remains low (.2369); tol=1 adds only 13 sensors and no mean gain.
- No target labels/features were used; candidate tolerance and diagnostics were source-only. The source-only OOF at tol=2 is a selection result, not an independent final validation.
- A production change is **not** justified: partial support changes the feature mask semantics, gains are small, strict full-pair recovery is 0 at the primary tolerance, and no independent validation exists.

### A4. Answers to Track A acceptance questions

1. **Why is common temperature support absent?** The production longest-sweep selection picks phase sweeps at different temperature sub-ranges; the triple intersection is empty on the canonical grid. All phases are present; R1/R2 are valid; channel support is not the first failure.
2. **How do A and B differ?** Same mechanism, strong asymmetry in frequency (A 137 vs B 18); A selected supports are wider but analyte–air/purge–analyte gaps are larger; B has one no-pairwise-overlap case. No missing-phase/channel difference.
3. **How many of 149 pairs are really recoverable?** With **bounded nearest matching** at 2 grid steps (4.59 °C): **28 pairs in any-direction partial mode; 0 pairs strict both-direction**. At 3 steps: 53 pairs any-direction, 2 strict. Adaptive support alone: 0. Phase-specific representation could technically retain all 149 pairs but is not equivalent and has no classifier evidence.
4. **What methods do not require extrapolation?** Adaptive support (0 recovered), bounded nearest grid matching (only real support grid points, fixed tolerance; values/masks explicit), phase-specific representation (no compensation equivalence), channel-specific support (no effect). No synthetic fill, no out-of-range values.
5. **How much extra support?** tol=2: 33/155 no-support sensor records, 28/149 pairs (partial), 22 A / 11 B; tol=3: 59 sensors, 53 pairs. Old support 485 pairs; expanded pair interest 513 (tol=2) or 538 (tol=3), but only 28/53 pairs have partial one-direction support.
6. **How does source-only OOF change?** At tol=2 any-direction, old-under-expanded A +.0095/B +.0022, expanded all .3419 vs .3382 baseline; recovered-only .2024 mean; tol=3 expanded .3319 (worse). No robust improvement.
7. **Are old 485 supported pairs degraded?** No at tol=2 (slight improvement under expanded training; fixed old contract unchanged); tol=3 slightly worse expanded.
8. **Basis for production preprocessing change?** **No.** Recovery is partial, strict pair recovery at 4.59 °C is 0, and recovered-only generalization is weak. Keep production unchanged; if pursued, phase-specific/partial-support representation must be a separate validated experiment.

---

## Track B — A2/A5/A6 class separability

### B1. Confusion baseline (existing M10 LDA OOF, seed 42; fixed folds)

All-255 M10 LDA: mean BACC **.5901**; A2 recall .363, A5 .435, A6 .566. Mean pairwise error rates across 8 contexts:

| Direction of error | Rate |
|---|---:|
| A2 → A5 | .249 |
| A5 → A2 | .185 |
| A5 → A6 | .176 |
| A6 → A5 | .222 |
| A1 → A2 | .145 |

P1 pooled rates were A2→A5 .281, A5→A2 .224, A6→A5 .230, A5→A6 .150, A1→A2 .121; P2 per-context rates vary (P1 A/B A6↔A5; P2 A/B A5↔A6/A4 and A1↔A2; P3 A/B A2↔A5; P4 A/B A4↔A1 and A2↔A5). Confusion matrices by context/date and pairwise rates are in `class_separability/confusion/`.

A5 recall by date: P1 A .810/.976/.235; P1 B .810/.476/.059; P2 A .389/.286; P2 B .778/.071; P3 A .071/.558/.540/.472; P3 B .357/.837/.800/.556; P4 A .214/.407/.216; P4 B .286/.259/.243. `A2_A5_A6_by_date.csv`.

### B2. Controlled M10 feature-group ablations

Fixed source-date folds; deterministic shrinkage LDA; no target data; all variants share samples/folds. Full per-context results in `group_ablations/m10_group_ablation_per_context.csv`.

| Variant | n feat | Mean BACC | A2 recall | A5 recall | A6 recall | A2→A5 | A5→A2 | A5→A6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **all_255** | 255 | **.5901** | .363 | .435 | .566 | .249 | .185 | .176 |
| no_masks | 232 | .5860 | .357 | .425 | .555 | .248 | .194 | .165 |
| R1_R2_only | 120 | .5772 | .359 | .431 | .494 | .265 | .196 | .129 |
| R1_only | 59 | .5557 | .358 | .403 | .473 | .241 | .193 | .138 |
| R2_only | 59 | .5609 | .341 | .418 | .489 | .249 | .188 | .143 |
| R11_R12_only | 120 | .3282 | .155 | .208 | .340 | .157 | .144 | .094 |
| all_four_channels | 248 | .5880 | .368 | .427 | .558 | .246 | .189 | .173 |
| all_four_channels_plus_masks | 271 | .5887 | .369 | .420 | .563 | .245 | .187 | .181 |
| A_response_contrast | 112 | .5370 | .286 | .413 | .565 | .246 | .154 | .141 |
| B_residual_response | 72 | .3315 | .213 | .262 | .439 | .220 | .197 | .110 |
| A_absolute_phase | 24 | .2776 | .207 | .168 | .408 | .126 | .165 | .162 |
| C_temperature_response | 48 | .4885 | .270 | .357 | .534 | .241 | .172 | .198 |
| D_hysteresis | 12 | .3236 | .214 | .222 | .308 | .203 | .199 | .121 |
| E_channel_interactions | 12 | .2643 | .132 | .158 | .391 | .150 | .178 | .114 |
| E_masks | 23 | .2041 | .115 | .128 | .336 | .116 | .125 | .236 |
| contrast_plus_residual | 184 | .5741 | .347 | .431 | .559 | .237 | .181 | .147 |
| cooling_only | 112 | .5230 | .309 | .389 | .569 | .232 | .149 | .154 |
| heating_only | 112 | .5462 | .283 | .421 | .546 | .250 | .172 | .162 |
| cooling_heating | 224 | .5751 | .349 | .418 | .572 | .252 | .180 | .170 |

**All-255 is best.** No feature group exceeds it; R1/R2-only lowers A6 substantially; R11/R12-only is weak; masks add little (+.001 from all-four+masks vs all-four in BACC, but all-255 still better); contrast is the strongest single group; absolute phase, residual and masks alone are weak. No controlled group gives a reproducible improvement over all features.

### B3. Feature-level discriminability and date drift

Top features (mean |Cohen's d| across contexts, `top_features_A2_A5_A6.csv`):

- **A2 vs A5:** heating R2/R1 `delta_analyte_absmax`, `delta_analyte_mean`, `delta_analyte_std`; cooling R1/R2 `delta_analyte_std`; all in `A_response_contrast` (top .550; group mean |d| .221).
- **A5 vs A6:** cooling R12/R11 `delta_analyte_norm_mean` (top .991 / .803), cooling R2/R1 `delta_analyte_mean` (.791/.786), absmax/area; again `A_response_contrast` (group mean |d| .460).
- **A2 vs A6:** contrast .446, residual .400, interactions .378, hysteresis .431, temperature .299, absolute .240, masks .140.

Group mean |d| (contexts aggregated; `feature_group_effect_aggregated.csv`): A2/A5 contrast .221 > hysteresis .160 > temperature .157 > interactions .149 > residual .143 > masks .138 > absolute .129; A5/A6 contrast .460 > residual .416 > interactions .402 > hysteresis .383 > absolute .288 > temperature .277 > masks .139.

**A5 date instability.** Normalized date range of A5 feature means (mean across contexts; `A5_date_drift_by_group.csv`): absolute phase .604, contrast .560, temperature .534, masks .512, hysteresis .474, residual .461, interactions .383. A5 recall varies from .06 to .98 across dates. This is date/environment-dependent signal shift, not a single bad feature group; no group removes it.

**Sensor A/B differences.** Mean absolute standardized A−B feature differences are largest for masks (1.18), temperature (.87), residual (.68), absolute (.60), contrast (.59); R11/R12 coverage/support features are among the largest . R1/R2 class signal is present on both sensors, but support/phase dynamics differ strongly by sensor; this is consistent with domain shift and support asymmetry.

### B4. Unused channels and additional phase signal

- Existing `M_feature` support for R3–R10 and R13–R17 is **zero** in all Packs; X values for those channels are zero (`channel_support_summary.csv`). R11/R12 are supported only in Packs 1–3 (mean mask fraction .34–.44) and absent in Pack_4.
- X-channel ablation (compensated M0 X[36,100] summaries; same folds/source-only LDA): X_R1_R2 .433; X_R11_R12 .246; X_all_four_active .444; X_all_17 .444; X_R3_R10 **.143 (chance)**; X_R1_R2_plus_R3_R10 .433. Thus:
  - there is **no unused signal** in R3–R10/R13–R17;
  - all-17 adds nothing over the active four;
  - R11/R12 contribute some A6/air signal in Packs 1–3, but are absent on Pack_4;
  - M10 all-feature .590 remains higher than these M0-X summary diagnostics.
- Existing M8 phase-preserving raw-view pilot was already negative for Pack_4; no new phase feature beyond M10 was found in the current feature structure.

### B5. Answers to Track B acceptance questions

1. **Which features distinguish A2/A5/A6?** A2/A5: heating R1/R2 `delta_analyte` mean/absmax/std (contrast group). A5/A6: cooling R11/R12 `delta_analyte_norm_mean` plus R1/R2 delta mean/absmax/area (contrast). A2/A6: contrast/residual/interactions/hysteresis. These are existing M10 features.
2. **Which features increase confusion?** No single group explains it: confusion persists in all groups; absolute-phase, residual, masks and temperature groups are weak alone; even contrast+R1/R2 retains A2→A5 .265 and A6→A5 .241. Low mask support and high cross-sensor/support variability contribute; A5 date drift and class overlap dominate.
3. **Why is A5 unstable by date?** A5 feature distributions drift strongly across dates in all groups (normalized ranges .38–.60); A5 recall collapses on specific dates (e.g. P1 B 2026-10-08 .059, P2 B 2026-10-13 .071; P3 A 2026-10-16 .071) while other dates are .8–.98. This is consistent with date/environment-dependent class shift; no single feature group or sensor explains it.
4. **How do A and B differ?** Confusion patterns and A5 date recalls differ by sensor; support/mask/temperature features show the largest A−B differences. A5 is unstable on both, with different bad dates; R11/R12 availability is Pack-dependent (absent Pack_4). Domain shift remains substantial.
5. **Is there additional signal in existing phase features?** No verified unused signal: M10 already includes phase absolute/contrast/residual/temperature/hysteresis/masks; R3–R10/R13–R17 are absent; R11/R12 are used in M10; M8 phase views were negative. All-255 is best.
6. **Which feature groups give reproducible improvement?** None. No group beats all-255; R1/R2-only (-.013), all-four+masks (-.001), no-masks (-.004) all slightly lower; contrast-only, residual-only, masks-only are much lower.
7. **How do per-class recall/confusion change?** See table; all-255 gives the best balance. R1/R2-only hurts A6 (.494 vs .566) and A6↔A5; R11/R12 helps A6 but is weak alone; contrast preserves A5/A6 reasonably (.413/.565) but loses A2 and BACC.
8. **Is a new representation justified?** **No** from existing feature structure: no controlled group/ablation yields a reproducible improvement, no unused channel signal, and A5/A2/A6 overlap plus date instability remain. A new representation would need a new measurable hypothesis, not a sweep.

---

## Leakage / fold integrity / checks

- Fixed existing date folds (`reports/competition_transfer_7class/fold_assignments.csv`) reused; source-only OOF; train dates and eval dates disjoint by construction; all model fits occur inside source folds only; no target labels/features used for fit or selection.
- P1 integrity checks reused: 12 folds, 0 split/date/sample leakage; M10 OOF complete; 0 label mismatches; LDA seed-invariant. P2 Track A/B did not change folds.
- Track A raw extraction was bounded to the 155 no-support sensor records (plus explicit 8-record smoke); no full raw rescan; no cache rebuild; no extrapolation; nearest matching uses only existing grid support points and records masks.
- Track A/B OOF use deterministic LDA; source-only; no target score optimisation. The tol=2 recovery candidate is *selected* using source data; its source OOF is therefore a selection result, not an independent final test.
- `py_compile` of the new script: passed; execution status COMPLETE; runtime ~67.8 s (second run with cached files); no production files changed; `git diff --check` OK. Existing P1/M12 artifacts and raw data untouched.

## Artifacts

```
artifacts/p2_support_discriminability_20261222/
  experiment_manifest.json
  audit_summary.json
  diagnostics/execution.log
  pack4_support/
    failure_taxonomy/no_support_sensor_directions.csv
    failure_taxonomy/no_support_pairs.csv
    failure_taxonomy/support_taxonomy_summary.json
    candidates/nearest_matching_recovery_rows.csv
    candidates/pair_retention_by_tolerance.csv
    evaluation/source_only_oof_recovery.csv
    evaluation/source_only_oof_recovery_summary.csv
    evaluation/recovered_feature_distribution_summary.csv
    evaluation/support_recovery_summary.json
  class_separability/
    confusion/confusion_by_context.csv
    confusion/pairwise_confusion_rates.csv
    confusion/A2_A5_A6_by_date.csv
    feature_analysis/feature_effect_sizes_A2_A5_A6.csv
    feature_analysis/feature_group_effect_sizes.csv
    feature_analysis/feature_group_effect_aggregated.csv
    feature_analysis/top_features_A2_A5_A6.csv
    feature_analysis/A5_date_drift.csv
    feature_analysis/A5_date_drift_by_group.csv
    feature_analysis/sensor_AB_feature_differences.csv
    feature_analysis/channel_support_summary.csv
    group_ablations/m10_group_ablation_per_context.csv
    group_ablations/m10_group_ablation_summary.csv
    group_ablations/x_channel_ablation_per_context.csv
    group_ablations/x_channel_ablation_summary.csv
    evaluation/class_separability_summary.json
```

## Decisions and next step

- **Track A: NO-GO** for production/preprocessing change. Technical partial recovery exists, but it is small/partial, strict two-direction pair recovery is 0 at the primary tolerance, and recovered-only BACC is weak. Do not change production pipeline; if pursued, a phase-specific/partial-support representation is a separate hypothesis requiring independent validation.
- **Track B: NO-GO** for a new representation or raw-sequence experiment from this evidence. No feature group/channel adds reproducible signal; A2/A5/A6 overlap and A5 date instability remain; same-sensor ceiling .5901 is below .70.
- **New verified signal toward 0.80?** **No.** No Track A/B result provides a new, checked source of information that materially improves the 7-class strict-zero-shot ceiling. The 0.80 target remains unsupported.
- **Next recommended experiment (bounded, non-model):** a date-stratified **acquisition-state audit for A5 and Pack_4** using already existing raw covariate columns (Valve/Pump/MFC/Chip/heater/temperature cadence/state fields; no raw-sequence model) to test whether A5 date collapse and Pack_4 support loss correlate with measurable acquisition conditions. Rationale: P2 shows the residual problems are date/sensor/support dependent, not missing feature groups or labels; only a new measurable covariate/hypothesis can justify another representation experiment. Stop if no reproducible covariate relation is found.

*Stage: P2 (support recovery and class-separability audit), complete. No commit/push.*
