# P1 — Phase Mapping, Compensation & Label/Data Ceiling Audit

**Date:** 22.12.2026
**Repo:** `C:\Users\User\Desktop\гит хакатон\sber-hakaton-git`
**Branch / HEAD:** `exp014-domain-shift` / `45a76d2712d475ab8249d7e0d8b1f876c7c4efe9`
**Status:** read-only research audit, `COMPLETE`; no production preprocessing, raw data, caches, checkpoints, configs or models changed; no commit/push.
**Audit script:** [scripts/audit_phase_label_ceiling.py](../scripts/audit_phase_label_ceiling.py) — PyTorch + standard library only, no NumPy/SciPy/sklearn.
**Artifacts:** `artifacts/phase_label_ceiling_audit_20261222/` (final); failed intermediate attempts preserved as `artifacts/phase_label_ceiling_audit_20261222_failed1/` and `_failed2/`.
**Input provenance:** SHA-256 of manifests, fold assignments, M10 OOF, P1 audits and all source files are in `experiment_manifest.json`, `audit_summary.json`, `diagnostics/execution.log`, and `label_quality/raw_sha256_inventory.csv`.

---

## Decision

**NO-GO** — for a raw-sequence experiment now, and for the 0.80 strict zero-shot target under the current protocol.

The physical **UserLabel→p1/p2/p3 mapping is not organizer-confirmed** (Q13 says `Cycle=1` is historical and UserLabel defines the phases; the physical mapping remains OPEN). That is an open documentation item, not evidence of a phase-mapping error. The measured evidence does not support 0.80: even the best same-sensor OOF is **0.5901**, below the predeclared Gate C reference of ~0.70, while strict cross-sensor M0 is **0.2581** and the best tested M12 ensemble is **0.2832**. Phase mapping and compensation are not the primary bottleneck; labels are mostly consistent, but there are real metadata/coverage caveats.

---

## 1. Exists an actual error in the current phase mapping?

**No evidence of a phase-order/mapping error.**

- Code trace: `normalize_timestamp_groups_csv` → `TimestampGroupAnnotation` maps raw `UserLabel` tokens: `продувка→purge`, `аналит→analyte`, `воздух→air` (`src/torch_native/preprocessing/normalization.py`). `segment_timestamp_groups` requires exactly `purge → analyte → air` with one consistent Cycle (`segmentation.py`, `PHASE_INDEX`, `feature_ready`). `preprocess_frame` (M0) and `build_feature_sample` (torch-native) take the first three ordered `(UserLabel, Cycle)` segments.
- Full P1 audit (`reports/pt004d_phase_timestamp_gap_audit_20261219.json`): 6,021 accepted CSV files, 13,855,216 unique timestamp groups, zero file errors; 13,805,519 LABELED groups, 4,401 AMBIGUOUS, 45,296 UNLABELED; labeled groups are balanced across `air` (4,603,185), `analyte` (4,600,079), `purge` (4,602,255).
- Feature-ready audit (`reports/pt004d_feature_ready_gap_policy_audit_20261219.json`): **6,021/6,021** accepted files feature-ready with no practical cutoff; **6,020/6,021** with the 10× diagnostic cutoff (only Pack_4 `exp171_Analyte_6_2026-10-21_15-52-39.csv` splits and becomes not-ready). All cache/phase rows in the audited cohorts have `status=ok`.
- Bounded raw sample (`phase_mapping/raw_phase_sequence_sample.csv`): one measurement per Pack×sensor×class = **56 files / 28 unique A/B pairs** (all 7 classes, all 4 Packs, both sensors). After the leading unlabeled/ambiguous groups every file has the canonical order **purge → analyte → air**, one cycle value (`1`), is cycle-consistent and feature-ready. Extra blocks (4–6 per file) are leading/inter-phase UNLABELED/AMBIGUOUS rows, not alternative phase orders.
- Phase order is therefore structurally consistent; `air` class still contains the three phases (consistent with Q13: the analyte can be air), so class `air` does not mean “no analyte phase”.
- Physical names (which of purge/analyte/air is p1/p2/p3) are **not confirmed by organizers**. The only order-preserving assignment is `purge→p1, analyte→p2, air→p3`, which also matches the documented physical order air→air+analyte→air and the compensation sign `air−p2` as implemented. This is a supported reconstruction, not an official semantic confirmation.

## 2. Controlled phase-mapping ablation

Only physically/order-justified options were considered. There is no justified alternative cycle choice (`Cycle=1` everywhere; no multi-cycle feature-ready files) and no alternative phase order. The only controlled mapping sensitivity test is the diagnostic **pre/post swap** (purge↔air as M10 pre/post references), which explicitly violates the observed order and is **not** a proposed replacement.

M10 full-255 features rebuilt from phase caches are **bit-identical** to the existing M10 cache in all 8 Pack×sensor contexts (`phase_mapping_feature_rebuild_checks.csv`, max abs diff 0.0). Fixed existing date folds, source-only, deterministic shrinkage LDA, seed 42 (LDA seed-invariant; verified across 42/43/44):

| Variant | Mean source OOF BACC | SD contexts | Air recall | A5 recall |
|---|---:|---:|---:|---:|
| Current cache (purge→pre, air→post) | **0.5901** | 0.167 | 0.909 | 0.435 |
| Diagnostic pre/post swap | 0.5676 | 0.165 | 0.907 | 0.408 |

Current mapping is better in **7/8** contexts; the swap is better only in same-sensor Pack_2 B (.5909 vs .5521). Mean change −0.0225. This supports the current order-preserving semantics but does not prove organizer intent.

## 3. Compensation audit

Actual production formulas (both paths):

- M0 (`src/preprocessing.py::preprocess_frame`, `src/torch_native/preprocessing/pipeline.py::build_feature_sample`):
  `X = (G_purge + G_air)/2 − G_analyte`, per cooling/heating, with common mask `purge ∩ analyte ∩ air`; invalid cells zeroed; per-channel masks also intersect channel validity.
- Torch-native (`features.py::compensate_three_segments`, `direction="air_minus_cycle2"`): `(first + third)/2 − cycle2`; with first=purge, cycle2=analyte, third=air, identical to the written `(p1+p3)/2−p2` baseline. The technical slide’s opposite sign was not used; organizer clarification fixed the baseline sign as **air−p2**.
- Compensation is **symmetric in purge and air**; therefore swapping pre/post does not change M0/M7 compensated X (only M10 phase-reference features change). Masks are intersected; no missing-phase imputation.

Controlled ablation (source-only, R1/R2 only, M7 shape/relative/mask features + deterministic shrinkage LDA, same date folds; **diagnostic**, not production M0/M7 scores):

| Compensation variant | Formula | Mean BACC | SD contexts | Air recall | A5 recall | Mean mask support |
|---|---|---:|---:|---:|---:|---:|
| Current mean baseline | `(G_purge+G_air)/2 − G_analyte`; mask all three | **0.4716** | 0.113 | 0.889 | 0.273 | 0.590 |
| Post-air only | `G_air − G_analyte`; mask air∩analyte | 0.3944 | 0.093 | 0.840 | 0.221 | 0.613 |
| Pre-purge only | `G_purge − G_analyte`; mask purge∩analyte | 0.4643 | 0.109 | 0.867 | 0.356 | 0.614 |
| Sign reversed | `G_analyte − (G_purge+G_air)/2` | 0.4740 | 0.115 | 0.888 | 0.271 | 0.590 |
| Raw analyte (no baseline) | `G_analyte`; mask analyte | 0.2918 | 0.061 | 0.598 | 0.171 | 0.657 |

- The current mean baseline is best among the physically standard baselines; post-air-only is clearly worse (−0.0771); pre-purge-only is slightly lower (−0.0073); sign reversal is +0.0025, negligible and not an improvement claim (sign is fixed by organizer docs).
- Per-context results are mixed: pre-purge-only is better in Pack_1 A, Pack_3 A/B, Pack_4 B; current is better in Pack_1 B, Pack_2 A/B, Pack_4 A. No alternative is uniformly better. There is **no evidence of a compensation error** and no basis to change production compensation.
- Full mask support differs across variants; the current common-mask support is 0.590, post/pre-only 0.613–0.614, raw 0.657. This is an inherent coverage trade-off, not merely a classifier effect.

## 4. Label consistency / data quality

- **Raw files:** 5,752 manifest-referenced files (2 × 2,876 pairs), all present, hashed; **0 exact SHA-256 duplicate groups**; existing Pack_2/Pack_4 SHA inventory values match. `label_quality/raw_sha256_inventory.csv`, `duplicate_raw_sha256.csv`.
- **IDs / labels / files:** 0 mismatches between `sample_id`, Pack, class, date/time, `exp_A/B`, and file-name metadata; 0 duplicate `sample_id`; A/B file suffixes identical except for experiment prefix; no class/date contradiction found.
- **Confirmed metadata desync (not label corruption):** 33 pairs (33/2,876 = **1.15%**) have B-file filename time ±1 s vs measurement_time/A-file/sample_id; all are primary-eligible; 7/33 have `phase_agreement_below_threshold`, 26 clean. Match remains 1:1 (`matched_rows_1to1`), phase equality ≥98.34% (median 99.97%), cycle equality ≥99.13%, max row delta ≤0.999 s. These are **B filename timestamp metadata mismatches**, not class-label errors; likely A/B acquisition start offsets. `label_quality/timestamp_desync_pairs.csv`, `timestamp_desync_summary.json`.
- **Cohort coverage:** 2,876 manifest rows → 2,868 primary-CV-eligible → **2,717 in feature/phase/M10 OOF**. Missing 151 primary rows: **Pack_4 150/635 (23.6%)** — 149 `no_feature_support` + 1 `coverage_below_threshold` — and **Pack_3 1/1,025** `no_feature_support`. Pack_4 additionally had 8 sparse-date rows already excluded from primary eligibility. Pack_4 feature retention by class is uneven: air 78.0%, A1 66.3%, A2 69.1%, A3 83.3%, A4 73.3%, A5 79.6%, A6 83.3%. `label_quality/cohort_flow.csv`, `cohort_class_coverage.csv`, `primary_missing_from_feature_cache.csv`.
- **Phase annotations at raw level:** full P1 audit has 4,401 AMBIGUOUS and 45,296 UNLABELED groups overall; current segmentation does not invent labels, and these do not prevent 6,020/6,021 files from being feature-ready. Sample files show leading/inter-phase unlabeled/ambiguous rows; no phase-order violations.
- **Pack_4 no-support:** 149 pairs (155 sensors; A 137, B 18) lack common temperature support across purge/analyte/air and are excluded by the existing no-extrapolation policy; 7/33 timestamp-desync pairs have `phase_agreement_below_threshold`; this is a data/support limitation, not a label error. The 0.8 target must be evaluated on the cohort actually available (~485 Pack_4 pairs, 2,717 total), not on 635/2,868 primary rows.
- **Near-duplicate caution:** exact raw duplicates are absent; nearest-neighbour analysis in standardized M10 feature space shows low same-class nearest-neighbour fractions (0.179–0.565 per context), consistent with overlapping class distributions, **not** proof of label error or physical indistinguishability. `source_only_cv/nearest_neighbour_summary.csv`, `nearest_neighbour_pairs.csv`.

## 5. Class separability / source-only ceiling

Existing M10 source-only OOF predictions (3 seeds 42/43/44; LDA predictions seed-invariant) and existing date folds were reused, not retrained. Fold integrity: 12 folds; 0 split mismatches, 0 train/test sample overlap, 0 date overlap; every cache sample has exactly one OOF prediction; 0 OOF label mismatches (`source_only_cv/fold_checks.json`, `oof_integrity_checks.json`).

Reference M10 models (mean over 8 Pack×sensor contexts × 3 seeds when applicable):

| Model | Mean source OOF BACC | SD contexts |
|---|---:|---:|
| LDA shrinkage | **0.5901** | 0.167 |
| Linear L2 | 0.5783 | 0.158 |
| MLP compact | 0.5669 | 0.181 |
| RBF-SVM RFF | 0.4995 | 0.137 |
| kNN | 0.4440 | 0.123 |

Per Pack/sensor LDA (seed 42; `m10_lda_oof_per_context.csv`):

| Context | BACC | Air recall | A5 recall | A3 recall |
|---|---:|---:|---:|---:|
| Pack_1 A | .670 | 1.000 | .680 | .953 |
| Pack_1 B | .708 | .972 | .402 | .961 |
| Pack_2 A | .560 | .985 | .326 | .873 |
| Pack_2 B | .552 | .970 | .348 | .491 |
| Pack_3 A | .765 | 1.000 | .483 | .846 |
| Pack_3 B | .788 | 1.000 | .706 | .938 |
| Pack_4 A | .293 | .628 | .282 | .253 |
| Pack_4 B | .384 | .718 | .256 | .373 |

- **Best same-sensor OOF = 0.5901 < 0.70 Gate C reference.** Pack_4 A is especially weak (.293); Pack_1/3 are strongest (.67–.79). Per-date BACC ranges widely (e.g. Pack_1 A .602–.706; Pack_2 A .525–.579; Pack_3 B .680–.868; Pack_4 A .241–.322), and A5 recall varies strongly by date (e.g. Pack_1 A .235–.976, Pack_2 B .071–.778, Pack_3 A .071–.558). `m10_lda_oof_per_date.csv`.
- **Pooled pairwise confusion (LDA OOF):** A2→A5 28.1%, A6→A5 23.0%, A5→A2 22.4%, A5→A6 15.0%, A1→A2 12.1%, A6→A2 10.2%, A4→A5 8.8%. The A2/A5/A6 cluster is the dominant systematic confusion; A1/A2 and A4/A5 are secondary. Context-specific patterns differ: P1 A/B is dominated by A6↔A5; P2 A/B by A5↔A6/A4 and A1↔A2; P3 A/B by A2↔A5; P4 A/B by A4↔A1 and A2↔A5.
- **Feature geometry** (`class_separability_pairs.csv`): lowest Fisher-like ratios include Pack_3 A/B A2–A5 (1.89/2.03), Pack_1 B A2–A6 (2.83), Pack_4 B A1–A5 (2.07), Pack_2 A A1–A2 (2.25). Nearest-centroid in-sample BACC .305–.665; nearest-neighbour same-class fractions .18–.57. These are descriptive and optimistic (in-sample), not proof of physical indistinguishability; together with OOF confusion they point to class overlap and date/sensor sensitivity in the current representation.
- **Strict cross-sensor references (not recomputed here):** M0 full-cohort .2581; M10 all-feature LDA .2399; M10 R1/R2 LDA .2704; M7 .2067; M12 M0+M10 soft .2832; oracle among M0/M7/M10 .505 (hard-selector diagnostic only).

## 6. What limits transfer / answers to the audit questions

1. **Phase mapping error?** No evidence. Observed phases are consistently purge→analyte→air, one Cycle; current code requires exactly that; full P1 audit shows 6,020/6,021 feature-ready. Physical mapping remains organizer-unconfirmed; current order-preserving mapping is best supported and pre/post swap is worse (mean .5901→.5676).
2. **Physical interpretation confirmed?** **No** — Q13 says UserLabel defines phases; physical p1/p2/p3 mapping is OPEN; no organizer confirmation available. Current purge→p1, analyte→p2, air→p3 is an inference consistent with phase order, documented physical sequence and documented compensation sign.
3. **Compensation error?** No evidence. Formula matches documented `air−p2`; current mean baseline is best among physically standard alternatives; alternatives are mixed across contexts; sign reversal negligible; no production change justified.
4. **Source-only OOF change if preprocessing changed?** Phase pre/post swap: −0.0225 mean (7/8 contexts worse). Compensation alternatives: post-only −0.0771, pre-only −0.0073, sign-reversed +0.0025, raw −0.1798 relative to current mean (diagnostic M7-shape R1/R2 LDA). No robust improvement from changing either.
5. **Poorly separated classes?** A2/A5/A6 cluster strongest; A1/A2, A4/A5 secondary; patterns vary by Pack. A5 is especially date-unstable. Not enough to claim physical indistinguishability; label noise is not indicated.
6. **Label/data quality evidence?** No confirmed class-label errors, duplicate IDs, or duplicate SHA-256. Confirmed: 33 B-filename timestamp ±1 s metadata desyncs (1.15%), 151 primary rows missing from caches (150 Pack_4; 1 Pack_3), 8 Pack_4 sparse-date exclusions, Pack_4 class-coverage skew, and P1 ambiguous/unlabeled raw groups. These are real limitations for a 0.8 claim.
7. **Real same-sensor OOF?** Best M10 LDA .5901 mean (range .293–.788 by context); M10 MLP .5669; all models below .70.
8. **What limits transfer?** Representation/separability and sensor domain shift remain dominant; Pack_4 support/coverage and date instability are additional limits; phase mapping and compensation are not proven blockers; labels are mostly clean but coverage is incomplete.
9. **Basis for raw-sequence experiment?** **No.** Gate C: best same-sensor OOF .5901 < ~.70 → probability of strict-ZS 0.80 is low; raw-sequence representation is not justified automatically. A new hypothesis would need to explain the A2/A5/A6 overlap and Pack_4 weakness first.
10. **Is 0.80 mean BACC realistic under current strict zero-shot protocol?** **No / low probability** on the current data and cohort: same-sensor ceiling .5901, strict cross-sensor best ~.27–.28, and the current labels/features do not separate all classes. Official metric definition/aggregation (BA₁/BA₂, four experiments) is also still unresolved; 0.8 should not be promised before that and before a stronger representation/coverage.

---

## Artifacts

```
artifacts/phase_label_ceiling_audit_20261222/
  experiment_manifest.json
  audit_summary.json
  diagnostics/execution.log
  inventory/                         (dir; raw SHA inventory is under label_quality)
  phase_mapping/
    p1_full_phase_audit_summary.json
    raw_phase_sequence_sample.csv
    phase_mapping_assessment.json
    phase_mapping_feature_rebuild_checks.csv
    phase_mapping_ablation_per_context.csv
    phase_mapping_ablation_predictions.csv
    phase_mapping_ablation_summary.csv
    phase_mapping_ablation_checks.json
  compensation/
    compensation_formula_evidence.json
    compensation_ablation_per_context.csv
    compensation_ablation_predictions.csv
    compensation_ablation_summary.csv
  label_quality/
    raw_sha256_inventory.csv
    duplicate_raw_sha256.csv
    label_metadata_issues.csv
    timestamp_desync_pairs.csv
    timestamp_desync_summary.json
    cohort_flow.csv
    cohort_class_coverage.csv
    primary_missing_from_feature_cache.csv
    class_distribution_by_date.csv
    label_consistency_summary.json
  source_only_cv/
    fixed_fold_manifest.csv
    fold_checks.json
    fold_manifest.json
    oof_integrity_checks.json
    m10_model_summary.csv
    m10_lda_oof_per_context.csv
    m10_lda_oof_per_date.csv
    pairwise_class_confusion.csv
    class_separability_pairs.csv
    nearest_neighbour_pairs.csv
    nearest_neighbour_summary.csv
    reference_contexts.csv
```

Report: `reports/phase_label_ceiling_audit_20261222.md`.

## Checks and limitations

- `py_compile` of `scripts/audit_phase_label_ceiling.py`: passed.
- Audit script executed to `status=COMPLETE`; runtime 105.5 s; `audit_summary.json` and `experiment_manifest.json` status COMPLETE; no false PASS.
- Existing date folds validated: 12 folds, zero split/date/sample leakage; M10 OOF complete, 0 label mismatches, LDA seed-invariant; M10 feature rebuild from phase caches bit-identical (0.0 max diff).
- Target labels/features were not used for fitting, selection, or preprocessing choice; source-only OOF; existing target references are cited from prior reports only.
- No raw data, cache, checkpoint, model, config, or production preprocessing was changed; no commit/push.
- Limitations: physical p1/p2/p3 semantics remain unconfirmed; 56-file raw phase sample is bounded (not a full raw rescan; full P1 audit reused); 33 B-timestamp desyncs are metadata-level; Pack_4 has large support/coverage loss; classifier confusion is not proof of physical indistinguishability; M7-shape compensation ablation is diagnostic and not directly comparable to M0/M7 production scores.
