# PROJECT M43 REPORT — read-only audit and source publication

**Date:** 2026-12-29
**Scope:** read-only reconciliation + source release. No new raw-data audit, training, inference, calibration, cache build, Target access or BACC calculation was performed. W0036 remains NOT PASSED.
**Evidence:** `docs/M43_READ_ONLY_AUDIT_2026-12-29.md`, `docs/W0092_TEAM_ITERATION_1_2026-12-29.md`, `docs/W0093_M41_M42_READ_ONLY_INTEGRITY_AUDIT_2026-12-29.md`, `docs/W0095`–`W0097`, M9.4/M11 reports and existing aggregate summaries. All model numbers below are Source-side research diagnostics, `Q40_UNVERIFIED`, not official BA1/BA2/T.

## 1. Executive Summary

- **Physical sensor identity remains UNKNOWN.** There is no authoritative crosswalk experiment ID ↔ A/B ↔ physical device/board/channel. Four Packs are four logical Pack-local cohorts, not proven four independent hardware domains. The number of independent physical sensor domains is **UNKNOWN**, not 4 and not 8.
- **PT-005 is a useful research reconstruction, not a Q40-validated builder.** Existing measurements show Pack-dependent behaviour: it recovers Pack_4 support (485→634 pairs) but can lower M22 BACC on Pack_3 (~−.026). Real timestamp-bounded annotations, dual review, adjudication, governance and cross-Pack × A/B validation are absent.
- **M9.4 one-analyte correction is NO-GO as tested.** All fixed bias/scale/affine/latent variants failed stability and class-preservation criteria; calibration/evaluation ID overlap was 0 in 95/95 split checks, but the Source checkpoint shares Q3 counterparts with calibration rows.
- **M11 cross-Pack PDS is NO-GO; target-specific PDS is NOT TESTED.** M11 used pairs from other Packs without target-Pack calibration pairs. It does not disprove classical target-specific DS/PDS, but that regime requires confirmed organizer permission and a new protocol.
- **M42 FSEL has exploratory signals only.** P1 FSEL50 .3011, P2 FSEL100 .2784, P4 FSEL200 .4416 are outer-selection maxima; P4 nested FSEL is .4140 (about baseline), P3 gives no gain. SNORM alone is negative.
- **UDA/meta-learning:** DANN/CORAL and one-analyte variants were negative; sparse few-shot/MMD/InfoNCE infrastructure is synthetic-only and does not establish real-data improvement. Meta-learning was not tested and has no established fit to the official one-Pack streaming interface.
- **No new real-data experiment is authorized.** The immediate next action is the Q40 real-evidence package + hardware/cohort crosswalk, not another model sweep.

## 2. Hardware & Data Identity Audit — BLOCKED / UNKNOWN

| Pack | Sensor ID | Experiment ID | Physical device | Channels | Dates | Independent domain? | Evidence |
|---|---|---|---|---|---|---|---|
| Pack_1 | A, B logical sides | Pack-local experiment cohort; physical IDs UNKNOWN | UNKNOWN | R1/R2/R11/R12/R16/R17 availability in historical audits | 3 dates (P1) | UNKNOWN | Pack-local data contract; W0046/W0075; W0094; no hardware registry |
| Pack_2 | A, B logical sides | Physical IDs UNKNOWN | UNKNOWN | R1/R2 + R11/R12; B-side weak; BME availability historical | 2 dates (P2) | UNKNOWN | W0092/P7 audits; no physical crosswalk |
| Pack_3 | A, B logical sides | Physical IDs UNKNOWN | UNKNOWN | R1/R2 + R11/R12 | 4 dates (P3) | UNKNOWN | W0043/W0092; 1,025 local paired IDs ≠ confirmed official 1,024 core |
| Pack_4 | A, B logical sides | Physical IDs UNKNOWN | UNKNOWN | R1/R2 only; R11/R12 absent; BME present | 3 dates (P4) | UNKNOWN | W0092 data/signal audit; no hardware registry |

**Answer:** the number of genuinely independent physical sensor domains suitable for Multi-Sensor Domain Generalization is **UNKNOWN**. Do not infer independence from Pack names. R2 remains BLOCKED.

## 3. PT-005 Physics Diagnostics — EXISTING EVIDENCE REVIEWED / Q40 OPEN

- Actual recent M24–M42 paths use PT-005/PT-004-derived local caches and phase features; PT-005 cache was used by EXP-025/026 and M25/M28/M35/M37–M42 where stated. Legacy and PT-005 builders remain distinct; no universal promotion.
- Existing audit (`reports/team_data_20261229/DATA_SIGNAL_AUDIT_2026-12-29.md`, summarized in W0092): Pack_4 PT-004 support loss was cadence-sensitive (`|ΔT| > 0.2 °C` at 50 ms ≈ 4 °C/s); lowering the diagnostic threshold improved support, and PT-005 paired recovery reached 634 pairs. One file was rejected for a 7.6 s timestamp gap.
- Temperature peak / heating / cooling / three segments / below-200 °C eligibility / service-loop exclusion / service hold exclusion / gas-transition exclusion / missing values / masks / ADC sentinel / duplicate timestamps are documented in W0042–W0049 and W0073–W0084. Engineering rules are **not** organizer-approved event boundaries.
- ADC near 10.4 MΩ is censored/unmeasured at channel level; channel validity is not temperature eligibility. Q40 real event masks are NOT PROVEN.
- BME688_H is optional; missing/all-zero BME must not break the pipeline. Historical whole-phase humidity includes possible service-zone influence; V-sweep-only summaries reduce, but do not eliminate, Q40 risk.
- No new temperature-support map, response curves, validity report or raw-trace plots were generated under the active W0036 hold. Existing evidence is in the cited reports; all PT-005/M41/M42 features remain `Q40_UNVERIFIED`.

## 4. M9.4 One-Analyte Calibration Audit — VERIFIED NO-GO (as tested)

Existing artifacts: `src/torch_native/m9_4_calibration.py`, `scripts/run_m9_4_one_analyte_calibration.py`, `configs/m9_4_one_analyte.json`, `reports/m9_4_one_analyte_20261221/`, `tests/torch_native/test_m9_4_one_analyte.py`.

- Tested: Pack_2/Pack_4, both directions, Analyte_1/Analyte_5, n=1/2/3/5/10, multiple disjoint nested draws, seed-42 checkpoints; M3 target z-score, global/channel bias, affine and latent bias.
- Best Analyte_1 M3 mean gain: +.0095 at n=5, +.0107 at n=10, below the predeclared +.02; driven by Pack_2 B→A while Pack_2 A→B and Pack_4 were worse. Analyte_5 n=10 about +.0038.
- Per-class drops include A5/air; class preservation and stability criteria failed.
- 95/95 split checks: calibration/evaluation ID overlap 0, evaluation exact complement. Source training still used Q3 synchronous counterparts of calibration measurements; this is not a fully sync-independent model.
- **Minimum work to close M9.4 formally:** none for the tested fixed-correction line; it is already closed as NO-GO. A different few-analyte method would be a new hypothesis, not a completion of M9.4.

## 5. DS/PDS Protocol Assessment — CROSS-PACK NO-GO; TARGET-SPECIFIC NOT TESTED

M11 (`reports/m11_pds_20261222/`, `src/torch_native/m11_pds.py`, `configs/m11_pds.json`) used pairs from other Packs, not target-Pack calibration pairs: baseline M10 R1/R2 LDA .2704; best phase PDS .1541; shuffled-pair control .1520; 0/8 contexts improved; air and A5 recalls dropped.

- M11 does **not** test classical target-specific DS/PDS built from permitted calibration pairs of the new sensor.
- Organizer permission for synchronized pairs / one-analyte calibration / Master–Slave / local-window PDS is not confirmed as a universal competition rule. No Target calibration experiment was run.
- A Source-only pilot may be designed only as a separate calibration regime with explicit permission, calibration roster, disjoint evaluation and shuffled-pair negative control. It cannot be mixed with strict zero-shot.

## 6. Source-DG FSEL Assessment — EXPLORATORY

M42 (`artifacts/team6_m42_dg/`, `scripts/team6_m42_dg_lda.py`) used labels from one Source sensor and unlabeled opposite Source sensor for feature selection/normalization; this is Source-DG, not strict single-sensor zero-shot and not labelled both-sensor training.

| Pack | BASE | Best outer FSEL/SNORM_FSEL | Qualification |
|---|---:|---|---|
| Pack_1 | .2628 | SNORM_FSEL50 .3139; FSEL50 .3011 | exploratory outer-selection |
| Pack_2 | .2383 | SNORM_FSEL50 .2793; FSEL100 .2784 | exploratory; no inner confirmation |
| Pack_3 | .3218 | FSEL200 .3144 | no gain over BASE |
| Pack_4 | .4137 | FSEL200 .4416 | exploratory; nested FSEL .4140, NOT confirmed |

- FSEL selects via F-ratio and labeled-vs-unlabeled Source shift; SNORM alone lowers P1–P4 results and harms A→B.
- No P1/P2/P3 nested M42 confirmation; P2 has only two dates, so no valid inner LOO (fixed fallback).
- P1/P2 gains are plausible but not sufficient; next test must move selection inside outer train and apply to the strong M22 raw/compact path, not only compact LDA.

## 7. UDA / Meta-learning Assessment — NO-GO / SYNTHETIC ONLY

- M9.2: DANN .2273 vs calibration-only .1909 nominal mean, but both B→A contexts worsened and per-class drops were large; Deep CORAL .1707. Not temporal validation; evaluation features were not fit, but calibration/evaluation dates overlapped. Closed as tested.
- M9.4: one-analyte fixed corrections NO-GO. M11 PDS: no-go. MMD/InfoNCE/sparse few-shot/ensemble/offline adapters are synthetic/API work; no real-data gain is established.
- Target adaptation/calibration would be a separate regime requiring permissions and a frozen protocol; it cannot be called strict zero-shot.
- Meta-learning needs episodic label structure or target support sets not present in the official one-Pack streaming interface; it is not implemented and not recommended now.

## 8. Confirmed / reproduced research results (Source-only; Q40_UNVERIFIED)

| Regime | Pack | Best reported | Detail | Status |
|---|---|---:|---|---|
| Strict single-sensor | P1 | .4134 | E1+V hard-vote ensemble | EXPLORATORY (per-Pack selection) |
| Strict single-sensor | P2 | .2810 | V | EXPLORATORY |
| Strict single-sensor | P3 | .3804 | V seed-vote | EXPLORATORY |
| Strict single-sensor | P4 | .4224 | nested C0/C1/C2±humidity LDA | REPRODUCED / nested-confirmed within P4 |
| Strict equal-Pack | P1–P4 | .3743 (approx.) | mixed protocols | INTERNAL only |
| Non-strict both-Source | P1 | .6175 | V_ALL | EXPLORATORY |
| Non-strict both-Source | P2 | .5446 | V ensemble | EXPLORATORY |
| Non-strict both-Source | P3 | .7484 | V_PSNORM | EXPLORATORY |
| Non-strict both-Source | P4 | .6750 | AUG_V+ALL_V | EXPLORATORY (per-Pack selection) |
| Non-strict equal-Pack | P1–P4 | .6464 | mixed protocols | INTERNAL only |
| Source-DG | P4 | .4416 | FSEL200 | EXPLORATORY; nested .4140 |
| Source-DG | P1/P2/P3 | .3139/.2793/.3144 | best outer | EXPLORATORY |

Same-sensor controls (diagnostic only, not transfer): P1 .6802/.6786; P2 .6252/.3584; P3 .8118/.7727; P4 .6887/.8302 (A→A/B→B). Cross-sensor P1 .1587/.3670; P2 .3334/.1432; P3 .2687/.3750; P4 .3846/.4429 (A→B/B→A). These controls show the main loss is cross-sensor shift, not same-sensor geometry alone; P2 A4 is partly intrinsic/B-sensor weakness.

## 9. Open questions

| ID | Question | Status |
|---|---|---|
| R2 | Authoritative Pack ↔ physical device ↔ sensor A/B ↔ p1/p2/p3 ↔ chemistry crosswalk | UNKNOWN / BLOCKED |
| H1/Q40 | Real timestamp-bounded annotations, independent reviews, adjudication, governance, Pack × A/B coverage | OPEN / BLOCKED |
| H2 | Independent authorized Target evaluation cohort/interface | BLOCKED; old holdout reused |
| H3 | Frozen preregistration: cohort IDs, folds, seeds, uncertainty, failure/STOP rules | PARTIAL / NOT FROZEN |
| H4 | Measured builder/fit compute cap | BLOCKED / not approved |
| R1 | Official BA1/BA2 aggregation, Pack/direction weights, mode scoring and calibration accounting | PARTIAL / OPEN |
| — | Exact service-zone boundaries and duplicate-timestamp conflict policy | UNVERIFIED / NEEDS ADJUDICATION |

## 10. Leakage risks and limitations

- Legacy E1/whole-phase humidity and PT-005 features are `Q40_UNVERIFIED`; they may include service/transition influence. V-sweep-only features reduce but do not eliminate this risk.
- M24/M25/M26 feature builders are Pack-dependent; do not promote one Pack's winner to all Packs.
- M41/M42 use fixed output paths without overwrite guards; do not rerun in place. Historical M41 has a vacuous assertion; M41/M42 per-fold class-support and ID-overlap proof is incomplete.
- M40 used sklearn BACC without a fixed seven-class label list; a missing true class could disappear from a fold denominator. Future reports must use `strict_seven_class_metrics` or explicitly mark missing-class invalid.
- Target was not accessed; no official score can be claimed. The local Target holdout was reused historically and is not an independent final evaluation.
- 0.90 is not reached. Current evidence gives no confirmed route to 0.90.

## 11. GO / NO-GO by direction

| Direction | Decision | Reason |
|---|---|---|
| Source code publication | **GO** (source-only branch/PR) | Tests and provenance checks passed; no data/weights/logs included |
| New real-data model experiments | **NO-GO now** | W0036 NOT PASSED; H1–H4/R1/R2 open |
| Hardware-domain multi-sensor DG | **NO-GO until crosswalk** | Physical independence UNKNOWN |
| PT-005 promotion as Q40-valid | **NO-GO** | Real Q40 evidence absent; Pack-dependent effect |
| M9.4 one-analyte fixed correction | **NO-GO as tested** | Closed; no stable gain, class drops |
| Cross-Pack PDS | **NO-GO** | M11 below baseline and shuffled control |
| Target-specific DS/PDS | **NOT TESTED** | Requires permission and separate protocol |
| FSEL/Source-DG on M22 path | **CONDITIONAL GO after gates** | Exploratory signals only; nested selection required |
| DANN/CORAL/one-analyte repeat | **NO-GO** | Prior negative evidence |
| Meta-learning | **NOT TESTED / low priority** | No established fit to one-Pack streaming regime |

## 12. Priority plan M44

1. **Immediate (no model run):** assemble the real H1/Q40 annotation, review, adjudication and governance package; request/obtain the hardware and cohort crosswalk. No synthetic substitute.
2. After a gate review, freeze H3 preregistration and H4 compute cap, and resolve R1 scoring/calibration accounting.
3. Then run exactly one preregistered Source-only comparison. Recommended first experiment: **Q40-valid M22-family feature path + Source-DG FSEL selection inside outer-train**, on P1–P3 strict with P4 nested confirmation and P2 fixed-fallback declared. Baseline: matched no-FSEL M22; report both directions, per-class recall, confusion matrices, class-support validity and fold/seed dispersion.
4. Do not open Target until H2 and explicit owner authorization. Do not mix strict, Source-DG, non-strict, UDA and calibration metrics.
5. Keep non-strict P4 M34/M40 as a separate, explicitly labelled research track; do not use it to claim strict performance.

The W0045/W0052 Phase-Residual candidate remains the formally documented alternative; however its one-date/one-seed M23 pilot was weak (A→B .1429 vs matched control .2811), so it is not the first recommended run until Q40-valid support is established. The M22 family is the strongest strict Source baseline and the FSEL question is the most direct test of cross-sensor feature stability.

## 13. Source publication record

The source release is prepared in a separate worktree on a branch stacked on open PR #8–#11 (base head `42aebf627aada1baee9074927a30a5a6da29e4fa`). It adds only source, tests, configs, selected notebooks/launchers, and documentation; raw data, caches, predictions, logs, weights and run artifacts are excluded. `origin/main` still contains W0031 documentation that conflicts with the PR stack in four long-lived docs; therefore the branch is intentionally not merged or rebased and no direct main write is performed. Full validation is recorded in `docs/W0098_SOURCE_RELEASE_2026-12-29.md`.

**Status legend:** VERIFIED — independently checked; REPRODUCED — rerun/consistent; EXPLORATORY — outer-selection/uncertain; NOT TESTED — no run; BLOCKED — concrete blocker; UNVERIFIED — insufficient evidence.
