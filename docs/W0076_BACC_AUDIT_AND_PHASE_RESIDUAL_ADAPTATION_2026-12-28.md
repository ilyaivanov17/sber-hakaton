# W0076 — BACC audit, feasibility assessment and Stage-3 Phase-Residual adaptation adapters

**Date:** 28.12.2026  
**Owner direction:** audit existing M13–M22/W0036–W0075 evidence; choose the highest-value route to higher BACC; implement it without inventing invalid evaluation or target-label leakage.  
**Status:** audit complete; Phase-Residual CORAL/MMD/DANN/paired-contrastive adapters implemented and synthetic-tested; **no new real-data model run, no Target access, no new BACC claim**.  
**Decision:** **NO-GO for a 0.80 claim under currently available evidence.** M18 remains the best historical research reference (BACC 0.406282), not a compliant production/final model.

---

## 1. Executive decision

The deep audit confirms the W0036 conclusion rather than an unproven 0.80 route:

- Best historical local Target result remains **M18 BACC 0.406282 / Macro-F1 0.365621**. M20 (0.404075) and M22 (0.403021) did not improve it; M21 failed its Source gate and had no Target evaluation.
- The valid PT-005 Pack-local Source evidence is much weaker: **EXP-025 cross-sensor BACC 0.281841** (72 runs); **EXP-026 same-sensor control 0.487901** vs cross 0.283834 on 2,863 common IDs (paired penalty **−0.204068**).
- The historical M18/M20/M22 Target numbers use the old PT-004/M13 path and **pooled `Pack::Analyte_i` labels**. Q58 explicitly warns that the same Analyte suffix may denote different chemicals across Packs; therefore M18 is a **historical research reference**, not a chemically validated global seven-class model. It is also not Q40-eligible and its local Target holdout has been reused.
- Even a perfect cross-sensor correction would not reach 0.80 while the same-sensor ceiling is ~0.488 on the compliant PT-005 representation. The bottleneck is **both** representation/class information and cross-sensor transfer; more classifier tuning or another loss weight cannot close a >0.39 gap.
- The strongest unproven modeling route is the **Phase-Residual representation** (recover purge-reference, analyte−purge response, post-air−purge recovery, with independent masks) plus validated Q40 event eligibility and Pack-local labels. Its expected gain is a hypothesis, not a measured result.
- Because W0036 remains open and no independent authorized Target evaluation exists, this task **did not** run a new real-data experiment, did not use Target labels, and cannot claim a new BACC. The highest-value work that can proceed safely is the missing **Stage-3 adaptation layer for the Phase-Residual model**; it is now implemented and tested on synthetic fixtures.

This is an honest feasibility decision, not project cancellation. M0/PT-004/P8 defaults and all historical artifacts are unchanged.

---

## 2. Evidence audit

### 2.1 Historical Target reference (PT-004/M13 path; reused local holdout; pooled labels/preprocessing)

| Model | Target BACC | Target Macro-F1 | Source CV BACC | Verdict |
|---|---:|---:|---:|---|
| M13 nested-refit baseline | 0.297723 | 0.243322 | 0.437603 | reference |
| **M18 humidity-aware** | **0.406282** | **0.365621** | **0.587424** | best historical research reference |
| M20 residual humidity gating | 0.404075 | 0.364652 | 0.590809 | NO-GO vs M18 (−0.002207) |
| M22 pack-class-balanced loss | 0.403021 | 0.361270 | 0.599583 | NO-GO vs M18 (−0.003261) |
| M21 modality dropout | no Target | — | 0.582499 | Source gate failed |

- M18 is the **only** historical experiment with a large, accepted Target gain over its immediate baseline (M13): **+0.108559 BACC**. Its gain came from the optional BME688_H block (H_delta + absolute/reliability features), confirmed by M19 attribution (H_delta alone and absolute H alone were ~0.56 source; only their combination reproduced M18's ~0.61).
- M20 and M22 improved Source CV by +0.0034 and +0.0122 over M18 but **regressed on Target**; Source gain was not a valid predictor of Target gain.
- M18 weak contexts: Pack_2 B→A .288491, Pack_2 A→B .330960, Pack_4 A→B .331760, Pack_4 B→A .338069. Best: Pack_3 A→B .582451; Pack_1 A→B .529355.
- M18 class recalls: air .818801, A1 .352291, **A2 .305300**, **A3 .333610**, A4 .380250, A5 .420256, **A6 .233463**. Low classes are A6/A2/A3/A1; air is the only high-recall class.
- M18 largest confusion counts: A6→A5 837; A2→A4 614; A3→A5 608; A1→A5 598; A4→A5 508; A6→A1 482; A2→A5 475; A2→A3 288; A6→A4 226; A3→A1 318. The dominant errors are **A6/A1/A2/A3/A4 → A5 or A4**, i.e. analyte-to-analyte collapse, not air confusion. Any improvement must first reduce these pair collapses.
- M18 direction means: A→B .443631, B→A .368932. A→B is better overall, but Pack_2/Pack_4 remain weak in both directions.
- M20/M22 target changes: M20 best context P2 A→B +0.039447 but P1 A→B −0.020561; M22 P3 A→B +0.058294 but P1 A→B −0.025533 and A5 recall −0.055278. Source-balanced losses did not produce a robust target gain.

**M18 vs M13 nested-refit Target BACC by Pack and direction:**

| Context | M13 | M18 | Δ |
|---|---:|---:|---:|
| Pack_1 A→B | .410651 | .529355 | +.118704 |
| Pack_1 B→A | .288862 | .412242 | +.123379 |
| Pack_2 A→B | .290462 | .330960 | +.040498 |
| Pack_2 B→A | .262857 | .288491 | +.025633 |
| Pack_3 A→B | .396565 | .582451 | +.185886 |
| Pack_3 B→A | .300469 | .436928 | +.136459 |
| Pack_4 A→B | .205112 | .331760 | +.126647 |
| Pack_4 B→A | .226807 | .338069 | +.111262 |
| **Pack_1** | .349757 | .470799 | +.121042 |
| **Pack_2** | .276660 | .309725 | +.033066 |
| **Pack_3** | .348517 | .509689 | +.161173 |
| **Pack_4** | .215959 | .334914 | +.118955 |
| **A→B** | .325698 | .443631 | +.117934 |
| **B→A** | .269749 | .368932 | +.099184 |

**M18 Target class recall (mean over 24 runs; support over all runs):**

| Class | M13 recall | M18 recall | Δ | M18 F1 | Support |
|---|---:|---:|---:|---:|---:|
| air | .822179 | .818801 | −.003378 | .781959 | 2322 |
| Analyte_1 | .285946 | .352291 | +.066345 | .319328 | 2166 |
| Analyte_2 | .039988 | .305300 | +.265312 | .301693 | 2400 |
| Analyte_3 | .312135 | .333610 | +.021475 | .282657 | 2208 |
| Analyte_4 | .234167 | .380250 | +.146083 | .323323 | 1992 |
| Analyte_5 | .277656 | .420256 | +.142600 | .280446 | 2064 |
| Analyte_6 | .111991 | .233463 | +.121472 | .269942 | 2310 |

**M18 confusion counts (sum over 24 runs; rows = true air,A1..A6; columns = predicted air,A1..A6):**

`[[1993,44,114,123,16,16,16],[41,790,84,242,122,598,289],[110,78,799,288,614,475,36],[114,318,227,670,197,608,74],[56,48,508,215,871,262,32],[20,263,120,204,207,1030,220],[30,482,57,226,81,837,597]]`

**M13 baseline confusion counts (same order):**

`[[1984,102,3,160,8,41,24],[78,658,87,315,497,423,108],[87,488,96,299,653,661,116],[124,420,66,603,502,416,77],[39,415,97,262,594,492,93],[39,343,71,224,599,664,124],[48,451,65,265,626,606,249]]`

**Historical experiment verdicts (not all directly comparable: M13–M17 use their original run setting; M18–M22 use the nested-refit setting):**

| Experiment | Target BACC | Source CV BACC | Verdict / note |
|---|---:|---:|---|
| M13 | .301011 (original); .297723 (nested) | .478407; .437603 | baseline |
| M14 thermal dynamics | .301949 | — | NO-GO (+.000938) |
| M15 class separability | — | — | audit only |
| M16 hard-pair margin | .297867 | .480289 | NO-GO (−.003144) |
| M17 structured channel dropout | no Target | .465241 | Source gate failed; NO-GO |
| **M18 humidity-aware** | **.406282** | **.587424** | best historical research reference |
| M19 attribution | no Target | .560006 / .558811 (controls) | no eligible candidate; NO-GO; M18 remains |
| M20 residual humidity gating | .404075 | .590809 | Target NO-GO vs M18 |
| M21 modality dropout | no Target | .582499 | Source gate failed |
| M22 pack-class-balanced loss | .403021 | .599583 | Target NO-GO vs M18 |

**M20/M22 Source-CV improvements over M18 (+.0034/+.0122) did not translate to Target; neither M20 nor M22 improved M18.**

### 2.2 Valid Pack-local PT-005 Source evidence

- **EXP-025**: 72 cross-sensor Pack-local date-held-out runs; 17,193 prediction rows; cross BACC 0.281841 (equal-weight 8-context mean), 0.283834 run-weighted; A→B .303006, B→A .260676.
- **EXP-026**: matched 2,863-ID same-sensor control; same BACC .487901, cross .283834, paired difference **−0.204068**; cross lower in 71/72 matched runs. Same-sensor itself is <0.50, so feature/class separability is a first-order problem in addition to sensor shift.
- **EXP-027**: broad repeated-shift hypothesis failed its preregistered breadth gate (2/4 Packs vs 3/4 required); no universal affine correction.
- **EXP-028**: descriptive error decomposition; no causal remedy; cannot be converted into a model selection signal.
- These are **Source-only research proxies**, not Target scores and not directly comparable to M18's pooled Target number.

### 2.3 Other M-experiments

- **M6/M7 few-shot:** M6 K=5 .3498 vs M0 .2553 (non-strict few-shot); M7+M6 .3825; not zero-shot and below 0.80.
- **M10/M11 physics/PDS:** M10 same-sensor date-OOF .5901 but strict cross-sensor .2399 vs M0 .2581; R1/R2-only degraded air recall; M11 PDS .1541, 0/24 contexts better. NO-GO.
- **M12 ensemble:** best soft ensemble .2832 vs M0 .2577 (+.0255), 7/8 contexts, but A5 recall −.060 and no GO; oracle selector is label-aware/non-deployable.
- **M14 thermal, M16 hard-pair, M17 structured channel dropout, M19 attribution:** no accepted target/source improvement; M17 source gate failed; M19 no eligible candidate.
- **M21:** Source .582499; failed source gate; no Target.
- No experiment after M18 has demonstrated a robust, compliant gain over M18.

### 2.4 Label / temperature / phase / missingness / reproducibility risks

1. **Q58 label ontology (critical):** M13 `stack_batches()` strips `Pack::` and pools equal Analyte suffixes across Packs. Q58 says equal suffixes may denote different chemicals; historical pooled M18/M20/M22 class metrics are not chemically valid global labels. Keep Pack-local classes; no cross-Pack suffix pooling.
2. **Q40 phase eligibility (critical):** PT-005 is an engineering selector, not validated Q40 event masking. Service/gas-replacement/unstable events must be excluded; informative V-sweeps (~peak→minimum→next peak) include below-200 °C; ADC-censored MOX cells remain missing. Current Q40 helpers are synthetic protocol code; no raw-data eligibility proof across all Packs/sides.
3. **Physical phase mapping / temperature:** UserLabel phase order purge→analyte→air is known, but physical p1/p2/p3 mapping and exact A/B hardware identity remain unproven; PT-005 compresses three phase curves into one compensated representation.
4. **Support/missingness:** Pack_4 has severe R11/R12/ADC support loss; BME688_H is optional and all-zero/absent must fall back; M18's humidity evidence is strong but was not tested on the valid PT-005 representation.
5. **Roster/provenance:** Pack_3 local 1,025 IDs vs historical official 1,024 core; do not infer the omitted ID; local target holdout is reused and cannot be an independent test for iterative selection.
6. **Reproducibility:** M18 nested audit and M22 independent Target/Source audits exist; CI (W0069/W0070) reported 553 passed, 10 skipped; historical artifacts are preserved. The current worktree has extensive uncommitted W0037–W0075 work; no cleanup was performed.
7. **Official evaluation boundary (W0075):** official input is described as one Pack with a small calibration portion; cross-Pack synchronized-pair tables from other Packs were rejected for that path. Any final model must be Pack-local and supply all supported calibration modes separately.

---

## 3. Method inventory and ranking

| Method | Existing evidence / code | Status | Expected BACC leverage | Cost / blocker |
|---|---|---|---|---|
| MLP baseline | M0/M13; `model.py`, `training.py` | validated historical | low alone | baseline |
| 1D-CNN | `MaskedCNN1D`; P4/P7/M8 | weaker than MLP in historical evidence | low-medium | low |
| Physical features | M10/M11, PT-005, PhaseResidual | M10 same-sensor improved, cross worse | **high if phase-valid** | Q40 + raw builder |
| **Phase-Residual** | `phase_residual*.py`; synthetic only | design + isolated implementation; not run | **highest modeling hypothesis** | Q40 event eligibility; no real run |
| Humidity (H_delta/absolute) | M18/M19/M20 | only accepted historical target gain (M18) | **high, if valid Pack-local** | not on PT-005; Q40; must avoid pooled-label illusion |
| CORAL | legacy M9; PhaseResidual adapter **added W0076** | legacy real runs; synthetic adapter tests only | medium (targets the .204 cross penalty) | no PhaseResidual real run |
| MMD | W0061 primitive; PhaseResidual adapter **added W0076** | synthetic only | medium | no real run |
| Adversarial DANN | legacy M9; PhaseResidual adapter **added W0076** | legacy real runs; synthetic adapter tests only | medium, higher instability risk | no PhaseResidual real run |
| Paired contrastive | W0062 primitive; PhaseResidual adapter **added W0076** | synthetic only | medium-high in synchronized-pair mode | pair provenance; separate regime |
| Few-shot prototypes/linear head | M6, W0063 sparse helpers | legacy synthetic/real M6; not PhaseResidual | high in M3/M4/M5 modes, not zero-shot | calibration budget/protocol; Q40; target labels only in permitted calibration |
| Ensemble | M12 diagnostic; W0064 fusion primitive | no validated members/frozen weights | incremental | only after validated members |
| Class-balanced/focal loss | M22 | Source +, Target − | low | deprioritize unless error-specific mechanism |
| PDS/affine calibration | M11/EXP-027 | negative / broad shift rejected | low | do not repeat |

**Ranking of next actions by expected BACC impact per cost:**

1. **Make the data/feature contract valid and Pack-local:** Q40-valid V-sweep event masks, Pack-local labels, no cross-Pack pooling, no reused holdout for selection. Without this no BACC claim is defensible.
2. **Phase-Residual representation with optional H_delta:** recover purge/analyte/post-air information that PT-005 compresses; validate same-sensor ceiling first (currently .488). This is the only route that attacks both representation and transfer.
3. **Stage-3 adaptation on that representation:** CORAL/MMD/DANN/paired contrastive on the same tensors; use source-only date/Pack validation and guard against A5/A6/air collapse. Adapters are now implemented; real run requires authorization.
4. **Few-shot calibration as separate official modes (M3/M4/M5):** potentially large with labeled calibration, but not zero-shot; report separately.
5. **Ensemble of individually validated models** (frozen weights from source OOF only).
6. **Deprioritize** further PT-004 pooled reweighting/gating (M20/M22 already show Source gain ≠ Target gain), PDS, MMD/DANN without phase-valid representation.

**Why 0.80 is not currently supportable:** best historical Target .4063; compliant Source cross .2818; compliant same-sensor .4879. The gap to 0.80 is .3937 from M18 and .5182 from the compliant cross-sensor proxy. No existing result, mechanism, or validated feature pipeline supports a credible 0.80 claim. The 0.90 stretch target is further unsupported.

---

## 4. Implemented in this task (Stage-3 Phase-Residual adapters)

**New files:**

- `src/torch_native/phase_residual_adaptation.py`
- `tests/torch_native/test_phase_residual_adaptation.py`

**What it does:**

- Reuses `PhaseResidualMLP`, Source-TRAIN PhaseResidual normalizer, `phase_residual` mask contract, `m9_uda.coral_loss`, `DomainDiscriminator`/`gradient_reverse`, `domain_losses.multi_kernel_mmd_loss`, and `paired_sensor_info_nce_loss`.
- Implements `train_phase_residual_adaptation` for **coral**, **mmd**, and **dann** with unlabeled target-calibration tensors; target labels are not accepted by the API.
- Implements `train_phase_residual_paired_contrastive` for synchronized pair IDs; target labels are absent; pair-ID sets must match exactly; target rows are reordered to source-pair alignment.
- Enforces Pack-scoped identity (`air`, `Analyte_1..6`), source-only normalizer fit, target masks intersected with source support, evaluation-ID overlap rejection, target-calibration count/ID uniqueness, finite loss/gradient checks, and deterministic seeds.
- Keeps M0 separate; the module does not load Target data, train on real data, select models, or claim BACC. It is an adapter layer for a future authorized Phase-Residual experiment.
- **Verification:** `py_compile` PASS; focused synthetic suite **6/6 tests passed** (`Ran 6 tests in 4.594s`). Tests cover CORAL/MMD/DANN finite training and prediction shape; source-only normalizer; target/evaluation overlap and duplicate IDs; paired InfoNCE exact alignment and mismatched pair-set rejection; no target-label argument in either API; method/validation errors.
- No model/preprocessing/production change; no raw data, cache, Target labels or Target inference accessed.

**Why this is the right next implementation:** the Stage-3 inventory (W0056/W0059) found CORAL/DANN only for the legacy 36×100 MLP, MMD/InfoNCE only as primitives, and no Phase-Residual adapters. This closes the largest identified **code/integration** gap on the highest-value candidate path without creating a second feature builder or trainer.

---

## 5. Authorization boundary and exact next action

W0036 remains an internal research hold; W0075/W0074 do not waive it. The current task did **not** receive an explicit owner override for real-data W0036 runs, so no real Source OOF, training, Target access or Target scoring was performed. This is an internal project decision, not an organizer rule; it can be changed by an explicit owner decision.

**Before any real experiment can produce a legitimate new BACC, the owner must explicitly authorize and close these items:**

1. **W0036 override** for a specific bounded experiment (decision question, preregistration, folds/seeds, guardrails, resource cap). Source-only is the safe first step; Target requires a genuinely independent authorized evaluation path.
2. **Q40 executable eligibility:** validated event masks across all Packs/sides, with the existing PT-005 selector not silently promoted to official policy.
3. **Pack-local label contract:** no pooled `Pack::Analyte_i`; use same-Pack source/target labels and Pack-local metrics.
4. **Independent Target evaluation**, not the reused local holdout; W0075 one-Pack input boundary and requested calibration mode(s) must be fixed.
5. **Compute budget and checkpoint/resume plan** for the chosen experiment.

**Single next step (recommended):** obtain the explicit owner decision on the bounded W0036 experiment; if approved, run a **Pack-local Phase-Residual M0 vs Stage-3 (CORAL/MMD/DANN) Source-only pilot** on the owner-confirmed Pack_3 working cohort (1,025 IDs), with Q40-valid event masks, M18 as historical reference only, and no Target labels. If the owner does not authorize W0036, keep M18 as historical research reference and do not claim 0.80/0.90.

---

## 6. Bottom line

- **Best confirmed historical model:** M18 BACC 0.406282, Macro-F1 0.365621, with major Q58/Q40/reused-holdout caveats; **not** a compliant final model.
- **Best compliant Source evidence:** cross-sensor .281841, same-sensor .487901; no compliant Target score.
- **New methods implemented:** Phase-Residual CORAL/MMD/DANN/paired-contrastive adapters, synthetic-tested 6/6.
- **New BACC:** none; no real run and no Target access; therefore **NO-GO for 0.80/0.90 under current evidence**.
- **Production/preprocessing/model defaults:** unchanged.
