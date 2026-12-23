# M16 — Hard-Pair Metric Learning & Cross-Sensor Transfer

**Date:** 23.12.2026
**Stage:** M16 research; strict zero-shot; production unchanged.
**Baseline:** M13 M0 (0.301011 target BACC).
**Artifacts:** `artifacts/m16_hard_pair_margin_transfer_20261223/`
**Scripts:** [m16_preanalysis.py](../scripts/m16_preanalysis.py), [run_m16_source_cv.py](../scripts/run_m16_source_cv.py), [run_m16_final.py](../scripts/run_m16_final.py), [m16_hard_pair.py](../src/torch_native/m16_hard_pair.py), tests [test_m16_hard_pair.py](../tests/torch_native/test_m16_hard_pair.py)
**Config:** [configs/m16_hard_pair_margin_transfer.json](../configs/m16_hard_pair_margin_transfer.json)
**Progress log:** `m16_progress.jsonl` (24 entries)
**Runtime:** ~35 min total (216 source-CV runs + 6 final models + target/robustness); run status COMPLETE.

## Verdict: **NO-GO (research); production unchanged**

M16 M0 target mean BACC **0.297867** vs M13 M0 **0.301011**: **−0.003144** (worse). No predeclared GO criterion pattern is met: only Pack_2 positive, only B→A positive (B→A +0.0014, A→B −0.0077), 3/8 contexts positive, 0/3 seeds positive, A2 gain only +0.0022, macro-F1 worse (−0.0031). A4 **did not** exceed the allowed drop (recall .196→.182, −0.014), A5/A6 no new collapse, no class drop >0.10; but the objective did not improve transfer. M13 M0 remains the research baseline; M16 is a negative controlled result. Target 0.90 is no closer: gap **0.602133**.

---

## 1. Batch feasibility (pre-analysis)

M13 pooled source, batch 128, 30 epochs, seeds 42/43/44:

| Direction | Batches | Active batch fraction | Mean active hard pairs | Pair both-present | Pair with ≥2 each |
|---|---:|---:|---:|---:|---:|
| A→B | 1,980 | **1.0000** | **4.9985** | 99.95–100% | 99.80–99.95% |
| B→A | 2,070 | **1.0000** | **4.9961** | 99.90–99.95% | 99.57–99.76% |

- Hard-pair term is active in **100% of minibatches**; each of the five predefined pairs is present in ~99.5–100% of batches and with ≥2 examples per class in ~99.5–100%. Class counts per batch are balanced (mean ~16–20 per class). Feasibility is **not** a limitation.
- Pair coverage is nearly identical to the full-set coverage; no batch-sampling change was made.

## 2. M13 source embedding geometry (source-only)

Using existing M13 checkpoints on pooled source (6 direction×seed contexts), normalized 64-d embeddings, L2-normalized class centroids:

| Pair | Median centroid distance | Min–max | Mean across contexts |
|---|---:|---:|---:|
| A2–A4 | 0.239 | 0.170–0.254 | 0.222 |
| A2–A5 | 0.219 | 0.176–0.273 | 0.222 |
| A4–A5 | 0.327 | 0.098–0.351 | 0.220 |
| A5–A6 | 0.457 | 0.227–0.502 | 0.372 |
| A4–A6 | 0.653 | 0.223–0.685 | 0.472 |

- A2–A4, A2–A5, A4–A5 are the closest pairs; A5–A6 is intermediate; A4–A6 is least hard on average but has low minimum (0.223). Predicted pairs are mostly confirmed hard; A4–A6 is a weaker hard-pair choice (M15 confusion A4→A6 was secondary).
- Own-centroid choice for A2/A4/A5/A6 is only 31–65% across Pack/contexts (mean ~40%); nearest-other confusions include A2↔A4/A5, A4↔A5/A6, A5↔A6.
- **Margin retained at 0.5.** 0.5 was fixed a priori; source distances span 0.10–0.69, medians 0.22–0.47, so 0.5 is above the hard-pair medians (aggressive but attainable) and below the median A4–A6. No target data used; no margin sweep.

## 3. Implementation, tests, and M13 equivalence

- **Architecture:** M13-equivalent mask-aware MLP (masked X+M_feature 7000 → 128 → 64 → 7, GELU, dropout 0.2); forward additionally exposes the 64-d penultimate embedding. No new layers/features/preprocessing.
- **Loss:** L2-normalize embeddings; class centroids from normalized embeddings; L2-normalize centroids; `d(i,j)=||c_i−c_j||₂`; `L_pair=max(0, margin−d)²`; `L_hard=mean` over the five predefined pairs whose two classes are present; if none, 0; `L_total = L_M13_CE + λ·L_hard`. CE remains the existing class-weighted CE; no oversampling or class-balanced sampler.
- **Tests:** 7/7 targeted tests passed: embedding dimensions; normalized centroid distance and gradient flow; missing-class pair skipping; one-pair and no-pair behavior; finite losses; reproducibility; λ=0 total=CE; nonzero λ total=CE+λ·L_hard; training finite. Test log in `tests/`.
- **λ=0 equivalence:** M16 at λ=0 on the fixed A→B Pack_1 2026-10-06 fold, seed 42 reproduced M13 source-CV **exactly**: 169/169 predictions identical, BACC 0.41191 both, best epoch 11 both. This validates the M13 training recipe preservation.
- **Training diagnostics:** target models ran 30 epochs; mean active batch fraction **1.0**; mean active pairs **4.995–5.0**; final hard loss 0.0071–0.0241; final CE 0.8948–1.0162; no NaN/Inf; gradient norms finite. Hard-pair term genuinely operated in every batch.

## 4. Source-only lambda selection (no target data)

Predeclared candidates 0.05/0.10/0.20; 12 folds × 2 directions × 3 seeds = 72 runs each; M13 source CV reused (72 runs; not rerun). Baseline M13 source CV BACC **0.478407**, macro-F1 **0.436466**, class recalls: air .9249, A1 .4129, A2 .2045, A3 .7010, A4 .3306, A5 .3139, A6 .4611.

| λ | Source CV BACC | Δ vs M13 | Macro-F1 Δ | Max class recall drop | Eligible |
|---:|---:|---:|---:|---:|---|
| **0.05** | **0.480289** | **+0.001882** | +0.002797 | 0.046144 (A6) | **YES** |
| 0.10 | 0.472350 | −0.006057 | −0.006078 | 0.056925 (A6) | no |
| 0.20 | 0.474345 | −0.004062 | −0.005960 | 0.059957 (A6) | no |

- **Chosen λ = 0.05:** only candidate satisfying the predeclared source-only constraints (mean BACC ≥ M13−0.005; no class recall drop >0.05; macro-F1 ≥ M13−0.01). λ 0.10/0.20 failed BACC and class-drop constraints. No target labels/predictions/confusions used; selection recorded before target training.
- **Source CV at λ=0.05:** recalls air .9241, A1 .4112, A2 .2289, A3 .7093, A4 .3482, A5 .3255, A6 .4149. Source-only A2/A4/A5 recall improved (+.0245/+.0176/+.0116), A6 dropped −.0462; mean BACC/F1 slightly up.
- **Hard-pair source confusion at λ=0.05:** A2→A4 457→475, A2→A5 515→536, A4→A5 413→437 (worse); A5→A6 447→355, A4→A6 290→218 (better). Source separability is **mixed**, not uniformly improved.
- **Source-validation geometry (mean over 72 runs):** hard-pair centroid distances **decreased** for all five pairs despite the margin term: A2–A4 .310→.234; A2–A5 .271→.235; A4–A5 .268→.192; A5–A6 .442→.389; A4–A6 .548→.419. The metric term at λ=.05 did **not** expand source centroid separation; the source confusion changes are not explained by centroid distance expansion (A2/A4/A5 confusion worsened with smaller distances; A5–A6/A4–A6 confusion improved despite smaller distances). This is a negative mechanistic finding and an important limitation.

## 5. Target results (exact P5/M13 IDs; 24 runs)

**Overall:** M16 BACC **0.297867** (M13 .301011, Δ **−0.003144**); accuracy **.297061** (M13 .300456, −.003395); macro-F1 **.246877** (M13 .249997, −.003120); BACC seed std .071997 vs .075669. Predictions: 15,462 rows; SHA-256 `46a596fc6c9faebd9edb3646d1bca21bde89819a09d073f893fa517333b5940b`; no target label columns; written/hashed before scoring.

| Pack / direction | M16 | M13 | Δ |
|---|---:|---:|---:|
| Pack_1 A→B | .381593 | .400646 | **−0.019054** |
| Pack_1 B→A | .316356 | .311076 | +0.005280 |
| Pack_2 A→B | .335701 | .335056 | +0.000645 |
| Pack_2 B→A | .229524 | .219048 | +0.010476 |
| Pack_3 A→B | .368727 | .369287 | −0.000560 |
| Pack_3 B→A | .340046 | .349432 | −0.009385 |
| Pack_4 A→B | .174913 | .186784 | −0.011870 |
| Pack_4 B→A | .236080 | .236762 | −0.000682 |

**Packs:** Pack_2 **+0.005561**; P1 −.006887, P3 −.004973, P4 −.006276. **Directions:** A→B −.007710; B→A +.001422. **Seeds:** 42 −.002246; 43 −.002369; 44 −.004816 (0/3 positive). Positive contexts: 3/8 (P1 B→A, P2 A→B, P2 B→A); negative: 5/8. Positive Packs: 1/4 (P2).

**Per-class target recall:**

| Class | M13 | M16 | Δ | M13 F1 | M16 F1 |
|---|---:|---:|---:|---:|---:|
| air | .8102 | .8006 | −.0097 | .7609 | .7699 |
| Analyte_1 | .2923 | .2758 | −.0165 | .2092 | .1859 |
| **Analyte_2** | **.0225** | **.0247** | **+.0022** | .0331 | .0364 |
| Analyte_3 | .2572 | .2492 | −.0079 | .2243 | .2058 |
| **Analyte_4** | **.1962** | **.1823** | **−.0138** | .1318 | .1309 |
| **Analyte_5** | **.3907** | **.3885** | **−.0022** | .2246 | .2200 |
| **Analyte_6** | **.1380** | **.1639** | **+.0259** | .1661 | .1793 |

A2 remains near-floor (+.002, far below required +.02). A4 drop is −.014 (within the allowed .05 but no improvement). A6 improved (+.026); A5 flat; A1/A3/air slightly down.

## 6. Error analysis: transitions and reciprocal confusion

- **M13→M16 flips:** 2,507 of 15,462 predictions (16.2%); corrected **501**, worsened **567**, wrong→wrong **1,439** (net −66; wrong→correct + corrected-worsened = 501−567). Transition classes: corrected 501, worsened 567, wrong→wrong 1439. By true class: A2 corrected 20 / worsened 25 / wrong→wrong 415; A4 99 / 146 / 162; A5 152 / 141 / 83; A6 129 / 37 / 215; A1 45 / 108; air 17 / 36; A3 39 / 74.
- **Reciprocal confusion (counts M13→M16):**
  - A2→A5 **1,082→1,064** (−18); A2→A4 **375→333** (−42); A2→A6 **141→236 (+95)**; A2→A1 363→355; A2→air 104→70.
  - A4→A5 **789→791 (+2)**; A4→A6 **117→169 (+52)**; A4 correct 478→431; A4→A1 267→256; A4→A2 43→49.
  - A5→A4 **393→352 (−41)**; A5→A6 **164→217 (+53)**; A5 correct 960→971; A5→A1 242→226.
  - A6→A5 **838→807 (−31)**; A6→A4 **465→391 (−74)**; A6 correct 319→411; A6→A1 355→372.
- Dominant target pairs remain A2→A5 (~44%), A4→A5 (~40%), A6→A5 (~35%); A2→A5/A4 slightly lower, but A2→A6 and A4→A6 increased, and A5→A6 increased. A6 is the only clear class win; A2/A4/A5 reciprocal confusions are not broadly reduced. The full 7×7 M13/M16 matrix and per-context/seed/date breakdowns are in `metrics/m16_confusion_comparison.csv`, `evaluation/m16_flip_transitions.csv`, `evaluation/m16_target_date_breakdown.csv`.
- **Pack_4:** both directions negative (A→B −.0119, B→A −.0007); M15's support analysis remains relevant (R11/R12 support ~0, R1/R2 .10–.17 in Pack_4); M16 did not address support loss. A4/A5/A6 target recall in Pack_4 remains low; Pack_4 is not fixed by the margin term.
- **Source validation geometry vs confusion:** all hard-pair source distances decreased; A2/A4/A5 source hard-pair confusion worsened, A5–A6/A4–A6 improved. Geometry change does **not** match a straightforward "more separated = better" story; the hard-pair term changed the representation but not in the intended direction, and target worsened.

## 7. Robustness and reproducibility

- 6/6 final models, 24/24 target runs, 216/216 source-CV runs; 5,154 exact evaluation IDs/seed, 8 contexts; predictions 15,462; ID uniqueness; supports identical to M13; no target labels in predictions; prediction hash recorded and re-read; all 6 checkpoint SHA-256 match; one checkpoint (`M16_A_to_B_seed42.pt`) reloaded and re-inferred on the exact target cohort: **0 differing predictions**; source/target isolation, source-only normalizer, no target stats, no target sensor in source training; no NaN/Inf; preprocessing fingerprints M13 caches unchanged; no production/M13/M14 changes; no commit/push.
- `m16_progress.jsonl` normalized to JSONL (24 entries); `selection/lambda_selection.json` records source-only choice; `go_no_go_decision.json` has predeclared criteria and final decision.
- Artifacts: `preanalysis/` (feasibility, geometry, minibatch coverage), `source_cv/` (216 runs, metrics/predictions, source validation geometry), `selection/`, `checkpoints/`, `predictions/`, `metrics/`, `evaluation/` (flips, transitions, focus pairs, dates, robustness, leakage, fingerprints), `tests/`, `train_logs/`, `environment/`, `inputs_hashes.json`, `audit_summary.json`, `experiment_manifest.json`, `go_no_go_decision.json`. Large per-run JSONs remain local.

## 8. Answers to the 12 final questions

1. **Did the hard-pair objective actually operate in enough batches?** **Yes, in essentially all batches.** Active batch fraction **1.0** (A→B 1,980/1,980; B→A 2,070/2,070); mean active hard pairs **4.9985/4.9961** of 5; each pair present in 99.9–100% of batches and with ≥2 examples/class in 99.6–100%; target training mean active pairs 4.995–5.0. No low-activity problem; final hard loss 0.0071–0.0241.
2. **Which λ was selected and why?** **λ = 0.05.** It was the only candidate satisfying the predeclared source-only constraints: source BACC .480289 vs .478407 (+.001882), macro-F1 +.002797, max class recall drop .046144 (A6) ≤.05. λ 0.10 (−.006057 BACC; max drop .0569) and 0.20 (−.004062; max drop .0600) were ineligible. No target data used; tie rule lower λ.
3. **Did source-only class separability improve?** **Not clearly; mixed.** Mean BACC +.0019 and macro-F1 +.0028; A2/A4/A5 source recall improved (+.0245/+.0176/+.0116), A6 fell −.0462; A2→A4, A2→A5, A4→A5 source confusion **worsened**, A5→A6/A4→A6 improved; source validation hard-pair centroid distances **decreased** for all five pairs. The objective changed the representation but did not expand hard-pair centroid geometry.
4. **Did A2 improve?** Target A2 recall .022516→.024694, **+0.00218** (required +.02; FAIL). Source A2 improved +.0245, but target remains near-floor; A2→A5 still 44.3%; A2→A6 rose +95. No meaningful target A2 gain.
5. **Was A4 preserved?** Target A4 .196150→.182321, **−.013829**, within the allowed −.05 (criterion PASS), but not improved; A4→A5 unchanged (789→791), A4→A6 +52, A4 correct 478→431.
6. **Did A2/A4/A5/A6 reciprocal confusions decrease?** **Only partially/mixed, not broadly.** A2→A5 −18 and A2→A4 −42; A5→A4 −41; A6→A4 −74 and A6→A5 −31 (A6 improved). But A2→A6 +95, A4→A6 +52, A5→A6 +53; A4→A5 +2. Dominant A2/A4/A5 confusions remain large; A4/A5 unchanged; A2/A4 not improved.
7. **Did both directions gain?** **No.** A→B **−0.00771**; B→A +0.00142. Only B→A positive; A→B negative.
8. **How many Packs/contexts improved?** **1/4 Packs** (Pack_2 +.00556); P1 −.00689, P3 −.00497, P4 −.00628. **3/8 contexts** positive (P1 B→A +.0053, P2 A→B +.0006, P2 B→A +.0105); 5/8 negative. **0/3 seeds** positive.
9. **How much better is M16 than M13?** **It is worse:** BACC **−0.003144** (0.297867 vs 0.301011); accuracy −.003395; macro-F1 −.003120. Not a research improvement.
10. **How close to BACC 0.90?** **Not closer:** 0.297867; gap **0.602133** (M13 gap 0.598989). Target KPI unmet by a wide margin.
11. **Can M16 be the new research baseline?** **No.** M13 M0 remains baseline. M16 is a negative controlled result: the objective was active and preserved M13 at λ=0, but target transfer and source hard-pair geometry did not improve; A6 is the only clear target class gain while A2/A4/A5 remain poor and A1/A3/air slightly down.
12. **What do you recommend next?** **Do not iterate λ/margin or add more hard-pair sweeps.** Freeze M13 M0 and treat M16 as evidence that a source-only centroid-margin term at this scale does not fix the problem. The dominant remaining issue is **cross-sensor domain shift/support**: M15/M16 show target-only errors 24–34%, 1–3.8 SD feature shifts, Pack_4 R11/R12 loss and low R1/R2 support, and no improvement from source metric learning. The next single controlled intervention should target **support/domain robustness** (e.g., source-only structured channel/support augmentation or support-invariant feature handling), evaluated on fixed source CV and exact target IDs, with no target labels; A2 may also require a separate class-specific approach because it remains near-floor even in source. Production/P8 unchanged until a replicated gain over M13 clears the predeclared criteria.
