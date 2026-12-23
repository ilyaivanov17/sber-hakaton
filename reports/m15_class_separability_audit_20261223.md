# M15 — Class-Separability Root-Cause Audit (A2/A4/A5/A6)

**Date:** 23.12.2026
**Stage:** M15 diagnostic only (no training); P6/P7 research support; production unchanged.
**Inputs:** frozen M13/M14 predictions and metrics, exact P5 evaluation IDs, source-CV predictions/folds, cached features/masks, manifest; target labels used only post-hoc. No cache/checkpoint/artifact/raw/label changes.
**Artifacts:** `artifacts/m15_class_separability_audit_20261223/`
**Script:** [audit_m15_class_separability.py](../scripts/audit_m15_class_separability.py)
**Runtime:** 192 s (final run); no models trained.

## Executive findings

1. **The M14 "A2 contradiction" is an index/label bug in M14 criteria code, not a metric error.** M14 used `mean_per_class_recall[1]` and `[5]`; index 1 is **Analyte_1**, index 5 is A5. The field `A2_delta=-0.014997` is the **A1** delta. Actual **A2** (index 2) is **0.022516 → 0.032703, +0.010187**; A1 is **0.292348 → 0.277351, −0.014997**. Supports are identical (2,400 A2 samples; mean per-run recall vs pooled recall differ due context support). The M14 NO-GO is unaffected: A2/A5-not-both-worse remains true, and the decision failed on mean gain, breadth, direction, and A4 collapse.
2. **A4 collapse is real and is a class trade-off, not a support/seed/pooling artifact.** A4 support is identical (1,992 summed across 24 runs; same seeds/contexts). Mean per-run A4 recall **0.196150 → 0.087184 (−0.108966)**; pooled recall **0.239960 → 0.085843 (−0.154117)**; correct A4 **478 → 171**; A4→A5 **789 → 1,022** (39.6%→51.3% of A4). M14 flips: **329** samples formerly correct as A4 became A5; A5 corrected 405, A4 worsened 343.
3. **A2 is intrinsically poorly separable, and target transfer makes it worse.** Source CV A2 recall is only **0.227 (M13)** / **0.170 (M14)**; target recall **0.023 / 0.033**. A2 errors go mainly to A5 (45%/53%), A4, A1, A6. Source errors for A2 are already dominant; target adds a large target-only component.
4. **Source-only confusion already contains the main problem pairs.** M13 source CV: A2→A5 515, A2→A4 457, A4→A5 413, A5→A6 447, A6→A5 452 (of 16,737 validation predictions). A4 source recall is 0.359; A2 0.227; A5 0.308; A6 0.475. These are not target-only phenomena.
5. **Transfer adds a large target-specific component.** On 2,577 common samples per direction/seed, **36–41%** are wrong in both source and target; **24–34%** are target-only wrong; only 9–12% source-only wrong. Source→target recalls drop for A3 (.73→.22), A1 (.46→.30), A6 (.48→.14), A2 (.23→.03), A4 (.36→.24/M14 .09); A5 improves (.31→.47/M14 .57).
6. **Feature support and feature distributions shift strongly across sensors.** Cached masks show R11/R12 near-zero in Pack_4, R1/R2 support only .10–.17 in Pack_4 vs .60–.84 in Pack_1–3 B / P3 A; source→target standardized feature-mean shifts reach **1–3.8 SD** (R11/R12, R1/R2, mask/support). Many high-frequency errors in Pack_3 still have R1/R2 support .75–.84, so missing support alone does not explain A2/A4/A5/A6 confusion.
7. **Class distributions overlap intrinsically.** For A2/A4/A5/A6, own-centroid assignment is only **36–48%** (chance 25%); nearest-centroid confusion mirrors MLP errors (A2↔A4/A5, A4↔A5/A2, A5↔A6). Eta² among the four problem classes is low in most contexts (≈0.03–0.09 in P1/P2/P4; higher only where R11/R12 have support, e.g. P3 A R12 0.38, P2 B R11/R12 ≈0.19–0.20). R1/R2 carry most overall class information but are weak *between* A2/A4/A5/A6.
8. **Phase/temperature composition is not the driver.** UserLabel phase fractions are essentially 33/33/33 for every class/Pack/sensor; eta² of phase fractions and temperature range for the four problem classes is ≈0.00–0.03. The phase protocol is balanced; phase is not an unused class signal here.

---

## 1. Metric consistency: exact denominators and aggregation

- Evaluation IDs: exact P5/M13 IDs; 5,154 per seed over 8 contexts; supports are identical for M13/M14 per context and seed (0 support mismatches).
- **Mean per-class recall**: unweighted mean of the 24 per-run recalls (each Pack×direction×seed run has its own class support; supports differ by context).
- **Pooled recall**: Σ TP / Σ class support over 24 runs.
- **Confusion sum**: sum of the 24 per-run 7×7 matrices; row sums are class support summed across 24 runs.

| Class | M13 mean per-run recall | M14 mean per-run recall | Mean Δ | M13 pooled | M14 pooled | Δ pooled | Support (identical) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Analyte_1 | 0.292348 | 0.277351 | **−0.014997** | 0.297322 | 0.281163 | −0.016159 | 2,166 |
| **Analyte_2** | **0.022516** | **0.032703** | **+0.010187** | 0.025417 | 0.035417 | +0.010000 | **2,400** |
| Analyte_4 | 0.196150 | 0.087184 | **−0.108966** | 0.239960 | 0.085843 | **−0.154117** | **1,992** |
| Analyte_5 | 0.390681 | 0.453816 | +0.063135 | 0.465116 | 0.571221 | +0.106105 | 2,064 |

- **A2 contradiction resolved:** M14 criteria code's `a2_delta` used index 1 (A1), not index 2 (A2). Actual A2 mean per-run recall is 0.033 vs 0.023 (+0.010); A1 is 0.277 vs 0.292 (−0.015). The M14 field `A2_delta=-0.014997` is A1's delta. `A2_A5_not_both_worse` remains true either way; NO-GO unaffected. M14 artifacts were not modified; this report records the correction.
- **A4:** supports identical; 24 runs, 3 seeds, 8 contexts; A4 row sum 1,992 both models; A4→A5 789→1,022; A4 correct 478→171. Mean Δ (−0.108966) and pooled Δ (−0.154117) differ only because A4 support varies by context; both are negative. No support/seed/pooling artifact.

## 2. Source-only separability (fixed Pack+date folds; 72 runs/model)

Source CV BACC: **M13 0.478407**, **M14 0.480210** (+0.001803). Source CV accuracy: 0.4996 / 0.5018. Group overlap = 0; all 12 folds have 7 classes.

**M13 source confusion pairs (counts out of 16,737 predictions):**

| Error pair | M13 count | M14 count | Note |
|---|---:|---:|---|
| A2→A5 | 515 | 637 | A2 worst class; M14 worsens source A2 |
| A2→A4 | 457 | 497 | A2↔A4 overlap |
| A4→A5 | 413 | 483 | A4/A5 overlap |
| A5→A6 | 447 | 366 | A5/A6 overlap |
| A6→A5 | 452 | 543 | A6/A5 overlap |
| A2→A6 | 372 | 316 | A2 also leaks to A6 |

Source class recalls (M13): air .919, A1 .459, **A2 .227**, A3 .731, **A4 .359**, **A5 .308**, **A6 .475**. M14 source: air .920, A1 .484, **A2 .170**, A3 .764, A4 .362, A5 .372, A6 .433. Thus A2 is already intrinsically weak in source; A4/A5/A6 already confuse; M14 source A4 is unchanged while target A4 collapses.

- **Seed stability (M13):** A2 A→B recall by seed .204/.285/.271; B→A .169/.208/.228. A4 .347/.308/.339 (A→B), .385/.379/.390 (B→A). A5 A→B .294/.278/.204; A6 B→A .647/.578/.649. A2 is poor across all seeds; A4/A5/A6 confusion is not seed noise.
- **Date folds:** source A2 recall ranges ~0–.52; A4 ~.02–.83; A5 ~0–.93; A6 ~.05–.97 across Pack×date folds. Severe folds exist (e.g. Pack_4 A→B 2026-10-19 A2 0, A4 .17; Pack_3 A→B 2026-10-17 A2 .17; Pack_1 B→A 2026-10-06 A2 .076). Date/Pack variation is real but pair types recur across folds; no single-date explanation.
- **Sample-level overlap with target** (2,577 common samples per direction/seed; M13): A→B both wrong ~40–41%, target-only ~24–27%, source-only ~11–12%; B→A both wrong ~36–38%, target-only ~34%, source-only ~9–10%. By class (M13 seed 42): A2 A→B both wrong 309/target-only 83; B→A both wrong 326/target-only 73. A4 A→B both 203/target-only 112; A6 B→A both 122/target-only 224. A5 has substantial source-only errors (98/127) and improves on target.

## 3. Target transfer errors (M13/M14 M0; 24 runs each)

**A2 false negatives:** M13 A2 recall 0.0225; predicted A5 45.1%, A4 15.6%, A1 15.1%, A6 5.9%, other 15.8%. M14 A2 recall 0.0327; predicted A5 53.1%, A6 12.5%, A1 11.2%, A4 4.2%, other 19.0%. A2 remains near-floor; M14 shifts some A2 errors from A4 to A5/A6.

**A4/A5/A6 pairs (pooled counts over 24 runs):**

| Pair | M13 count | M14 count | M13 rate | M14 rate |
|---|---:|---:|---:|---:|
| A4→A5 | 789 | **1,022** | 39.6% | 51.3% |
| A5→A4 | 393 | 130 | 19.0% | 6.3% |
| A5→A6 | 164 | 273 | 8.0% | 13.2% |
| A6→A5 | 838 | 951 | 36.3% | 41.2% |
| A6→A4 | 465 | 261 | 20.1% | 11.3% |
| A4 correct | 478 | **171** | 24.0% | 8.6% |
| A5 correct | 960 | 1,179 | 46.5% | 57.1% |
| A6 correct | 319 | 471 | 13.8% | 20.4% |

- M14 shifts the decision boundary **from A4 toward A5** (and partly A6): 329 samples that M13 classified correctly as A4 became A5 in M14; 405 A5 errors were corrected vs 186 A5 correct→wrong; A4 was corrected only 36 vs worsened 343; A6 corrected 233 vs worsened 81. Net flips: 950 corrected / 863 worsened / 2,644 wrong→wrong out of 4,457 flips (28.8% of 15,462 predictions). This is a class trade-off, not a uniform error reduction.
- **Contexts (M14 BACC / A4 recall / A2 recall):** P1 A→B .397 / A4 0.000 / A2 .023; P1 B→A .308 / .029 / .079; P2 A→B .322 / .060 / .070; **P2 B→A .222 / .000 / .000**; P3 A→B .416 / .059 / .038; P3 B→A .330 / .183 / .026; P4 A→B .200 / .120 / .013; P4 B→A .221 / .247 / .013. M13 A4 was .000 in P1 A→B and P2 B→A, .617 in P3 B→A; M14 P3 B→A A4 falls .617→.183, P1 B→A .260→.029; P3 A→B .205→.059. Pack2 B→A and several contexts have all four problem analytes at/near zero recall in both models — a context-level collapse beyond A4.
- **Date:** target date/context breakdowns vary strongly; Pack_4 dates and Pack_2 B→A are weak; but the dominant pairs (A2→A5, A4→A5, A6→A5) recur across dates and Packs; not a single date artifact.

## 4. Feature separability, masks, phase, and domain shift

- 2,717 cached pairs / 5,434 sensor rows; 34 signal rows (cooling R1–R17, heating R1–R17) + shared temperature-support rows 17/35; separate feature mask `[2,17,100]`.
- **Channel support:** R1/R2 carry most overall class information (all-7 eta² often .5–.9); for A2/A4/A5/A6, eta² is much lower: P1 A ≈.09 (R1/R2); P1 B .06 (R1/R2); P2 A .04–.05; P2 B R11/R12 ≈.19–.20; P3 A R11/R12 ≈.30–.38; P3 B R12 .18, R1/R2 .09; Pack_4 A/B ≈.03–.04. Pack_4 has **R11/R12 support 0** and R1/R2 support only .10–.17; Pack_2/Pack_3 have partial R11/R12; Pack_1 R11/R12 .14–.25. Support differs by class only modestly (e.g. A4 R1 .60–.83; A5 .61–.83; A6 .59–.84) — A4's support is not uniquely low.
- **Intrinsic overlap:** pairwise standardized centroid distances among A2/A4/A5/A6 are small in many contexts (A2–A4 .076 P2 B, .090 P4 A, .170 P1 B; A4–A5 .163 P1 A, .182 P3 A, .147 P4 B; A5–A6 .108 P4 A, .129 P1 B). Own-centroid assignment is 36–48% (chance 25%); nearest-other confusion mirrors MLP errors (A2→A4/A5/A6; A4→A2/A5/A6; A5→A2/A4/A6; A6→A2/A4/A5). A2 is closest to A4/A5 in several contexts; A4/A5/A6 form an overlapping cluster.
- **Source→target shift:** standardized feature-mean shifts reach 1–3.8 SD (R11/R12, R1/R2, mask mean, temperature support). P1 A→B R11 shifts ≈+3; P2 A→B R11 ≈−3.6; P3 shifts ≈+2.5 (mask/temperature/support); P4 ≈+1.9 (R1/R2). This is a strong cross-sensor domain shift, not only class confusion.
- **Phase/temperature:** time-weighted phase fractions are ~0.33/0.33/0.33 for every class/Pack/sensor (balanced protocol); eta² of phase fractions and temperature range for the four problem classes is ≈0.00–0.03. Phase composition does not explain A2/A4/A5/A6 errors; temperature range has little class signal. Feature X rows 17/35 are shared temperature-support masks, not phase signals.
- **Support–error relation:** representative high-frequency errors split into (a) low-support Pack_4 samples (mask mean 0.009–0.037; R11/R12 0; R1/R2 .09–.25) and (b) high-support Pack_3 samples (R1/R2 .75–.84; R11/R12 .28–.81). Thus missing support is severe in Pack_4 but cannot explain the Pack_3 A2/A4/A5/A6 confusion; both intrinsic overlap and domain shift are needed.

## 5. Sample-level diagnostics (24 representative error samples)

- High-frequency errors trace to manifest labels unchanged; dates/Packs preserved; most quality flags are empty (one `phase_agreement_below_threshold`).
- Pack_4 high-frequency errors (A2→A5, A5→A6, A6→A5, A5→A4) have mask mean 0.009–0.037, R11/R12 support 0, R1/R2 .07–.25; many are also wrong in source CV (source error count 3–6/6).
- Pack_3 high-frequency A2/A4/A5/A6 errors have **good** R1/R2 and R11/R12 support (e.g. R1/R2 .75–.84, R11/R12 .28–.81); source error count 3–6/6. These reflect genuine class overlap and transfer confusion, not missing channels.
- No label changes; no raw-quality re-audit; no new feature sweep.

## 6. Hypotheses: evidence and counter-evidence

| Hypothesis | Evidence | Counter-evidence |
|---|---|---|
| **A. Intrinsic class overlap** | A2 source recall .227/.170, target .023/.033; A2→A5/A4 dominant; centroid own fraction 36–48% for A2/A4/A5/A6; pairwise centroid distances small; eta² among 4 classes low in most contexts; source errors across folds/seeds. | Air/A3/A1 are strongly separable in source (.92/.73/.46); overlap is not uniform; target transfer adds large degradation. |
| **B. Source training weakness** | A2/A4/A5/A6 errors already in source CV; M13 source A4 .359, A5 .308; seed/fold persistent; M14 source A2 .170. | Source CV BACC .478; air/A3 high; M14 source A4 unchanged but target A4 collapsed; source CV +0.0018 did not predict target; not simple undertraining. |
| **C. Cross-sensor domain shift** | Source→target drops: A3 .73→.22, A1 .46→.30, A6 .48→.14, A2 .23→.03, A4 .36→.24/.09; huge feature-mean shifts (1–3.8 SD); target-only errors 24–34%; B→A target-only 34%. | Shared errors 36–41%; some pairs/source errors pre-exist; A5 improves; A4/A5 boundary shift in M14 is model-specific. |
| **D. Missing signal/channel support** | Pack_4 R11/R12 0, R1/R2 .10–.17; sample errors low support; Pack_4 lowest BACC; support varies by Pack/sensor/class. | Pack_3 high-support errors (R1/R2 .75–.84); A2 poor where R1/R2 high; Pack_2 B→A catastrophic despite reasonable support; not sole cause. |
| **E. Date/acquisition confounding** | Source fold recall varies strongly by Pack/date; Pack_4 dates low; target context/date variation; Pack_2 B→A collapse. | Error pairs recur across dates, seeds, and Packs; class-conditional confusion persists; not a single date artifact. |
| **F. Annotation/sample-quality issue** | Some high-frequency errors have quality flags/low support; manifest labels; no label changes. | Most errors have no quality flag; errors recur across many samples/seeds; labels consistent with manifest; no evidence of systematic annotation error; no label audit performed. |

**Overall:** A (intrinsic overlap), C (cross-sensor domain shift), and D (support loss, especially Pack_4/partial R11/R12) are primary; B contributes to A2/A4/A5/A6 source errors; E is secondary; F has no systematic evidence.

## 7. Answers to the six final questions

1. **Is A2 intrinsically poorly separable?**
   **Yes, substantially.** Source CV A2 recall is only .227 (M13) / .170 (M14); target .023/.033. It is confused mainly with A5/A4/A6; 4-class centroid overlap is high (own-cluster 36–48%), A2→A5 alone is 45–53% of target A2; source errors appear across all folds/seeds. A2 is the clearest intrinsic-overlap class, amplified by transfer. Air/A3/A1 show that the feature space is not uniformly weak.

2. **Why did A4 worsen so much in M14?**
   **A4→A5 (and A4→A6) boundary shift on target, not support/seed/pooling.** Supports identical (1,992), seeds/contexts identical; A4 correct 478→171; A4→A5 789→1,022 (51.3% of A4); 329 samples that M13 classified correctly as A4 became A5; M14's thermal branch moved many A4/A1/A3/A6 predictions toward A5/A6 while correcting 405 A5 and 233 A6 errors. Source A4 recall was unchanged (.359→.362), so this is a target/decision-boundary effect, not source A4 learning failure. A4 is the class caught between the A2/A5/A6 cluster and the A5 attractor.

3. **How does A4 differ from A5/A6?**
   A4 has similar channel support (R1/R2/R11/R12) to A5/A6, so it is not simply missing channels. It is a **boundary class**: A4–A5 centroid distances are small (.15–.33, lowest .163 P1 A), A4–A2 small in P1/P2/P4, A4–A6 moderate; A4 has fewer target samples (1,992 vs A5 2,064/A6 2,310), lower source recall (.359 vs A5 .308/A6 .475), and target recall that swings strongly by context (.617 in P3 B→A M13, 0 in P1 A→B/P2 B→A). A5 is the dominant attractor; A6 is distinct from A4 but also leaks to A5. A4's target collapse is a boundary/decision shift; its signal is not uniquely missing.

4. **Which errors already existed in source training?**
   A2→A5/A4/A6, A4→A5, A5↔A6, A6→A5; A2/A4/A5/A6 recalls already low in source (.227/.359/.308/.475 M13); A2 poor across all seeds; A4→A5 and A5↔A6 present across folds and dates. These are intrinsic/source-training weaknesses, not target-only.

5. **Which problems appear only at transfer?**
   Large target-only error shares (24–34%; B→A ~34%); A3/A1/A6/A2 huge source→target recall drops (A3 .73→.22, A6 .48→.14, A1 .46→.30, A2 .23→.03); context-level collapse (Pack_2 B→A all four problem analytes at/near 0); A4→A5 rate rises (39.6%→51.3% in M14) and A5→A4 suppressed (19.0%→6.3%); A5 improves on target while most others fall; feature-mean shifts 1–3.8 SD. Target-only errors exceed source-only errors, especially B→A.

6. **Which single change has the highest expected effect?**
   **Add one source-only hard-pair margin / hard-negative loss term for A2/A4/A5/A6 to the existing class-weighted CE**, keeping the M13 MLP architecture, features, sampling, preprocessing, seeds and strict zero-shot protocol unchanged. This is **one** objective-level change. It directly targets the source errors that pre-exist (A2→A5/A4, A4→A5, A5↔A6), the intrinsic overlap (centroid distances/own-cluster 36–48%), and the A4/A5/A6 boundary trade-off; it can be validated on the fixed source CV folds and cannot adapt to target. Expected effect is **moderate**, not guaranteed: target-only errors (24–34%) and the 1–3.8 SD feature shift mean domain shift must also be addressed eventually; support loss in Pack_4 will remain a separate limitation.

## 8. Limitations and artifacts

- No training; M13/M14 checkpoints/predictions/metrics, caches, raw, labels, production untouched; target labels only post-hoc for diagnostics; no target-label feature/threshold selection; no feature sweep.
- Feature separability is descriptive (eta², centroid distances, own-centroid fraction, channel support); no classifier was trained; phase/temperature summary uses limited raw Timestamp/UserLabel/Chip_T0/T1 reads, not a raw quality audit.
- Physical A/B chip/bench identity remains unproven (M14 preflight); direction-specific results use file roles only.
- Source CV folds have all 7 classes; group overlap 0; support is balanced at target; A2/A4/A5/A6 counts and denominators are documented.
- Artifacts: `diagnostics/metric_consistency_audit.json`, `diagnostics/a2_a4_by_context_seed.csv`, `source_cv/` confusion pairs, class recall, date breakdown, seed stability; `target/` confusion pairs, context confusion, focus pairs, date breakdown, seed stability, source-target error overlap; `features/` channel support, feature sample summary, phase/temp summary, eta², pairwise centroid, centroid-nearest, source-target shift; `m13_m14/` flip transitions and summary; `sample_diagnostics/sample_level_error_diagnostics.csv`; `hypotheses/hypotheses_evidence.json`; `inputs_hashes.json`, `checks.json`, `audit_summary.json`.
- **Next step (not run in M15):** one controlled strict-zero-shot intervention — source-only pairwise margin / hard-negative objective for A2/A4/A5/A6, same M13 MLP and evaluation IDs; validate on source CV, then target; do not adopt M14; production/P8 unchanged.
