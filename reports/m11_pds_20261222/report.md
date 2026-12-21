# M11 — Cross-Pack PDS Calibration Transfer

**Scope:** research-only cross-Pack calibration-transfer experiment; **not strict zero-shot**; no production/P8/M0–M10 changes; no commit/push; no M12. Branch `exp014-domain-shift`, HEAD `a8d5fc0`.

**Verdict: NEGATIVE.** Cross-Pack PDS did not preserve 7-class separability and did not improve transfer. It reduced mean strict cross-sensor BACC from the M10 R1/R2 LDA baseline **.2704** to **.1385–.1541** across budgets (best PDS phase budget 20 = .1541); mean is below M0 (.2581) and near chance (.1429). Negative-control shuffling gave .1520, essentially the same as real PDS (.1541): no evidence that true paired matching drove any gain. All four Packs were held out in turn; no target-Pack pairs, labels, or evaluation curves entered mapping fit.

## 1. Raw data / schema actually available

- Raw phase curves are **not** in the M10 255-feature cache; M10 cache stores features only. Absolute phase levels were recovered from raw phase caches:
  - Packs 1–3: `data/processed/m10_phase_20261222/` (M8 extraction; 2,232 paired records ×2 sensors); Pack_4: `data/processed/m8_phase_20261221/` (485×2). All phase statuses OK.
  - Curves retain conductance `G` for pre-purge, analyte, post-purge × cooling/heating × active channels R1/R2/R11/R12 × 100-point temperature grid 168–395 °C, plus masks. M10 converts to `logR = −log(G)` on valid cells.
- **Channels:** R1/R2 are present on both sensors and all Packs; R11/R12 are present only in Packs 1–3 and effectively absent in Pack_4. The all-pack primary uses **R1/R2 only**; R11/R12 are not synthesized.
- **Temperature grid/masks:** common 168–395 °C grid; masks encode support; Pack_4 has only R1/R2 support. M10 sign checks (M10 report): analyte R1/R2 logR is positive for all Packs; post residual sign differs by Pack/sensor (negative in Pack_1 A, Pack_2 B, Pack_3 A, Pack_4 B; positive in Pack_1 B, Pack_2 A, Pack_3 B, Pack_4 A). Post-purge is treated as residual, not a clean baseline.
- R1/R2-only features are cached in `data/processed/m11_physics_r12_20261222/` (255-column M10 schema with R11/R12 masks cleared; 127 non-constant R1/R2-information features). PDS mapping itself operates on **temperature-ordered logR curves**, not the compact feature order.

## 2. Feature ablation (diagnostic; fixed M10 shrinkage LDA)

Existing full M10 features, identical same-sensor date folds and strict-M0 full-cohort IDs; fixed LDA (shrinkage 0.2, equal priors); no hyperparameter search. Diagnostic only; not a target-label tuning step.

| Variant | Same-sensor mean | Cross mean | Cross air | Cross A5 | Cross A3 |
|---|---:|---:|---:|---:|---:|
| All M10 (255) | .5901 | .2399 | .363 | .326 | .132 |
| No absolute phase means | .5868 | .2474 | .381 | .367 | .121 |
| Delta_analyte only | .5374 | .2009 | .429 | .144 | .027 |
| Delta_analyte + temp/hysteresis | .5803 | .2419 | .401 | .244 | .154 |
| Delta_analyte + delta_post | .5741 | .2492 | .417 | .292 | .248 |
| Without delta_post | .5660 | .2273 | .259 | .271 | .084 |
| **R1/R2-only M10 baseline (PDS baseline)** | **—** | **.2704** | **.413** | **.283** | **.452** |

- Absolute phase means are not the main cross-sensor problem (removing them helps only +.0075); analyte-only features lose A5/A3; adding post improves A3/air but still does not reach M0; removing post hurts air/A3.
- **R11/R12 features hurt cross-sensor transfer:** R1/R2-only LDA baseline .2704 vs full M10 .2399 (+.0305), and vs M0 .2581 (+.0123); air still drops (.413 vs .819), A3 rises (.452 vs .120), A5 slightly lower (.283 vs .297). This baseline is above M0 on mean but fails air preservation and is not a strict-zero-shot improvement claim (M0 reference remains full MLP; see comparison caveat below).
- PDS primary was predeclared as phase-wise R1/R2 curves; ablation was not used to select a winning feature set by target labels.

## 3. PDS implementation

- **Primary input (phase-wise):** `logR(T)` for pre-purge, analyte, post-purge × cooling/heating × R1/R2 (12 groups). For each output temperature j, a local ridge model predicts source logR at j from target logR in a truncated temperature window `[j−w/2, j+w/2]` (odd window w ∈ {3,5,7}; boundaries truncated).
- **Ridge/regularization:** target window columns standardized; intercept unpenalized; ridge λ ∈ {0.1, 1.0}; missing target window cells mean-imputed from training column means; samples require valid source at j and target at j; `min_samples=5`; otherwise fallback to source mean. Output mask requires valid target at j. No cross-channel or 255×255 unconstrained mapping; separate mappings for A→B (target B→source A) and B→A (target A→source B).
- **Contrast ablation:** full-pool mapping of target `delta_analyte` only, and `delta_analyte`+`delta_post`; pre-purge remains target reference; R1/R2 only. Post is never used as a clean baseline.
- **Inner validation (only the 3 mapping-training Packs):** leave-one-training-Pack-out reconstruction on the budget-20 block; metric MAE/RMSE on held-out training Pack curves. Selected: most folds window 3 / ridge 1.0; Pack_1 B→A and Pack_4 B→A window 5 / ridge 1.0. Inner MAE was high/heterogeneous: 3.45 (Pack_1 A→B), 0.64 (Pack_1 B→A), 0.62 (Pack_2 A→B), **19.79** (Pack_2 B→A), 2.81/3.67 (Pack_3), 0.60 (Pack_4 A→B), 1.77 (Pack_4 B→A). Low reconstruction error was not assumed to imply better BACC.
- PDS mapping fit uses **no labels at all**; classifier is M10 LDA trained on the evaluated Pack's source-sensor R1/R2 features and source labels; target transformed curves get features and are classified; target labels only scoring.

## 4. Leave-one-Pack-out / budgets / controls

- For each outer Pack P (all four), mapping fit uses paired curves from the **other three Packs only**; no P pairs, labels, or evaluation curves used. All four Packs served as outer held-out Pack; both directions.
- Pair selection: label-free timestamp-hash blocks of 20 per Pack; **3 disjoint deterministic draws**; nested budgets **2/5/10/20 per training Pack** = 6/15/30/60 pairs total; pair IDs in `m11_pair_selection.csv`; outer Pack never appears in a fit set.
- **Full-pool reference:** all available paired curves from the other three Packs (no target Pack); **negative control:** budget-20 samples, source/target correspondence shuffled **within each training Pack**, same 3 draws; **contrast ablation:** full pool.
- Checks: `m11_checks.json`; `m11_inner_validation.csv`, `m11_inner_selected.csv`; no target labels/Pack pairs/eval features in mapping fit. Robustness checks (`validate_outer_exclusion`) fail closed. Note on recovery: PDS/contrast rows were saved before a final baseline-merge KeyError; they were recovered intact from `reports/m11_pds_20261222_failed1/` and summaries regenerated without rerunning PDS; the merge bug was fixed in the script. No PDS mapping was rerun or tuned on outer results.

## 5. Results

Reference full-cohort strict M0 (existing MLP, same eval IDs): **.2581** (P1 A→B .2947, P1 B→A .3323, P2 A→B .3177, P2 B→A .1429, P3 A→B .2738, P3 B→A .3355, P4 A→B .1877, P4 B→A .1805); M1 historical mean .1243 MLP/.1294 CNN (not rerun). M10 full-feature LDA .2399; M10 R1/R2 LDA no mapping **.2704**.

| Method | Budget | Mean BACC | Air recall | A5 recall | A3 recall | vs M10 R1/R2 baseline |
|---|---|---:|---:|---:|---:|---:|
| M0 full-cohort reference | none | .2581 | .819 | .297 | .120 | −.0123 |
| M10 LDA R1/R2 no mapping | none | **.2704** | .413 | .283 | .452 | — |
| PDS phase R1/R2 | 2/Pack (6) | .1385 | .124 | .066 | .073 | −.1318 |
| PDS phase R1/R2 | 5/Pack (15) | .1484 | .190 | .072 | .054 | −.1220 |
| PDS phase R1/R2 | 10/Pack (30) | .1503 | .181 | .139 | .052 | −.1201 |
| PDS phase R1/R2 | 20/Pack (60) | .1541 | .148 | .091 | .123 | −.1163 |
| PDS negative control (shuffled) | 20/Pack | .1520 | .158 | .144 | .051 | −.1183 |
| PDS full pool | all | .1561 | .041 | .174 | .145 | −.1143 |
| PDS contrast: analyte only | all | .1736 | .156 | .029 | .374 | −.0967 |
| PDS contrast: analyte+post | all | .1927 | .317 | .043 | .373 | −.0777 |
| M1 historical reference (not rerun) | 30 other-Pack pairs | .1243 | — | — | — | — |

- **No budget improves transfer.** Best phase PDS is budget 20 (.1541), still −.1163 vs M10 R1/R2 and below M0; **0/24 Pack×direction×draw contexts** at budget 20 beat the M10 baseline; full-pool 0/8, negative 0/24, contrast 0–1/8. No minimal budget with a gain exists.
- **Per-context collapse** (budget 20 phase PDS vs M10 R1/R2): Pack_1 A→B .170 vs .238; Pack_1 B→A .190 vs .394; Pack_2 A→B .155 vs .415; Pack_2 B→A .160 vs .208; Pack_3 A→B .132 vs .193; Pack_3 B→A .135 vs .320; Pack_4 A→B .158 vs .242; Pack_4 B→A .131 vs .154. All 8 worse; no Pack-direction positive.
- **Class preservation:** PDS budget 20 air recall .148 vs baseline .413, A5 .091 vs .283, A3 .123 vs .452; full pool air .041; contrast analyte+post air .317/A5 .043/A3 .373. PDS destroys the air/A5/A3 structure that the R1/R2 baseline had improved.
- **Negative control:** .1520 vs real PDS .1541; real paired matching is not meaningfully better than shuffled correspondence. There is no evidence that PDS gains come from correct A/B matching.
- **Fallback/masks:** fallback fraction higher at low budget (b2 .681, b5 .087, b10 .051, b20 .043, full .018); negative .044. Even full pool (low fallback) gives .156, so fallback is not the sole cause.
- **M10 ablation / R1/R2 baseline:** R1/R2-only baseline .2704 is the best cross-sensor mean in M11, but air .413 vs M0 .819; it would not pass the no-air-drop criterion. M10 full features .2399; R11/R12 inclusion hurts cross-sensor transfer. Neither is strict M0.

## 6. Go / No-Go evaluation

| Criterion | Result |
|---|---|
| Mean strict cross-sensor BACC not below M0 | **FAIL**: best PDS .1541 < M0 .2581 |
| Mean gain ≥ +.03 vs M10 no mapping | **FAIL**: best −.1163 (phase b20); contrast best −.0777 |
| Positive in ≥6/8 contexts | **FAIL**: 0/8 (phase b20); contrast 0–1/8 |
| No air/A5 drop >.05 | **FAIL**: air −.266, A5 −.192 at b20 vs M10 baseline |
| Reproducible across calibration draws | **FAIL**: all budgets/draws far below; sd small, mean negative |
| Minimal budget without target labels | **No budget works**; no minimal budget |
| Not only one Pack | **FAIL**: all Packs worse |

**Conclusion:** M11 PDS is a clear negative result. The shared cross-Pack local mapping does not transfer to a held-out Pack; inner reconstruction is often poor/heterogeneous; real PDS is indistinguishable from shuffled correspondence; and class structure (air/A5/A3) collapses. Per instructions, do not increase mapping complexity or run a large sweep without a new physical hypothesis. Keep M10 R1/R2 features and ablation findings as research observations; do not promote to production; M0 remains the safe baseline; M1 historical rejection stands.

## 7. Artifacts / state

- `reports/m11_pds_20261222/`: `report.md`, `m11_feature_ablation_{same_sensor,cross_sensor,summary}.csv`, `m11_inner_validation.csv`, `m11_inner_selected.csv`, `m11_reference_m0.csv`, `m11_baseline_m10_lda_r1r2.csv`, `m11_pair_selection.csv`, `m11_pds_results.csv`, `m11_all_methods_results.csv`, `m11_pds_summary.csv`, `m11_go_no_go.csv`, `m11_checks.json`, `m11_metadata.json`; failed-first run preserved in `reports/m11_pds_20261222_failed1/` (same PDS rows + partial files).
- Code: `src/torch_native/m11_pds.py`, `scripts/run_m11_pds_transfer.py`, `configs/m11_pds.json` (if present), `tests/torch_native/test_m11_pds.py`; R1/R2 feature cache `data/processed/m11_physics_r12_127_20261222/`.
- No production/P8/M0–M10 changes; no commit/push; no M12. Tests/compilation checked locally; see final response for any limitation.
