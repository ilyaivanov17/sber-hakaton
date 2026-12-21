# M10 — Physics-Aware Feature Benchmark

**Scope:** research-only feature extraction + benchmark; no production/P8/M0–M8/M9 changes; no commit/push; no M11/PDS run. Branch `exp014-domain-shift`, HEAD `a8d5fc0`.

**Verdict:** **same-sensor separability improved substantially; strict cross-sensor transfer did not.** M10 compact log-resistance differentials raise same-sensor date-grouped mean BACC from M7 .4705 to **.5901** (LDA), **.5783** (Linear), **.5669** (MLP); all seven classes improve vs M7. But strict cross-sensor M0 mean is **.2399** (LDA best), **.2117** (MLP), below the existing full-cohort M0 MLP **.2581**; air recall collapses and Pack_4 B→A remains weak. Domain shift, not within-sensor separability, is now the dominant blocker. This is a **partial positive**: keep M10 features for M11/PDS research, do not replace M0/production.

## 1. Raw phase availability, units and lost levels

- Existing compensated caches `X[36,100]` lose absolute pre/analyte/post levels: they store `(purge+post_air)/2 − analyte` (plus masks). M7's 250 features were computed from that compensated response only; M8 extracted raw phase curves for Pack_4 only and tested a multi-view deep model.
- M10 recovers absolute phase levels from raw phase curves: M8 extraction (`_build_phase_curve`, production sweep selection/temperature alignment) stores **conductance** `G` for `purge` (pre), `analyte`, `air` (post), cooling/heating, active channels R1/R2/R11/R12, grid 168–395 °C (100 points), with masks. M10 converts `G` to `logR = −log(G)` on valid cells.
- **Phase caches used:** Pack_1/2/3 → new `data/processed/m10_phase_20261222/` (M8 phase extraction; 2,232 paired records ×2 sensors; all statuses OK); Pack_4 → existing `data/processed/m8_phase_20261221/` (485×2, all OK). No raw rescan beyond M8 extraction; no production preprocessing change.
- **Absolute levels no longer lost:** `A_absolute_phase` keeps pre/analyte/post logR means; differential features are relative to pre-purge. Post-purge is treated as residual, never as an equivalent clean baseline.

## 2. Sign and physical interpretation (data-driven)

`data/processed/m10_physics_20261222/m10_phase_sign_summary.csv` (computed over all valid cells, both directions; R1/R2 shown; R11/R12 support is strongest in Pack_1/Pack_2/Pack_3 B, essentially absent in Pack_4):

| Pack | Sensor | analyte ΔlogR R1/R2 (mean; frac+) | post ΔlogR R1/R2 (mean; frac+) | interpretation |
|---|---|---|---|---|
| Pack_1 | A | +0.089/+0.087; 81%/79% | −0.121/−0.118; 2%/2% | analyte resistance ↑; post residual below pre |
| Pack_1 | B | +0.223/+0.223; 96%/97% | +0.197/+0.195; 96%/95% | analyte and post both above pre |
| Pack_2 | A | +0.127/+0.130; 92%/93% | +0.103/+0.103; 81%/81% | both positive; post residual positive |
| Pack_2 | B | +0.055/+0.055; 75%/73% | −0.070/−0.068; 8%/8% | analyte ↑; post residual negative |
| Pack_3 | A | +0.090/+0.091; 80%/81% | −0.074/−0.075; 10%/10% | analyte ↑; post residual negative |
| Pack_3 | B | +0.177/+0.178; 95%/95% | +0.172/+0.171; 98%/98% | both positive |
| Pack_4 | A | +0.180/+0.187; 94%/94% | +0.234/+0.240; 97%/97% | both positive; post residual above analyte |
| Pack_4 | B | +0.094/+0.099; 71%/73% | −0.023/−0.029; 24%/25% | analyte ↑; post residual near/negative |

- **No uniform sign assumption:** analyte response is positive (resistance↑) for R1/R2 in all Packs, but post-purge residual sign differs by Pack/sensor and is often opposite; R11/R12 behave differently/weakly (Pack_1 B and Pack_3 B positive; Pack_4 absent; R12 weak). This directly supports the organizer's warning that post-purge can contain residual analyte and is not a clean baseline.
- R11/R12 are present only in Packs 1–3; Pack_4 has only R1/R2. Mask/support features preserve missingness; no artificial channel filling.

## 3. Feature representation (compact, physical, 255 features)

Source: `src/torch_native/m10_physics_features.py`; cache: `data/processed/m10_physics_20261222/`; metadata/signs in `m10_feature_metadata.json`/`m10_phase_sign_summary.csv`.

- **A. Response contrast:** `delta_analyte(T)=logR_analyte(T)−logR_pre(T)`; per direction/channel: amplitude (mean/std/absmax), integral and positive/negative area, normalized shape mean/std, temperature at extremum, centroid/width, slope vs T, half-max span, common coverage. Absolute phase means are retained separately.
- **B. Residual response:** `delta_post(T)=logR_post(T)−logR_pre(T)`; mean/std/absmax, integral, positive/negative area, recovery ratio `post_delta/analyte_delta`, post slope. Post is residual, never substituted for pre.
- **C. Temperature response:** temperature extremum/centroid/width/slope/half-max span of differential responses (embedded in A/B; explicit union slice 48 columns).
- **D. Hysteresis:** heating−cooling analyte-delta differences per channel: mean abs, signed mean, abs area (12 features).
- **E. Channel interactions/masks:** pairwise analyte/post delta differences for R1/R2/R11/R12 (12); per-curve common coverage and global support/active-channel masks (23).
- **Counts:** 255 total: absolute 24, response contrast 112, residual 72, hysteresis 12, interactions 12, masks 23; temperature slice 48 overlaps A/B (so groups sum >255). No per-temperature-point raw vectors.
- **Why not M7/M8:** M7's 250 features are shape/relative/mask statistics of the **compensated** cache (no pre/analyte/post absolute levels, no logR differential, no explicit residual/hysteresis). M8 used raw phase curves as **un-differenced multi-view deep inputs** and was negative on Pack_4; M10 builds **compact signed logR differentials** with pre-purge reference and residual post, then uses tabular classifiers. M10 is not a repeat of M8's architecture or raw-view hypothesis; only the M8 phase-extraction utility/cache is reused.
- **BME688:** not included in the main feature set. M10 phase caches contain only R1/R2/R11/R12 and temperature grid, no BME fields; optional BME ablation was not run. BME is never mandatory. This is an explicit limitation, not a silent omission.

## 4. Classifier comparison and protocol

Same features and splits for every model; fixed a priori; no feature selection/tuning on evaluation; standardization fit on training rows only; no target labels, no target calibration, no evaluation features in fit.

| Model | Implementation |
|---|---|
| **MLP_compact** | existing `m7_features.CompactMLP` (d→128→64→7, GELU, dropout .2, 30 epochs, batch 128, Adam 1e-3, wd 1e-4), train-only standardization |
| **Linear_L2** | multinomial logistic regression, class-balanced CE, L2, standardized, fixed 400 epochs |
| **RBF_SVM_RFF** | RBF-SVM approximation: random Fourier features D=256, γ=1/(2d) + one-vs-rest linear hinge SVM (L2, class weights); exact kernel SVM unavailable without sklearn |
| **LDA_shrinkage** | multiclass LDA, pooled covariance shrunk 0.2 toward diagonal, equal priors |
| **kNN** | distance-weighted k=5 Euclidean; compact tabular baseline alternative (ExtraTrees unavailable: sklearn not installed) |

- **Same-sensor:** existing source-CV leave-one-date-out folds; all 4 Packs × both sensors; train = other dates; 3 seeds 42/43/44; pooled OOF; 0 sample-ID overlap.
- **Cross-sensor:** strict M0 paired same-date transfer; source sensor train → target sensor eval; all 4 Packs × A→B/B→A; seed 42/43/44; target labels scoring only; no calibration; full paired cohort (N=793/415/1024/485), identical evaluation IDs to full-cohort M0 reference.
- References: M7 same-sensor .4705; M7 strict M0 .2067 (N−35 eval cohort, not identical to full-cohort M10); existing full-cohort M0 MLP **.2581** (P6/P7 transfer_summary; 8 contexts); M8 Pack_4 CE .258.
- Checks: `m10_checks.json`; 0 same-sensor fold overlap; strict M0 no target labels/calibration/evaluation-feature fit; paired source/target IDs share sample IDs by Q3 (not target calibration).

## 5. Same-sensor results (date-grouped OOF, mean over seeds)

| Model | Mean BACC | vs M7 .4705 | Pack_4 mean | A5 mean recall | air mean recall |
|---|---:|---:|---:|---:|---:|
| **LDA_shrinkage** | **.5901** | **+.1196** | .3382 | .435 | .909 |
| Linear_L2 | .5783 | +.1078 | .3536 | .401 | .881 |
| MLP_compact | .5669 | +.0964 | .3167 | .429 | .920 |
| RBF_SVM_RFF | .4995 | +.0290 | .3097 | .314 | .762 |
| kNN | .4440 | −.0265 | .2595 | .285 | .824 |
| M7 all (reference) | .4705 | — | .2903 | .324 | .910 |

Per Pack/sensor (LDA best unless noted; full table in `m10_same_sensor_summary.csv`):

| Context | M7 all | M10 LDA | M10 Linear | M10 MLP | M10 RBF | M10 kNN |
|---|---:|---:|---:|---:|---:|---:|
| Pack_1 A | .4342 | .6700 | .6623 | .6385 | .5547 | .4887 |
| Pack_1 B | .5651 | .7084 | .6691 | .6884 | .5738 | .5361 |
| Pack_2 A | .4814 | .5605 | .5087 | .4684 | .4390 | .4276 |
| Pack_2 B | .4551 | .5521 | .5468 | .5375 | .4880 | .5175 |
| Pack_3 A | .5710 | .7654 | .7754 | .7924 | .7176 | .6170 |
| Pack_3 B | .6634 | .7878 | .7566 | .7769 | .6033 | .4460 |
| Pack_4 A | .2934 | .2927 | .2917 | .2424 | .2590 | .1987 |
| Pack_4 B | .3352 | .3837 | .4156 | .3910 | .3603 | .3202 |

- **Class-wise vs M7 all:** M10 MLP improves all seven classes: air .920 vs .910, A1 .466 vs .331, A2 .320 vs .255, A3 .684 vs .642, A4 .530 vs .288, A5 .429 vs .324, A6 .619 vs .544. LDA improves six of seven (A1 .517, A2 .363, A3 .711, A4 .628, A5 .435, A6 .566) and is essentially tied on air (.909 vs .910). The improvement is not a single-class effect.
- **Pack_4:** LDA clears baseline mean .2903 to .3382 (A tie .293; B .384), Linear .3536; MLP .3167; Pack_4 A remains weak for MLP (.242); A5 improves on Pack_4 A (.252–.282 vs M7 .154) and B MLP .534.
- **Classifier takeaway:** on 255 compact features small-sample regularized linear/LDA models **beat** the compact MLP, RBF-SVM(RFF), and kNN; the existing MLP is not the best tabular model here. Seed sd for MLP same-sensor contexts .003–.022; LDA/kNN deterministic; RBF .004–.039.

## 6. Strict cross-sensor M0 results (full paired cohort, mean over seeds)

| Model | Mean BACC | vs full-cohort M0 .2581 | Pack_4 A→B | Pack_4 B→A |
|---|---:|---:|---:|---:|
| **LDA_shrinkage** | **.2399** | **−.0182** | .2424 | .1537 |
| MLP_compact | .2117 | −.0464 | .2380 | .1698 |
| kNN | .2019 | −.0562 | .2173 | .1414 |
| Linear_L2 | .1940 | −.0641 | .1999 | .1548 |
| RBF_SVM_RFF | .1533 | −.1048 | .2202 | .1551 |
| M0 full-cohort MLP (reference) | .2581 | — | .1877 | .1805 |

Per context (full cohort; M0 vs best M10 models):

| Pack | Direction | M0 full | M10 LDA | M10 MLP | M10 best | Δ best − M0 |
|---|---|---:|---:|---:|---|---:|
| Pack_1 | A→B | .2947 | .2435 | .1611 | LDA .2435 | −.0512 |
| Pack_1 | B→A | .3323 | .4051 | .3035 | LDA .4051 | **+.0728** |
| Pack_2 | A→B | .3177 | .3658 | .2976 | LDA .3658 | **+.0481** |
| Pack_2 | B→A | .1429 | .1727 | .1429 | kNN .1878 | **+.0449** |
| Pack_3 | A→B | .2738 | .1429 | .1414 | kNN .1495 | **−.1243** |
| Pack_3 | B→A | .3355 | .1933 | .2393 | kNN .2937 | **−.0418** |
| Pack_4 | A→B | .1877 | .2424 | .2380 | LDA .2424 | **+.0547** |
| Pack_4 | B→A | .1805 | .1537 | .1698 | MLP .1698 | **−.0107** |

- **Not a systematic cross-sensor improvement:** best M10 model (LDA) improves 4/8 contexts (Pack_1 B→A, Pack_2 A→B, Pack_2 B→A, Pack_4 A→B) and loses 4/8, most severely Pack_3 A→B (−.124). It does not beat M0 on mean; M10 MLP does not beat M0 either.
- **Air collapse:** M10 cross-sensor air mean recall: LDA .363, MLP .335, Linear .171, kNN .459, RBF .175 vs M0 .819. The same-sensor air preservation does not transfer.
- **Other classes (mean across contexts):** M10 LDA vs M0: A1 .208 vs .283, A2 .015 vs .055, A3 .132 vs .120, A4 .145 vs .070, A5 **.326 vs .297**, A6 **.489 vs .163**; MLP: A5 .171, A6 .611. M10 captures chemistry-related signal (A6/A5/A4 in some contexts) but the air/background and A1/A2 structure shifts between sensors; cross-sensor gains are context-specific.
- **Pack_4:** A→B improves (LDA .242 vs .188; MLP .238); B→A stays below M0 (.154–.170 vs .181); Pack_4 B→A remains the unresolved direction.
- **M7 M0 .2067 caveat:** M7 evaluated on the N−35 calibration-pool-complement cohort, not the full paired cohort; M10 is evaluated on full N. The valid same-ID comparison is full-cohort M0 .2581; M7's number is a reference only. No direct claim that M10 improves M7 M0 should be made from different cohorts.

## 7. M10 success criteria and interpretation

| Criterion | Result |
|---|---|
| Improve same-sensor BACC vs M7 | **YES**: LDA +.1196, Linear +.1078, MLP +.0964 mean; LDA improves 7/8 contexts (Pack_4 A essentially tied/slightly lower, .2927 vs .2934), improves six classes and ties air; Pack_4 mean .338 vs .290 |
| Improve strict cross-sensor BACC vs M0 | **NO**: best LDA .2399 vs full M0 .2581 (−.0182); MLP .2117; per-context mixed 4/8 |
| Preserve air and weak analytes | **Same-sensor YES**, cross-sensor **NO** (air .335–.459 vs M0 .819); A5 mixed; Pack_4 B→A weak |
| Advantage across several Packs/directions | Same-sensor broad; cross-sensor only selected contexts (P1 B→A, P2 A→B, P4 A→B); no broad transfer gain |

**Scientific conclusion:** the physics-aware differential features genuinely improve **within-sensor class separability**; this is the main M10 result. However, they do **not** solve sensor domain shift: absolute/pre-reference levels and class-conditional residuals shift across sensors, and the air/background class suffers most. This is consistent with the M9 evidence that domain shift, not only feature extraction, limits transfer. M10 should be retained as a **research feature set** for M11/PDS, not promoted to production and not presented as strict-zero-shot improvement.

## 8. Readiness for M11/PDS (not run)

- Compact feature cache is ready: `data/processed/m10_physics_20261222/{Pack}_{A,B}.pt` with features [N,255], labels, dates, sample IDs, feature names/groups, phase source provenance; paired sample vectors available for all 4 Packs.
- Proposed M11 (separate approval): leave-one-Pack-out PDS mapping using **other Packs only**, real paired sample vectors, no target-Pack labels, no target-Pack pairs; compare 5/10/20/50/100 pairs; strict M0 reference and M1 mean-affine comparison; do not repeat M1 mean-affine. M10 features are the intended input; no M11/PDS run here.
- BME688 optional ablation remains unrun (no BME in phase caches); could be a separate optional study, never mandatory.

## 9. Protocol/leakage checks and artifacts

- `m10_checks.json`: same-sensor fold sample-ID overlap 0; cross-sensor strict M0 target labels never used for training; no target calibration; no target features in fit; paired source/target sample IDs share by Q3 (not calibration). Standardization fit on training rows only; fixed models/features; no eval-label tuning. Seeds 42/43/44; 3 runs per context/model.
- **Artifacts:** `m10_same_sensor_metrics.csv`, `m10_cross_sensor_metrics.csv`, `m10_same_sensor_summary.csv`, `m10_cross_sensor_summary.csv`, `m10_overall.csv`, per-class/confusion in metrics/predictions (`m10_same_sensor_oof_predictions.csv`, `m10_cross_sensor_predictions.csv`), fold/cross checks, `m10_metadata.json`, `m10_checks.json`; feature cache metadata/signs in `data/processed/m10_physics_20261222/m10_feature_metadata.json`, `m10_phase_sign_summary.csv`. Code: `src/torch_native/m10_physics_features.py`, `scripts/build_m10_physics_features.py`, `scripts/run_m10_physics_benchmark.py`, `configs/m10_physics_features.json`, `tests/torch_native/test_m10_physics_features.py` (6 tests).
- No sklearn/scipy installed: RBF-SVM is an RFF approximation, ExtraTrees not run (kNN used as compact baseline); BME optional ablation not run. These are explicit limitations.
- M0–M8/M9 results, production preprocessing, P8 unchanged; no commit/push. Stop here; M11/PDS not started.
