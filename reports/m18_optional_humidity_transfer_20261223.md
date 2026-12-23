# M18 — Optional BME688_H Humidity-Aware Cross-Sensor Transfer

**Date:** 23.12.2026
**Stage:** M18 research; strict zero-shot; production unchanged.
**Baseline:** M13 M0 (target BACC 0.301011; source CV 0.478407).
**Config:** [configs/m18_optional_humidity_transfer.json](../configs/m18_optional_humidity_transfer.json)
**Artifacts:** `artifacts/m18_optional_humidity_transfer_20261223/`
**Scripts/module/tests:** [build_m18_humidity_features.py](../scripts/build_m18_humidity_features.py), [run_m18_source_cv.py](../scripts/run_m18_source_cv.py), [run_m18_final.py](../scripts/run_m18_final.py), [m18_humidity.py](../src/torch_native/m18_humidity.py), [test_m18_humidity.py](../tests/torch_native/test_m18_humidity.py)

## Verdict: **GO for further research; production unchanged**

All predeclared GO criteria passed. M18 M0 mean target BACC **0.406691** vs M13 M0 **0.301011**: gain **+0.105680** (accuracy **0.403821** vs .300456; macro-F1 **0.365849** vs .249997). All 4 Packs, both directions, all 8 Pack×direction contexts, and all 3 seeds improved. A2 target recall rose **0.0225→0.2790 (+0.2565)**, A4 **0.1962→0.3878 (+0.1916)**, A5 **0.3907→0.4853 (+0.0946)**, A6 **0.1380→0.2194 (+0.0814)**; no new collapse. Fallback works in all missing-humidity tests. Target 0.90 remains far: **0.406691**, gap **0.493309** (improved from 0.598989 by +0.105680). M18 is the strongest research result so far, but not production-ready.

---

## 1. BME688 inventory (all four Packs, both sensors; paired manifest)

- **5,752 raw files / 2,876 pairs** (Pack_1 1,586; Pack_2 830; Pack_3 2,050; Pack_4 1,286; 2,876 A + 2,876 B). All files exist.
- BME688_H/T/P columns present in **5,752/5,752**; numeric H in **5,752/5,752**; numeric coverage 1.0; non-finite 0.
- **All-zero HTP candidate: 0**; **constant H: 0**; `suspected_disabled_sensor`: 0; `humidity_available_primary`: **5,752/5,752**. No Q44 all-zero case was observed in the paired manifest.
- Ranges: H **20.82–53.39 %RH**; T **26.35–52.18 °C**; P **96,171–102,979 Pa**; GasRes constant 6.4e6; heaterTemp 0; heaterControl 1. H is nonconstant within files.
- `cycle_values`: **only `цикл 1`** in all 5,752 files; files with multiple cycles: **0**. Repeated-thermocycle consistency cannot be estimated; cycle-delta consistency is recorded as unavailable. Within-phase dispersion and pre/post difference are reported instead.
- Inventory fields kept separate: `column_present_H/T/P`, `numeric_H`, `coverage_H`, `nonfinite_H`, `all_zero_candidate_HTP`, `constant_H/T/P`, `suspected_disabled_sensor`, `humidity_available_primary`, phase medians, coverage, H ranges, cycle values. Q44: all-zero HTP is **not** declared an official sentinel; primary treats it as unavailable; alternative sensitivity is separate.

## 2. H_delta definition and source-only signal check

- Phase mapping uses existing production UserLabel phases: **pre_air = purge**, **analyte = analyte**, **post_air = air/post-purge**. No new Pack-specific segmentation.
- `H_air_baseline = (H_pre_air + H_post_air)/2` using phase medians; `H_delta = H_analyte − H_air_baseline`; `H_pre_post_diff = H_pre_air − H_post_air`; coverage, within-phase dispersion, reliability.
- **Source-only H_delta eta² across 7 classes = 0.364** (5,579 source samples); per Pack/sensor: .21–.82 (P2 A lowest .21; P4 B highest .82). Class means: air +.035, A1 −.116, A2 +.010, A3 −.044, A4 +.070, A5 −.074, A6 −.126. Date eta² .199 (some date dependence); correlation with MOX summaries is small: cool_R1 −.076, cool_R2 −.082, mask_mean −.161, temp_support −.200, temp_range +.125. **H_delta carries substantial class information largely complementary to MOX; signal gate pass.**
- Source humidity availability = 1.0; fallback frequency = 0.0 in source CV.

## 3. Architecture and fallback policy

- M13 MOX encoder unchanged: masked 7000 → 128 → 64, GELU, dropout 0.2. Humidity branch: 14 H features → 32 → 16 (GELU, dropout 0.2); fusion 64+16 → 7. Only new direction is optional BME688_H; no thermal branch, hard-pair loss, channel dropout, PDS, ensemble, or extra environmental modality.
- 14 H features: H_delta, air baseline, analyte, pre/post, pre-post diff, within-analyte/air std, phase coverage ×3, overall coverage, reliability, availability.
- **Fallback:** use M18 when `h_available=1` and `h_reliability ≥ 0.5`; otherwise use M13 checkpoint/path. Missing H values are imputed to source-training means for M18 math (never passed as NaN/Inf; zeros never treated as real humidity when availability=0); target-batch calibration and other target files are not used. M13 remains an independent fallback.
- **Tests:** 6/6 targeted tests passed (model/branch shapes and finite logits; missing-humidity imputation; fallback helper; training with missing humidity; determinism; branch actually affects logits). Log in `tests/`; artifact report.
- Source-only training: same M13 pooled source; 6 target models; 24 target runs; `m18_progress.jsonl` records milestones.

## 4. Source-only validation (72 runs; 12 folds × 2 dirs × 3 seeds)

| Metric | M13 M0 | M18 M0 | Δ |
|---|---:|---:|---:|
| Source CV BACC | **0.478407** | **0.610169** | **+0.131762** |
| Source CV macro-F1 | **0.436466** | **0.579781** | **+0.143315** |
| A→B / B→A | .459821 / .496993 | .580196 / .640141 | +.1204 / +.1431 |
| Pack_1 / P2 / P3 / P4 | .4873 / .4643 / .5804 / .3429 | .6380 / .4984 / .7377 / .4868 | +.1507 / +.0341 / +.1573 / +.1439 |
| Seed 42 / 43 / 44 | .4748 / .4785 / .4819 | .6121 / .6090 / .6094 | +.1373 / +.1305 / +.1275 |

Source class recalls (M13→M18): air .9249→.9330; A1 .4129→.4580; **A2 .2045→.4939**; A3 .7010→.7027; **A4 .3306→.6851**; **A5 .3139→.4350**; **A6 .4611→.5634**. No class dropped (max drop −0.0016); source gate **PASS**. Source fallback BACC = .610169 (no missing H in source). H branch clearly raises source separability, especially A2/A4/A5/A6.

## 5. Target results (exact P5/M13 IDs; 24 runs)

Predictions written and SHA-256 hashed before target labels; no label columns. M18 target humidity available fraction **1.0**; primary fallback used **0** times (all target files have valid H); M18 M0 = fallback on this cohort.

| Model | Mean BACC | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| M13 M0 | 0.301011 | 0.300456 | 0.249997 |
| **M18 M0** | **0.406691** | **0.403821** | **0.365849** |
| M18 fallback | 0.406691 | 0.403821 | 0.365849 |

**Per-context (M13→M18):** P1 A→B .4006→.5036 (+.1030); P1 B→A .3111→.4016 (+.0906); P2 A→B .3351→.3490 (+.0139); P2 B→A .2190→.2764 (+.0573); P3 A→B .3693→.5934 (+.2242); P3 B→A .3494→.4594 (+.1099); P4 A→B .1868→.3236 (+.1369); P4 B→A .2368→.3465 (+.1097). **8/8 contexts positive.**
**Packs:** P1 +.0968, P2 +.0356, P3 +.1671, P4 +.1233 (4/4 positive). **Directions:** A→B +.1195, B→A +.0919. **Seeds:** 42 +.1114, 43 +.1034, 44 +.1022 (3/3 positive).

**Per-class target recall (M13→M18):** air .8102→.8160 (+.0058); A1 .2923→.3395 (+.0471); **A2 .0225→.2790 (+.2565)**; A3 .2572→.3199 (+.0628); **A4 .1962→.3878 (+.1916)**; **A5 .3907→.4853 (+.0946)**; **A6 .1380→.2194 (+.0814)**. A2/A4/A5/A6 all improved; no class collapse.

**M13→M18 flips:** 6,489 of 15,462 (42.0%); corrected **2,502**, worsened **669**, wrong→wrong 3,318. By class: A2 corrected 688/worsened 25 (biggest gain); A4 506/90; A5 469/223; A6 308/90; A1 233/126; A3 241/83; air 57/32.
**Focus pairs:** A2→A5 1,082→625; A2→A4 375→570; A2→A6 141→39; A4→A5 789→339; A4→A6 117→32; A5→A4 393→192; A5→A6 164→176; A6→A5 838→1,066 (worse), A6→A4 465→85, A6 correct 319→537. A2/A4 dominance dropped sharply; A6→A5 remains a problem (and rose), but A6 overall improved.

**Fallback / missing-humidity tests (same 15,462 IDs; post-hoc; no tuning):**

| Test | M18 BACC | Fallback BACC | Fallback used | Mismatches | Works |
|---|---:|---:|---:|---:|---|
| all available | .406691 | .406691 | 0 | 0 | yes |
| BME688_H missing | .296762 | **.301011** | 15,462 | 0 | yes |
| all humidity values missing | .296762 | **.301011** | 15,462 | 0 | yes |
| all-zero BME688 HTP pattern (primary) | .263732 | **.301011** | 15,462 | 0 | yes |
| constant humidity | .263732 | **.301011** | 15,462 | 0 | yes |
| partial coverage 0.25 | .406002 | **.301011** | 15,462 | 0 | yes |
| partial coverage 0.75 | .406611 | .406611 | 0 | 0 | yes |
| all BME688 absent | .296762 | **.301011** | 15,462 | 0 | yes |

- Fallback always maps unavailable samples to the M13 path and available samples to M18; mapping mismatches 0; all predictions finite/complete; same sample IDs.
- All-zero **alternative** sensitivity (treat zeros as available, M18 branch): BACC **.261232**, worse than primary fallback .301011; primary Q44 policy (unavailable → fallback) is safer; not chosen by target metrics. Constant/zero H for M18 also degrades to .2637, supporting fallback.
- Primary target data had valid H everywhere, so fallback was not exercised in the main score; robustness is established by the synthetic same-ID tests.

## 6. Answers to the eight final questions

1. **Does H_delta carry stable class information?** **Yes, very strong source-side.** Overall source eta² **.364**; per Pack/sensor .21–.82; class means separate A1/A6/A5/A4/air; source CV BACC .4784→.6102 (+.1318), macro-F1 +.1433; the H branch raises source A2/A4/A5/A6 recalls substantially. Date eta² .199 indicates some date dependence, but correlation with MOX features is weak (|r| ≤ .20); H is complementary, not merely a date/Pack proxy.
2. **Does BME688_H improve strict-zero-shot transfer vs M13?** **Yes.** Target BACC **.301011→.406691 (+.105680)**; accuracy +.103365; macro-F1 +.115852. All GO criteria pass: gain ≥.02, 4/4 Packs positive, both directions positive, 8/8 contexts positive, 3/3 seeds positive, macro-F1 better, A2/A4 no new collapse, fallback all tests.
3. **How did A2/A4/A5/A6 change?** **All improved:** A2 +.2565 (near-floor .0225→.2790), A4 +.1916 (.1962→.3878), A5 +.0946 (.3907→.4853), A6 +.0814 (.1380→.2194). No new collapse; A2/A4 are no longer near-floor; A6→A5 confusion remains/rose, but A6 correct rose.
4. **Both directions?** **Yes:** A→B +.119482; B→A +.091878.
5. **Which Packs improved?** **All four:** P3 +.167053; P4 +.123286; P1 +.096756; P2 +.035626 (smallest but positive; P2 A→B only +.0139). P3 A→B is the largest context (+.2242).
6. **Does this reproduce the user's preliminary ~15/200 effect?** **Qualitatively yes, and larger in this protocol.** Removing H (fallback to M13) drops BACC by **.105680** = **10.57/100 = ~21.1/200**; M18 evaluated without H falls to .296762 (22.0/200 below full M18); all-zero/constant H drops to .263732 (28.6/200 below full M18); alternative all-zero-as-available .261232. The user's ~15/200 (7.5/100) is in the same direction and order; exact magnitude differs because evaluation, model, and missing-H simulation differ. The preliminary effect is supported.
7. **How robust is fallback when BME688 is absent?** **Robust in all predeclared tests.** All 8 variants pass: fallback mapping mismatches 0, all 15,462 IDs present, no NaN/Inf, identical IDs; missing/absent/all-zero/constant/low-coverage→M13 .301011; partial coverage 0.75→M18 .406611; all-zero alternative M18 .261232 confirms fallback is preferable. H branch degradation without valid H (M18 .2968/.2637) is expected; primary fallback avoids it. Primary target was 100% H-available, so fallback was tested synthetically (no target tuning).
8. **How close to BACC 0.90?** M18 **.406691**; gap **.493309**. Improved by +.105680 over M13 (gap .598989), but still far from 0.90; target KPI not met.

## 7. Decision, limitations, and next step

- **Verdict: GO for further research; production GO = false; production unchanged.** This is the first positive controlled result over M13: H_delta is strongly informative in source and transfers under strict zero-shot with all criteria met and robust fallback. Not production-ready: BACC .4067 vs .90; single H branch; no external validation beyond Packs 1–4.
- **Limitations:** BME688_H is board/ambient humidity, not necessarily MOX sensing-material humidity; UserLabel phase mapping pre_air=purge/post_air=air is explicit but phase-based; only Cycle 1 exists, so repeated-thermocycle consistency is unavailable; date eta² .199 (some acquisition/date dependence); H delta from phase medians may be sensitive to phase segmentation; all-zero Q44 handling is a predeclared policy, not an official sentinel; missing-H tests are synthetic; physical A/B identity unproven; no target statistics used for H definition/fallback.
- **Next step:** keep M18 as the new research baseline for further study; do not productionize yet. Next controlled step should verify the H effect under an independent protocol (e.g., leave-one-Pack-out/date-heldout source validation and a predeclared H ablation/robustness write-up without target tuning) and investigate the remaining A6→A5 and Pack_2 A→B weaknesses; target 0.90 remains the KPI. No production/P8 changes until separate validation.
- **Artifacts:** `inventory/` (BME688 inventory + summary), `humidity/` (features, definitions, H_delta source diagnostics), `source_cv/` (72 runs, metrics/predictions), `source_gate/` (H signal + source gate), `checkpoints/` (6 + hashes), `predictions/` (M13/M18/fallback fixed + hashes), `metrics/` (per-run, aggregates, contexts, classes, confusion), `evaluation/` (flips, focus pairs, humidity availability, missing-humidity tests, all-zero sensitivity, robustness, leakage, fingerprints), `tests/`, `environment/`, `m18_progress.jsonl`, `inputs_hashes.json`, `audit_summary.json`, `go_no_go_decision.json`. Large sample-level files remain local.
