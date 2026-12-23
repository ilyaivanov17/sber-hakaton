# M19 — Humidity Signal Attribution & Generalization Validation

**Date:** 23.12.2026
**Stage:** M19 research; strict zero-shot; production unchanged.
**Baselines:** M13 M0 target 0.301011 / source CV 0.478407; M18 M0 target 0.406691 / source CV 0.610169.
**Config:** [configs/m19_humidity_attribution.json](../configs/m19_humidity_attribution.json)
**Artifacts:** `artifacts/m19_humidity_attribution_20261223/` (246 files; `m19_progress.jsonl` 218 entries)
**Code/tests:** [run_m19_source_cv.py](../scripts/run_m19_source_cv.py), [run_m19_final.py](../scripts/run_m19_final.py), [m19_attribution.py](../src/torch_native/m19_attribution.py), [m19_phase_segmentation_audit.py](../scripts/m19_phase_segmentation_audit.py), [test_m19_attribution.py](../tests/torch_native/test_m19_attribution.py)

## Verdict: **NO-GO for a new M19 baseline; M18 remains research baseline**

Neither attribution control passed the predeclared source gate, so **no M19 candidate was selected and no M19 target training/evaluation was run**. Fixed-fold source CV: M18 **0.610169**, Delta-only **0.560006**, Absolute-H-control **0.558811**; both controls are **~0.050 below M18** (gate allowed ≤0.01) and both lose A2/A4 substantially. M18 was **not** modified and remains the baseline. Production is unchanged.

The attribution result is nevertheless clear: **H_delta alone is not the main signal**. Delta-only and Absolute-H-control are essentially tied in-domain; M18's full branch needs **both**, with H_delta more robust to date shift.

---

## 1. Q33 / phase segmentation audit (existing production vs temperature)

- **Existing production segmentation:** `segment_timestamp_groups` defines phase blocks from **UserLabel**; temperature is used only by `find_longest_directional_sweep` to select the longest heating/cooling sweep **inside** each labeled phase. No deterministic temperature-only phase-boundary segmentation exists in the inspected production path.
- **Raw data check (all 5,752 files):** every gas phase spans the full thermocycle range (~173–397 °C). Phase temperature-range overlap: mean **0.982–0.988** of the full span (Pack_2 0.985; Pack_4 0.982; min per-file 0.841). Boundary temperatures: median **366.9–380.3 °C**, overall range **293.2–393.7 °C**; ~**2.1–2.4%** of observations sit within ±2 °C of a boundary, and the same high-temperature band occurs repeatedly inside phases.
- **Conclusion:** temperature alone cannot uniquely distinguish purge/analyte/air gas phases; no temperature-based boundary rule can be derived without new arbitrary Pack-independent logic. Per "не придумывай искусственные границы", no artificial temperature boundaries were invented. **Temperature-based-segmentation sensitivity is NOT ESTABLISHED**; this is a limitation, not a positive/negative result. M18/M19 `H_delta` remains dependent on UserLabel phases. Q33 was not ignored; it is currently not operationalizable with the validated production implementation.
- Artifacts: `phase_segmentation/phase_segmentation_audit.csv` and `.json` (5,752 files; boundary temperatures, phase ranges, overlap, near-boundary fractions, H phase medians/H_delta).

## 2. Attribution candidates (predeclared; no target selection)

| Candidate | Humidity features | Source CV BACC (72 fixed folds) | Macro-F1 | vs M13 | vs M18 |
|---|---:|---:|---:|---:|---:|
| M13 | none | 0.478407 | 0.436466 | — | — |
| **M18 full** | 14 | **0.610169** | **0.579781** | +.131762 | — |
| Delta-only | H_delta + availability + reliability (3) | 0.560006 | 0.520581 | +.081599 | **−.050163** |
| Absolute-H-control | phase H levels/stds/coverage/reliability/availability, no H_delta, no pre-post diff (12) | 0.558811 | 0.524493 | +.080404 | **−.051358** |

- Both controls improve over M13 by ~+.080 BACC, but **neither reproduces M18**; M18 full adds ~+.050 over both. H_delta and absolute H are approximately equally informative alone in-domain.
- Class recalls: M13 `[.9249,.4129,.2045,.7010,.3306,.3139,.4611]`; M18 `[.9330,.4580,.4939,.7027,.6851,.4350,.5634]`; Delta-only `[.9400,.4269,.3517,.6661,.5574,.4430,.5349]`; Absolute `[.9271,.4285,.4431,.7062,.4880,.3841,.5348]`.
- Delta-only loses **A2 −.1421** and **A4 −.1277** vs M18; A5 is +.0080. Absolute loses A2 −.0508, **A4 −.1971**, A5 −.0509. H_delta alone helps A5; absolute alone helps A2 more than A4; **both are needed for M18's A2/A4 level**.
- By Packs: Delta-only P1 .5734, P2 .4816, P3 .6381, P4 .4947; Absolute P1 .5411, P2 .5251, P3 .6699, P4 .4509; both above M13 in all four Packs, below M18 in all four. By direction: Delta A→B .5462 / B→A .5738; Absolute .5366 / .5810; M18 .5802 / .6401; M13 .4598 / .4970.
- Source gate: required BACC ≥ M18−0.01 and A2/A4/A5 drop ≤.05. **Both candidates FAIL** (BACC −.050; A2/A4 drops >.05; Absolute also A5 −.051). **No candidate selected; no target runs.** Eligibility details: `selection/m19_candidate_selection.json`.

## 3. Date/session-grouped held-out validation (source-only)

Three date groups held out across all Packs (G1 10-06..08; G2 10-12..13; G3 10-16..21); 72 runs per candidate; group overlap zero; all seven classes in each validation group.

| Model | Date-heldout BACC | Macro-F1 | G1 | G2 | G3 | vs M13 |
|---|---:|---:|---:|---:|---:|---:|
| M13 | 0.332200 | 0.268869 | .4373 | .2388 | .3205 | — |
| **M18** | **0.399381** | 0.358499 | .5323 | .2801 | .3857 | **+.067181** |
| Delta-only | **0.404741** | 0.355293 | .5496 | .2993 | .3654 | **+.072541** |
| Absolute-H-control | 0.354121 | 0.303055 | .4908 | .2434 | .3281 | +.021921 |

- **Signal persists under date/session-grouped validation** for M18 and both controls (all above M13 overall; M18 and Delta above M13 in all three groups). Absolute is only +.022 and is the least date-robust.
- All models degrade relative to fixed-fold source CV (M18 .610→.399; Delta .560→.405; Absolute .559→.354); temporal domain shift is substantial. **H_delta is more date-robust than absolute H**: Delta-only .4047 vs Absolute .3541; M18 full .3994. This supports H_delta as the more transferable component, though it does not establish H_delta as sufficient in-domain.
- Date-heldout class recalls: M18 A2 .2367, A4 .3218, A5 .3070, A6 .1443; Delta A2 .1868, A4 .2998, A5 .3888, A6 .1191; Absolute A2 .1984, A4 .5259, A5 .1327, A6 .1305; M13 A2 .0977, A4 .2715, A5 .1821, A6 .0996.

## 4. Feature extraction stability / confounding

- All 5,752 paired files have BME688_H; numeric coverage 1.0; all-zero HTP 0; constant H 0; H availability primary 5,752/5,752. H range 20.82–53.39 %RH; T 26.35–52.18 °C; P 96,171–102,979 Pa; only Cycle 1 (no repeated thermocycles). Inventory from M18 unchanged; no raw/cache changes.
- H_delta source-only eta² = **.364**; per Pack/sensor .21–.82; date eta² **.199**; weak correlation with MOX (|r|≤.20). Class means: air +.035, A1 −.116, A2 +.010, A3 −.044, A4 +.070, A5 −.074, A6 −.126.
- Extraction is stable across dates/Packs in availability and definition, but **date dependence is real** (.199) and **phase boundaries are UserLabel-dependent**; no temperature alternative. "Feature extraction stable" for M19 gate is accepted only with these explicit limitations.
- No target labels/statistics used for feature definitions, candidate selection, or segment thresholds.

## 5. Missing-modality / fallback

- No M19 candidate was selected or trained, so M19-specific fallback tests are **N/A**. The existing **M13 fallback remains unchanged**; M18 fallback was verified on all 8 missing-H variants (M18 artifact). M13 fallback checkpoint hashes are recorded in `evaluation/fallback_checks.json`.
- All H available in source and target; no missing-H test was needed for the M19 decision. All-zero HTP is still treated as suspected disabled/unavailable, not an official sentinel (Q44).
- No target prediction artifact exists for M19; therefore predictions/hashes and target missing-modality tests are not fabricated.

## 6. Source-only selection and GO/NO-GO

- **Predeclared selection:** eligible iff source BACC ≥ M18−.01, > M13, and A2/A4/A5 source recall drop ≤.05 vs M18; choose highest eligible; tie within .005 prefer Delta-only. **Eligible: none** (Delta −.050, Absolute −.051; A2/A4 drops >.05).
- **M19 verdict: NO-GO for a new baseline; M18 remains research baseline.** Source criteria failed; target evaluation was not run, so target new-baseline criteria (BACC ≥ .3967, both directions > M13, ≥3/4 Packs > M13, macro-F1 not worse than M18 by >.01) are **not evaluated**. M18 target 0.406691 remains the best research KPI; target 0.90 remains unmet (gap .493309).
- `go_no_go_decision.json` status: `NO_GO_NO_ELIGIBLE_CANDIDATE`; target models trained: 0; target runs: 0; production GO: false.

## 7. Final answers

1. **Is H_delta the main useful signal?** **No, not on its own.** Delta-only .5600 vs Absolute-H-control .5588; M18 full .6102. Both controls are ~+.080 over M13, but M18's extra ~+.050 requires the combination. H_delta is the **more date-robust** component (date-heldout .4047 vs Absolute .3541; M18 .3994), and it is needed for A5 in-domain, but it is not the sole/main driver; absolute H contributes comparably in-domain and is needed for A2/A4.
2. **Does absolute humidity add independently of H_delta?** **Absolute alone adds over M13 (+.080), but not over Delta-only (+.559 vs +.560); no independent advantage over H_delta in-domain.** In combination, M18 full exceeds both controls by ~+.050, so absolute H adds in the full branch. It is less date-robust (.354 vs .405) and loses A4 strongly, so it is not a reliable standalone signal.
3. **How dependent is M18 on UserLabel phase segmentation?** **Strongly dependent.** H_delta, absolute phase medians, coverage and reliability all use UserLabel purge/analyte/air blocks. No deterministic temperature-based production phase segmentation exists; phase temperature ranges overlap ~98%; boundary temperatures are not unique. M18's humidity signal cannot be reproduced from temperature-derived phases with the existing implementation.
4. **Does the result persist under temperature-based segmentation?** **Not established.** Temperature alone cannot uniquely separate the gas phases; no validated temperature-based phase boundaries exist; artificial boundaries were not invented. This is an unresolved limitation of M18 and a direct consequence of Q33 not yet operationalizable.
5. **Does the signal persist under date-heldout validation?** **Yes, but attenuated.** M18 .3994 vs M13 .3322 (+.0672); Delta-only .4047 (+.0725); Absolute .3541 (+.022); M18 and Delta beat M13 in all three date groups. Temporal shift lowers all models substantially; H_delta is the most stable H component.
6. **Can M18 be considered robust for further development?** **Yes as a research baseline, with explicit caveats; not production.** It has a large target gain (.301→.407), source CV .610, date-heldout signal (+.067 vs M13), robust M13 fallback, and all M18 GO criteria passed. However: strong UserLabel/phase-segmentation dependence, no temperature-based validation (Q33), date shift attenuation, absolute-H date fragility, residual A6→A5 confusion, and target far from 0.90. M19 found no eligible new baseline; **M18 remains the research baseline**. Production stays unchanged.

## 8. Artifacts and checks

- `phase_segmentation/`: 5,752-file audit CSV/JSON; existing production inspection; Q33 limitation.
- `features/`: candidate feature manifests (M13, M18, Delta-only, Absolute-H-control).
- `source_cv/`: fixed-fold 72-run M13/M18 reused + Delta/Absolute fresh; date-heldout 3 groups × 4 candidates; metrics/predictions; summaries.
- `selection/`: eligibility and no-candidate decision; `go_no_go_decision.json`; `audit_summary.json`; `experiment_manifest.json`.
- `evaluation/`: robustness checks, fallback checks, inputs hashes, source artifacts.
- `tests/`: 5/5 M19 targeted tests passed (feature partition, no-branch M13, H branch, missing imputation, candidate training, finite predictions).
- No M19 checkpoints/predictions (predeclared source gate failed); no target labels; M13/M18 artifacts untouched; no production/cache/ADC changes; no commit/push.
