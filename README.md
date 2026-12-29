# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon 2026–2027

**Last updated:** 2026-12-29 - W0098 / source-release publication and M43 audit handoff; W0036 remains active.
**Репозиторий:** https://github.com/ilyaivanov17/sber-hakaton
**Latest verified `origin/main`:** `6230bf8241a7b7a48a613c85eafed8d88b86f24e` (W0031 snapshot).
**This release branch:** stacked on open PR #8–#11 (base head `42aebf627aada1baee9074927a30a5a6da29e4fa`); it adds W0088–W0097 source, tests, configs and documentation without modifying `main`.
**Цель:** воспроизводимый 7-class cross-sensor transfer MOX; основной benchmark — strict zero-shot A→B и B→A.

> **Текущая граница:** W0036 hold active; H1/Q40 real evidence, H2 independent Target evaluation, H3 frozen preregistration and H4 compute budget are NOT complete. No new real-data training, inference, calibration, cache rebuild or Target access is authorized by the source release. M41/M42 numbers are Source-side research diagnostics, not official BA1/BA2 or Target score. Start with `docs/MASTER_PROJECT_CHECKLIST.md`, `docs/PROJECT_WORKING_PROTOCOL_2026-12-29.md`, `docs/NEXT_TRAINING_READINESS_2026-12-29.md` and `docs/W0098_SOURCE_RELEASE_2026-12-29.md`.

> **Точка входа перед любой работой:** сначала прочитать AGENTS.md, затем docs/COMPETITION_MISSION.md, docs/PROJECT_STATUS.md, docs/WORK_PLAN_PYTORCH_ONLY.md, docs/CHATGPT_HANDOFF.md и последние записи docs/RESEARCH_WORKLOG.md. Не начинать новый эксперимент, пока не сверены актуальные ограничения Q40/Q58 и уже существующие артефакты.

---

## 1. Что мы строим

Классификатор должен обучаться на данных одного экземпляра MOX-сенсора и переносить распознавание на второй сенсор с минимальной потерей качества.

- 7 классов внутри каждого Pack: air, Analyte_1–Analyte_6.
- Pack_1–Pack_4 — отдельные наборы измерений; обозначения аналитов являются Pack-local.
- Направления переноса A→B и B→A — разные задачи.
- Primary benchmark: strict zero-shot — обучение только на разрешённом Source TRAIN, без target-side fit, target calibration или pseudo-labeling.
- Same-sensor controls A→A и B→B — диагностические контроли, не transfer score.
- Единица наблюдения — один measurement/sample, а не временная строка.

Целевые ориентиры: Target Balanced Accuracy 0.80, stretch goal 0.90. Пока ни один из этих показателей не достигнут.

## 2. Current status - 2026-12-27 / W0036

| Workstream | Latest measured result | Status |
|---|---:|---|
| Best historical strict-zero-shot Target research reference (M18) | BACC 0.406282, Macro-F1 0.365621 | Research GO; Production GO=false |
| M20 Target | BACC 0.404075 | NO-GO |
| M21 Source | BACC 0.582499; Source gate not passed | NO-GO |
| M22 Source | BACC 0.599583; Macro-F1 0.571029 | Source GO |
| M22 Target | BACC 0.403021; Macro-F1 0.361270 | NO-GO |
| EXP-025 actual run-bound Source cross-sensor CV | A->B 0.303006; B->A 0.260676; equal-8-context 0.281841 | Complete; 72 fits; Source-only |
| EXP-026 matched same-sensor control | same 0.487901; cross 0.283834; paired delta -0.204068 | Complete; Source-only; audit W0031 |
| EXP-027 paired feature-shift diagnostic | 78/112 repeatable cells; 2/4 Packs pass breadth gate | Executed; broad hypothesis NO-GO |
| EXP-028 Source OOF error decomposition | 72 run metrics; 504 per-class metrics; 8 matched common-ID contexts | Complete; read-only; Source-only |

**W0037 data/physics audit:** historical evidence points to interacting constraints: Pack-local analyte ontology, incomplete official V-cycle/temperature eligibility, discarded phase/residual information, asymmetric channel support and heterogeneous sensor response. No single causal root has been proven; see docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md. EXP-029 and all new model runs remain on hold.

**W0036 strategy decision:** stop the experiment treadmill. EXP-029 is NOT authorized. M18 remains the best historical local Target reference (0.406282); M20 (0.404075) and M22 (0.403021) did not improve it despite Source-CV gains. No new experiment is approved until the decision, mechanism, protocol, independent-validation, GO/NO-GO and resource-budget gates in docs/RESEARCH_STRATEGY_RESET_2026-12-27.md pass. The reused local Target holdout must not be used for repeated candidate selection.

**EXP-027:** 2,863 common-ready pairs. Pack_3 and Pack_4 show repeatable Pack-local R1/R2 shifts across many local classes; Pack_1 and Pack_2 do not pass the preregistered class-breadth criterion. The overall GO rule required 3/4 Packs and was not met. No model was trained, no Target data was accessed, and no transform was applied. Report: `docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md`.

**EXP-028:** actual EXP-025 cross-sensor OOF errors are strongly Pack-, direction- and class-dependent. Pack_2 B->A maps Analyte_1/2/3 to air (zero pooled recall); Pack_3 A->B maps multiple analytes to Analyte_1; Pack_4 B->A maps five analytes to Analyte_3 (zero pooled recall). EXP-026 matched common-ID comparison confirms cross BACC is lower than same-sensor in all 8 Pack/direction contexts. EXP-027 shift repeatability is not a direct proxy for classification harm; descriptive Pack/class Spearman rho is -0.4049 and counterexamples exist. Report: `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`.

**EXP-025 provenance erratum (W0035):** the actual trained run is cross-sensor-only: 72 prediction files / 17,193 rows; equal-weight 8-context mean run BACC 0.281841, mean across 72 run rows 0.283834, A->B 0.303006 and B->A 0.260676. The previously cited 144 prediction sets and EXP-025 same-sensor values came from a distinct 2,867-ID lineage: its companion preflight says no training, while its summary claims 72 fits. This conflict is unresolved and the lineage does not match the actual run-bound manifest.

**Outlier/coverage correction:** the EXP-026 census `grid_temp_c` field disagrees with the PT-005 grid for 13/13 flagged positions. EXP-027 reconstructed temperature from `grid_index` and config; 7 flags are below 200 C and 6 are in the primary region. Removing these only in sensitivity did not change primary pooled medians, robust effects, signs or decisions. Below-200 C remains Source-only sensitivity because Q61 has no recorded answer.

**EXP-025 provenance correction:** the actual 72-fit run is bound to the original 2,868-ID preregistration (SHA-256 `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`). Actual run metrics are in `artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/`; the alternative `reports/exp025_pt005_pack_local_source_cv_20261225/summary.json` belongs to a 2,867-ID lineage whose preflight and summary conflict on training status, and is not the actual run-bound metric source.

**Organizer Q&A:** the supplied question table is shared among multiple teams. Q13 answers UserLabel phase order `purge -> analyte -> air`; Cycle=1 is historical. Q40 prohibits service zones for target model/demo but permits research. Q61 below-200 C eligibility, Q58/Q75 physical A/B mapping and Q43/Q55/Q57 official scoring/calibration remain unresolved. Never pool Pack-local Analyte suffixes.

**Git checkpoint:** W0031-W0035 are being published on `research/exp026-aggregate-review-20261226` through PR #8, which remains open and unmerged; main remains `a04df4714ea844e38de31f34a296ab8f4c67b1e7`. A snapshot showed 3,277 untracked paths; all were preserved and none were mass-staged or deleted.

**Execution speed:** latest successful fast tier 59/59 in 10.382 s; preprocessing tier 194 PASS + 4 expected SKIP in 15.123 s; integrated full regression 411 PASS + 10 expected CUDA SKIP in 20.769 s. Full PT-005 cache (5,736 files) already completed in 601.92 s with 4 workers. See `docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md`; docs-only edits do not trigger test suites.

**PR status:** PR #8 is open for review, not merged; main remains unchanged. W0037 read-only evidence map is in docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md. EXP-029 is NOT authorized. Next: consolidate organizer blockers Q58/Q75, Q40/Q61, Q11/Q15/Q43/Q55/Q57 and verify Q59 self-check delivery/allowed use. No new model run or Target access.

**Important:** EXP-025/026/027/028 are Source diagnostics; their BACC/feature-shift summaries are not competition Target score. M23 alpha=0.25 remains frozen. M0/PT-004/P8 defaults are unchanged. PT-005 is not officially production-approved.


## 3. Что уже сделано — по этапам

### 3.1. Данные и базовая инфраструктура
1. Инвентаризированы исходные Pack и CSV; построены measurement manifests и строгая синхронизация A/B.
2. Зафиксирован семиклассовый contract с полноценным классом air.
3. Реализованы PyTorch contracts, Source-only training/inference, safe checkpoints, metrics и leakage controls.
4. Реализованы reconstructed PT-004 preprocessing и основной M0/P8 путь. Численная parity закрытому organizer transform code не доказана; PT-004 остаётся provisional.
5. Сформированы date-held-out folds, paired transfer protocol, regression tests и Windows clean CPU environment.

### 3.2. Исследовательские модели M0–M23
- M0 — сохранённый production/reference baseline; его defaults не менялись.
- M6–M9 — few-shot, representation и UDA исследования; non-strict режимы отдельно маркируются.
- M10–M12 — physics-aware features, PDS и ensembles; production GO не получен.
- M13–M17 — multi-Pack/source transfer, thermal dynamics, class separability, hard-pair loss и structured support; универсального production улучшения не получено.
- M18 — optional BME688_H ветка. Лучший локальный Target research reference: BACC 0.406282. BME остаётся optional; zero/all-zero fallback обязателен.
- M19 — reduced humidity attribution variants; NO-GO.
- M20 — residual humidity gate: Source GO, Target NO-GO (0.404075).
- M21 — humidity modality dropout: Source NO-GO.
- M22 — Pack-class-balanced loss: Source GO, Target NO-GO (0.403021).
- M23 — alpha=0.25 softened weighting preregistered, но не реализован и не обучен. Preregistration frozen; Q58/Q40 блокируют запуск.

История и доказательства: docs/PROJECT_STATUS.md, docs/RESEARCH_WORKLOG.md, соответствующие документы в experiments/.

### 3.3. PT-005 V-cycle preprocessing и Source cache
- Создан отдельный PT-005 paired V-cycle selector/feature pipeline; он не заменяет PT-004/M0.
- Полный Source cache обработал 5 736 файлов; 5 731 feature-ready, 5 selector rejections, 0 processing exceptions.
- Cache fingerprint: 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Независимая integrity audit подтвердила 5 736 raw SHA-256 и 5 731 tensor/mask payloads. Cache хранится локально; повторное построение не нужно без изменения fingerprint.
- 4 worker processes выбраны по benchmark: exact tensor/mask parity; 8 workers дают лишь небольшой прирост относительно 4.
- **PT-005/Q40 boundary:** organizer Q13 confirms UserLabel semantic order purge -> analyte -> air; Cycle=1 is historical, not a physical cycle index. Q40 prohibits service zones in target model/demo but permits research. Exact numeric V-sweep bounds and below-200 C eligibility remain unresolved (Q61); PT-005 source-derived thresholds are not an official Q40 PASS.

### 3.4. EXP-025 — Pack-local cross-sensor Source CV
- 12 outer date folds; 72 fit runs; 3 seeds; фиксированные 30 epochs.
- Actual run-bound lock/audit: 72 prediction files / 17,193 prediction rows; 72 fits; 504 run x Pack-local class aggregate rows. The alternate 2,867-ID lineage has conflicting preflight and summary training-status metadata and is not the actual run source.
- Actual EXP-025 cross-sensor-only BACC: equal-weight 8-context mean run BACC 0.281841; mean across 72 run rows 0.283834; A->B 0.303006; B->A 0.260676. Same-sensor comparison is a separate EXP-026 matched common-ID result, not an EXP-025 metric.
- Вывод: PT-005 сам по себе не устраняет sensor/file-side domain shift.
- **EXP-025 provenance correction W0035:** the actual trained 72-fit manifest binds to the original 2,868-ID preregistration restored in this branch. The tracked 2,867-ID protocol is a separate lineage; its preflight and summary disagree on training status and it is not the source of actual-run metrics. See docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md and the W0035 erratum in docs/RESEARCH_WORKLOG.md.

### 3.5. EXP-026 — matched same-sensor control
- 12 folds × 2 same-side directions × 3 seeds = 72 fits; 17 193 predictions.
- Prediction lock и integrity audit: PASS; Target labels не использовались.
- В 71/72 сопоставленных run pairs cross-side BACC ниже same-side.
- Paired report: cross BACC 0.283834; same BACC 0.487901; mean paired difference −0.204068.
- Common-sample comparison использует 2 863 ID; 12 из 72 run pairs имеют отличающиеся TEST ID sets.
- Вывод: существенный file-side penalty подтверждён на Source. Физическую идентичность A/B и единственную причинную составляющую domain shift это не доказывает.

Подробные protocol, integrity and diagnostics:
- docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md
- experiments/exp026_pack_local_same_sensor_control_pt005_preregistration.md
- W0027 record in docs/RESEARCH_WORKLOG.md
- Local detailed artifacts: reports/exp025_pt005_pack_local_source_cv_20261225/, reports/exp026_registered_20261225/ and corresponding artifacts/ folders. Sample-level outputs are intentionally not published.

## 4. Что блокирует финальное решение

### Q40 — physical temperature-cycle boundaries
Q13 confirms the semantic UserLabel phase order purge -> analyte -> air; Cycle=1 is historical and not a physical cycle index. Exact numeric V-sweep limits and permission for points below 200 C remain unresolved (Q61).

### Q58 — chemical mapping across Packs
Одинаковые суффиксы Analyte_i в разных Pack могут означать разные вещества. **Нельзя объединять локальные классы между Pack** до получения таблицы Pack × local label → actual chemical substance. В коде прежний pooled path M13/M22 стирает Pack prefix; это документированный semantic-risk blocker. M23 остаётся frozen и не запускается.

### Scoring and calibration rules
Q43/Q55/Q57 остаются открытыми: формула BA₁/BA₂, вес Pack/direction и режим калибровки для официального score. Strict zero-shot — наиболее предпочтительный режим по словам организаторов, но официальный scoring mode не подтверждён.

### Sensor identity and new self-check
Организаторы ещё должны уточнить experiment ID → physical sensor A/B mapping. Q59: дополнительный paired dataset обещан только как попытка подготовки к 28.12.2026, поставка и статус official test не гарантированы.

Полная запись: docs/AUDIT_Q58_Q40_2026-12-25.md, docs/ORGANIZER_MEETING_2026-12-25.md, docs/ORGANIZER_QA_REGISTER_2026-12-21.md.

## 5. Next actions - strict order

1. PR #8 is open for review on branch `research/exp026-aggregate-review-20261226`; do not merge automatically. W0034 is committed/pushed at `e69fcb0b3d8398f328d7d2c008001559eb10112f`.
2. Do not repeat EXP-025/026/027, rebuild PT-005 or loosen the preregistered EXP-027 NO-GO criteria.
3. Start EXP-028 with a read-only inventory of existing EXP-025/026 aggregate confusion outputs by Pack, direction, date fold and Pack-local class. Inspect existing matrices first; derive only missing summaries from local OOF data. No refit, Target access, calibration, transform fitting or cache rebuild.
4. Obtain only relevant organizer clarifications: Q61 below-200 C V-sweep eligibility, experiment ID to physical A/B mapping (Q58/Q75), and official calibration mode / BA1-BA2 aggregation (Q43/Q55/Q57/Q11/Q15).
5. Any future model/transform hypothesis requires its own preregistration, Pack-local labels, Source-only selection, leakage controls and stop rules. Until then, no new model training, Target adaptation or M0/PT-004/P8 change.
6. Continue P6 submission preparation against confirmed official scoring/protocol; do not present Source BACC or feature-shift diagnostics as competition Target score.

## 6. Проверки и быстрая работа

Последний full regression **после интеграции origin/main** (25.12.2026): **411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP**; 431 collected, 421 run; 20.769 s по JSON report. Включает Target-label access isolation tests из main.

Windows PowerShell from repository root:

    $py = Join-Path $env:LOCALAPPDATA 'sber-hakaton-p5-clean-20261220\Scripts\python.exe'
    & $py scripts\run_test_tiers.py --tier fast
    & $py scripts\run_test_tiers.py --tier preprocessing
    & $py scripts\run_test_tiers.py --tier full

Python 3.12 reproducibility (W0080; clean isolated environment, no dependency changes):

    py -3.12 --version
    py -3.12 -m pip --version
    & $py --version
    & $py -c "import torch, numpy; print(torch.__version__, numpy.__version__)"
    & $py -m unittest tests.torch_native.test_q40_attestation tests.torch_native.test_phase_residual_provenance -v
    & $py -m pip check

The base `py -3.12` interpreter is Python 3.12.1 x64 but does not contain torch/pandas; the P5 clean venv (`sber-hakaton-p5-clean-20261220`) is Python 3.12.1 x64 with torch 2.16.0+cpu / NumPy 2.5.5. The CI lock (`requirements.txt`) pins PyTorch 2.16.0+cpu and NumPy 2.5.4 by default; do not claim package parity across the two environments without a clean install/CI rerun. See `docs/W0080_PYTHON312_ENVIRONMENT_REPRODUCIBILITY_2026-12-28.md`.

W0082–W0090 add the Q40-aware Phase-Residual builder, exact grid mapping, mandatory provenance boundary for dataset/trainer/checkpoint/inference, synthetic end-to-end tests and submission templates. Read `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md` first. **No real Source-only training, Target access, OOF, cache rebuild or BACC is authorized; H1/Q40 real evidence remains open.** Status: READY FOR OWNER REVIEW; NOT READY for real Source-only training authorization.

Unit test tiers do not read raw MOX data, build the feature cache or train a model. Reuse the audited PT-005 cache for experiments; do not rebuild it for small edits. See docs/TEST_EXECUTION_OPTIMIZATION.md.

## 7. Data, code and publication rules

- Raw CSV, raw traces, feature tensors/cache, .pt/.pth checkpoints, sample-level predictions, per-sample audit CSVs and private run data stay local.
- Publish only reviewed source, tests, configs, preregistrations, documentation and compact aggregate reports.
- Never use git add . or git add -A; stage explicit allowlists.
- Never run force-push, reset, clean or bulk deletion.
- Do not overwrite or drop user changes and untracked artifacts.
- No direct change to production M0, PT-004 defaults or P8 defaults without a separate approved protocol.
- Every completed action/experiment/audit/decision must be recorded chronologically in docs/RESEARCH_WORKLOG.md, with paths, hashes, checks, decision and exactly one next step.

## 8. Documentation — source of truth

| File | Purpose |
|---|---|
| AGENTS.md | Mandatory working rules and continuation protocol |
| docs/COMPETITION_MISSION.md | Competition goal, stages, non-negotiable scientific constraints |
| docs/PROJECT_STATUS.md | Current measured status and results |
| docs/WORK_PLAN_PYTORCH_ONLY.md | Current workstream and engineering plan |
| docs/RESEARCH_WORKLOG.md | Append-only chronology / anti-repeat journal |
| docs/CHATGPT_HANDOFF.md | Persistent context for ChatGPT continuation |
| docs/NEXT_CHAT_HANDOFF_2026-12-25.md | Current next-step handoff prompt |
| docs/PROJECT_CONTEXT.md | Stable technical context and data contract |
| docs/AUDIT_Q58_Q40_2026-12-25.md | Detailed code/data restrictions and audit findings |
| docs/ORGANIZER_MEETING_2026-12-25.md | Latest organizer meeting notes |
| docs/ORGANIZER_QA_APPLICABILITY_2026-12-27.md | Multi-participant Q&A applicability and confirmed organizer constraints |
| experiments/exp027_source_paired_shift_robust_diagnostic_preregistration.md | Frozen EXP-027 diagnostic-only Source protocol and execution record |
| docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md | Aggregate EXP-027 results and predeclared NO-GO decision |
| docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md | Measured test tiers, cache reuse, worker choice and standard progress-report format |
| docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md | Corrected run-bound Source OOF error decomposition and provenance correction |
| docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md | W0037 read-only data/measurement-physics root-cause evidence map |
| experiments/exp028_source_oof_error_decomposition_preregistration.md | EXP-028 preregistration and append-only correction amendment |
| scripts/run_exp028_source_oof_error_decomposition_runbound.py | Hash-bound, read-only EXP-028 aggregate runner |
| docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md | Reconciles the actual 72-fit EXP-025 run manifest to its original preregistration |
| experiments/exp025_pack_local_cross_sensor_pt005_preregistration.md | Original run-bound 2,868-ID EXP-025 preregistration (no sample IDs) |
| docs/TEST_EXECUTION_OPTIMIZATION.md | Measured runtimes and test-tier strategy |

Historical experiment records are preserved; their old next-action statements do not override the latest W0037 snapshot.
