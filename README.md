# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon 2026–2027

**Last updated:** 2026-12-27 - W0034 / EXP-026 and EXP-027 research closed; execution efficiency policy and current handoff updated.
**Репозиторий:** https://github.com/ilyaivanov17/sber-hakaton
**Latest main HEAD:** `a04df4714ea844e38de31f34a296ab8f4c67b1e7` (PR #7 merge; PR #5/#6/#7 merged).
**Цель:** воспроизводимый 7-class cross-sensor transfer MOX; основной benchmark — strict zero-shot A→B и B→A.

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

## 2. Current status - 2026-12-27 / W0034

| Workstream | Latest measured result | Status |
|---|---:|---|
| Best historical strict-zero-shot Target research reference (M18) | BACC 0.406282, Macro-F1 0.365621 | Research GO; Production GO=false |
| M20 Target | BACC 0.404075 | NO-GO |
| M21 Source | BACC 0.582499; Source gate not passed | NO-GO |
| M22 Source | BACC 0.599583; Macro-F1 0.571029 | Source GO |
| M22 Target | BACC 0.403021; Macro-F1 0.361270 | NO-GO |
| EXP-025 PT-005 Source cross-sensor CV | A->B 0.298496; B->A 0.264680 | Complete; Source-only |
| EXP-026 matched same-sensor control | same 0.487901; cross 0.283834; paired delta -0.204068 | Complete; Source-only; audit W0031 |
| EXP-027 paired feature-shift diagnostic | 78/112 repeatable cells; 2/4 Packs pass breadth gate | Executed; broad hypothesis NO-GO |

**EXP-027:** 2,863 common-ready pairs. Pack_3 and Pack_4 show repeatable Pack-local R1/R2 shifts across many local classes; Pack_1 and Pack_2 do not pass the preregistered class-breadth criterion. The overall GO rule required 3/4 Packs and was not met. No model was trained, no Target data was accessed, and no transform was applied. Report: `docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md`.

**Outlier/coverage correction:** the EXP-026 census `grid_temp_c` field disagrees with the PT-005 grid for 13/13 flagged positions. EXP-027 reconstructed temperature from `grid_index` and config; 7 flags are below 200 C and 6 are in the primary region. Removing these only in sensitivity did not change primary pooled medians, robust effects, signs or decisions. Below-200 C remains Source-only sensitivity because Q61 has no recorded answer.

**EXP-025 provenance correction:** the actual trained 72-fit run is bound to the original 2,868-ID preregistration, restored in this branch at its original path (raw SHA-256 `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`). The tracked 2,867-ID docs preregistration is a separate preflight-only/no-training protocol. The reconciliation is committed and pushed on `research/exp026-aggregate-review-20261226`; PR creation is the current publication step. Sample-level data remain unpublished.

**Organizer Q&A:** the supplied question table is shared among multiple teams. Q13 answers UserLabel phase order `purge -> analyte -> air`; Cycle=1 is historical. Q40 prohibits service zones for target model/demo but permits research. Q61 below-200 C eligibility, Q58/Q75 physical A/B mapping and Q43/Q55/Q57 official scoring/calibration remain unresolved. Never pool Pack-local Analyte suffixes.

**Git checkpoint:** W0031-W0033 are committed and pushed at `f9152c72f63266fc803668a7d10f67035abe745a` on `research/exp026-aggregate-review-20261226`; main remains `a04df4714ea844e38de31f34a296ab8f4c67b1e7`. At the initial W0034 check there was no PR; PR #8 was subsequently opened and remains open, unmerged, and mergeable. Initial W0034 documentation commit `e69fcb0b3d8398f328d7d2c008001559eb10112f`. A snapshot showed 3,277 untracked paths; all were preserved and none were mass-staged or deleted.

**Execution speed:** latest successful fast tier 59/59 in 10.382 s; preprocessing tier 194 PASS + 4 expected SKIP in 15.123 s; integrated full regression 411 PASS + 10 expected CUDA SKIP in 20.769 s. Full PT-005 cache (5,736 files) already completed in 601.92 s with 4 workers. See `docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md`; docs-only edits do not trigger test suites.

**PR status:** PR #8 is open for review, not merged; main remains unchanged. Do not repeat EXP-025/026/027 or rebuild PT-005. The next research action is an EXP-028 read-only inventory of existing Source OOF confusion/aggregate outputs per Pack, direction and date fold; no refit or Target access.

**Important:** EXP-025/026/027 are Source diagnostics; their BACC/feature-shift summaries are not competition Target score. M23 alpha=0.25 remains frozen. M0/PT-004/P8 defaults are unchanged. PT-005 is not officially production-approved.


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
- Independent OOF audit: 72/72 fit checkpoints и 144 prediction sets проверены; 48 агрегатов пересчитаны; ошибок нет.
- BACC: A→A 0.490973; B→B 0.504948; A→B 0.298496; B→A 0.264680.
- Вывод: PT-005 сам по себе не устраняет sensor/file-side domain shift.
- **EXP-025 provenance correction W0033:** the actual trained 72-fit manifest binds to the original 2,868-ID preregistration restored in this branch. The tracked docs 2,867-ID prereg is a separate preflight-only/no-training protocol and remains unchanged. See docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md.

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
| docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md | Reconciles the actual 72-fit EXP-025 run manifest to its original preregistration |
| experiments/exp025_pack_local_cross_sensor_pt005_preregistration.md | Original run-bound 2,868-ID EXP-025 preregistration (no sample IDs) |
| docs/TEST_EXECUTION_OPTIMIZATION.md | Measured runtimes and test-tier strategy |

Historical experiment records are preserved; their old next-action statements do not override the latest W0034 snapshot.
