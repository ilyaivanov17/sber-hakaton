# Current project snapshot — W0032 / 28.12.2026

**Latest organizer answers:** see [final rules and roadmap](docs/ORGANIZER_FINAL_RULES_2026-12-28.md). Q120 confirms ranking-only evaluation (no fixed pass threshold); Q121 prioritizes stable performance with a reasonable minimal calibration budget; Q116 requires temperature-peak-based V-sweep selection with service zones excluded; Q117 requires independent per-file Target inference; Q58/Q104 confirm Pack-local analyte semantics; Q84 discourages cross-Pack calibration for official Pack-k evaluation. Q43/Q55/Q57/Q119 still leave official BA aggregation/calibration scoring unresolved.

**Team internal calibration result:** 5 unlabeled synchronized pairs (air + 1–2 analytes) gave T=147.5/200 vs 144.4/200 without them (+3.1). This is an internal validation result, not an official contest score; robustness across Pack and direction still needs to be established.

**Next engineering action (W0033):** PT-005-only ADC saturation exclusion (do not change PT-004), synthetic tests and focused preprocessing regression. W0032 static audit also flagged service-zone proof and M2 batch-wide target statistics; see [master checklist](docs/MASTER_PROJECT_CHECKLIST.md).

---

# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon 2026–2027

**Последняя актуализация:** 28.12.2026 — W0032; единый чек-лист и текущий аудит опубликованы в feature branch, PR ожидает review.
**Репозиторий:** https://github.com/ilyaivanov17/sber-hakaton
**Последние release merges:** PR #5 ba0f94747951a5c8de3e8c8264981f256b97449d; PR #6 post-merge docs sync 2bd4a3b6b2823a5f954f29fc125fb8a07106b88e.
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

## 2. Текущий статус на 28.12.2026

| Направление | Последний проверенный результат | Статус |
|---|---:|---|
| Лучший исторический strict-zero-shot Target research reference — M18 | BACC 0.406282, Macro-F1 0.365621 | Research GO; Production GO=false |
| M20 Target | BACC 0.404075 | NO-GO |
| M21 Source | BACC 0.582499; Source gate не пройден | NO-GO |
| M22 Source | BACC 0.599583; Macro-F1 0.571029 | Source GO |
| M22 Target | BACC 0.403021; Macro-F1 0.361270 | NO-GO |
| EXP-025 PT-005 Source cross-sensor CV | A→B 0.298496; B→A 0.264680 | Завершён, Source-only |
| EXP-026 matched same-sensor control | same 0.487901; cross 0.283834 | Завершён, Source-only |

**Важно:** Target-метрики M18/M20/M22 получены в прежних feature/protocol условиях и не доказывают Q40-compliant финальную производительность. EXP-025/026 — Source date-held-out диагностика; их BACC нельзя выдавать за конкурсный Target score. Официальная формула BA₁/BA₂ и scoring/calibration mode пока не получены.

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
- **Ограничение:** техническая готовность PT-005 не означает официальное Q40 PASS. Физические границы V-cycles и UserLabel mapping ещё не подтверждены организаторами.

### 3.4. EXP-025 — Pack-local cross-sensor Source CV
- 12 outer date folds; 72 fit runs; 3 seeds; фиксированные 30 epochs.
- Independent OOF audit: 72/72 fit checkpoints и 144 prediction sets проверены; 48 агрегатов пересчитаны; ошибок нет.
- BACC: A→A 0.490973; B→B 0.504948; A→B 0.298496; B→A 0.264680.
- Вывод: PT-005 сам по себе не устраняет sensor/file-side domain shift.
- Cohort preregistration: 2 867 IDs; Pack_3 disputed ID исключён только из этого EXP-025 protocol по консервативному решению. Это не признание образца невалидным.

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
Организаторы разрешают информативные V-shaped cooling/heating sweeps и запрещают использовать для целевой модели газообменные переходы, выдержку около 300 °C и служебные температурные участки. Старый PT-004 Pack_4 audit выявил 0/3 811 selected phase pairs в широком диагностическом полном V-envelope. PT-005 — отдельная версия и не считается автоматически одобренной. Нужны точные границы и mapping UserLabel purge/analyte/air на физические термоциклы.

### Q58 — chemical mapping across Packs
Одинаковые суффиксы Analyte_i в разных Pack могут означать разные вещества. **Нельзя объединять локальные классы между Pack** до получения таблицы Pack × local label → actual chemical substance. В коде прежний pooled path M13/M22 стирает Pack prefix; это документированный semantic-risk blocker. M23 остаётся frozen и не запускается.

### Scoring and calibration rules
Q43/Q55/Q57 остаются открытыми: формула BA₁/BA₂, вес Pack/direction и режим калибровки для официального score. Strict zero-shot — наиболее предпочтительный режим по словам организаторов, но официальный scoring mode не подтверждён.

### Sensor identity and new self-check
Организаторы ещё должны уточнить experiment ID → physical sensor A/B mapping. Q59: дополнительный paired dataset обещан только как попытка подготовки к 28.12.2026, поставка и статус official test не гарантированы.

Полная запись: docs/AUDIT_Q58_Q40_2026-12-25.md, docs/ORGANIZER_MEETING_2026-12-25.md, docs/ORGANIZER_QA_REGISTER_2026-12-21.md.

## 5. Что делать дальше — в строгом порядке

1. **Текущая следующая задача — только read-only review EXP-026.** Разобрать feature-domain shift, standardized shift, R1/R2 affine mapping, heating outlier census и per-class confusion. Отделить устойчивые patterns от низкого common-mask coverage и редких выбросов. Не обучать модель.
2. Получить/зафиксировать ответы организаторов по Q40, Q58 и physical experiment→sensor mapping; если ответа нет — сохранять blocker, не угадывать.
3. Провести source-only sample-boundary audit PT-005 по всем Pack и проверить исключение служебных зон Q40. Не менять исторические cache fingerprints и M0/P8.
4. После получения chemical mapping — построить и проверить canonical class mapping. Не исправлять M23 задним числом; при необходимости регистрировать новый протокол.
5. Только после закрытия входных blockers зарегистрировать не более одной новой гипотезы (следующий ID EXP-027), включая split, controls, metrics, stop rules и leakage checks. Использовать Pack-local labels.
6. Повторить сопоставимую Source validation; не использовать outer TEST/Target labels для selection. Target evaluation — только по явно разрешённому и заранее зафиксированному protocol.
7. Завершить P6: official scoring protocol, clean offline retraining/inference, notebook/kernel verification, reproducibility report, aggregate metrics/confusion matrices, 1–3 slide PDF, licenses/third-party inventory and submission archive.

**Не запускать model zoo, M23/M24+ pooled training, Target adaptation или новое обучение на PT-005 до устранения blockers.**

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
| docs/TEST_EXECUTION_OPTIMIZATION.md | Measured runtimes and test-tier strategy |

Historical experiment records are preserved; their old next-action statements do not override the latest W0027 snapshot.
