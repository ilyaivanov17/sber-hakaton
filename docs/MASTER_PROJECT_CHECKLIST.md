# Единый главный чек-лист MOX — актуальное состояние W0081

**Дата:** 28.12.2026  
**Источник состояния:** локальные документы W0047–W0081, текущая рабочая копия и подтверждённые статические проверки; не опубликованный `main`. W0060–W0062 сохранены как история.

## Последний статус W0079–W0081

- [x] W0079: статический аудит Q40 ↔ Phase-Residual provenance gap завершён; найдено, что raw SHA-256, Timestamp digest, aggregate digest, config fingerprint и source-mask → grid support не связаны end-to-end.
- [!] W0079: кодовая интеграция не завершена. Простая проверка пути/хешей недостаточна; требуется применить Q40 masks до filtering/interpolation и доказать support mapping. Старый builder остаётся Q40_UNVERIFIED.
- [x] W0080: Python 3.12.1 найден; py_compile выбранных Q40/Phase-Residual модулей прошёл.
- [!] W0080: PyTorch и pytest в Python 3.12 отсутствуют; NumPy 2.3.4 отличается от reference 2.5.5. Зависимости не устанавливались.
- [x] W0081: статический аудит preregistration завершён; перечислены незамороженные поля F00–F11.
- [!] Source-only training, Source OOF, raw-data/cache operations и новые эксперименты не разрешены владельцем; не запускать.
- [!] H1/Q40 остаётся OPEN; H3 частично; H4 BLOCKED. H2 требуется для независимой Target-оценки, но не для самого Source TRAIN.

**Текущий следующий шаг:** восстановить изолированное окружение Python 3.12.1 с подтверждёнными версиями PyTorch/NumPy/pytest; затем продолжить synthetic-only W0079 provenance integration. Не запускать реальные данные или обучение без нового разрешения.  

### W0079–W0081 implementation update (same date, later)

- **W0079:** implemented `src/torch_native/phase_residual_provenance.py` + selected-sweep bounds in existing builder; raw SHA-256, Timestamp axes, Q40 aggregate digest, config digest, source/mapped mask digests and 8 tensor digests are bound; legacy/unprovenanced results and tensor substitution are rejected. Tests `test_phase_residual_provenance.py`: **14/14 PASS**. Remaining limitation: grid mapping is a documented Q40 support-envelope policy, not exact interpolation-weight mapping; trainer/inference do not yet require provenance.
- **W0080:** clean P5 venv is Python 3.12.1 x64, torch 2.16.0+cpu, NumPy 2.5.5; `pip check` clean; **128 focused tests PASS** under that venv (Q40+PhaseResidual+provenance+adaptation). Base `py -3.12` lacks torch. CI pinned to 3.12.1 but not rerun; clean-install and NumPy 2.5.4/2.5.5 pin remain open. Full reports: `docs/W0080_PYTHON312_ENVIRONMENT_REPRODUCIBILITY_2026-12-28.md`, `docs/W0079_Q40_PHASE_RESIDUAL_PROVENANCE_BINDING_2026-12-28.md`.
- **W0081:** full static Source-readiness audit added: `docs/W0081_SOURCE_DATA_READINESS_STATIC_AUDIT_2026-12-28.md` (architecture, contracts, defects, leakage and Pack×direction matrices, Stage A–D checklist, missing preregistration parameters, blockers). H1/Q40, H3, H4 remain open; no Source training authorized.
- Parallel preregistration audit docs (`*_GAP_AUDIT`, `*_READINESS_AUDIT`, `*_PREREGISTRATION_READINESS_AUDIT`) are preserved; this block records the implementation/clean-venv status that supersedes their “runtime not possible” statements.

### W0082–W0090 technical integration update (same date)

- **W0082:** exact Q40 grid mapping (`q40_grid_mapping.py`): raw group indices, timestamps and exact not-a-knot weights per grid cell, channel masks, service/ADC/Q40 validity before filtering, digests; fail-closed on service/duplicate/grid/empty support. Policy `q40_exact_grid_mapping_v1` is a PROJECT PROPOSAL; legacy W0079 envelope remains for legacy PT-005 only.
- **W0083:** protected provenance boundary (`phase_residual_provenance_pipeline.py`): `VerifiedPhaseResidualDataset`, protected trainer entry, checkpoint sidecar binding SHA-256+dataset digest, protected inference; rejects naked tensors/legacy provenance/tampered data. Legacy research APIs kept separate; no optimizer step on valid synthetic dataset.
- **W0084:** unified Q40-aware builder (`q40_phase_residual_builder.py`): aggregate → raw Q40 masks before filter/interp → exact mapping → Phase-Residual + averaged-air control → provenance-bound sample; MOX coverage, optional BME, no extrapolation; legacy PT-005 rejected by protected path.
- **W0085:** fresh `.venv_w0085` clean-install attempt/result in `W0090` footer; CI pinned 3.12.1 but not rerun; NumPy 2.5.4 CI lock vs 2.5.5 P5 venv unresolved.
- **W0086:** prereg template/schema `configs/source_pipeline_preregistration_w0086.*`; cohort/folds/seeds template marked PROJECT PROPOSAL; unknown/BLOCKED fields explicit; no fits.
- **W0087:** `test_q40_pipeline_e2e.py` synthetic end-to-end + negative matrix; result in `W0090` footer; no real training/Target.
- **W0088–W0089:** checklist and `docs/SUBMISSION_PACKAGE/` templates (no fake weights/metrics/results); W0090 final audit `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md`.
- **Status: READY FOR OWNER REVIEW; NOT READY for real Source-only training authorization.** H1/Q40 real evidence, real Q40-aware validation, frozen prereg, independent Target path, physical mapping and clean CI remain blockers.
**Рабочая копия:** `sber-hakaton-git` (текущий worktree)
**Ветка:** `research/exp026-aggregate-review-20261226`  
**HEAD:** `c3b1653` (рабочее дерево содержит незакоммиченные W0037–W0081 локальные изменения; не очищать и не перезаписывать)
**Статус файла:** локальный рабочий документ, не закоммичен и не опубликован.  
**Главное правило:** этот чек-лист — первая точка сверки после `AGENTS.md`. Исторические планы и старые «следующие шаги» не отменяют W0036 hold и последний W0081 snapshot.

Обозначения: [x] выполнено и подтверждено; [~] частично/локально/требует подтверждения; [ ] не сделано; [!] блокер/запрет.

---

## 1. Цель проекта и критерии успеха

- [x] Задача: классификация MOX-измерений с переносом между двумя сенсорами.
- [x] Семь классов внутри каждого Pack: `air` + `Analyte_1` … `Analyte_6`.
- [x] A→B и B→A — отдельные направления; same-sensor A→A/B→B — диагностические контроли.
- [x] Основной research reference — strict zero-shot: любые обучаемые параметры fit только на Source TRAIN.
- [x] Zero-shot, unsupervised target adaptation и few-shot calibration — три разных информационных режима; нельзя смешивать их метрики или называть адаптацию zero-shot.
- [ ] Primary KPI BACC 0.80 не достигнут на независимом, разрешённом evaluation set.
- [ ] Stretch KPI BACC 0.90 не достигнут и не доказан; это цель, а не прогноз/обещание.
- [!] Повторно используемый локальный Target holdout не является независимым тестом и запрещён для итеративного выбора новых моделей.
- [ ] Финальный метод, протокол оценки, reproducibility package и submission package не утверждены.

## 2. Источники требований и их приоритет

1. **Официальное Положение и Challenge** — выше устных формулировок и внутренних интерпретаций.
2. **Письменные ответы организаторов**, если их происхождение и применимость к MOX установлены.
3. **Видеовстречи/ASR** — полезные устные разъяснения; без аудио/даты/подтверждения не превращать их в формальную поправку.
4. **Проектные интерпретации и технические гипотезы** — явно помечать как наши решения, не приписывать организаторам.

Правила provenance:
- [x] Общая таблица вопросов организаторов — общий реестр нескольких участников. Номер строки не доказывает, что вопрос задал владелец проекта или MOX-команда.
- [x] W0050 выделяет только относящиеся к MOX ответы и сопоставляет их с отдельными фрагментами встреч.
- [x] W0051 — дополнительный текст ASR, вставленный владельцем проекта 28.12.2026; дата самой встречи, говорящий, ссылка на запись и способ ASR не указаны; аудио не прослушано.
- [!] W0051 остаётся устным/ASR источником, а не формальным изменением регламента.
- [x] Владелец подтвердил 28.12.2026, что дополнительных ответов сейчас нет; коммуникационный сбор Q&A закрыт, повторно запрашивать запись/письменное подтверждение не планируем.
- [!] Не повышать W0051 до формального правила: сохранять его provenance как oral/ASR и применять консервативно.

## 3. Этапы P1–P6

| Этап | Содержание | Статус | Комментарий |
|---|---|---|---|
| P1 | Grouped phase segmentation | [x] | Реализована сегментация по Timestamp/UserLabel; есть проверки границ/порядка |
| P2 | Raw-to-feature preprocessing | [~] | PT-004 реконструкция и PT-005 research pipeline существуют; официальная Q40-eligibility не доказана |
| P3 | 7-class paired dataset | [~] | Manifests/paired plans есть; физический A/B map и chemical crosswalk не закрыты |
| P4 | PyTorch baseline/research | [x] | M0 и исторические исследования выполнены; это не доказывает независимый Target KPI |
| P5 | Final model/inference | [~] | Изолированный phase-residual candidate синтетически реализован; не подключён к M0/PT-004/P8 и не eligible для Target |
| P6 | Submission | [ ] | Нет финального разрешённого протокола/модели/независимой оценки и готового пакета сдачи |

## 4. Что уже сделано и что подтверждено

### Базовая инженерная инфраструктура
- [x] PyTorch model/training/inference/checkpoint/metrics contracts.
- [x] Leakage guards: Target labels не должны попадать в fit/model selection.
- [x] Source-only baseline M0 и отдельные режимы inference.
- [x] PT-004 raw-to-feature pipeline как реконструкция письменного описания; numerical parity с закрытым organizer transform code не подтверждена.
- [x] PT-005 paired V-cycle selector как отдельная research-версия, не production promotion.
- [x] PT-005 Source cache построен и отдельно integrity-аудирован: 5,736 файлов; 5,731 feature-ready; 5 selector rejections; 0 processing exceptions; fingerprint `50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743`.
- [x] EXP-025/026/027/028 — исторические завершённые исследования/диагностики. Не повторять без материального изменения данных, кода или протокола.

### Q40 / phase-residual engineering
- [x] W0044: read-only audit frozen PT-005 selector на 2,863 accepted Source A-side files / 8,589 phase windows. Это поддерживает поведение на уже принятых Source A окнах, но не доказывает полный service-event detector для всех Pack и обоих сенсоров.
- [x] W0047: отдельные phase-residual modules — representation, normalization, Source-only trainer, per-file inference API, checkpoint, raw phase builder и matched unchanged PT-005 control.
- [x] W0047 tensor contract: `[N,3,2,17,100]`; блоки purge reference, analyte-minus-purge, post-air-minus-purge; независимые masks.
- [x] W0047 baseline parity проверена на synthetic fixture; legacy M0/PT-004/P8 не менялись.
- [x] W0047 synthetic regression: 66 tests run, 64 passed, 2 CUDA-only skipped (PyTorch CPU environment).
- [x] W0048: annotation-driven Q40 structural validator; exact Timestamp mapping; fails closed on gaps/overlaps/ambiguous boundaries; не является газообменным детектором.
- [x] W0048 synthetic Q40 tests: 26 passed; integrated W0047/W0048 regression: 92 run, 90 passed, 2 CUDA-only skipped.
- [x] W0049: dual-review annotation agreement, coverage/gap/overlap accounting, disagreement spans, adjudication record binding, strict JSON I/O and schemas.
- [x] W0049 focused Q40 tests (W0048+W0049): 62 passed; integrated W0047/W0048/W0049 + model/contracts/PT-004/PT-005: 128 run, 126 passed, 2 CUDA-only skipped; py_compile passed.
- [!] Synthetic tests establish software behaviour only. No human annotation corpus, authenticated reviewer identity, real Q40 truth or cross-Pack/both-sensor event validation exists.
- [!] W0047 raw builder always marks `Q40_UNVERIFIED`, `q40_validated=false`, `target_feature_eligible=false`. Never use it for competition Target inference or final demo until gate passes.

### Organizer-source work
- [x] W0050: reconciled shared Q&A table provenance and MOX-relevant subset; preserved meeting ASR as a separate source layer.
- [x] W0051: documented additional oral mentoring transcript and its limitations.
- [!] W0051 statements are not a formal rule amendment and do not lift W0036.
- [x] Дополнительных ответов и записи для проверки нет по подтверждению владельца; W0051 сохраняется как oral/ASR без повышения до формального правила. Повторный запрос источника не планируется.

## 5. Organizer constraints to preserve

### Target regimes and evaluation
- [x] Keep three modes separate: strict zero-shot; unlabeled Target adaptation; few-shot labeled calibration.
- [x] W0051 orally says the complete Target batch may be supplied together and unlabeled Target data may be used for adaptation; operational preference is independent classification of each measurement.
- [!] Official scored regime, exact calibration count/selection, calibration-example exclusion from score, authorized independent evaluation interface and exact Target data-access procedure remain unresolved.
- [!] Oral permission does not lift W0036 hold.
- [x] Few-shot calibration and synchronized pairs must be separately reported with exact IDs/counts and disjoint scored evaluation records if later authorized.
- [x] Strict zero-shot must not fit on Target features, labels, batch statistics, thresholds or calibration transforms.
- [x] Local Target holdout has been reused; do not use it for iterative model selection.

### Class labels, sensors and Pack identity
- [x] Seven classes including air.
- [x] `Analyte_i` suffixes are Pack-local; same suffix can denote different chemicals in different Packs.
- [!] No Pack × Analyte → actual substance crosswalk. No cross-Pack pooling of `Analyte_i`.
- [~] Pack pair/timestamp synchronization information exists, but exact physical experiment-ID → sensor A/B mapping and p1/p2/p3 aliases remain unresolved.
- [x] A→B and B→A must be reported separately.

### Q40 temperature and service eligibility
- [x] Semantic rule: only informative V-shaped cooling/heating sweeps are eligible.
- [x] Exclude gas replacement/displacement, purge/gas-change transitions, service holds near 300 °C, short loops such as 390→295→300→390 and unstable/non-stabilized transitions.
- [x] Ordinary monotonic V-sweep crossings near 300 °C remain eligible; do not remove a whole fixed temperature band.
- [x] ~175 °C is a described setpoint, not a universal minimum; do not impose a universal 175/200 °C cutoff.
- [!] No exact timestamp boundaries or real raw-file-bound positive/negative event annotations exist.
- [!] PT-005 295–305 °C / 2.5 s is an engineering setting, not an organizer-approved threshold or proof of Q40 compliance.
- [x] W0048 validates caller-supplied annotations/thermal structure; it does not detect gas exchange from temperature alone.
- [x] W0049 checks consistency between reviewers; it does not authenticate identities or prove event truth.
- [ ] Obtain timestamp-bounded positive/negative event examples with raw CSV SHA-256, Pack/sensor/measurement/phase identity, independent reviews and adjudication.
- [ ] Validate across all Packs and both sensor sides, including ordinary 300 °C crossings that must remain eligible.

### W0051 oral operational clarifications — preserve as provisional
- [~] BME688 humidity/environment fields are optional; may be absent, zero-filled or unreliable. Fallback required. Constant humidity within cycle is only an oral approximation.
- [~] Pack_2/Pack_3 duplicate rows: organizer suggested removing duplicate Timestamp rows while retaining singleton records. Conflicting duplicate-value handling remains unspecified.
- [~] ADC sentinel 10,400,000 Ω is invalid/unmeasured, not a physical resistance. Do not feed it as an ordinary value. Verify source/wording before changing baseline.
- [~] Sensor temperature ceilings may differ (~370 vs ~390–395 °C); paired comparisons should use common overlapping support and must not extrapolate. Exact resampling/anti-aliasing rule not specified.
- [~] 2–3 day temporal drift attributed orally to sensor material relaxation/annealing; temporal splits allowed, exact test period unknown.
- [~] Common preprocessing/model policy across Packs preferred; individual damaged-file exclusion needs objective evidence and audit trail.
- [~] Concentration may vary slightly across repeats; purge and post-air signals are not necessarily interchangeable.
- [~] Test size “around 100+” is an estimate, not guaranteed. Class/repeat coverage and final notebook interface remain unclear.

### Scoring, environment and submission
- [!] Q43/Q55/Q57: official BA1/BA2 aggregation, Pack/direction weighting, scored regime and calibration rules remain unresolved.
- [x] Written Regulation takes precedence over early verbal statements: local execution; no external cloud/VM/Kaggle/Colab for competition training/evaluation.
- [x] Formal environment recorded in project docs: Windows 10–11 or Ubuntu 22.04+, Python >=3.11, x64, RAM <=32 GB.
- [ ] Final submission package, independent evaluation report, pinned requirements, reproducible commands, weights/retraining path and presentation/PDF not signed off.

## 6. W0036 — global research hold (highest priority)

**Until every required gate is explicitly reviewed and passed, do not perform data-dependent work or make competition-performance claims.**

Prohibited:
- real-data preprocessing or cache build/rebuild;
- raw Source/Target CSV access for new analysis;
- Source/Target training or inference;
- Target access, target calibration, adaptation, transform fitting or target-statistic fitting;
- Source OOF or new model-selection diagnostics;
- new experiment IDs/runs, including EXP-029;
- modifying PT-004/PT-005 production behaviour or promoting W0047 builder;
- using the reused local Target holdout for repeated selection;
- cross-Pack `Analyte_i` pooling;
- changing thresholds or gates after seeing results.

Allowed, subject to the existing repository rules:
- documentation/provenance reconciliation;
- read-only review of organizer sources already available in the repository; no further recording or written clarification is being requested;
- read-only review of existing code/reports without opening raw data, caches, labels, predictions or other prohibited artifacts;
- designing one decision-driven recovery candidate without running it;
- preserve/describe existing synthetic-only engineering results; do not expand synthetic implementation without an explicit new allowance.

### Eight approval gates for any future experiment (from W0036 strategy reset)

1. [ ] **Decision question:** one concrete decision the result will settle; if either outcome leads to the same action, do not run it.
2. [ ] **Mechanism:** falsifiable physical/statistical explanation and why the intervention should change the outcome.
3. [ ] **Evidence and novelty:** inventory existing code/reports/tests/cache aggregates; prove the question is unanswered; no repeat of EXP-025–028 or PT-005 cache rebuild without material fingerprinted reason.
4. [ ] **Protocol eligibility:** resolve relevant organizer constraints or prove the study is source-only and cannot be mistaken for an eligible Target method; no prohibited service zones, class pooling or unauthorized adaptation.
5. [ ] **Validation path:** define independent unit, folds, seeds, baselines, primary metric, per-class/Pack/direction guardrails and genuinely independent final evaluation source.
6. [ ] **Preregistered decision gates:** set GO/NO-GO thresholds and failure handling before execution; never lower gates after seeing results.
7. [ ] **Resource budget:** bounded smoke/preflight, measured runtime estimate, cache reuse, checkpoint/resume and explicit stop condition.
8. [ ] **Expected KPI relevance:** explain how the metric could translate into Target BACC and what would falsify that link; Source BACC is not Target progress.

### Четыре обязательных W0036 hold-gates

- [!] **H1 — Q40:** timestamp-bounded positive/negative event annotations with credible provenance, independent review/adjudication and cross-Pack/both-sensor validation.
- [!] **H2 — independent Target evaluation:** organizer-authorized access/interface and genuinely independent evaluation cohort; reused local holdout is not sufficient.
- [!] **H3 — complete preregistration:** folds/cohort/seeds/uncertainty/guardrails/failure handling/selection rules and declared Target-information regime.
- [!] **H4 — measured compute budget:** actual builder/fit runtime and local hardware budget for the approved candidate.

### Related protocol blockers (separate from the four W0036 hold-gates)

- [!] **R1 — scoring/official regime:** BA1/BA2 and official zero-shot/adaptation/calibration scoring rules remain unresolved.
- [!] **R2 — ontology/hardware:** Pack-local chemical mapping and physical sensor A/B / p1-p2-p3 mapping unresolved.
- [x] **R3 — W0051 communication status:** владелец подтвердил, что других ответов сейчас нет; дальнейший запрос записи/письменного ответа не планируется. Само содержание остаётся oral/ASR, не формальной поправкой.
- [~] **R4 — data contract:** duplicate Timestamp conflict handling, ADC sentinel, common temperature support and file-exclusion policy need versioned decisions after the hold is lifted.

## 7. Current model and metric interpretation

- [x] M0/PT-004/P8 remain the unchanged legacy/production reference path.
- [x] M23 remains frozen, unimplemented and untrained; do not start M24+ pooled experiments.
- [x] W0047 phase-residual candidate is isolated and synthetic-only; not wired into M0/PT-004/P8.
- [!] W0047 inference API accepts plain phase tensors and does not enforce Q40 eligibility; do not use for Target. Future inference must require an aggregate three-phase Q40 attestation and mask digest.
- [~] Reusable Q40 foundations already exist: per-phase schema, exact Timestamp mapping, V-sweep validation, dual-review comparison and adjudication. W0056 found the aggregate wrapper must still enforce reviewed/complete flags, full coverage/no overlaps and decision=resolved; real reviewer authority is not authenticated by ID strings.
- [!] W0047 raw CSV builder accepts arbitrary path/Pack and is not bound to SourcePlan/file task/raw-file SHA-256. W0056 confirmed SourceTrainPlan itself holds IDs/labels only; existing PT-005 task/path/hash/fingerprint helpers can be reused without reusing its cache.
- [!] W0047 checkpoint lacks source cohort/manifest hash, outer fold/direction, builder/code/config fingerprint and Q40 annotation/adjudication provenance.
- [!] W0047 optional Source validation currently requires all seven classes; compatibility with every Pack/date inner split must be resolved before preregistration freeze.
- [!] W0047 candidate builder/fit runtime and peak RAM are unmeasured; 2.896× input-width ratio is analytical only.
- [x] Historical EXP-025–028 are completed diagnostics; do not repeat them.
- [!] Historical local Target metrics are reused-holdout research references, not independent competition scores.
- [!] No valid independent Target BACC 0.80 or 0.90 has been established.
- [ ] After W0036 release only: one preregistered candidate, one authorized independent evaluation, uncertainty and worst-case Pack/direction/class reporting.

## 8. Git, local worktrees and artifact protection

- [x] Active local worktree identified: `sber-hakaton-w0047`, branch `research/w0050-shared-organizer-qa-provenance-20261228`, HEAD `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`.
- [!] W0047–W0062 changes are local and uncommitted. Do not stage, commit, push, create PR or merge without explicit owner instruction.
- [!] Preserve every existing untracked artifact and local modification; never use `git add .`, `git add -A`, cleanup or mass deletion.
- [!] W0044 worktree also has local modified docs and a deleted `1234.webm`; do not touch.
- [!] Original clone contains thousands of untracked reports/artifacts and is behind origin; do not use it as the active workspace.
- [x] The attempted full extra worktree checkout failed due insufficient disk space; only the newly created failed directory was removed. Original clone and existing worktrees were not modified by that attempt.
- [x] PR #8 and #9 remain existing open/unmerged items per current local handoff.
- [x] PR #12 was opened by mistake from stale main-based W0032 docs and then closed unmerged after discovering W0051. Do not merge it.
- [ ] Before any future Git operation: inspect branch, HEAD, upstream, status, PR base/head, exact changed paths and disk capacity.

## 9. Текущий статус W0062 и следующий шаг

**W0062 завершена: проведена статическая сверка W0061 с mission, P6 submission requirements, W0052 и действующими проектными инструкциями. Исправлены документальные неточности по provenance air-recall порога и составу submission package; W0036 остаётся активным.**

- [x] Создан `docs/W0057_PHASE_RESIDUAL_TYPED_PIPELINE_INTEGRATION_BLUEPRINT_2026-12-28.md`; создан read-only review `docs/W0058_W0052_PREREGISTRATION_CONSISTENCY_REVIEW_2026-12-28.md`.
- [x] Разделены два пути: Source — через SourceTrainPlan + A/B file task; Target — только через отдельно авторизованный evaluation interface, не через SourcePlan.
- [x] Зафиксирована последовательность: freeze run contract → Source tasks → три Q40 phase bundles → dual review/adjudication → exact combined mask digest → phase-residual builder → eligible sample → Source-only fit/checkpoint → per-file Target inference.
- [x] Добавлены ограничения W0052: grouped A/B/repeats; local Pack_3=1,025 is not official 1,024; 12 Pack/date folds × 2 directions × 3 seeds is conditional template; eight Pack×direction contexts; Pack-local ontology; W0052 GO gates; one-shot independent Target after Source GO/authorization.
- [x] Определены immutable typed objects, границы валидации, hard-fail причины и audit provenance.
- [x] Сохранено требование идентичного cohort/mask для candidate и PT-005 control; PT-005 cache/tensors не переиспользуются.
- [!] H1/H2/H4 остаются blocked; H3 partial. W0057/W0058/W0059 не закрывают W0036 gates и не разрешают реализацию.
- [x] W0057–W0059 — документация. Код и тесты не запускались; реальные данные, манифесты, кэши, метки, аннотации, checkpoint, predictions, Source OOF, training, inference, Target, BACC и compute pilot не использовались.
- [x] Дополнительных ответов организаторов нет; W0051 остаётся oral/ASR, дальнейший запрос записи/ответа не планируется.
- [x] Следующая итерация W0060 завершена: создан реестр подтверждённых и неизвестных полей preregistration.
- [x] Следующая итерация W0061 завершена: создан Freeze Checklist с зависимостями и STOP-критериями.
- [x] W0062 завершена: статически сверены W0061, W0052, W0045 и P6 submission requirements; уточнён статус air-recall draft 0.03, исправлена формулировка PDF 1–3 слайда, добавлены архив/Markdown report/license requirements. См. `docs/W0062_STATIC_AUDIT_FREEZE_CHECKLIST_2026-12-28.md`.

**Единственный следующий шаг:** W0063 — проверить согласованность актуальных верхних snapshot-инструкций (`AGENTS.md`, `COMPETITION_MISSION.md`, `PROJECT_CONTEXT.md`, `WORK_PLAN_PYTORCH_ONLY.md`, `PROJECT_STATUS.md`, `CHATGPT_HANDOFF.md`) после W0062; без данных, тестов и изменения кода.

---

## 10. Протокол для каждого следующего чата

1. Прочитать `AGENTS.md`.
2. Прочитать этот `docs/MASTER_PROJECT_CHECKLIST.md`.
3. Прочитать первые актуальные snapshots `docs/PROJECT_STATUS.md`, `docs/CHATGPT_HANDOFF.md`, `docs/WORK_PLAN_PYTORCH_ONLY.md`.
4. Сверить актуальный локальный worktree/branch/HEAD/status; не предполагать, что GitHub main совпадает с локальной W0050 веткой.
5. Прочитать исходный документ конкретной текущей задачи и только относящиеся к ней файлы.
6. Перед любой работой проверить W0036: разрешён ли именно этот тип действия.
7. В конце итерации записать: W-ID, цель, что проверено/изменено, точные тесты (или not run), что не делалось, статус gates, один следующий шаг.
8. Не объявлять тесты/эксперименты выполненными без фактического лога.
9. Не задавать повторно уже закрытые широкие вопросы организаторам; задавать только узкие вопросы, которые действительно остаются открытыми.
10. Никогда не терять provenance: official written rule ≠ shared Q&A ≠ oral ASR ≠ project interpretation.


## W0060 — реестр подтверждённых и нерешённых полей предрегистрации (28.12.2026)

- [x] Создано docs/W0060_PREREGISTRATION_CONFIRMED_VS_UNKNOWN_REGISTER_2026-12-28.md.
- [x] Поля разделены на четыре класса: письменное подтверждение, устное уточнение W0051, проектное исследовательское решение, неизвестное значение.
- [x] Зафиксировано, что новых ответов организаторов нет; повторно запрашивать запись/ответы не нужно.
- [x] Сохранено различие между локальной Pack_3 cohort 1,025 paired IDs и официальным core 1,024; не выбрасывать спорный ID без решения.
- [x] Исторический EXP-025 fold template (P1=3/P2=2/P3=4/P4=3), два направления, три seed и 8 reporting contexts помечены как исследовательский шаблон, не официальная схема.
- [x] Черновые W0052 GO-пороги (+0.03 mean BACC, минимум 6/8 contexts, нижняя граница −0.03, air-recall guardrail) явно не названы официальным проходным минимумом.
- [x] Вынесены нерешённые cohort/folds/seeds, uncertainty estimator, air-recall threshold, BA1/BA2, Target interface/cohort, compute cap, Q40 governance, physical A/B map, chemical crosswalk и data contract.
- [x] W0036 hold и запреты на Source OOF/Target/эксперименты/compute pilot сохранены.
- [ ] H1: реальные независимые Q40 annotations, adjudication и cross-Pack/both-sensor validation.
- [ ] H2: авторизованная независимая Target cohort и интерфейс.
- [ ] H3: полный preregistration freeze — cohort/folds/seeds/uncertainty/guardrails/scoring/failure policy.
- [ ] H4: измеренный compute budget после разрешения.
- [ ] R1: официальная BA1/BA2 формула и scored information regime.
- [ ] R2: физическая карта A/B/p1-p2-p3 и cross-Pack chemical crosswalk.
- [ ] R4: duplicate Timestamp conflicts, temperature grid/resampling и auditable file-exclusion policy.
- [ ] P6: финальный reproducibility/submission package.

**W0060 scope:** documentation only. No code/tests/data/manifests/cache/labels/annotations/checkpoints/predictions/Source OOF/training/inference/Target/BACC/compute pilot/experiment accessed or run. No Git staging/commit/push/PR/merge.

**Next:** W0061 — static completeness audit of W0060 against W0052/W0055/W0057 and a preregistration freeze checklist with dependencies and stop conditions.


## W0061 — preregistration freeze checklist (28.12.2026)

- [x] Создано docs/W0061_PREREGISTRATION_FREEZE_CHECKLIST_2026-12-28.md.
- [x] Неизвестные W0060 преобразованы в 15 freeze-блоков F00–F14 с зависимостями.
- [x] Для каждого блока записаны PASS/STOP criteria и текущий статус.
- [x] Разделены авторизация, Source OOF и независимая Target evaluation; Target gate не подменяет Source readiness.
- [x] Добавлена STOP matrix для identity/hash/Q40/leakage/parity/zero-shot/compute/Target checkpoint violations.
- [x] Зафиксирован H4 governance deadlock: compute pilot запрещён W0036, а H4 требует измерений; нужен отдельный разрешённый bounded pilot либо применимые заранее существующие измерения.
- [x] Выявлена документационная неоднозначность air-recall: W0045 worklog содержит ≤0.03, поздние W0052/W0058/W0060 отмечают численный предел как unresolved. Значение не считается frozen до reconciliation.
- [ ] H1: реальные независимые Q40 annotations, adjudication и cross-Pack/both-sensor validation.
- [ ] H2: авторизованная независимая Target cohort/interface и официальный information regime.
- [ ] H3: frozen identity/cohort/data contract/folds/seeds/scoring/uncertainty/air-recall threshold/failure policy.
- [ ] H4: разрешённое измерение compute и matched candidate/control cap.
- [ ] R1: BA1/BA2, calibration selection/exclusion и scoring regime.
- [ ] R2: физическая карта A/B/p1-p2-p3 и cross-Pack chemical crosswalk.
- [ ] R4: duplicate Timestamp conflicts, temperature grid/resampling и auditable exclusion policy.
- [ ] P6: clean-environment reproducibility и submission package.

**W0061 scope:** documentation only. No code/config/schema/tests/runtime changes; no raw data/cache/labels/annotations/predictions/checkpoints accessed; no preprocessing/Source OOF/training/inference/Target/BACC/compute pilot/experiment. No W0036 gate passed. No organizer request. No staging/commit/push/PR/merge.

**Next:** W0062 — static audit of the freeze checklist against existing project instructions and submission requirements; reconcile only documentary wording/ownership conflicts, no data access or tests.

---

## W0076 — BACC audit, feasibility decision and Phase-Residual Stage-3 adapters (28.12.2026)

- [x] Проведён аудит M13–M22, EXP-025–EXP-028, W0036–W0075 и текущих модулей; полный отчёт: `docs/W0076_BACC_AUDIT_AND_PHASE_RESIDUAL_ADAPTATION_2026-12-28.md`.
- [x] Зафиксирован лучший исторический local Target reference: **M18 BACC 0.406282 / Macro-F1 0.365621**; M20 0.404075 и M22 0.403021 его не улучшили; M21 не прошёл Source gate.
- [x] Зафиксировано, что M18 — historical research reference, а не валидная финальная модель: Q58 pooled-label mismatch (M13 снимает `Pack::`), Q40 не доказан, локальный Target holdout переиспользован; PT-005 cross BACC 0.281841, same-sensor 0.487901.
- [x] Проверены MLP, CNN, physical features, phase residual, CORAL, MMD, DANN, paired contrastive, few-shot, ensemble; составлен рейтинг по ожидаемому BACC и стоимости.
- [x] Реализованы Stage-3 адаптеры для Phase-Residual: `src/torch_native/phase_residual_adaptation.py` (CORAL/MMD/DANN + synchronized-pair InfoNCE; target labels отсутствуют в API; Source-TRAIN normalizer; overlap/ID validation).
- [x] Добавлены синтетические тесты: `tests/torch_native/test_phase_residual_adaptation.py`; **6/6 passed**, `py_compile` PASS.
- [ ] Реальный Source OOF / Phase-Residual training / Target evaluation: **не выполнялись** (W0036 hold, нет явного owner override, Q40/Target gates не закрыты).
- [ ] Primary KPI 0.80 и stretch 0.90: **NO-GO по имеющимся доказательствам**; новых BACC claims нет.
- [x] Production/preprocessing/models/исторические артефакты не изменялись; новые файлы не закоммичены.

**W0076 next:** получить явное решение владельца по bounded W0036 experiment; при одобрении — Pack-local Phase-Residual M0 vs CORAL/MMD/DANN Source-only pilot на Pack_3 (1,025 IDs) с Q40-valid masks; без одобрения M18 остаётся historical reference, 0.80 не заявлять.


## W0077 — static Q40 executable-protocol audit (28.12.2026)

- [x] Проверен W0074 `src/torch_native/q40_protocol.py`: сегментные peak→minimum→next-peak маски, service-zone exclusion across modalities, независимая channel-validity mask, три семантических сегмента.
- [x] Проверены W0048/W0049 timestamp-bound annotation, dual-review и adjudication primitives; подтверждено, что это отдельный слой от W0074.
- [x] Зафиксированы ограничения: extrema indices и service masks поступают от caller; модуль не доказывает правильность экстремумов/масок, не связан с raw-file hash/Timestamp/review provenance и не выдаёт aggregate attestation/digest.
- [x] Сверено W0073 с W0043/W0047: `purge` = pre-air reference, `air` = post-air reference; `analyte - mean(purge, air)` соответствует mean(two air sweeps). Формула не требует изменения; остаются alignment/provenance gates.
- [x] Уточнено W0056: unanimous path в W0049 уже учитывает reviewed+complete через mapper; adjudication path всё ещё требует внешней проверки source flags, resolved decision и полноты final annotation.
- [x] Создан отчёт `docs/W0077_Q40_EXECUTABLE_PROTOCOL_STATIC_AUDIT_2026-12-28.md`; добавлен addendum в Q40 contract.
- [ ] H1/Q40: timestamp-bounded positive/negative real annotations with credible provenance, dual review/adjudication, reviewer authority and cross-Pack/both-sensor validation.
- [ ] Aggregate three-phase attestation: exact file identity, all phase/review/adjudication hashes, per-channel masks, policy version and canonical digest.
- [x] Phase-reference wording reconciled: W0043/W0047 map purge=pre-air and air=post-air; averaged-air formula matches W0073. No formula change needed.
- [ ] H2 independent Target cohort/interface; H3 complete preregistration; H4 authorized measured compute budget remain open.
- [x] W0077 scope: documentation-only. No code/tests executed or changed; no raw data/annotations/cache/labels/predictions/Source OOF/training/inference/Target/calibration/BACC/compute pilot accessed or run. Production and model defaults unchanged.
- [x] W0036 hold retained; no owner override inferred from this task.

**Next:** obtain explicit bounded W0036 authorization and an approved real annotation process before integrating/validating the aggregate three-phase attestation against real timestamp-bound evidence.


## W0078 — Q40 aggregate attestation implementation (28.12.2026)

**Что реально реализовано (synthetic/software):**
- [x] `src/torch_native/q40_attestation.py`: единый aggregate attestation для ровно `purge`/`analyte`/`air`, file identity (Pack/measurement/sensor/raw relative path/raw SHA-256/combined Timestamp digest/versions), типизированные `Q40FileIdentity`, `Q40ReviewEvidence`, `Q40PhaseInput`, `Q40PhaseAttestation`, `Q40AggregateAttestation`, `Q40EligibilityResult`, `Q40EligiblePhaseResidualSample`.
- [x] Переиспользованы W0048/W0049 (`Q40AnnotationSet`, timestamp mapper, `compare_q40_annotation_sets`, `validate_q40_adjudication_record`, canonical annotation/adjudication hashes) и W0074 (`build_v_sweep_mask`, service exclusion, channel validity semantics, no 200 °C cutoff).
- [x] Два независимых reviewer (разные ID, reviewed+complete, full coverage, no overlaps) или adjudication (resolved, третий adjudicator, source hash binding, reviewed/complete final, no ambiguous); external governance registry reference required; path traversal/root checks.
- [x] V-sweep/annotation/extrema binding; service mask must exclude annotated exclusions and not overlap valid informative area; ADC-censored MOX masked per channel без удаления температурной позиции; BME688_H optional; common temperature grid required (no interpolation).
- [x] Deterministic canonical aggregate digest (identity, phase annotation/review/adjudication hashes, mask/channel/grid digests, policy/validator/schema/feature-contract versions, governance digest); verify/check/digest APIs.
- [x] Opt-in Phase-Residual boundary: `build_q40_eligible_phase_residual_sample(...)`; legacy `phase_residual_builder` не изменён; `target_feature_eligible` всегда False; `Q40_POLICY_VALIDATED` не эмитится.
- [x] Документ: `docs/W0078_Q40_AGGREGATE_ATTESTATION_IMPLEMENTATION_2026-12-28.md`; обновлены Q40 contract, worklog, status/handoff.

**Что доказано synthetic tests:**
- [x] `tests/torch_native/test_q40_attestation.py`: **28/28 tests passed**; Q40 focused suite (protocol/eligibility/annotation review/IO/attestation): **96/96 passed**; `py_compile` PASS. Покрыты все 28 обязательных сценариев, включая unanimous/adjudicated paths, missing/duplicate phase, raw/Timestamp mismatch, coverage gaps, reviewer/adjudicator collisions, reviewed/complete flags, unresolved adjudication, bad hashes, service overlap/leakage, ADC sentinel with preserved temperature, missing BME, invalid extrema, grid mismatch, digest sensitivity, foreign Pack/sensor, path traversal, policy version, foreign attestation reuse.
- [x] Additional synthetic coverage: phase order, no eligible support, unauthorized reviewer, channel tamper, rederivation mismatch, opt-in boundary, legacy builder still Q40_UNVERIFIED, tampered digest/phase.

**Что требует real annotations / внешних evidence (НЕ закрыто):**
- [ ] H1/Q40 real-data validity: реальные timestamp-bounded positive/negative Q40 annotations, независимые human reviews, adjudication, реальный governance registry/authority, покрытие всех Packs и обоих sensor sides.
- [ ] Q40 executable real event mask validation; synthetic PASS не является real-data Q40 proof.
- [ ] Real attestation на real measurement; external authority/registry не аутентифицируется строками ID.
- [ ] H2 независимая Target cohort/interface; H3 полная preregistration; H4 измеренный compute budget; R1/R2/R4 open.
- [ ] Owner authorization for real-data access/run; W0036 hold remains; no real CSV/Target/model run/BACC.

**W0078 next:** при явном owner authorization — сначала собрать/проверить реальный timestamp-bound annotation/governance package (два ревьюера, adjudication, registry) и прогнать aggregate attestation validator; только после H1 evidence review рассматривать Phase-Residual training/Target. Без authorization сохранять Q40/H1 OPEN и `target_feature_eligible=False`.


## W0095 — scoring/reporting contract update (29.12.2026)

- [x] W0095: official top-level formula fixed as T = 100 × (BA1 + BA2); BA1 = source sensor and BA2 = other sensor per official wording; score scale 0–200.
- [!] R1 exact Pack/direction aggregation, same-sensor score role, mode-level scoring and exact calibration accounting remain OPEN / UNKNOWN. Do not invent.
- [x] Official evaluation boundary per W0075: one Pack; no cross-Pack synchronized-pair table in official path absent new written approval.
- [x] Remaining files processed independently, one file at a time; no joint Target batch statistics.
- [x] Reporting contract: preserve Pack × direction × seven Pack-local classes, support/recall/precision/confusion matrices; same-sensor diagnostics separate.
- [x] Any eight-context or equal-Pack summary is INTERNAL / RESEARCH-ONLY / PROVISIONAL, never official BA1/BA2/T.
- [x] Strict zero-shot, Source-DG, non-strict both-Source, UDA, few-shot and synchronized-pair calibration remain separate information regimes.
- [!] H1/Q40 real evidence OPEN; R2 physical A/B/channel crosswalk UNKNOWN; cross-Pack chemistry UNKNOWN; W0036 ACTIVE/HOLD; H2 OPEN; H3 OPEN; H4 PARTIAL.
- [x] No data, predictions, Target, training, inference, calibration, preprocessing, cache, tests or Git mutation in W0095.
- **Report:** docs/W0095_OFFICIAL_SCORING_AND_REPORTING_CONTRACT_2026-12-29.md.
- **Next:** W0096 read-only audit of existing scoring/report labels for accidental official BA1/BA2 claims.

- [~] Q112 partial scoring clue retained: seven-class macro BA per Pack, then average across four Packs. Exact source/scope and mapping to BA1/BA2 and both transfer directions still require verification; do not close R1 from this alone.

## W0097 — strict seven-class metric contract (29.12.2026)

- [x] Подтверждена M40 denominator inconsistency: scripts/team6_m40_ensembles.py:63,72,74-75 вызывает sklearn BACC без фиксированного семиклассового labels; отсутствующий true class может исчезнуть из знаменателя.
- [x] Добавлен future-only src/torch_native/strict_seven_class_metrics.py: Pack-local canonical order, обязательные Pack/direction, explicit INVALID при нулевом support/неверном порядке/чужих labels, support + confusion matrix + per-class recall.
- [x] Добавлены strict metric tests; результат целевого запуска зафиксирован в docs/W0097_STRICT_SEVEN_CLASS_METRIC_CONTRACT_2026-12-29.md.
- [ ] Legacy M40 migration не выполнялась: изменение summarize поменяло бы семантику повторных M40 расчётов. Нужен отдельный versioned strict output path; исторические артефакты не трогать.
- [ ] R1 остаётся PARTIAL; официальный BA1/BA2/T adapter не реализовывать.

**Следующий шаг:** отдельный M40 strict adapter с новыми именами/каталогом результатов, сохраняя legacy outputs без перезаписи.