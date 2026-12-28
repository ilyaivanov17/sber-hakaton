# Единый главный чек-лист проекта MOX — W0032

**Дата актуализации:** 28.12.2026  
**Репозиторий:** https://github.com/ilyaivanov17/sber-hakaton  
**Ветка фиксации:** `docs/master-checklist-w0032` (документационный PR; код и production-настройки не менялись).  
**Главный принцип:** этот файл — единая контрольная точка. Перед каждой новой итерацией сначала читать его, затем `AGENTS.md`, `docs/COMPETITION_MISSION.md`, `docs/PROJECT_STATUS.md`, актуальный worklog и соответствующие исходники. Старые «следующие шаги» внутри исторических записей не переопределяют этот чек-лист.

Обозначения: [x] подтверждено документами/кодом/проверкой; [~] частично сделано или требует повторной проверки; [ ] не сделано; [!] блокер/несоответствие.

---

## 1. Цель и критерии готовности

- [x] Конкурсная задача сформулирована как перенос классификации MOX между двумя сенсорами.
- [x] Семь классов внутри каждого Pack: `air`, `Analyte_1` … `Analyte_6`.
- [x] Оба направления переноса обязательны: A→B и B→A.
- [x] Основной reference-режим — strict zero-shot: обучение/нормализация только по Source TRAIN; Target не участвует в fit.
- [x] Same-sensor A→A/B→B используются только как диагностические контроли.
- [ ] Достичь конкурентного и устойчивого Target BACC; исторический ориентир проекта 0.80, stretch 0.90 пока не достигнут.
- [ ] Подтвердить устойчивость по каждому Pack, направлению и всем классам, а не только средним значением.
- [ ] Подготовить воспроизводимый локальный offline train/inference package и финальную презентацию/отчёт.
- [x] Q120: фиксированного проходного минимума нет; оценка используется для ранжирования.
- [x] Q121: важны все классы и устойчивость при разумном минимуме калибровки.

## 2. Непереступаемые правила организаторов

### Данные, метки и разбиения
- [x] Все 7 классов должны учитываться; `air` — полноценный класс.
- [x] Analyte suffixes являются Pack-local: одинаковый индекс внутри Pack согласован для двух чипов, но между Pack может означать другое вещество.
- [!] Не объединять классы разных Pack и не делать cross-Pack pooled training без реальной химической карты.
- [x] A→B и B→A оцениваются отдельно.
- [x] Калибровочные примеры исключаются из BA.
- [x] Непарные Source-файлы могут использоваться для Source-only обучения; непарные файлы не являются paired transfer evaluation.
- [x] Официальный Pack-k сценарий не должен калиброваться по синхронным парам других Pack (Q84).
- [x] Экспериментальные пары/соответствие физических сенсоров не считать окончательно установленными без подтверждения.

### Target inference и калибровка
- [x] Один Pack подаётся отдельно; калибровочная часть может быть предоставлена отдельно.
- [x] Каждый оставшийся Target-файл должен интерпретироваться независимо (Q117).
- [!] Запрещены общие mean/std и иные статистики по всем неразмеченным Target-файлам Pack для нормализации/адаптации.
- [x] Предпочтителен zero-shot; затем небольшой бюджет калибровки.
- [x] Около пяти синхронных пар — разумный вариант, если они покрывают air и 1–2 аналита; это не обязательный лимит и не официальный score.
- [x] Размеченная калибровка: преимущественно air + максимум 1–2 аналита; calibration IDs исключить из BA.
- [x] Все режимы (M0, unsupervised, few-shot, synchronized pairs) показывать раздельно, с числом файлов/меток/пар.
- [!] Режим M2 в текущем API считает target statistics по всему переданному батчу; нельзя подавать туда все evaluation-файлы одного Pack как один общий batch. До отдельной per-file обёртки M2 не использовать в официальном Q117-пути.
- [~] M3 использует только выделенные calibration rows для статистик и исключает их из evaluation; ещё нужно проверить, что production caller не вычисляет общие статистики по evaluation-файлам.

### Температурные зоны и сигналы
- [x] Использовать полный информативный V-shaped sweep охлаждения/нагрева, включая температуры ниже 200 °C, если они входят в разрешённый V-участок.
- [x] Использовать все три measurement segments (purge/analyte/air) только внутри разрешённых V-участков.
- [x] Служебные зоны, подцикл около 390→295 °C, выдержку около 300 °C и газообменные переходы исключать из Target model/demo (Q40/Q116).
- [x] Организаторы не дадут точных Timestamp-границ; нужен воспроизводимый temperature-peak selector.
- [!] Наличие selector и synthetic tests само по себе не доказывает, что служебные точки исключены на реальных файлах.
- [x] Не использовать временную коррекцию дрейфа по Timestamp/дате.
- [x] Внешние environment-колонки-заглушки не использовать как реальные измерения.
- [x] BME688 optional; нули/пропуски считать отсутствием данных, модель обязана работать без BME.
- [!] Сопротивления около/выше 10.4 МОм исключать/маскировать как out-of-range, не клиппировать в искусственное валидное значение.
- [x] Дублированные Timestamp обрабатывать по закреплённому нормализатору; дубликаты строк удалять/разруливать по зафиксированной политике.
- [x] Пустые каналы сохранять в каноническом порядке и сопровождать validity masks.
- [x] Не делать глобальную временную коррекцию по дате/времени.

### Scoring и сдача
- [x] Q120: нет фиксированного проходного порога.
- [x] Q112: macro precision/recall aggregation — по 7 классам на Pack, затем среднее по четырём Pack.
- [!] Q43/Q55/Q57/Q119: официальная формула BA₁/BA₂, веса Pack/direction и scoring/calibration mode не закрыты.
- [x] Отчёты обязаны раскрывать per-Pack/per-direction/per-mode metrics и confusion matrices.
- [x] Offline/local execution; без внешних сервисов при обучении/проверке.
- [x] Официальное Положение: Windows 10–11 или Ubuntu 22.04+, Python >=3.11, x64, RAM до 32 GB; пользовательская локальная разработка ведётся только на Windows.
- [ ] Финальный чистый запуск, закреплённые requirements/seed/config, веса, README, PDF 1–3 слайда и расширенная презентация.
- [ ] Финальная проверка GitHub на отсутствие raw CSV, cache, sample-level predictions, приватных и локальных артефактов.
- [x] Дедлайн, зафиксированный в документах Положения: 11.01.2027, 23:59 МСК; перед отправкой сверить последнюю версию регламента.

## 3. Этапы проекта P1–P6

| Этап | Содержание | Статус | Что закрывает этап |
|---|---|---|---|
| P1 | Grouped phase segmentation | [x] DONE | Timestamp groups, phase/cycle segmentation, порядок фаз, тесты |
| P2 | End-to-end raw-to-feature preprocessing | [~] PARTIAL | PT-004 реконструкция и PT-005 pipeline/cache есть; Q40 service-zone compliance и ADC policy требуют исправления/аудита |
| P3 | 7-class paired dataset | [~] PARTIAL | manifests/sync A-B/source plans существуют; нужно финально подтвердить Pack-local labels и sensor identity |
| P4 | PyTorch baseline и оценка | [x] RESEARCH BASELINE DONE | source-only training/inference, checkpoints, leakage controls, EXP-025/026; качество переноса недостаточно |
| P5 | Final model selection and inference | [!] BLOCKED | Q40 selector, Q117 per-file contract, ADC mask, official scoring unresolved; M23 frozen |
| P6 | Submission package | [~] PARTIAL | P8 submission assets historically exist; финальный Q40-compliant package и presentation не подтверждены |

### P1 — сегментация
- [x] Timestamp grouping/normalization.
- [x] Continuous UserLabel phase blocks; gaps/unknown labels treated as boundaries.
- [x] Phase order/cycle consistency guards.
- [x] Synthetic tests and documented phase contract.

### P2 — preprocessing
- [x] PT-004 reconstructed pipeline exists separately.
- [x] PT-005 paired V-cycle selector exists separately from PT-004.
- [x] Feature contract: X [36,100], M_feature [2,17,100]; channel masks preserved.
- [x] Native cadence preserved; phase median timestamp delta used for filter sampling rate.
- [x] Full Source cache built and independently integrity-audited.
- [!] PT-005 selector currently chooses last high run before global trough and first high run after; requires real-trace audit proving selected bounds exclude service subcycles/transitions.
- [!] Service-band rule only rejects when contiguous 295–305 °C dwell exceeds 2.5 s; it does not explicitly mask the service band or prove all forbidden service intervals excluded.
- [!] Base PT-004 config sets `out_of_range_policy="clip"`; PT-005 inherits it. Out-of-range ADC points remain accepted after clipping. Must change PT-005 policy to exclusion/masking with tests; do not silently change PT-004 legacy behavior.
- [ ] Prove full permitted temperature support including <200 °C remains available after selection and masks.
- [ ] Audit three phase blocks on representative raw files across all four Packs and both sensors.
- [ ] Audit no forbidden service-zone contribution to any X or M_feature position.
- [ ] Verify missing/all-zero BME, empty channels, duplicate timestamps, ADC cap and corrupted files under final PT-005 contract.
- [ ] Freeze a new PT-005 fingerprint after approved changes; rebuild only affected cache entries and independently verify.

### P3 — paired dataset
- [x] Pack/sample manifests and synchronization infrastructure.
- [x] 7-class Source plan and both A/B file sides.
- [x] Pack-scoped class names used in current PT-005 Source workflow.
- [~] Reconcile historical Pack_3 one-ID cohort discrepancy before claiming every EXP-025/026 cohort identical.
- [ ] Confirm experiment ID → physical sensor A/B mapping.
- [ ] Validate official Pack-k workflow does not depend on other Packs or cross-Pack calibration.

### P4 — model and evaluation
- [x] PyTorch model/training/inference/checkpoint/metrics contracts.
- [x] Target-label access isolation tests and source-only fitting.
- [x] EXP-025 Source-only Pack-local date-held-out CV complete.
- [x] EXP-026 matched same-sensor control and paired integrity audit complete.
- [x] Historical M18/M20/M22 research comparisons documented.
- [!] Cross-sensor Source gap remains large; Source BACC is not Target BACC.
- [ ] Do not run broad model zoo; only one preregistered hypothesis after preprocessing/data blockers resolved.
- [ ] Recheck internal 5-pair T=147.5 vs 144.4 result across Pack/direction/repeats, report variance and worst case; do not call it official.
- [ ] Per-class recall, confusion and calibration burden stability on frozen, compliant splits.

### P5 — final model and inference
- [x] M0 strict zero-shot checkpoint inference exists.
- [x] P7 modes M0/M2/M3 exist as separate modes.
- [!] M2 batch statistics violate Q117 if the entire unlabeled evaluation pack is passed together.
- [~] M3 uses calibration-only statistics; validate production orchestration and per-file evaluation.
- [ ] Implement/verify one-file-at-a-time Target feature construction, preprocessing, normalization and prediction.
- [ ] Ensure target feature construction uses one file alone (no joint A/B temperature boundaries; no pack-wide stats).
- [ ] Verify both A→B and B→A with same code path and separate metadata.
- [ ] Ensure calibration IDs excluded from all BA calculations.
- [ ] Ensure prediction CSV includes sample ID, class, optional probabilities, mode, Pack, direction, preprocessing/model version and warnings; no labels.
- [ ] Test malformed, incomplete, low-support and all-missing optional channels with explicit uncertainty/error behavior.

### P6 — submission
- [x] Public GitHub repository, README and historical P8 scripts/notebook exist.
- [~] Historical CPU/offline smoke tests exist; Jupyter-kernel compatibility was not verified in the prior record.
- [ ] Re-run final clean Windows CPU/offline installation and smoke tests after code freeze.
- [ ] Confirm requirements pin Python/library versions and no runtime network dependency.
- [ ] Include final model weights/checkpoints and exact training configs/seeds.
- [ ] Include reproducible training and inference commands.
- [ ] Prepare final report: methods, per-Pack/direction metrics, confusion matrices, calibration budget, limitations, runtime.
- [ ] Prepare 1–3 page PDF and expanded final presentation.
- [ ] Audit public repository for prohibited/private artifacts.
- [ ] Verify deadline and submission procedure; create final immutable release/tag if appropriate.

## 4. Подтверждённые результаты — не переинтерпретировать

- [x] PT-005 cache: 5,736 raw files; 5,731 feature-ready; 5 rejected; 0 processing exceptions; integrity audit PASS; fingerprint `50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743`.
- [x] EXP-025 Source OOF: A→A 0.490973; B→B 0.504948; A→B 0.298496; B→A 0.264680; 12 date folds; 72 fits; independent OOF audit PASS.
- [x] EXP-026 paired Source comparison: same 0.487901 vs cross 0.283834; cross lower 71/72 pairs; 72 fits / 17,193 predictions; integrity PASS.
- [x] Historical M18 Target research: BACC 0.406282 / Macro-F1 0.365621. M20/M22 Target NO-GO. Not official score and not proof of Q40 compliance.
- [x] Internal five-pair result: T=147.5/200 vs 144.4/200 (+3.1), internal only, needs robustness replication.
- [x] Latest recorded full regression (25.12.2026): 431 collected, 421 executed, 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP. This was not rerun in W0032.

## 5. W0032 — static code audit findings

Scope: read-only review of `paired_vcycle.py`, PT-005/PT-004 configs, `pipeline.py`, `p7_inference.py`, `inference.py`, `adaptation_protocol.py` and relevant synthetic tests.

1. **PT-005 selector:** `select_paired_vcycle_bounds` smooths mean chip temperature, finds global trough, takes last high-temperature run before and first after it, then returns paired cooling/heating bounds. This is a plausible peak-anchored selector, but not a full proof of service-zone exclusion on real files.
2. **Service zone:** 295–305 °C is currently measured as a contiguous dwell diagnostic; selection is rejected only if dwell >2.5 s. There is no explicit per-row service-zone mask in this selector. A real-trace audit is mandatory.
3. **ADC:** `configs/pt004_provisional_pipeline.json` declares `out_of_range_policy="clip"` and `adc_max_ohm=10400000`. `_accepted_channel_values` accepts clipped out-of-range values. PT-005 inherits the base policy. This conflicts with organizer guidance to exclude/mask values at/above the ADC ceiling. **Do not edit PT-004 globally; create an explicit PT-005 override and tests.**
4. **Q117:** `p7_inference.run_mode_inference(mode="M2")` calls `target_batch_statistics` with every row in the provided `features` tensor. If this tensor contains all unlabeled Target files, the mode is transductive across the pack and is not Q117-compliant. M0 does not use target statistics. M3 derives stats from explicitly supplied calibration rows only, then applies them to evaluation features; production caller still needs review.
5. **Generic fold inference:** `run_transfer_inference` fits on Source TRAIN, then loads Target TEST and applies the Source normalizer. It does not fit Target-wide statistics, but it is a fold-level API, not proof of the final one-file operational wrapper.

**What was not done in W0032:** no raw CSV/cache was available for a fresh real-trace inspection in this tool context; no training, Target inference, cache rebuild, code modification or tests were run. The previously recorded 411-PASS full regression is historical evidence only.

## 6. Открытые blockers — порядок закрытия

- [!] **B1 / Q40/Q116:** prove exact PT-005 permitted V-cycle boundaries and exclusion of service subcycle/hold/gas transitions on representative real traces across Pack × sensor. Need inspect raw temperature and selected indices/diagnostics.
- [!] **B2 / Q115:** PT-005 must exclude/mask ADC saturation instead of clipping it; add isolated PT-005 policy and regression tests.
- [!] **B3 / Q117:** enforce per-file Target inference; disable/restrict M2 for multi-file evaluation batch; verify M0/M3 orchestration.
- [!] **B4 / Q58/Q104:** no real chemical mapping for Pack-local Analyte labels; no pooled cross-Pack training; M23 remains frozen, unimplemented and untrained.
- [!] **B5 / Q43/Q55/Q57/Q119:** official BA₁/BA₂ aggregation and official calibration scoring mode unresolved.
- [~] **B6:** physical experiment ID → sensor A/B mapping and final test selection semantics need confirmation.
- [~] **B7:** additional 13-class pack purpose/permission (Q73/Q59) not fully resolved; do not mix into official training by assumption.
- [~] **B8:** exact per-class minimum in test pack not confirmed (Q118); do not invent one.

## 7. Anti-repeat and safety rules

- Do not rerun the 5,736-file cache build or EXP-025/026 unless raw/config/code fingerprint changed or an integrity defect is found.
- Do not repeat the historical EXP-026 aggregates review unless a concrete question requires it; next priority is PT-005 compliance.
- Do not start M23/M24+ pooled training; Q58 remains unresolved.
- Do not access Target labels or use them for fit/model selection.
- Do not use M2 over all evaluation files in a Pack.
- Do not promote PT-005 to production until B1 and B2 close and full regression passes.
- Do not modify M0/PT-004/P8 defaults in an unrelated patch.
- Do not stage raw CSV, cache, checkpoints, sample-level predictions, local reports with IDs or secrets.
- Keep all changes on a feature branch; publish via PR; no direct push to main.
- At each iteration: state W-number, purpose, files changed, exact tests actually run, findings, checklist changes, blockers and exactly one next engineering step.

## 8. Единственный следующий инженерный шаг

**W0033: реализовать изолированную PT-005 ADC saturation exclusion policy (не меняя PT-004), добавить synthetic tests proving values at/above 10.4 MΩ are masked/not interpolated, then run focused preprocessing tests.** Перед кодом перечитать `PreprocessingSpec`, policy validation and current PT-005 tests. После этого отдельно вернуться к B1 real-trace service-zone audit. Не запускать обучение.
