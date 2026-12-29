# M43 — read-only reconciliation audit (2026-12-29)

**Статус:** read-only review завершён; новые эксперименты не запускались. M43 не подтверждает достижение 0.90. Все численные результаты ниже — исторические Source-side BACC diagnostics, если явно не указано иное; они не являются официальным Target score.

## 1. Объём и ограничения аудита

Проверены актуальные mission/guardrail-документы, W0081–W0092, Q40 contract, существующие отчёты M9.2/M9.4/M11/M27–M34/M42 и связанные summaries/scripts. Новые raw CSV и cache tensors не открывались; Target не открывался; обучение, inference, calibration, cache rebuild и тесты не запускались.

Работа выполнена одним исполнителем, без новых агентов. Использованы уже существующие артефакты и их отчёты.

**Git/среда на момент аудита:**
- Branch: `research/exp026-aggregate-review-20261226`.
- HEAD: `c3b1653`; upstream отстаёт на 46 коммитов.
- Worktree уже содержит 528 изменённых/неотслеживаемых записей; staged changes не обнаружены. Существующая модификация/удаление `1234.webm` сохранены.
- Python в `.venv_w0085`: 3.12.1.
- Свободно на C: около 93.3 GB.
- Никаких Git-операций, удаления, checkout, staging, commit или push не выполнялось.

## 2. M43-A — Hardware & Data Identity

**Результат: BLOCKED / UNKNOWN.**

Доступные проектные документы подтверждают логические обозначения Sensor A/B и Pack-local experiment cohorts, но не дают авторитетного физического crosswalk:
- физический experiment ID → sensor A/B;
- физическая идентичность устройства/платы;
- алиасы физических каналов p1/p2/p3;
- химический crosswalk для Pack-local Analyte_1…Analyte_6.

В COMPETITION_MISSION и W0046/Q58 эти пункты прямо остаются открытыми. Поэтому число независимых физических сенсорных доменов по имеющимся доказательствам установить нельзя. Нельзя считать четыре Pack четырьмя независимыми аппаратными доменами без физического подтверждения.

**Решение:** не запускать Multi-Sensor Domain Generalization, опираясь только на Pack labels. Для этого сначала нужен документированный hardware crosswalk; неизвестные значения остаются UNKNOWN.

## 3. M43-B — Physics / PT-005 diagnostics

**Результат: EXISTING EVIDENCE REVIEWED; Q40 остаётся OPEN / NOT PROVEN.**

Из уже выполненного Source-аудита `reports/team_data_20261229/DATA_SIGNAL_AUDIT_2026-12-29.md`:

1. **Pack_4 PT-004 support failure имеет установленную техническую причину.** При 50 ms cadence порог `|ΔT| > 0.2 °C` соответствует примерно 4 °C/s, тогда как при 100 ms в Pack_3 — 2 °C/s. Длинные плавные участки Pack_4 дробились на короткие фрагменты; трёхфазное температурное пересечение становилось пустым.
2. **Cadence sensitivity:** снижение порога до 0.05 °C восстановило common support у 137/137 проблемных A-записей без потери прежних A-ok записей в диагностике. PT-005 paired V-cycle восстановил 137/137 A и 18/18 B no-support записей; Pack_4 paired cohort вырос с 485 до 634. Один файл остался отвергнут из-за 7.6 s timestamp gap / segmentation-not-ready.
3. **PT-005 не является универсальной заменой PT-004.** В сравнении на общих когортах он улучшал Pack_4 support, но снижал M22 BACC в Pack_3 примерно на 0.026. Эффект builder зависит от Pack.
4. **ADC sentinel остаётся проблемой.** Значение около 10.4 MΩ трактуется в W0051 как invalid/unmeasured. В существующей PT-004 конфигурации значения выше лимита clipped и считаются поддержанными. В Pack_4 A почти все такие значения находятся ниже 200 °C; часть восстановленного PT-005 low-temperature support поэтому может быть цензурированным сигналом, а не физическим измерением.
5. **Q40 service zones не восстановлены из имеющейся разметки.** В raw scan нет event-level service/gas-replacement labels; температурные данные сами по себе не позволяют доказать, что все служебные интервалы исключены.
6. **Humidity leakage risk:** M24/E1 whole-phase humidity summaries включают служебные участки и потому не являются Q40-validated. M27/M34 используют отдельные V-sweep humidity features, что уменьшает этот риск, но само по себе не доказывает правильность реальных event boundaries.
7. Pack_4 использует практически только R1/R2; R11/R12 отсутствуют. BME688_H присутствует в Source-файлах, но доступность не равна доказанной физической пригодности.

**Решение:** PT-005 — полезная исследовательская реконструкция V-cycle, но `Q40_UNVERIFIED`. Нельзя объявлять её конкурсно допустимой до реальных timestamp-bounded annotations, независимого review/adjudication/governance и проверки по всем Pack и обеим сторонам.

## 4. M43-C — M9.4 One-Analyte Calibration

**Результат: VERIFIED NO-GO для проверенного протокола.**

M9.4 уже проверил Pack_2/Pack_4, оба направления, Analyte_1/Analyte_5, n=1/2/3/5/10, несколько disjoint nested draws и методы M3 target z-score, global/channel bias, affine и latent bias.

- Лучший средний прирост M3 для Analyte_1: +0.0095 при n=5 и +0.0107 при n=10 — ниже заранее заданного +0.02.
- Для Analyte_5 лучший результат при n=10 — около +0.0038.
- Нет стабильного улучшения по всем Pack/direction; положительное среднее Analyte_1 в основном создаётся Pack_2 B→A, тогда как Pack_2 A→B и обе стороны Pack_4 ухудшаются.
- Есть существенные потери per-class recall: прежде всего A5 и air; часть class cells падает более чем на 0.05.
- 95 split checks прошли: calibration/evaluation ID overlap = 0, evaluation — точное дополнение calibration subset. Однако Source checkpoint обучался на синхронных Source counterparts этих измерений по Q3; это не полностью sync-independent модель.

**Решение:** закрыть протестированную линию одноаналитных bias/scale/affine/latent corrections. Это не опровергает все few-shot методы, но не даёт оснований увеличивать n или перебирать другие аналиты без новой физической гипотезы.

## 5. M43-D — DS/PDS and calibration transfer

**Результат: NO-GO для проверенного cross-Pack PDS; target-specific PDS не опровергнут.**

M11 использовал пары из других Pack для построения локального PDS mapping на отложенный Pack:
- baseline M10 R1/R2 LDA: 0.2704;
- лучший phase PDS: 0.1541;
- shuffled-pair negative control: 0.1520;
- ни один из 8 Pack×direction contexts не улучшился;
- air recall при PDS b20 снизился примерно на 0.266, A5 — на 0.192 относительно M10 R1/R2 baseline.

Реальное соответствие пар не дало преимущества над shuffled control. Cross-Pack mapping в этой постановке закрыть как отрицательное направление.

**Важная граница:** M11 не тестировал классический target-specific DS/PDS, обучаемый на разрешённых calibration pairs именно нового сенсора. Поэтому M11 не является доказательством бесполезности любого target-specific PDS. Такой вариант — отдельный calibration regime, не strict zero-shot, и требует подтверждённого calibration protocol.

## 6. M43-E — Source-DG / FSEL / linear summaries

**Результат: несколько локальных сигналов есть; универсального подтверждённого улучшения нет.**

### M42 Source-DG / FSEL

M42 использовал метки одного Source-сенсора и неразмеченные данные противоположного Source-сенсора для выбора признаков/нормализации. Это Source-DG, а не strict single-sensor zero-shot.

- P1: FSEL50 .3011 против BASE .2628; SNORM_FSEL50 .3139.
- P2: FSEL100 .2784 против BASE .2383.
- P3: FSEL не улучшил BASE .3218.
- P4: exploratory FSEL200 .4416 против BASE .4137.
- Nested P4 FSEL/BASE/SNORM_FSEL: .4140; nested LDA feature/humidity selection: .4224. Поэтому .4416 не подтверждён nested validation.
- SNORM отдельно ухудшал результаты.

### M27 PyTorch shrinkage-LDA

Уже реализован PyTorch float64 shrinkage-LDA, который воспроизвёл sklearn LDA на 24/24 folds с идентичными predictions и нулевой разницей BACC.

С V-sweep-only humidity результаты:
- P1 .2359;
- P2 .1837;
- P3 .2052;
- P4 .3847.

Это полезный PyTorch-compatible linear baseline, но не универсальная модель: на P1–P3 он существенно уступает M22; P4 показывает локальный выигрыш. RawH4 comparator P4 .4110 использует all-row humidity summaries и не должен считаться Q40-safe.

### M28–M34

- M28: PT-005 fixed-30 M22 — P3 .3653, P4 .3120; на P4 это выше M24 selected .2479. Ранний stopping/inner-epoch selection давал underfit.
- M30: корректные M13 both-sensor Source augmentation результаты по всем Pack: P1 .4499, P2 .4694, P3 .5371, P4 .4609; equal-Pack .4793. Это **non-strict** режим: в fit входят размеченные Source-записи обоих сенсоров.
- M30/M31 M22 V-sweep результаты были признаны INVALID/WITHHELD из-за несовпадения порядка 14 humidity features с M18 schema. Их нельзя использовать.
- M31 даёт валидный M13 epoch-policy результат для P1/P2; M22 V-sweep остаётся withheld.
- M33: seed ensemble почти не помог P4; для P3 дал небольшой прирост .3653 → .3739, частично за счёт даты 10-19.
- M34 — наиболее сильный локальный Source-only результат: P4 both-sensor augmentation + V-sweep humidity + per-sensor normalization + sensor-balanced batching = **.6571** (A→B .6587, B→A .6556), против M29 both-sensor baseline .5932 и strict M22 fixed-30 .3120. V-sweep humidity как отдельный рычаг дал +.0446; per-sensor normalization +.0209; sensor-balanced batching +.0114. Это только Pack_4, 3 даты, 18 outer runs, без date-cluster CI. Протокол **non-strict**, поскольку размеченные данные обоих Source-сенсоров участвуют в fit. Все данные остаются `Q40_UNVERIFIED`.

**Решение:** M34 — сильнейший исследовательский кандидат в non-strict Source-augmentation ветке, но не zero-shot результат и не конкурсная метрика. Нужны отдельная preregistration, проверка правил использования обеих сторон Source, Q40 evidence и независимая Target evaluation. Не переносить P4 результат на остальные Pack.

## 7. M43-F — UDA / meta-learning / few-shot

**Результат: текущие проверенные UDA варианты закрыты; API и synthetic groundwork не равны рабочей конкурсной модели.**

M9.2:
- M2 calibration-only mean .1909;
- DANN .2273;
- Deep CORAL .1707;
- DANN nominally выше M2, но ухудшал оба B→A contexts и вызывал большие per-class drops (включая air/A3/A4/A5). Deep CORAL был хуже.
- Evaluation features не использовались для fit; unlabeled calibration set был отдельным, но даты calibration/evaluation перекрывались. Это не temporal validation.

M11 PDS cross-Pack — отрицательный результат, описан выше. MMD/InfoNCE и few-shot head имеют synthetic/API реализации, но это не доказывает улучшение на реальных Source/Target. M9.4 one-analyte pilot — NO-GO. Target adaptation/calibration остаются отдельными режимами и не могут быть названы strict zero-shot.

**Решение:** не продолжать DANN/CORAL в прежней конфигурации и не запускать архитектурный sweep. Любой UDA/few-shot эксперимент требует отдельного режима, явного calibration roster, disjoint evaluation и отдельного разрешения.

## 8. Сводное решение M43

| Направление | Статус | Вывод |
|---|---|---|
| A Hardware identity | BLOCKED / UNKNOWN | Физический crosswalk A/B и независимость устройств не доказаны |
| B Physics / PT-005 | PARTIAL | Root cause P4 support loss найден; Q40 real event mask не доказан |
| C M9.4 | VERIFIED NO-GO | One-analyte bias/scale/affine/latent не дали устойчивого выигрыша |
| D Cross-Pack PDS | VERIFIED NO-GO | PDS хуже baseline; shuffled control почти такой же |
| D Target-specific PDS | NOT TESTED | Не смешивать с M11 |
| E Source-DG/FSEL | EXPLORATORY | Локальные улучшения; nested/Pack generalization недостаточны |
| E M27–M34 | REPRODUCED/EXPLORATORY per existing reports | PyTorch LDA parity verified; M34 .6571 non-strict P4-only |
| F UDA/meta/few-shot | NO-GO / SYNTHETIC ONLY | DANN/CORAL не сохраняют классы; API не равен real-data gain |

## 9. Блокировки и следующий шаг

Текущие project guardrails сохраняют W0036 hold. W0091 фиксирует ранее полученную ограниченную авторизацию Source-only пилотов, и W0092/M25–M34 содержат уже выполненные исследования. Это не является безусловным разрешением на новые real-data runs. В рамках данного аудита новые эксперименты, preprocessing, cache, training, inference, Target и тесты не запускались.

Остаются:
1. H1/Q40: реальные timestamp-bounded positive/negative event annotations, независимый review, adjudication, governance и cross-Pack/both-sensor validation.
2. H2: независимый авторизованный Target evaluation path.
3. H3: frozen preregistration — cohort, folds, seeds, uncertainty, GO/STOP, failure policy, compute cap.
4. H4: согласованный compute budget/cap.
5. R1/R2: официальный score aggregation/calibration regime и физический A/B/p1-p2-p3 mapping.

**Рекомендованный следующий шаг:** закрыть H1/Q40 и физическую идентификацию до нового обучения. После этого preregister отдельно (а) strict zero-shot control и (б) non-strict both-sensor Source augmentation с M34-подобным V-sweep/per-sensor-normalization кандидатом. Сравнить их на одинаковой Q40-valid support, folds и обоих направлениях; не смешивать метрики и не открывать Target до отдельного разрешения.

## 10. Verification

- Read-only review of existing docs, scripts, summaries and reports completed.
- No raw CSV/cache tensors or Target artifacts opened during this audit.
- No tests, model runs, training, inference, calibration, cache rebuild, or preprocessing changes performed.
- No Git operations performed.
- Only this new report is intended to be added by this task; no existing artifacts are overwritten.
