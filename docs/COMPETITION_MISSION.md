# COMPETITION MISSION — Сколтех × Сбер AI Hackathon 2026–2027

**Current review:** 2026-12-27 - W0046 organizer transcript supplement; PR #8 remains parent and draft PR #9 carries documentation-only follow-up. Main remains unchanged at the previously verified HEAD.
**Официальные технические требования (Положение хакатона, PDF в корне репозитория):** Windows 10–11 или Ubuntu 22.04+, Python 3.11+, x64, RAM до 32 GB; локальное обучение и проверка, внешние сервисы запрещены; допускаются PyTorch и/или TensorFlow, готовые модели с локальным inference; обязательны воспроизводимое повторное обучение, seeds, configs и версии библиотек. **Локальная среда проекта по решению пользователя:** только Windows; не устанавливать WSL/Linux/VM/Docker. Ubuntu runtime не проверялся.
**Главная цель:** получить воспроизводимое конкурсное решение для переноса классификации MOX между сенсорами A и B.  
**Verified main branch:** main; latest merge commit a04df4714ea844e38de31f34a296ab8f4c67b1e7 (PR #7 merged after PR #5/#6). Publish subsequent changes through a feature branch and PR.
**Срок сдачи по опубликованному Положению:** 11.01.2027, 23:59 МСК.  
**Очный финал:** 30.01.2027.


## W0046 organizer clarification snapshot - 2026-12-27

The additional organizer ASR transcript is curated in `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`; detailed provenance is in `docs/W0046_ORGANIZER_TRANSCRIPT_SUPPLEMENT_2026-12-27.md`, the Q40 contract in `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`, and remaining questions in `docs/ORGANIZER_OPEN_QUESTIONS_MOX_W0046_2026-12-27.md`.

- Q40 semantic rule: only the informative V-shaped cooling/heating sweep portions are target-eligible. Gas replacement/purge transitions, ~300 °C service holds, short loops such as 390→295→300→390 and unstable service segments are excluded from target features/demo. Normal monotonic V-sweep passages through ~300 °C remain eligible. The approximate 175 °C low setpoint is not a universal numeric cutoff; exact event/timestamp boundaries were not supplied.
- Q38: BME is optional and weakly informative; absence/all-zero fallback is mandatory. Phase deltas may be explored but are not a validated physical correction.
- Evaluation: same four Packs with held-out internal portions for the stated contest; per-Pack separate test batches, all seven classes, ~100+ files expected. Whole Pack is provided as a batch, while per-file prediction remains the desired operational capability.
- Target information modes (unlabelled Pack; Pack + labelled target examples; Pack + labelled synchronized examples) have an operational preference order but the official scoring mode is not defined.
- Downsampling to a common lower acquisition frequency is allowed; exact signal-processing implementation remains the team's responsibility. Pack-local analyte ontology remains mandatory.
- Q43/Q55/Q57 score and calibration details, Q50 OS confirmation and exact physical exp→A/B mapping remain open. The extra two-chip dataset is only a preparation promise, not yet a delivered evaluation source.

This clarification does not authorize implementation, training, inference, Target access, calibration, cache rebuild or any experiment. W0036's eight gates remain in force.

---

## 0. Current research snapshot - W0033 (2026-12-27)

- Live GitHub main/local main HEAD: `a04df4714ea844e38de31f34a296ab8f4c67b1e7`; PR #5/#6/#7 merged.
- PT-005 cache and EXP-025/026 are complete; do not rerun/rebuild without a proven integrity/input change. Latest integrated regression: 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP (431 collected / 421 executed; 20.769 s). W0032 runner syntax and one diagnostic execution passed; W0033 finalizer and staged checks passed.
- EXP-026 aggregate audit complete; Source cross-side penalty remains -0.204068 BACC vs same-side, cross lower in 71/72 matched pairs. This is a Source-only file-side result.
- EXP-027 diagnostic-only Source study completed on 2,863 common-ready pairs: 78/112 pooled cells meet the repeatable-shift threshold. Only Pack_3 and Pack_4 pass the preregistered Pack-level breadth gate; P1/P2 do not. Broad 3-of-4 Pack hypothesis = NO-GO. No training, Target inference, calibration or transform applied.
- EXP-026 outlier census grid_temp_c disagrees with the PT-005 grid for 13/13 flagged positions. EXP-027 used grid_index + PT-005 config; 7 points are below 200 C and 6 are in the primary >=200 C interval. Sensitivity removal changed no primary pooled median/effect/sign/repeatability decision.
- The consolidated organizer Q&A is a shared multi-participant register. Q13 confirms UserLabel semantic order purge -> analyte -> air; Cycle=1 is historical. Q40 prohibits service/unstabilized zones for target model/demo but allows research. Q61 below-200 C eligibility remains unanswered.
- Q58 forbids cross-Pack Analyte suffix pooling; physical experiment-to-sensor A/B mapping and Q43/Q55/Q57 scoring/calibration/BA1/BA2 details remain unresolved.
- EXP-025 provenance correction: actual 72-fit run binds to the original 2,868-ID prereg restored in this branch; provenance note docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md. Publication pending PR. Tracked 2,867-ID preflight-only preregistration remains separate and unchanged.
- M23 stays frozen/unimplemented/untrained. PT-005 is not officially production-approved. M0/PT-004/P8 unchanged.
- Next: publish the reconciled EXP-025 run-bound preregistration/provenance note through PR and request relevant organizer clarifications. No new model fits or Target evaluation.
- Details: docs/EXP-026_AGGREGATE_AUDIT_2026-12-27.md; docs/ORGANIZER_QA_APPLICABILITY_2026-12-27.md; docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md; docs/RESEARCH_WORKLOG.md W0031/W0032/W0033.

## 1. Что требуется построить

Разработать воспроизводимый preprocessing method и/или ML classifier, который учится на данных одного экземпляра MOX-сенсора и классифицирует отклики второго аналогичного сенсора с минимальной потерей качества.

Цель — подавить device-specific признаки, сохранив признаки аналита. Главный критерий прогресса — подтверждённое качество cross-sensor transfer, а не количество аудитов, файлов или экспериментов.

Финальный train/inference path должен работать локально без интернета и воспроизводиться из документированных зависимостей, конфигураций и seeds.

## 2. Обязательная конкурсная постановка

### 2.1. Семь классов

Канонический порядок классов:

1. `air`
2. `Analyte_1`
3. `Analyte_2`
4. `Analyte_3`
5. `Analyte_4`
6. `Analyte_5`
7. `Analyte_6`

`air` — полноценный supervised target class, а не служебный фон или control-only класс. **Q58 от 25.12.2026 прямо подтвердил, что локальные обозначения Analyte_1…Analyte_6 могут соответствовать разным веществам в разных папках.** Поэтому mapping строго Pack-scoped: не переносить numeric suffix/label mapping между папками и не объединять одноимённые классы при pooled training без таблицы соответствия реальным химическим веществам от организаторов. До получения таблицы считать меж-Pack semantic mapping открытым blocker.

### 2.2. Режимы переноса: strict zero-shot и отдельные режимы калибровки

Организаторы ранжируют режимы по эксплуатационной простоте. Наиболее ценный вариант — перенос без показа данных целевого сенсора. Далее по убыванию предпочтения: калибровка на одном аналите без синхронных межсенсорных пар; калибровка на нескольких аналитах; калибровка по большому числу синхронных пар для разных аналитов.

**Primary reference benchmark — strict zero-shot:**
- Fit модели, scaler, feature selection и всех learned parameters выполняется только на source sensor TRAIN.
- До завершения source-only fit не использовать target TRAIN, target labels, target statistics или target features для калибровки, adaptation, pseudo-labeling, alignment, CORAL, DANN и других target-side процедур.
- Синхронный target counterpart открывается после source-only fit и используется только как target TEST.
- Pair/sample ID — только ключ evaluator/alignment; его нельзя передавать модели как feature.
- Unpaired target measurements исключаются из primary paired TEST. Unpaired source measurements можно использовать только в отдельно описанном source-only training варианте.

**Дополнительные допустимые режимы по разъяснениям встречи 21.12.2026:**
- **Unsupervised target adaptation:** организатор прямо ответил, что использование неразмеченных данных второго сенсора предполагалось.
- **Few-shot calibration:** организатор описал отбор небольшого числа файлов целевого сенсора с известными аналитами, использование их для оценки межсенсорного отличия и последующую классификацию остальных файлов. Пример пяти файлов был иллюстративным; числовой лимит не установлен.
- **Cross-Pack calibration:** организатор разрешил строить межчиповую функцию/матрицу расхождения по данным других Pack, но рекомендовал минимизировать объём калибровочных данных. Прикладной предпочтительный сценарий — небольшое число известных файлов из самого оцениваемого Pack.

Эти варианты должны быть самостоятельными экспериментальными режимами с явным указанием использованных данных, меток, количества файлов и синхронных пар. Few-shot/cross-Pack calibration нельзя называть strict zero-shot. Калибровочную часть необходимо заранее отделять от evaluation; метки evaluation-файлов запрещено использовать для адаптации или выбора модели. Точный максимальный бюджет калибровки организаторами пока не установлен.

На встрече 25.12.2026 организатор описал три возможных состава входа для целевого сенсора: (1) только Pack откликов для распознавания; (2) Pack плюс несколько размеченных откликов второго сенсора; (3) Pack плюс размеченные отклики с timestamps для синхронизации с sensor-1 examples. Вариант 1 наиболее предпочтителен, затем 1+2, затем 1+3. Точный калибровочный budget и то, какой режим определяет официальный score, остаются открытыми (Q43/Q55/Q57).

Тестовые файлы второго сенсора будут поданы целиком, однако организатор рекомендовал стремиться к независимому распознаванию каждого отдельного измерения. Поэтому пакетный интерфейс допустим, но алгоритм не должен без необходимости зависеть от статистик остальных evaluation-файлов.

### 2.3. Направления и домены

Обязательно оценивать отдельно:
- A→B;
- B→A;
- каждый Pack/domain отдельно.

A→A и B→B — диагностические same-sensor controls, не transfer score. Не смешивать Pack и направления. Не публиковать одну общую оценку до подтверждения определения четырёх экспериментов и правила aggregation.

### 2.4. Метрики и scoring

Основная метрика — Balanced Accuracy. В конкурсном задании приведено:
`T = 100 × (BA₁ + BA₂)`,
где BA₁ — BA на исходном сенсоре, BA₂ — BA на другом сенсоре. Дополнительно обязательны precision, recall и confusion matrices.

Пока организаторы не определили точную агрегацию четырёх экспериментов, report должен показывать каждый Pack и каждое направление отдельно. Не придумывать pooled score или официальный score.

### 2.5. Среда

**Источники требований:** приведённые выше технические требования взяты из официального Положения хакатона (`Положение_хакатона_Сколтех_Сбер_ценные_призы.pdf`, раздел «Технические требования»). Они имеют приоритет над более ранним ответом Q17 от 20.12.2026, где фигурировали Ubuntu 24/26 и Python >=3.10.

**Локальное ограничение разработки:** все фактические P4/P5 проверки выполнены на Windows 11 x64; clean-venv Python 3.12.1 удовлетворяет официальному минимуму Python 3.11+. Python 3.10.20 запускался только для дополнительной диагностики и не считается конкурсно соответствующей средой. Пользователь подтвердил установленную RAM 32 GB, что укладывается в лимит; независимый hardware inventory и peak memory процесса отдельно не измерялись. Linux/WSL/VM/Docker не использовались; Linux runtime не проверялся, однако Windows является разрешённой ОС.

Решение проекта — PyTorch для основного ML и численного train/inference pipeline. sklearn-модели из EXP-001–013 остаются историческими исследовательскими ориентирами, не финальной моделью без письменного исключения.

### 2.6. Разрешённые additional environmental inputs — optional, coverage не гарантирован

Организаторы разрешили использовать BME688_H/T/P и другие environmental parameters. На встрече 21.12.2026 уточнено, что сами организаторы не использовали BME в основной модели и не рекомендуют единственную формулу обработки. Допускается использовать константную влажность на термоцикл, абсолютные значения или изменения между фазами Purge/Analyte/Air.

**Ограничение доступности:** BME-столбцы, вероятно, будут присутствовать, но заполненность не гарантируется. В отдельных случаях датчик отключался, а в файлы могли записываться нули. Поэтому BME — дополнительный признак, а не обязательная зависимость модели.

Перед интеграцией выполнить read-only аудит coverage, finite/missing/zero values, units/semantics, duplicate-Timestamp handling и доступности на обоих сенсорах во всех Pack. Сохранить fallback, который полностью работает без BME. Не считать нули корректными значениями без проверки.

### 2.7. Обязательное ограничение по информативным температурным зонам (Q40, 25.12.2026)

Организаторы прямо сообщили, что целевой модели и финальной демонстрации разрешено использовать только информативные V-образные температурные sweeps: охлаждение от высокой температуры к примерно 175–200 °C и последующий нагрев с анализом температурной зависимости отклика.

**Не использовать для обучения целевой модели или демонстрации решения:**
- переходные участки замещения воздуха аналитом и аналита воздухом;
- выдержки около 300 °C;
- служебные переходы наподобие 390→295→300→390 °C;
- другие нестабилизированные service segments, повторяемость которых организаторы не гарантируют.

These service zones may be studied for process understanding only. Before new target-model training, read-only inspection must verify that all model inputs, including M_feature, are built only from permitted cooling/heating sweeps. Do not assume historical M18/M22 feature paths comply without auditing the actual code. Organizer Q13 confirms the semantic UserLabel order purge -> analyte -> air; Cycle=1 is historical and is not a physical cycle index. Exact numeric V-sweep bounds and permission for points below 200 C remain unresolved (Q61). Software aliases p1/p2/p3 must be checked against code, not inferred from their names.

**Результат статического code audit W0022 (25.12.2026):** pipeline требует три упорядоченных phase-блока `purge → analyte → air` одного Cycle и выбирает cooling/heating sweeps внутри каждого блока; затем строит компенсированные признаки. См. `docs/AUDIT_Q58_Q40_2026-12-25.md`.

**Результат полного Source-only аудита W0023:** для Pack_4 проверены 635 SourceTrainPlan IDs и оба файла A/B (1,270 CSV), 3,811 выбранных пар phase-sweep. Ноль пар соответствует широкому диагностическому диапазону полного V-цикла (~395→175→395 °C с cooling до heating по времени). На стороне B медианные выбранные участки образуют локальный диапазон около 286→344 °C; сторона A также имеет неполные/несопоставленные половины. При этом `feature_ready` почти 100%, то есть текущий readiness gate не обнаруживает проблему. **Q40 BLOCKED для текущего Pack_4 feature path.** Диагностический диапазон не является числовым порогом организаторов. Исторические M18/M22 метрики сохраняются, но не доказывают Q40-compliant final performance. См. `docs/AUDIT_Q58_Q40_2026-12-25.md` §7 и `docs/RESEARCH_WORKLOG.md` W0023.

**Результат статического code audit W0022 по Q58:** M13 `stack_batches()` снимает Pack-префикс с `Pack::Analyte_i` и превращает одинаковые суффиксы разных Pack в общий class_id; M22 использует этот pooled loader и балансирует те же numeric class_id между Pack. Поскольку организаторы подтвердили, что local Analyte suffixes могут обозначать разные вещества, меж-Pack class mapping является blocker до получения таблицы `Pack + local label → real chemical substance`. M23 preregistration остаётся неизменной; не запускать M23 или другие pooled training до разрешения mapping. Подробные доказательства: `docs/AUDIT_Q58_Q40_2026-12-25.md`.

## 3. Не смешивать независимые семантические оси

AI agent обязан различать:

- **competition class** — `air` или `Analyte_1…Analyte_6`, target классификатора;
- **phase annotation** — технологическая аннотация временного ряда, например `purge`, `analyte`, `air`;
- **Cycle** — идентификатор цикла измерения;
- **sweep direction** — `cooling` или `heating`, вычисляемое по изменению температуры.

Это разные поля и разные понятия. Не подменять phase annotation конкурсным классом. Не выводить cycle из competition class. Не считать heating/cooling классом.

В исторических grouped CSV наблюдался порядок phase annotations `purge → analyte → air`. В описании физического измерения также представлены три цикла: воздух → воздух с аналитом → воздух. Это не даёт права автоматически приравнять названия фаз и номера физических циклов. Mapping должен быть явно подтверждён и закодирован отдельно.

## 4. Целевой preprocessing contract

Воспроизводимая реконструкция письменного baseline описывает последовательность:

1. Строгое чтение/восстановление CSV по известным правилам.
2. Разбор Timestamp, UserLabel, Cycle, температурных полей и сопротивлений R1–R17.
3. Преобразование сопротивлений в числа и обработка ошибок согласно явной policy.
4. Формирование T_mean согласно температурной схеме, подтверждённой аудитом/описанием.
5. Группировка по (UserLabel, Cycle) с сохранением необходимого порядка.
6. Выделение непрерывных участков охлаждения и нагрева по соседним изменениям T_mean: cooling < −0.2 °C, heating > +0.2 °C.
7. Выбор самого длинного непрерывного участка каждого направления с явной tie-break policy.
8. Порядок шести входных сегментов: p1c, p1h, p2c, p2h, p3c, p3h.
9. Каноническая температурная сетка 168–395 °C, 100 точек.
10. Фильтр Баттерворта первого порядка по температурной координате, fs=40, fc=1.
11. Ориентация cooling в общий возрастающий температурный порядок.
12. Кубическая интерполяция сопротивления R(T) на температурную сетку по наблюдаемому диапазону.
13. После interpolation вычислить conductance G(T)=1/R(T); без дополнительной нормализации, если это не объявлено отдельным исследованием.
14. За пределами фактически наблюдавшегося диапазона — нули плюс validity mask.
15. Компенсация cooling и heating по письменному выражению (p1 + p3)/2 − p2 (sign: air−p2).
16. Итоговый tensor: (36, 100) — 17 signal channels + mask для cooling и 17 signal channels + mask для heating.

Оригинальные example_run.ipynb и transform code организаторы не предоставляют. Поэтому код является реконструкцией письменного описания; нельзя заявлять parity с закрытой реализацией без доказательств.

### 4.1. Политики, которые нельзя угадывать

Остаются неоднозначности:
- соответствие наблюдаемых UserLabel phases `purge/analyte/air` физическим сегментам `p1/p2/p3`;
- необходимость resampling при наблюдаемой Timestamp cadence 100/50 ms при baseline filter `fs=40 Hz`, а также production gap cutoff;
- точный filter edge/initial-state behavior и short-series policy;
- exact strict CSV repairs;
- cubic spline boundary behavior (сам baseline domain задан как resistance-first);
- monotonicity policy;
- tie-break при равных по длине sweeps;
- channel validity и отличие observed/ADC-valid/feature-usable masks;
- заполнение missing/invalid resistance для features.

Открытая policy должна оставаться явным параметром или blocker. Fail closed лучше молчаливого предположения. Не объявлять provisional choice официальной семантикой.

## 5. Grouped normalization и annotation status

### 5.1. Validity masks и пустые каналы (P2.2)

Маски имеют разные уровни и не взаимозаменяемы:
- raw `observed` — конечное numeric R присутствует, включая finite out-of-range;
- raw `ADC in-range` — R попадает в закрытый диапазон [1, 10 400 000] Ω;
- `temperature-support` — общая температурная поддержка sweep/phase и две mask rows в `[36,100]`;
- `feature-usable` — поканальная пригодность каждой grid point, отдельный sidecar `bool[2,17,100]`.

Пустой канал не отбрасывает measurement и не сдвигает canonical R1–R17 order. Shared temperature mask не подменяет per-channel feature mask. Sidecar должна сопровождать `[36,100]` tensor и быть доступна mask-aware model path. Формальная спецификация: [PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md). Missing/invalid fill, out-of-range clip/reject и model-side integration остаются blockers; cache не создавать до их решения.

## 5. Grouped normalization и annotation status

Numeric records и phase annotations хранятся раздельно. Разрешённые статусы:
- `LABELED` — признанная phase и корректный cycle;
- `UNLABELED` — phase label отсутствует;
- `AMBIGUOUS` — phase/cycle annotation неоднозначна.

Требования сегментации:
- только LABELED записи участвуют в фазовой сегментации;
- AMBIGUOUS и UNLABELED сохраняют numeric values, но не получают выдуманную phase/cycle;
- AMBIGUOUS, UNLABELED, phase change, cycle change и временные разрывы закрывают текущий contiguous segment;
- запрещено склеивать участки через gap;
- запрещено назначать метку по соседней фазе;
- неизвестные непустые labels приводят к diagnostic/fail-closed behavior;
- неполная feature group получает явный diagnostic status;
- отсутствие feature-ready tensor не удаляет исходную numeric запись.

### 5.2. Phase/sweep selection contract (P2.3)

- Канонические phases: `purge → analyte → air`; неизвестная непустая `UserLabel` должна стать `AMBIGUOUS` без phase/Cycle, с сохранением raw label и diagnostic reason.
- Continuous block строится по одинаковым `(phase, Cycle)`; phase/Cycle changes, `AMBIGUOUS`, `UNLABELED` и timestamp gap строго больше explicit cutoff разрывают block. Через границы не склеивать; все numeric groups сохранять.
- Heating: соседний `ΔT > +0.2 °C`; cooling: `ΔT < −0.2 °C`; qualifying adjacent steps form a contiguous run, and selected bounds include endpoints.
- Самый длинный run wins; при равной длине primary tie-break — earliest start Timestamp. Это проектное, не organizer-confirmed правило.
- Cubic interpolation eligibility требует минимум 4 distinct temperature samples. 2/3-sample run сохраняется как diagnostic candidate, но получает `TOO_SHORT`; отсутствие run — `MISSING`.
- Primary measurement проходит segmentation gate только при одной последовательности purge→analyte→air, ровно одном block каждой phase, одинаковом Cycle и двух eligible sweeps на каждый block. Split-phase/multi-cycle measurements сохраняются, но не автоматически объединяются/выбираются.
- P1 10× gap cutoff остаётся diagnostic-only. P2.3 code synchronization опубликована; пользователь подтвердил `tests\\torch_native` 241/241 OK и `py_compile` changed source/test modules passed (20.12.2026); bounded full-data readiness differential audit остаётся pending. Подробности: [PT004 phase/sweep contract](PT004_PHASE_SWEEP_CONTRACT_2026-12-19.md).

### Последний локально сообщённый результат (19.12.2026)

Пользователь сообщил PASS полного grouped validation:
- 6 021/6 021 accepted CSV, 0 file errors;
- 13 855 216 unique Timestamp groups и столько же numeric groups;
- 13 805 519 LABELED, 4 401 AMBIGUOUS, 45 296 UNLABELED;
- 0 rejected rows;
- 10/10 semantic guards;
- raw first-row preservation: 0 mismatches по 235 538 672 R cells и 27 710 432 temperature values;
- полный audit и preservation audit завершились без file errors.

Эти значения получены из локального отчёта, переданного пользователем 19.12.2026. На момент создания этой remote revision они не подтверждены как закоммиченные в GitHub branch. Не запускать повторный full-dataset audit только ради воспроизведения этих чисел; сначала проверить наличие локальных отчётов и commit status.

## 6. Что уже сделано и что нельзя делать заново

Историческая часть:
- инвентаризация CSV и аудит данных;
- строгая A/B synchronization, manifest, date-based folds;
- историческая reconstructed preprocessing и 36×100 paired feature cache для 2 439 measurements;
- EXP-001–013: baseline, calibration, diagnostics, channel ablation, error audit и другие исследования;
- EXP-012 и EXP-013: исторические source-only PyTorch модели на 6 классах.

Эти исторические результаты не являются 7-class competition evaluation. Не переписывать и не переименовывать их.

Новая конкурсная инженерная часть уже содержит 7-class contracts, competition config и paired zero-shot runtime; локальные изменения grouped API и full-data validation сообщены пользователем отдельно. Перед изменениями всегда сверять локальную ветку/worktree и реальную версию файлов.

Не повторять закрытые audit/experiments без конкретного дефекта или обоснованного нового вопроса.

## 7. План выполнения до сдачи — строгий порядок

### P1 — grouped phase segmentation (DONE 19.12.2026)
- интегрировать grouped normalization result с существующей segmentation;
- сохранить связь numeric records и annotations по Timestamp;
- сформировать contiguous LABELED blocks;
- разрывать сегмент на AMBIGUOUS, UNLABELED, phase/cycle changes и gaps;
- отдельно сохранять phase, Cycle и cooling/heating;
- проверять phase order и циклы fail-closed;
- выбирать longest cooling/heating sweep с порогом 0.2 °C и явным tie-break;
- сохранить все numeric records и причины feature-ineligible groups.

**Готово, когда:** synthetic tests проверяют нормальный phase order, ambiguous/unlabeled interruption, отсутствие склейки через gap, cycle transitions, unknown labels, tie-break и numeric preservation; relevant tests проходят. Дополнительная P1 full-data проверка 19.12.2026 завершена на всех 6 021 accepted CSV: timestamp-gap distributions и candidate policies audited; segmentation readiness проверена на полном датасете при явно записанном 10× diagnostic cutoff; см. [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md).

### P2 — закончить end-to-end raw-to-feature pipeline
Собрать:
`CSV → grouped records → phase/cycle segments → cooling/heating → filter → temperature alignment → conductance → compensation → masks → (36,100) features`.

До полного run:
- явно закрыть необходимые policies или оставить конкретные blockers;
- добавить synthetic tests по каждой операции и границам;
- проверить малый набор локальных реальных measurements по всем Pack;
- включить preprocessing version/fingerprint в feature manifest;
- исключить silent drops и data leakage.

**Готово, когда:** каждый eligible measurement даёт корректный tensor или явный diagnostic status, все stages воспроизводимы, masks и значения согласованы.

### P3 — построить 7-class paired dataset
- использовать 7 canonical classes внутри каждого Pack;
- включить только допустимые feature-ready records;
- сохранить metadata pairing отдельно от model inputs;
- подготовить source TRAIN и синхронный target TEST по обоим направлениям;
- target features открывать только после source fit;
- исключить unpaired target from primary TEST;
- зафиксировать sample counts, class counts, fold/manifest и preprocessing version.

**Готово, когда:** данные и pairing целостны во всех Pack, направлениях и классах.

### P4 — полный 7-class PyTorch baseline и оценка
- начать с одного компактного заранее заданного MLP baseline;
- fit scaler/normalizer/model только на source TRAIN;
- inner validation использовать только внутри source TRAIN;
- не делать target adaptation;
- оценивать A→B и B→A отдельно в каждом Pack;
- сохранять Balanced Accuracy, macro precision/recall, confusion matrices, train/test counts, training metadata и errors;
- проводить class-level error analysis;
- зафиксировать seeds, packages, device, hyperparameters и repeatability.

Не запускать широкий sweep. Новый candidate допускается только при конкретной гипотезе, заранее описанном протоколе и критерии успеха; сравнивать его на том же split с baseline.

**Готово, когда:** весь запланированный evaluation завершился без fold errors и leakage, метрики и все классы reviewed, run воспроизводим.

### P5 — финальный выбор и inference
- сравнить кандидатов по transfer BA и стабильности между Pack/directions;
- проверить per-class recall и same-sensor controls;
- не выбирать кандидата только по pooled mean;
- зафиксировать preprocessing spec, model architecture, weights, seed, versions и CLI;
- проверить локальный inference без сети и повторное обучение.

### P6 — подготовить сдачу
Необходимо подготовить:
- ZIP или TAR.GZ с кодом, ноутбуками/скриптами, зависимостями и конфигурациями;
- README с инструкцией установки, обучения и проверки;
- weights/checkpoints, если применимо;
- Markdown с BA, precision, recall, confusion matrices, sample/split descriptions и parameter details;
- презентацию PDF на 1–3 слайда с архитектурой, логикой, результатами и ограничениями;
- перечень сторонних библиотек/моделей и лицензий;
- описание воспроизводимости и offline inference.

Не добавлять raw CSV, NPZ caches, sample-level predictions, credentials или другие закрытые артефакты, если это прямо не требуется официальным способом сдачи.

## 8. Анти-дрейф: обязательные запреты AI agent

1. Не менять цель: семиклассовый cross-sensor transfer MOX.
2. Не выдавать диагностику/аудит за конкурсный результат.
3. Не повторять полные аудиты, уже завершённые и не изменённые.
4. Не обучать финальную модель до готовности корректных 7-class features.
5. Не запускать широкие model/hyperparameter sweeps без предварительного протокола и конкретной гипотезы.
6. Не использовать target data для fit/adaptation в primary zero-shot evaluation.
7. Не смешивать Pack, directions, phase, Cycle, sweep direction и competition classes.
8. Не менять исторические EXP-001–013, baseline cache и legacy preprocessing без отдельного согласованного эксперимента.
9. Не удалять и не перезаписывать untracked files, local reports, raw data или cache.
10. Не загружать raw CSV, NPZ, sample-level predictions или checkpoints в GitHub без отдельной проверки и разрешения.
11. Не выполнять `git reset --hard`, `git clean`, force push, массовое удаление или `git add .`.
12. Не делать commit/push без прямого указания пользователя; перед записью проверять точные paths и текущий HEAD.
13. Не сообщать о тестах/full run/review, если нет фактического подтверждения.
14. Не выбирать молча значения спорных preprocessing policies.
15. Не начинать задачу вне P1–P6 без объяснения её прямой пользы для сдачи.

## 9. Протокол работы AI agent

В начале каждой задачи:
1. Прочитать этот документ, затем AGENTS.md и актуальный work plan/status.
2. Проверить ветку, HEAD, git status и локальные незакоммиченные изменения.
3. Назвать этап P1–P6 и конкретный результат задачи.
4. Изучить релевантные исходники и тесты; не перечитывать весь проект без причины.
5. Выполнять один последовательный этап; не перескакивать дальше.

После задачи:
- перечислить изменённые файлы;
- указать точные команды и результаты проверок;
- различать not run / compile passed / unit tests passed / smoke passed / full run passed / reviewed;
- указать открытые policies и blockers;
- предложить ровно один следующий шаг по P1–P6;
- обновить work plan/status, не переписывая исторические результаты.

При любой неопределённости сначала зафиксировать blocker и собрать минимальные доказательства. Не заменять недостающие данные предположениями.

## 10. Источники истины

1. Официальное конкурсное задание и Положение.
2. Датированные письменные разъяснения организаторов — в пределах того, что они действительно подтверждают.
3. Проверенные фактические данные, локальные отчёты и воспроизводимые логи.
4. Этот COMPETITION_MISSION.md — проектный план и обязательные инженерные ограничения.
5. AGENTS.md и актуальные work plan/status/handoff.
6. Исторические experiment docs и README.
7. Старые сообщения чата, комментарии и предположения.

При противоречии официальных требований и проектной трактовки приоритет у официальных материалов. Если противоречие официальных материалов не разрешено, пометить blocker и не угадывать.

---

**Главное правило:** каждый шаг должен приближать команду к воспроизводимому 7-class strict zero-shot transfer MOX между A и B и комплекту сдачи к 11.01.2027. Всё, что не приближает к этой цели, не делать без обоснования.
