# PT-004 — аудит реконструкции preprocessing

**Дата:** 18.12.2026; **обновлено:** 20.12.2026
**Ветка:** exp011-model-development  
**Статус:** PT-004A/B/C локально проверены пользователем (124/124, 139/139, 158/158; для PT-004C подтверждён `py_compile`). PT-004D CSV reader/inventory: 182/182 tests; bounded inventory выявил 6 040 CSV, из них 6 021 accepted и 19 rejected, одна схема из 59 columns. PT-004E raw-row normalizer: 196/196 tests и one-file real smoke после исправления fixtures. **PT-004D full-dataset metadata-only audit ЗАКРЫТ 19.12.2026:** 6 021/6 021 accepted файлов нормализованы, 0 file errors, 0 row-accounting failures; полный отчёт в `%TEMP%` проверен. После последнего phase/cycle fix: focused suite **200/200 OK**, `py_compile` — **exit code 0**. Фактические фазы: во всех 6 021 файлах 3 phase groups, `cycle=1`, порядок purge → analyte → air; [configs/baseline_protocol.json](../configs/baseline_protocol.json) исправлен 19.12.2026 на purge → analyte → air, regression guard добавлен. 19.12.2026 также реализован grouped numeric/annotation contract (LABELED/UNLABELED/AMBIGUOUS, AMBIGUOUS без phase): 16 synthetic tests + 2 config guards, torch-native suite 219/219 OK, full project suite 244 tests / 233 OK / 11 legacy import errors; ограниченный smoke 8 файлов — 0 rejected; **19.12.2026 выполнен full-data validation 6 021/6 021 accepted CSV: 0 file errors, 13 855 216 numeric groups, LABELED 13 805 519, AMBIGUOUS 4 401, UNLABELED 45 296, per-Pack/per-sensor shared aggregates match, 10/10 guards; raw numeric preservation — 0 mismatches на 13 855 216 группах; phase segmentation integration реализована (10 synthetic tests, torch-native 229/229 OK; полный real-data segmentation не запускался); дальнейшие общие normalization audits остановлены, следующий шаг — downstream filtering/interpolation/compensation.** Полный raw→feature pipeline, feature cache и official numerical parity с закрытым transform-кодом ещё не подтверждены. По повторной сверке 20.12.2026 compensation sign и interpolation domain уже определены официальным baseline (air−p2; cubic R→G=1/R); остаются вопросы о physical phase mapping, spline boundary details, monotonicity/filter/channel-validity policies. См. [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md).

Разделы 6–7 ниже сохраняют хронологические записи о промежуточных состояниях; актуальный статус — в заголовке и разделе 8.

## 1. Источники и границы аудита

Проверены два tracked-файла:

- [2026.07.14 - data_preprocessing_pipeline.md](../2026.07.14%20-%20data_preprocessing_pipeline.md) — письменное описание default pipeline из notebooks/example_run.ipynb.
- [src/preprocessing.py](../src/preprocessing.py) — текущая независимая реконструкция, прочитана только для аудита.

В последующих инженерных задачах добавлены `src/torch_native/preprocessing/` modules и synthetic tests. На момент первоначального read-only аудита этих модулей ещё не было; текущий inventory зафиксирован в `WORK_PLAN_PYTORCH_ONLY.md`.

**Ничего из этого аудита не изменяет:** src/preprocessing.py, существующий baseline NPZ cache, feature cache, EXP-001–013, локальные отчёты или результаты.

## 2. Зафиксированный письменным описанием алгоритм

Default pipeline документирован как последовательность:

1. DefaultCSVPreprocessing.
2. UserLabelCycleSegmentsFilter.
3. CoolingHeatingSegmentsTransform.
4. CanonicalTempAlignTransform(normalize=False, conductance=True).
5. CanonicalSubtractionFeaturesTransform(features=((0, 2, 4), (1, 3, 5))).
6. SimplifyLabels.

### CSV и подготовка строк

Описание указывает:

- чтение через EsmellRawDataset с csv_repair="strict"; известные проблемы с неэкранированным UserLabel исправляются, неисправимые строки приводят к ошибке;
- Timestamp — миллисекунды Unix-времени, преобразуется в Time;
- UserLabel делится по первой запятой на UserLabel и Cycle; строки без этих значений отбрасываются;
- значения OPEN/CLOSE и ON/OFF преобразуются в 1/0;
- R1–R17 переводятся в числа, непарсящиеся сопротивления заменяются на 10,400,000;
- T_mean_adc = (Chip_T(R1) + Chip_T(R2))/2; T_mean берётся из среднего Chip_T0_C и Chip_T1_C, если они есть, иначе из T_mean_adc;
- дубликаты удаляются по Timestamp, затем добавляется исходная experiment label.

### Циклы и направления

- Группировка выполняется по (UserLabel, Cycle); порядок групп — порядок первого появления.
- Индексы сегментов 0–5 предполагают, что первые три группы соответствуют «циклам 1–3». **Фактически по PT-004D (6 021/6 021 файлов): это три фазы одного `cycle=1` в порядке первого появления purge → analyte → air; пропущенных фаз и unknown labels нет.** Поэтому индексы 0–5 — это cooling/heating первых трёх групп (`p1c, p1h, p2c, p2h, p3c, p3h`), а не циклы 1–3. [configs/baseline_protocol.json](../configs/baseline_protocol.json) исправлен 19.12.2026 на purge → analyte → air; regression guard добавлен; compensation sign и resistance-first порядок interpolation заданы письменной baseline specification; полная numerical parity с transform-кодом не подтверждена.
- Направление определяется по соседним разностям T_mean: рост строго больше 0.2 °C — heating, падение строго меньше −0.2 °C — cooling.
- Для каждого направления выбирается самый длинный непрерывный run.
- Порядок фаз: p1c, p1h, p2c, p2h, p3c, p3h. Скользящее окно по умолчанию равно 1, дополнительного сглаживания на этом этапе нет.

### Temperature alignment, conductance и masks

- Температурная сетка: равномерная, 168–395 °C, 100 точек.
- На этом этапе не применяется зона 175–375 °C и не используется Chip_grad_set.
- Сначала оставляются исходные точки в пределах 168–395 °C. НЧ-фильтр Баттерворта первого порядка с fs=40, fc=1 применяется к температурной координате; каналы сопротивления напрямую этим фильтром не обрабатываются.
- Участки приводятся к общей возрастающей температурной координате; cooling при необходимости разворачивается.
- По письменному тексту сопротивление интерполируется cubic-интерполятором на каноническую сетку. Интерполяция выполняется только внутри наблюдавшегося температурного диапазона; вне диапазона значения равны нулю и помечаются mask.
- Для сопротивления задаётся диапазон [1, 10,400,000], затем используется G(T)=1/R(T); conductance ограничивается сверху единицей.
- Каждый сегмент даёт (mask, y), где y имеет форму (17, 100).

### Компенсация и выход

Для каждой тройки сегментов (a,b,c) текст задаёт:

```text
(y_a + y_c) / 2 - y_b
```

Отсюда по ожидаемому порядку:

- cooling: (p1c + p3c)/2 - p2c;
- heating: (p1h + p3h)/2 - p2h.

Разность записывается только в точках, где валидны все три masks; остальные позиции — нули. К 17 signal rows добавляется одна общая mask row. Итоговый layout одного сенсора: float32 (36, 100) — 17 cooling channels + mask, затем 17 heating channels + mask.

## 3. Сопоставление с текущей реконструкцией

Следующие пункты установлены сравнением текста с фактическим src/preprocessing.py:

| Область | Письменное описание | Текущая реконструкция | Статус |
|---|---|---|---|
| CSV repair | EsmellRawDataset, strict repair с восстановлением известных повреждений UserLabel | Новый csv_reader.py строго проверяет CSV-структуру, encoding задаётся явно, malformed rows отклоняются; точный UserLabel repair не реализован | Частично: reject_malformed реализован; known repairs заблокированы отсутствием правил |
| Дополнительные CSV поля | Указаны Time, state conversion и experiment label | Фокус на Timestamp, UserLabel, Cycle, температуре и R-каналах | Не полностью эквивалентно |
| Сегментация | Первые три группы интерпретируются как циклы 1–3 при сохранении порядка появления | Фактически данные дают 3 phase groups одного cycle=1 (purge → analyte → air); группы берутся в порядке sort=False, первые три используются, остальные игнорируются | Порядок фаз подтверждён данными 6 021/6 021; 19.12.2026 `baseline_protocol.json` исправлен и покрыт guard; позиционная сегментация всё ещё требует явного phase-name guard, а не предположения |
| Heating/cooling | Строгие пороги ±0.2 °C и самый длинный непрерывный run | Использует ±0.2 °C и longest-run selector без дополнительного сглаживания | Совпадает по описанному правилу |
| Temperature filter | Указан Butterworth order 1, fs 40, fc 1; не указана реализация forward/backward и padding | Вызывает SciPy butter + filtfilt; для коротких серий фильтр пропускается | Детали не специфицированы |
| Монотонность | Требуется строго монотонная temperature coordinate | После фильтрации немонотонные точки удаляются, а не вызывается ошибка | Отличается поведением |
| Порядок conductance/interpolation | Сначала cubic interpolation сопротивления R(T), затем G=1/R | Legacy reconstruction вычисляет G до interpolation; torch-native поддерживает оба domain, provisional config выбирает resistance | Official baseline domain определён как resistance-first; legacy implementation differs; spline boundary behavior и numeric parity не подтверждены |
| Cubic interpolation | Назван тип cubic | Добавлен torch-native not-a-knot cubic spline, тестируемый на точном восстановлении аналитических кубических функций | `not_a_knot` — явно версионированная реконструкция; parity со скрытым transform и порядком сопротивление/проводимость ещё не подтверждён |
| Compensation sign | Конкурсное задание стр. 3 и pipeline description §5 задают (p1+p3)/2−p2, sign air−p2 | Код/конфиг поддерживают явный direction; provisional config использует air_minus_cycle2 | Official baseline sign определён. Технический слайд показывает p2−p2_air, но footnote отсылает за знаком baseline к detailed pipeline description; UserLabel→physical p1/p2/p3 mapping остаётся open |
| Masks | Общая температурная mask для всех 17 каналов; пересечение трёх сегментов | Пересечение masks трёх сегментов, invalid positions зануляются | Совпадает на уровне описанного layout |
| Channel validity | Текст в основном описывает общую mask по температурной сетке | Отдельной per-channel validity mask нет; отсутствующие R-колонки подставляются ADC max | Нужно согласовать с ответом организаторов о пустых каналах |

Дополнительно: legacy src/preprocessing.py использует NumPy, pandas и SciPy. Он не может быть перенесён в final PyTorch-only path как есть. В новом runtime parser должен использовать Standard Library, а численные операции — PyTorch. Legacy файл остаётся неизменным.

## 4. Открытые вопросы, которые нельзя молча решать

1. **UserLabel-to-physical-cycle mapping:** observed order `purge → analyte → air` и physical diagram `air → air+analyte → air` не дают автоматического соответствия; нужно подтвердить, какая annotation является physical p1/p2/p3 и как трактовать purge.
2. **Interpolation implementation details:** baseline domain уже определён как cubic interpolation по resistance R с последующим reciprocal G=1/R. Но точный spline boundary condition и закрытая численная реализация transform-класса не опубликованы; текущий `not_a_knot` — явная project reconstruction, не подтверждённая parity.
3. **Filter implementation:** точное цифровое представление Butterworth, forward/backward или causal filtering, padding/edge treatment и поведение для коротких отрезков в описании не раскрыты.
4. **Monotonicity policy:** отвергать участок с немонотонной temperature или удалять точки, не превышающие максимальную ранее сохранённую температуру. Оба provisional режима (`reject`, `drop_non_increasing`) реализованы явно; default отсутствует, точное поведение закрытого transform неизвестно.
5. **CSV repair:** точные правила восстановления повреждённых строк и handling quoting/newlines требуют воспроизводимой спецификации.
6. **Empty channels:** ответ организаторов разрешает пустые дорожки/каналы, но текущая feature schema содержит две общие temperature masks, а не per-channel masks. Надо установить, означает ли «пустой канал» отсутствие нанесённого материала (валидный нулевой отклик) или отсутствие/невалидность измерений. Не вводить per-channel mask и не считать канал валидным автоматически без проверки данных/схемы.
7. **Cycle identity:** первые три сегмента считаются p1/p2/p3 по порядку появления. В новом parser нужно сохранять source group keys и выдавать диагностические counts, а не незаметно переставлять циклы.
8. **Failure accounting:** notebook dataset отбрасывает измерения с None/ошибкой. Новый builder должен сохранять причины и sample IDs в локальном отчёте; массовое silent drop неприемлемо.

## 5. Предлагаемый план реализации PT-004

1. Зафиксировать отдельный raw-row/segment contract: обязательные и опциональные CSV columns, timestamp units, label/cycle parsing, stable row order, duplicate handling и ошибки.
2. Реализовать Standard Library CSV reader с детерминированной обработкой encoding/quoting и диагностикой malformed rows; не копировать pandas behavior по предположению. **PT-004D implementation опубликована:** reject_malformed работает fail-closed; известная repair procedure не кодируется до получения точных правил.
3. Реализовать PyTorch-native segmentation и temperature-direction extraction; добавить synthetic fixtures на границы порогов ±0.2 °C, равные run lengths и порядок групп.
4. Реализовать PyTorch temperature filtering с явно заданными коэффициентами, edge/padding behavior и тестами на короткие/длинные серии. Любой provisional режим обозначить в конфиге.
5. Отдельно реализовать temperature-grid alignment, cubic interpolation и conductance. Порядок операций фиксировать в versioned preprocessing spec; тестировать на аналитических кривых, где два порядка дают разные результаты.
6. Реализовать masks, explicit compensation mode и формирование layout (36,100). Неразрешённый compensation должен fail fast.
7. Добавить synthetic CPU/CUDA tests, dependency-policy test, preprocessing version/hash в feature manifest, затем локально проверить в Windows venv.
8. До разрешения спорных пунктов и parity review не строить конкурсный feature cache и не сообщать 7-class real-data BA.

## 6. Дополнение после PT-004A (реализация опубликована, локальная проверка pending)

- В исходном письменном описании указано выбирать самый длинный непрерывный directional run, но не определено поведение при равной длине нескольких runs.
- В новом `segmentation.py` tie-break обязателен на уровне API: `earliest` или `latest`; default отсутствует. `PreprocessingSpec.sweep_tie_break_policy` также остаётся unresolved до явного выбора и входит в SHA-256 fingerprint.
- PT-004A: опубликованы versioned `PreprocessingSpec`, segmentation, resistance-to-conductance primitive, explicit-direction compensation, mask intersection и feature layout assembly. Пользователь подтвердил full focused suite **124/124 tests OK** после sync до `6981fc2`.
- PT-004B: опубликован `filtering.py` — bilinear first-order Butterworth, causal and forward-backward modes, explicit state/edge initialization, optional reflect padding and short-series reject/skip policy. Добавлено 15 synthetic tests, включая CUDA. Пользователь сообщил полный focused suite **139/139 tests OK**; отдельный `py_compile` log не приложен.
- PT-004C: опубликован `interpolation.py` с not-a-knot cubic spline, явным domain (`resistance`/`conductance`), monotonicity policy (`reject`/`drop_non_increasing`), mask и zero-fill вне диапазона. Добавлено 19 synthetic tests, включая CUDA. Локальная compile/test verification PT-004C ожидается.
- Фильтр не заявлен parity-equivalent к SciPy `filtfilt`; cubic spline не заявлен parity-equivalent закрытому organizer transform. CSV parser/repair и полная raw→feature orchestration ещё не реализованы.

## 6.1. Дополнение PT-004C и PT-004D

- **PT-004C local verification:** пользователь сообщил `py_compile` без ошибок и **158/158 tests OK за 18.256 s** после sync до `fe99bbb`. Реальный feature cache не запускался.
- **PT-004D implementation:** добавлен `src/torch_native/preprocessing/csv_reader.py` на Standard Library `csv.reader(strict=True)`, package exports и `tests/torch_native/test_csv_reader.py` (24 synthetic tests, including bounded-scan semantics). Добавлен `inspect_raw_measurement_csv(...)` и `scripts/inspect_torch_raw_csv.py`: по умолчанию header + максимум 25 логических записей на файл; `--sample-records 0` — header-only. Выводит прогресс каждые 250 файлов, размер и статус, без чтения всех 19 млн строк.
- Reader требует `Timestamp`, `UserLabel` и один из temperature schemas: `T_mean`, `Chip_T0_C + Chip_T1_C`, `Chip_T(R1) + Chip_T(R2)`. Он не требует `Cycle` или R1–R17 columns на этапе чтения, чтобы не отвергать сенсоры с отсутствующими каналами.
- Строки и значения сохраняются в исходном порядке и как raw strings; дубликаты Timestamp не удаляются, сортировки и numeric conversion нет. Запоминаются starting physical line numbers. Quoted commas/newlines поддерживаются стандартным CSV parser.
- UTF-8-BOM — default; CP1251 и иные codecs должны быть указаны явно. Автоматический encoding fallback не используется.
- Строки с неправильным числом полей и malformed quoting отклоняются. Пустые физические строки пропускаются и учитываются.
- `strict_known_repairs` не реализован: конкретные organizer rules для восстановления неэкранированного `UserLabel` отсутствуют. Reader не делает эвристических правок.
- **PT-004D local verification:** пользователь подтвердил полный focused suite `Ran 182 tests in 11.434s — OK`. Bounded inventory на локальном датасете: 6 040 CSV, 6 021 accepted, 19 rejected. Все accepted headers имеют один вариант из 59 columns. Полный проход по строкам тогда ещё не выполнялся.

## 7. Результат read-only аудита

- Read-only review письменного описания и legacy реконструкции завершён; выводы первоначального аудита сохранены без изменения legacy-кода.
- Зафиксированы расхождения и недоопределённые детали: interpolation domain, фильтрация, strict monotonicity, CSV repair, channel validity и compensation sign.
- PT-004A/B/C: пользователь подтвердил соответственно **124/124**, **139/139**, **158/158 tests**; для PT-004C отдельно подтверждён `py_compile`.
- PT-004D: reader и 24 tests опубликованы; на момент этого этапа локальные compile/tests ещё не были подтверждены. Позднее подтверждены 200/200 focused tests и полный metadata-only прогон — см. раздел 8.
- `src/preprocessing.py`, raw CSV, NPZ/cache, EXP-001–013 и локальные артефакты пользователя не изменялись.

**Исторический следующий шаг (на момент этого этапа; позднее выполнен — см. раздел 8):** один локальный compile + full focused-suite прогон (ожидается 182 tests), затем metadata-only inventory реальных CSV через `scripts/inspect_torch_raw_csv.py`. По агрегированному результату реализовать raw-row normalization и сквозной `.pt` cache path; не добавлять отдельные test-only этапы без необходимости. До выбора unresolved compensation/channel/filter/interpolation policies не заявлять parity и не публиковать конкурсную BA.


## 8. PT-004D full-dataset normalization audit (ЗАКРЫТ 19.12.2026)

Цель — проверить **все 6 021 inventory-accepted CSV** ровно один раз, не строя features и не меняя normalization semantics.

### Реализация

- Существующий `scripts/inspect_torch_normalized_csv.py` расширен флагом `--full-audit`; существующий bounded one-file smoke mode сохранён. Второй CLI и второй normalizer не создавались.
- Используются существующие `read_raw_measurement_csv` и `normalize_raw_measurement_rows`. Full audit не меняет parsing/normalization policies.
- `RawCSVReadResult.physical_line_count` добавлен для точного счёта физических строк после полного CSV EOF, включая header и physical lines внутри quoted multiline fields.
- Для каждой accepted inventory entry выполняется одна попытка полного чтения и нормализации. Duplicate relative paths в inventory блокируют запуск до чтения файлов; unsafe paths, missing files и parse/normalization errors записываются per file.
- Сверяются file size и фактический header с bounded inventory. Полный проход сохраняет actual header schema variants и флаг header drift. Full-audit exit code остаётся nonzero при file errors, row-accounting errors или несовпадении file size/header с inventory snapshot.
- Pack и `experiment_class` сопоставляются через `reports/baseline/measurement_manifest.csv` (`pack`, `run_type`, `class_label`, `file_A/file_B`). Это project baseline manifest, а не утверждение об официальном organizer mapping. `run_type` и `class_label` сохраняются отдельно. Файлы вне manifest не получают inferred class из filename; для них experiment_class остаётся unknown.
- Competition protocol classes читаются только как reference. Phase label (`air/analyte/purge/unknown`) — отдельная ось; фаза `air` не переименовывается в competition class и class mapping не меняется.
- Per-file, per-Pack, per-Pack × manifest run_type и per-sensor experiment/side summaries содержат R1–R17 channel coverage. Для каналов отдельно даны raw denominator (все nonblank logical data records успешно прочитанных файлов) и accepted denominator. В каждой channel-absence сводке явно указано число successfully normalized files и сколько file errors осталось not assessed. Missing, invalid, finite numeric, below/above ADC range не смешиваются. Никакие значения не заполняются и не clipping.
- Температурные source/missing/invalid counts, phase/cycle distributions, original first-appearance group order, duplicate/rejected row diagnostics, short-series warnings и file accounting записываются metadata-only.
- Число уникальных `(UserLabel, Cycle)` groups само по себе не сравнивается с числом типов фаз: корректные три фазы в двух циклах дают шесть групп. Неполнота оценивается по отсутствующим ожидаемым фазам внутри каждого observed cycle и по неизвестным phase labels.
- Short-series warning использует число unique valid Timestamp rows после duplicate keep-first; подозрительно коротким считается ряд меньше 0.5×median в когорте Pack × manifest run_type при размере когорты не менее 5 файлов. Это warning only, без исключения файлов и без изменения normalizer.
- По каждому successfully read file сравниваются file size и фактический header с bounded inventory snapshot; actual header schema variants сохраняются отдельно. Это не byte-level hash comparison. Snapshot mismatch и file-level error явно блокируют успешный exit.
- Report outputs — локальные JSON и Markdown. Raw CSV, sensor values, curves, tensors and sample-level predictions не экспортируются.

### Деноминаторы

- physical file lines: физические строки, потреблённые CSV reader, включая header;
- logical data records: непустые logical CSV records после header;
- valid Timestamp: конечное число Unix ms, которое может быть преобразовано в UTC datetime;
- duplicate Timestamp: точное совпадение numeric timestamp; policy stable sort + keep-first — текущая legacy-compatible reconstruction, не официально подтверждённый код;
- accepted rows: unique valid-timestamp rows с непустыми UserLabel, usable cycle и конечной температурой из выбранных header columns;
- rejected rows: все остальные row-level rejects; duplicates выведены отдельно;
- raw channel coverage: finite numeric cell count / all nonblank logical data records;
- accepted channel coverage: finite numeric cell count / accepted normalized records.
- channel absence/header absence assessment uses successfully normalized files only; any full-file errors are counted separately as not assessed.
- invalid/out-of-ADC warning thresholds are explicit CLI parameters (defaults: 1.0% of raw logical data records per file).

### Закрытие PT-004D (19.12.2026)

- Полный metadata-only прогон по 6 021 accepted CSV выполнен. Отчёт существует локально в `%TEMP%`: `pt004d_normalization_full_audit.json` и `.md` (создан 18.12.2026 19:54 после checkout `b9131ca`); он не перезаписывался. JSON metadata-only; он крупный из-за per-file `duplicate_row_details`, Markdown — агрегированный.
- Фактически проверено: 6 040 CSV в inventory; **6 021 accepted**; **19 rejected**; одна схема из **59 columns**; 6 021/6 021 успешно нормализованы; **0 file errors**; **0 row-accounting failures**; 13 808 437 accepted rows; 46 779 rejected (`missing_user_label`); 5 290 917 duplicate Timestamp rows; 0 invalid Timestamp; 5 551 файл с out-of-ADC warning; 11 полностью пустых R-каналов (R3–R10, R13–R15).
- После последнего phase/cycle fix: focused suite **200/200 OK (7.105 s)**, отдельный `py_compile` — **exit code 0**. Полный project suite в этой сессии не перезапускался; исторически: 225 tests, 214 passed, 11 import errors из-за отсутствующих pandas/scikit-learn; assertion failures нет. Не устанавливать legacy dependencies в основное PyTorch-only окружение.
- Audit не выполняет segmentation, filtering, interpolation, conductance, compensation, feature construction, cache creation или training. **PT-004D завершён как CSV inventory and metadata-only normalization audit; это не означает завершения feature preprocessing или конкурсного ML pipeline.**
- Даже полный успешный audit не разрешает preprocessing parity: compensation sign, per-channel validity, interpolation domain, monotonicity, filter application/edge/short-series, sampling frequency/resampling и missing-R semantics остаются открытыми. См. [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md).
- Отдельный dataset-wide duplicate-Timestamp/UserLabel conflict audit не является повтором PT-004D: он исследует только duplicate groups; его результаты фиксируются отдельно в `%TEMP%` и в decision register.

**Следующий шаг:** не строить feature cache/7-class BA до решения открытых preprocessing policies; зафиксировать decisions и выполнить версионированный raw→feature orchestration. Legacy `src/preprocessing.py`, EXP-001–013 и старые отчёты не изменять.

## 9. Dataset-wide duplicate Timestamp / UserLabel conflict audit (19.12.2026)

Отдельный Standard Library-only streaming проход по всем 6 021 accepted CSV; не является повтором PT-004D и не строит features. Реализация: [scripts/audit_duplicate_timestamp_conflicts.py](../scripts/audit_duplicate_timestamp_conflicts.py); regression test: [tests/torch_native/test_duplicate_timestamp_conflict_audit.py](../tests/torch_native/test_duplicate_timestamp_conflict_audit.py). Отчёт: `%TEMP%\pt004d_duplicate_conflict_audit_20261219.json` (59 333 bytes) и `.md` (8 808 bytes); старые отчёты не перезаписывались.

- Покрытие: 6 021/6 021 файлов, 0 file errors, 0 size mismatches, 19 146 133 rows, 0 invalid Timestamp. Duplicate rows removed = **5 290 917**, точно совпадает с PT-004D и per-Pack counts. Всего **5 274 804 duplicate groups** (размер 2 — 5 258 691, размер 3 — 16 113; >3 нет); 10 565 721 rows in groups.
- Каналы: R1–R17 differ **0**; chip temperatures differ **0** во всех группах. BME688 differ 2 650 653; control differ 46 785; only auxiliary differ 2 671 209; only UserLabel differs 1 640; label+aux differ 2 761; all compared fields identical 2 599 194.
- UserLabel: identical 5 270 403 (15 572 all-blank, 5 254 831 same nonblank); conflicting **4 401**; blank+nonblank **1 483**; multiple distinct nonblank **2 918**; first row blank 17 055; exactly **1 483** groups where keep_first retains blank and discards nonblank. Total nonblank rows discarded by keep-first 5 275 338 (mostly identical-label duplicates, not all phase-label loss). Parsed phase-key conflicts also 4 401.
- Timestamp intervals after unique-Timestamp grouping: overall p50=100 ms, p95=100 ms, p99=110 ms; p50 Pack_1/2/3 = 100 ms, Pack_4 = 50 ms. Это описание cadence, не решение о filter `fs`; полное распределение — в JSON/MD.
- **Вывод:** для sensed R1–R17 и temperatures чипа keep_first безопасен (значения идентичны во всех группах); для фазовой разметки политика не нейтральна (1 483 группы с потерей nonblank label при сохраняемой blank-строке; 4 401 конфликтная группа). Duplicate policy остаётся PROVISIONAL и включён в [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md) как пункт 11.
- После добавления regression test: focused suite **201/201 OK**, `py_compile` exit 0.

