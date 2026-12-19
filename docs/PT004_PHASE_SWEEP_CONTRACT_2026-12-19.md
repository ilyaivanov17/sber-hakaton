# PT-004 — контракт фазовой сегментации и выбора cooling/heating sweeps

**Дата:** 19.12.2026  
**Этап:** P2.3 — phase/sweep selection contract  
**Статус:** проектная семантика синхронизирована с normalizer/segmentation/`PreprocessingSpec` и regression tests; пользователь подтвердил полный `tests\\torch_native` suite 241/241 OK и `py_compile` изменённых source/test modules passed (20.12.2026). Bounded differential readiness audit на исходных CSV ещё ожидает выполнения. Organizer parity не заявляется.  
**Связанные документы:** [decision register](PT004_PREPROCESSING_DECISION_REGISTER.md), [validity masks specification](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md), [organizer follow-up questions](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md), [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md).

## 1. Основание и фактические границы

Действующая реализация `segment_timestamp_groups` уже:
- принимает grouped timestamp records и сохраняет все исходные группы в результате;
- формирует непрерывные LABELED blocks по паре `(phase, cycle)`;
- завершает block на смене phase/cycle, AMBIGUOUS/UNLABELED и временном разрыве;
- не соединяет блоки через такие границы;
- ищет самые длинные непрерывные heating/cooling runs по среднему chip temperature;
- требует явный `tie_break_policy` и явный `max_timestamp_gap_ms`;
- fail-closed завершает сегментацию, если внешний объект помечает неизвестную фазу как LABELED.

Полный dataset audit от 19.12.2026 наблюдал в 6 021/6 021 принятых файлах три фазы первого появления `purge → analyte → air` и `Cycle=1`. Это наблюдение о текущих данных, а не официальное доказательство того, что все будущие measurements всегда будут иметь только один цикл.

## 2. Канонизация UserLabel и неизвестные фазы

### 2.1. Разрешённые phase labels

После trim и casefold распознаются только явно перечисленные aliases:
- `air` / `воздух` → `air`;
- `analyte` / `аналит` → `analyte`;
- `purge` / `продувка` → `purge`.

Каноническая phase order для baseline — `purge → analyte → air`. Competition target classes `air` и `Analyte_1…Analyte_6` остаются независимыми от этих process-phase annotations.

### 2.2. Unknown nonempty UserLabel — fail-closed на normalization boundary

**Решение проекта:** неизвестная непустая phase string не должна получать `LABELED` только потому, что несколько duplicate rows содержат одинаковую строку.

После реализации правила:
- numeric timestamp group сохраняется;
- annotation получает `AMBIGUOUS`, `phase=None`, `cycle=None`;
- оригинальные значения остаются в `raw_user_labels`;
- добавляется машинно-читаемая diagnostic reason, например `UNKNOWN_PHASE_LABEL`;
- такой group не участвует в фазовой сегментации и является hard boundary;
- запрещено угадывать alias, заменять unknown label соседней фазой или удалять numeric payload.

Существующие правила сохраняются: полностью пустая разметка → `UNLABELED`; конфликтующие nonempty labels, blank+nonblank duplicate group и несогласованный/missing cycle → `AMBIGUOUS`. Fail-closed guard в `segment_timestamp_groups` остаётся второй линией защиты для malformed внешних grouped objects.

**Реализация:** `_canonical_phase` теперь возвращает только явно разрешённые canonical aliases. Любая неизвестная непустая метка даёт `AMBIGUOUS`, `phase=None`, `cycle=None`, сохраняет raw labels и код `UNKNOWN_PHASE_LABEL`; numeric group сохраняется. Защита в segmentation от malformed внешних `LABELED` объектов оставлена.

## 3. Формирование continuous phase blocks

Входные timestamp groups должны быть в строго возрастающем порядке после группировки exact duplicate timestamps. Для каждого group:

1. Только `LABELED` с известной canonical phase и нормализованным Cycle может войти в phase block.
2. Последовательные группы с одинаковыми `(phase, cycle)` объединяются в один continuous block, если timestamp gap не превышает явно переданный `max_timestamp_gap_ms`.
3. Смена phase или Cycle закрывает текущий block до обработки следующего.
4. `AMBIGUOUS` и `UNLABELED` закрывают текущий block и сами в block не включаются.
5. Разрыв timestamp строго **больше** `max_timestamp_gap_ms` закрывает block; равенство cutoff само по себе block не разрывает.
6. Нельзя соединять блоки через annotation boundary или timestamp gap. Все numeric groups остаются в исходном порядке в `PhaseSegmentationResult.groups`, независимо от feature eligibility.

`max_timestamp_gap_ms` остаётся обязательным явным параметром без production default. Значения 10× median cadence из P1 — только PROVISIONAL diagnostic policy, не production/organizer default.

## 4. Выбор directional sweep

### 4.1. Температурная координата

Для каждого timestamp group используется среднее выбранных chip-temperature values, как в текущей реализации. Источник temperature columns определяется normalization layer. Отсутствующая или non-finite temperature не должна незаметно заменяться соседним значением; она остаётся ошибкой/diagnostic input contract.

### 4.2. Квалификация соседнего шага

Порог остаётся документированным `direction_threshold_c = 0.2 °C` с **строгими** сравнениями:
- heating: `T[i+1] - T[i] > 0.2 °C`;
- cooling: `T[i+1] - T[i] < -0.2 °C`.

Значение ровно +0.2 °C или −0.2 °C не удовлетворяет условию. Квалифицирующие соседние шаги должны образовывать непрерывный run. Границы выбранного sweep включают обе крайние timestamp samples.

### 4.3. Самый длинный run и tie-break

**Решение проекта для primary preprocessing:** выбрать run с максимальным числом включённых timestamp samples. Если несколько runs имеют одинаковую максимальную длину, выбрать **самый ранний по Timestamp** run (`earliest`).

Обоснование: детерминированное хронологическое правило, не зависящее от target sensor, target labels или metric performance; обе функции/тесты уже поддерживают такую политику. `latest` остаётся допустимым explicit option для изолированных diagnostics/research, но не primary preprocessing policy.

Это проектный tie-break, а не подтверждённое organizer правило. В versioned `PreprocessingSpec` default установлен `earliest`; schema/identifier повышены до v2, поэтому fingerprint меняется. Segmentation API по-прежнему требует явный аргумент tie-break, который primary caller должен брать из spec; explicit `latest` остаётся диагностическим вариантом.

### 4.4. Минимальная длина sweep

**Правило проекта:** найденный directional run считается интерполяционно пригодным только при наличии не менее **4 distinct temperature samples**. Это следует из уже заданного `interpolation_min_points = 4` для cubic interpolation. Поскольку каждое qualifying adjacent step имеет строго ненулевое изменение температуры более 0.2 °C, выбранный run монотонен и его sample temperatures различны.

Разделять два понятия:
- **sweep detected** — найден хотя бы один qualifying adjacent step и можно сохранить диагностические `SweepBounds`;
- **sweep interpolation-eligible** — выбранный самый длинный run содержит ≥4 samples.

Если longest run содержит 2 или 3 samples, сохранять его bounds/длину для диагностики, но считать направление `TOO_SHORT`; не передавать его cubic interpolation. Если qualifying run отсутствует, статус направления — `MISSING`. Не заменять короткий longest run более коротким или несвязным набором точек.

После downstream filtering/monotonicity transformation число usable distinct temperatures нужно проверить повторно: если их стало меньше четырёх, соответствующая channel/phase curve не проходит interpolation eligibility. Filter-specific minimum samples остаётся отдельной открытой policy и может быть строже.

**Реализация:** `SweepStatus` разделяет `READY / MISSING / TOO_SHORT` для cooling и heating. Bounds 2–3 sample сохраняются диагностически, но не проходят eligibility; минимум берётся из `DEFAULT_PREPROCESSING_SPEC.interpolation_min_points=4`.

## 5. Структурный контракт одного feature measurement

Для primary baseline measurement считается sweep-ready только если выполняются все условия:
1. Ровно три continuous phase blocks.
2. Ровно один block каждой canonical phase: `purge`, затем `analyte`, затем `air`; нет повторного phase block.
3. Все три blocks имеют один и тот же normalized Cycle.
4. В каждом block есть interpolation-eligible cooling и heating sweeps (каждый ≥4 distinct temperature samples).
5. Нет backward phase transition, перепутанного порядка, пропущенной phase или дополнительного cycle.

Следствия:
- Phase block, разбитый на два из-за gap, `AMBIGUOUS` или `UNLABELED`, не склеивается. Повторный block той же phase делает эту measurement неготовой для текущей трёхфазной compensation.
- Несколько Cycle не смешиваются. `cycle=1` — единственная наблюдаемая схема текущего dataset audit, не универсальный default.
- Не выбирать первый/последний цикл и не усреднять cycles автоматически.
- До отдельного organizer clarification и новой архитектуры multi-cycle/split-phase measurement сохраняет все numeric groups и segmentation diagnostics, но не допускается в primary raw-to-feature transform.
- `AMBIGUOUS`/`UNLABELED` groups между различными canonical phases могут остаться вне phase blocks, при этом numeric payload сохраняется. Сам факт таких групп не является причиной удалить measurement, если три требуемых blocks остаются однозначными и все условия выше соблюдены.
- `PhaseSegmentationResult.feature_ready` означает только прохождение segmentation/sweep gate. Это ещё не гарантия успешной filtering, interpolation, compensation или полного feature tensor; downstream stages могут дополнительно признать curve/channel ineligible.

## 6. Матрица статусов и диагностик

Минимально необходимое диагностическое представление для каждой phase/direction:
- `MISSING` — qualifying adjacent run не найден;
- `TOO_SHORT` — longest run найден, но содержит только 2–3 samples;
- `READY` — longest run содержит ≥4 samples;
- выбранные bounds, sample count, start/end Timestamp и фактический temperature range;
- tie-break policy и direction threshold, использованные при выборе.

Для measurement-level gate сохранять причины: неизвестная phase label, missing/ambiguous annotation boundary, repeated/split phase, unexpected phase order, multiple/mismatched Cycle, missing/short directional sweep, timestamp gap split. Диагностика не должна превращать numeric groups в rejected rows.

## 7. Что остаётся открытым

- Production значение `max_timestamp_gap_ms`: 10× cadence остаётся только diagnostic policy.
- Filter application/edge/short-series policy и minimum filter samples.
- Какой interpolation domain выбрать и что делать с non-monotonic temperature points после filtering.
- ADC out-of-range clip/reject и missing/invalid resistance fill policy.
- Compensation direction и organizer parity.
- Допустимость отдельной обработки нескольких cycles/split-phase измерений; подготовлен follow-up вопрос №16 организаторам.
- После реализации minimum 4 samples нужно проверить влияние на старый P1 feature-ready denominator. Старые P1 counts вычислены по прежнему predicate «оба sweep bounds существуют»; без differential check их нельзя объявлять результатом нового P2.3 gate.

## 8. Required synthetic regression tests

1. Strict threshold: ±0.2 °C не qualify; значения за порогом qualify.
2. Longest contiguous run wins; endpoints both included.
3. Equal longest runs choose earliest Timestamp in primary policy; explicit `latest` remains diagnostic-only.
4. One qualifying delta → detected candidate with 2 samples, status TOO_SHORT.
5. Two consecutive qualifying deltas → 3-sample candidate, status TOO_SHORT.
6. Three consecutive qualifying deltas → 4-sample candidate, status READY.
7. No qualifying steps → MISSING, with raw groups retained.
8. Split phase by gap / AMBIGUOUS / UNLABELED → two blocks are not merged and measurement gate fails if this repeats a required phase.
9. Phase and Cycle transition closes the current block; all group records survive.
10. Multiple cycles / mixed Cycle across three phases → not ready; no auto-selection or cross-cycle compensation.
11. Unknown nonempty label becomes AMBIGUOUS at normalization boundary, keeps raw text and diagnostic reason, and never reaches LABELED segmentation.
12. Blank labels remain UNLABELED; known duplicate conflict remains AMBIGUOUS.
13. Timestamp gap strictly greater than cutoff splits; equality does not; production cutoff must be explicit.
14. Full input group tuple and numeric values are preserved exactly through segmentation, including boundary groups.

## 9. Граница готовности P2.3

**Документационная часть P2.3:** определены canonical phase aliases, fail-closed policy для unknown labels, непрерывные block boundaries, primary tie-break `earliest`, минимум 4 distinct temperature samples для cubic eligibility, handling missing/short sweeps и однократная трёхфазная/одноцикловая readiness condition.

**Инженерная синхронизация P2.3 опубликована:** unknown→AMBIGUOUS, spec v2 с `earliest`, per-direction short-sweep diagnostics, min-four gate и exact-three-block measurement gate реализованы; добавлены regression tests. Локальные `py_compile`/unit tests подтверждены пользователем: 241/241 tests OK и compile passed (20.12.2026). Bounded differential impact check старых P1 readiness counts на локальных исходных CSV остаётся обязательным; до его проверки, остальных unresolved preprocessing policies и утверждения feature contract cache/training не разблокируются.
