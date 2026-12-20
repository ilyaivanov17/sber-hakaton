# Актуальные вопросы организаторам — статус на 21.12.2026

**Статус:** draft уточнён, письмо ещё не отправлено. Ответы из сводной таблицы 20.12.2026 учтены. Pack-пары повторно подтверждать не нужно.

## Оставшиеся вопросы

| Тема | Статус |
|---|---|
| Физическое соответствие experiment → sensor A/B и правило pairing отдельных files | Pack pairs подтверждены Q14; буквенное A/B mapping — **OPEN** |
| Формула BA₁/BA₂, веса четырёх сценариев/экспериментов и объединение A→B/B→A | **OPEN**, Q11 и Q15 без ответа |
| Source held-out, paired target TEST, deferred/hidden protocol | **Частично:** Q3 подтвердил синхронный target TEST относительно source TRAIN; Q9 — команды выбирают split; точная формула и held-out design из Q15 остаются без ответа |
| Timestamp cadence, resampling к fs=40 Hz и production gap boundary | **OPEN** |
| UserLabel purge/analyte/air → физические p1/p2/p3 | **Частично:** Cycle=1 историческое поле по Q13; mapping физическим фазам остаётся OPEN |
| Допустимость optional target calibration/adaptation | **Частично:** Q12 задаёт приоритет strict zero-shot, но не полную formal policy |

## 1. Физическое соответствие A/B

Организаторы подтвердили пары: Pack_1 exp150/exp151, Pack_2 exp161/exp165, Pack_3 exp167/exp168, Pack_4 exp171/exp172. Синхронные эксперименты имеют одинаковые Timestamp. Просим уточнить, какой experiment в каждой паре физически соответствует sensor A, а какой sensor B, и достаточно ли точного Timestamp вместе с analyte/session metadata для pairing.

## 2. Агрегация BA₁/BA₂ — Q11 и Q15

Формула задания: T = 100 × (BA₁ + BA₂). Ответа на уточнение пока нет. Просим уточнить определения BA₁/BA₂, какие четыре сценария/эксперимента входят в агрегацию и какие веса применяются. Как объединяются Pack и оба направления A→B/B→A: macro-average, pooled predictions или иная схема? Просим привести числовой пример.

До ответа проект продолжает публиковать метрики отдельно по Pack и направлению; официальный aggregate score не рассчитывается.

## 3. Held-out/deferred/hidden protocol — Q15

Просим уточнить, используются ли для BA₁ отложенные source measurements, синхронен ли target TEST именно с source TRAIN или source held-out, как формируются четыре сценария и есть ли отдельная hidden/deferred выборка.

## 4. Timestamp cadence и gaps

Baseline задаёт Butterworth fs=40 Hz, fc=1 Hz; медианный Timestamp interval — около 100 ms в Pack_1–Pack_3 и 50 ms в Pack_4. Нужно ли ресемплировать к 25 ms до фильтрации? Какой gap разрывает continuous segment и одинаковы ли правила по Pack? Текущие 1 000/500 ms — provisional, не organizer-approved.

## 5. UserLabel phases и физические p1/p2/p3

Q13 пояснил, что Cycle=1 — историческое поле, а три участка определяются UserLabel. Просим уточнить, как purge/analyte/air соотносятся с физическими p1/p2/p3 и как обрабатывать повторные phase blocks или несколько физических циклов в одном measurement.

## 6. Optional target adaptation — Q12

Организаторы предпочитают strict zero-shot; калибровка на одном аналите, нескольких аналитах и синхронных парах имеет возрастающую эксплуатационную сложность. Просим уточнить, какие optional режимы допускаются отдельно и разрешены ли неразмеченные target examples. Primary strict zero-shot от этого вопроса не меняется.

## Уже определено официальными материалами — не спрашивать повторно

### Compensation direction — baseline specified; прежний Q14 снять с follow-up

В [конкурсном задании, стр. 3](../official/Challenge_final_%D0%97%D0%B0%D0%B4%D0%B0%D0%BD%D0%B8%D0%B5.txt) прямо заданы:

- cooling: `(p1c + p3c)/2 − p2c`;
- heating: `(p1h + p3h)/2 − p2h`;
- знак baseline: `air − p2`.

То же следует из [описания pipeline от 14.07.2026](../2026.07.14%20-%20data_preprocessing_pipeline.md), раздел 5. На слайде 6 технического описания показана физическая разность `p2 − p2_air`, но примечание под слайдом прямо отсылает за параметрами и знаком baseline к `data_preprocessing_pipeline.md`. Поэтому для воспроизведения baseline применяем именно `air − p2`. Это фиксирует sign формулы, но не закрывает отдельный вопрос о сопоставлении UserLabel names с физическими p1/p2/p3.

### Interpolation domain — baseline specified; отдельный вопрос снять

В [описании pipeline от 14.07.2026](../2026.07.14%20-%20data_preprocessing_pipeline.md), раздел 4, указано: сначала cubic interpolation сопротивления `R(T)`, затем `G(T)=1/R(T)`. Это baseline domain `resistance`. Legacy reconstruction, в которой conductance вычисляется до interpolation, не меняет формулировку официального baseline. Детали реализации cubic spline (например, boundary conditions) и parity с закрытым transform-кодом остаются отдельными инженерными ограничениями, но выбирать между resistance/conductance организаторов больше не спрашиваем.

### Filter sampling frequency

Baseline явно задаёт `fs=40` и `fc=1` для фильтра Butterworth. Открытым остаётся не значение fs, а связь этого параметра с фактическим Timestamp cadence, resampling и gap boundaries (вопрос 3 выше).

### Q10 — допустимость BME/environmental inputs: RESOLVED

В переданной пользователем сводке ответов организаторов указано: **«Да допускается использовать»** BME688_H/T/P и другие environmental parameters. Вопрос о допустимости закрыт; повторно задавать его не нужно. Read-only аудит coverage, semantics, deployment availability и duplicate-Timestamp handling остаётся отдельной последующей инженерной задачей.

### Ранее сообщённая семантика класса air (не путать с ответом Q13 от 20.12.2026)

Пользователь ранее сообщил разъяснение: фоновые примеси без целевого аналита остаются классом air; смесь, содержащая целевой аналит, относится к классу этого целевого аналита. Дата ответа и письменный источник здесь **не зафиксированы**; не приписывать ответу дату или документ.

## Q12 — target-data policy: дополнительные детали beyond strict zero-shot

Q15 не входит в основной список четырёх вопросов и не блокирует strict zero-shot baseline. Ответ организаторов задаёт приоритет полного zero-shot перед калибровкой, но не формально перечисляет все разрешённые режимы. При необходимости этот вопрос можно вынести отдельно; target adaptation не включать в основной fit/score без явного разъяснения.

---

## Готовый draft письма организаторам

**Статус:** подготовлен к отправке, но ещё не отправлен.

Здравствуйте!

Спасибо за предыдущие разъяснения. Мы учли подтверждение Pack-пар exp150/151, exp161/165, exp167/168 и exp171/172, а также приоритет strict zero-shot. Просим уточнить оставшиеся вопросы: физическое соответствие experiment A/B; точное определение и агрегацию BA₁/BA₂; формирование source held-out/deferred/hidden-test; связь Timestamp cadence с fs=40 Hz и gap boundary; mapping UserLabel purge/analyte/air на физические p1/p2/p3; формальную допустимость optional target calibration.

Будем признательны за точную формулу/числовой пример итоговой метрики и описание split protocol.

С уважением,
Команда проекта

**Отправка:** не выполнена. Подтверждённые Pack-пары, разрешение environmental inputs, семантика Cycle=1, возможность сдачи без ready weights и требования к среде повторно не запрашиваются.
