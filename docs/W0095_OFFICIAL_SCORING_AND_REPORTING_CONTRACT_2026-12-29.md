# W0095 — официальный scoring-контракт и матрица исследовательской отчётности

**Дата:** 2026-12-29  
**Тип:** documentation / preregistration contract; без экспериментов  
**Статус:** контракт отчётности зафиксирован; официальный BA1/BA2 aggregation остаётся OPEN.

## 1. Цель и границы

Свести подтверждённые правила официальной оценки и калибровки в однозначный внутренний контракт, не заполняя пробелы предположениями.

Проверены W0094, W0075, W0073, проектный реестр ответов организаторов, W0050, W0051, W0076, W0092, официальный регламент и действующие preregistration/checklist документы.

В этой итерации:
- не открывались raw CSV, cache tensors, predictions, checkpoints, Target, Target labels или Target-derived artifacts;
- не запускались обучение, inference, calibration, preprocessing, cache build или tests;
- не менялись код, configs, модели, исторические результаты и experiment artifacts;
- не выполнялись Git stage/commit/push и не менялись branch/HEAD.

## 2. Иерархия подтверждённых правил

### 2.1 Официальная верхнеуровневая формула

Подтверждено официальными материалами:

T = 100 × (BA1 + BA2)

- BA1 описана как Balanced Accuracy на исходном сенсоре.
- BA2 описана как Balanced Accuracy на другом сенсоре.
- Техническая шкала: 0–200 баллов.
- Дополнительно запрашиваются precision, recall и confusion matrices.
- WASS в просмотренных официальных материалах и проектном Q&A не определён. Не вычислять и не публиковать WASS как официальную метрику.

Формула подтверждена; это не означает, что подтверждены порядок вычисления BA1/BA2, Pack/direction weights или scored information regime.

### 2.2 Официальная граница входных данных и inference

Согласно W0075:
- официальный evaluation описан как вход одного Pack;
- вход содержит небольшую calibration portion и остальные measurements;
- схема с cross-Pack synchronized-pair table, построенной по остальным трём Packs, отклонена для этого evaluation path;
- не использовать межпаковые пары/статистики в официальном evaluation path без нового письменного разрешения.

Согласно W0073:
- оставшиеся измерения должны обрабатываться независимо, по одному файлу;
- не использовать весь Target Pack как совместный статистический пул для последовательного inference.

Это ограничения официального интерфейса. Они не дают разрешения на реальный запуск и не снимают W0036.

### 2.3 Calibration

Подтверждено:
- организаторы просят представить все поддерживаемые варианты и указать, какой вариант команда ожидает считать наиболее сильным;
- опции (1), (2), (3) должны оставаться отдельными режимами;
- в соответствующих разъяснениях выбранные calibration examples исключаются из BA;
- для synchronized Source/Target pair option пять пар названы хорошим объёмом; предпочтительно 1–2 analytes;
- точные calibration count, class composition, selection rule и score accounting по режимам не определены.

Не переносить «пять пар» на другие режимы и не объявлять это универсальным лимитом.

## 3. Неизвестные поля R1 — обязательные UNKNOWN

До однозначного письменного правила оставить UNKNOWN:

1. Как формируются BA1 и BA2 из Pack-level результатов.
2. Равный вес Packs, pooled aggregation или иной порядок.
3. Как направления A→B и B→A входят в BA1/BA2 и в каком порядке агрегируются.
4. Входят ли same-sensor controls в какой-либо официальный score component. Внутренняя практика проекта считает их диагностикой, но это не заменяет официальное подтверждение.
5. Считаются ли options (1), (2), (3) отдельно и как их результаты соотносятся с итоговым T.
6. Точное число и состав calibration examples для каждой опции.
7. Точная процедура исключения calibration examples из score для каждого режима.
8. Допустимость любого заранее вычисленного cross-Pack-derived information в официальном пути; текущая безопасная трактовка W0075 — не использовать.
9. Определение WASS.

**Provenance note:** архивный shared organizer inventory с нумерацией строк 1–115 явно помечен как общий реестр нескольких участников, не как список вопросов MOX. Его номера нельзя приписывать нашей команде или использовать как самостоятельное подтверждение scoring rule. В проверенных MOX-scoped документах отдельного подтверждённого ответа, который закрывал бы перечисленные поля R1, не найдено. Не ссылаться на неподтверждённый Q112 как на закрытие R1.

## 4. Обязательная матрица внутренней отчётности

Для каждого экспериментального результата сохранять атомарную детализацию:

| Pack | Direction | Source sensor | Eval sensor | Mode | Class | Support | Recall | Precision | BA context |
|---|---|---|---|---|---|---:|---:|---:|---:|
| P1–P4 | A→B / B→A | A / B | B / A | explicit mode | air, Analyte_1…6 | n | value | value | value |

Требования:
- каждый Pack содержит собственную семиклассовую онтологию; Analyte_i не объединять между Packs;
- показывать оба направления отдельно;
- показывать support и recall для каждого класса; precision и confusion matrix также сохранять;
- BA на уровне Pack × direction вычислять по семи классам этого Pack при наличии требуемого class support; неполные/неопределённые случаи явно маркировать;
- same-sensor A→A/B→B показывать в отдельном diagnostic разделе, не смешивать с cross-sensor transfer;
- не скрывать отсутствующие классы, исключённые файлы или неполное покрытие усреднением.

### 4.1 Допустимые внутренние сводки

Можно показывать:
- восемь контекстов P1–P4 × A→B/B→A;
- внутреннее невзвешенное среднее восьми context-level BA;
- внутреннее среднее по четырём Pack после предварительного объединения направлений по явно указанному правилу;
- среднее/разброс по folds/seeds и доверительные интервалы, если метод оценки неопределённости описан.

Каждая такая величина должна иметь маркировку **INTERNAL / RESEARCH-ONLY / PROVISIONAL** и точное определение знаменателя, весов, обработки отсутствующих классов и folds.

Запрещено:
- называть эти сводки BA1, BA2 или official T;
- умножать их на 100 и представлять как конкурсные баллы;
- выбирать модель по неоговорённому агрегату;
- подменять отсутствие official aggregation собственным предположением.

## 5. Разделение информационных режимов

| Режим | Информация при fit/adaptation | Статус отчётности |
|---|---|---|
| Strict single-source zero-shot | Labels и fit-параметры только из одного Source sensor; Target не используется для fit | Основной строгий research baseline; не называть official BA без подтверждённого evaluation mapping |
| Source-DG | Размеченный один Source sensor + неразмеченный второй Source sensor | Отдельный режим; не strict zero-shot |
| Non-strict both-Source augmentation | Размеченные данные обоих Source sensors | Отдельный режим; не strict zero-shot |
| UDA | Неразмеченные данные целевого домена используются для адаптации | Отдельно; требует разрешённого протокола и disjoint evaluation |
| Few-shot / labeled calibration | Размеченные calibration examples целевого сенсора | Отдельно; calibration IDs исключить из scored BA там, где это предусмотрено |
| Synchronized-pair calibration | Размеченные синхронные Source/Target пары | Отдельная calibration option; не zero-shot; соблюдать one-Pack official boundary |

Нельзя смешивать эти режимы в одной сравнительной колонке без явной маркировки режима, доступных labels, calibration budget и исключённых IDs.

## 6. Калибровочный accounting contract

Для каждого будущего разрешённого calibration run фиксировать:
- option/mode ID;
- Pack и sensor side;
- calibration sample IDs, file hashes, classes и число примеров;
- синхронные pair IDs и правило сопоставления, если применимо;
- все fit/adaptation операции и их входные данные;
- scored/evaluation IDs;
- проверку calibration IDs ∩ scored IDs = ∅;
- явное подтверждение per-file inference и отсутствия общих Target batch statistics;
- неизвестные правила официального score accounting не заполнять локальными предположениями.

Пока exact calibration protocol и W0036 hold не закрыты, этот раздел является контрактом будущего аудита, а не разрешением запускать калибровку.

## 7. Gates и текущий статус

| Gate | Статус после W0095 | Что требуется |
|---|---|---|
| R1 top-level formula | CONFIRMED | T = 100 × (BA1 + BA2) |
| R1 Pack/direction aggregation | OPEN / UNKNOWN | Однозначный официальный scoring specification |
| R1 mode scoring/accounting | OPEN / UNKNOWN | Правило сравнения/учёта options и calibration exclusion |
| W0075 one-Pack boundary | CONFIRMED | Не использовать cross-Pack pair table в official path |
| Per-file inference | CONFIRMED | Каждый оставшийся файл независимо |
| H1 / Q40 real eligibility | OPEN / NOT PROVEN | Реальные timestamp-bound annotations, независимые reviewers, adjudication и coverage |
| R2 physical identity | BLOCKED / UNKNOWN | Authoritative experiment → physical sensor/chip → A/B → channel crosswalk |
| Pack-local chemistry | BLOCKED / UNKNOWN across Packs | Authoritative chemistry crosswalk; до него labels остаются Pack-local |
| W0036 | ACTIVE / HOLD | Отдельное решение владельца и прохождение preregistration gates |
| H2 independent Target evaluation | OPEN | Отдельно разрешённый независимый evaluation path |
| H3 preregistration freeze | OPEN | Заполнить только подтверждённые поля, UNKNOWN оставить явными |
| H4 compute cap | PARTIAL | Закрыть измерение бюджета для конкретного разрешённого эксперимента |

## 8. Следствия для экспериментов и публикации цифр

1. Все M41/M42/M34 и прочие исторические метрики сохраняют собственный режим и caveats; W0095 не меняет их классификацию.
2. Source OOF BACC — исследовательская Source proxy, не official BA1/BA2 и не official T.
3. M34 P4 ≈0.6571 остаётся локальным non-strict результатом P4 на трёх датах; не переносить его на strict zero-shot, все Packs или официальный score.
4. M42 FSEL — Source-DG; exploratory P4 FSEL200 не становится nested-confirmed.
5. Никаких новых training/inference/calibration/Target операций из W0095 не следует.
6. H1/Q40, R2 и W0036 остаются открытыми; W0095 не является Training GO.

## 9. Следующая итерация

Рекомендуемый следующий шаг W0096: read-only audit существующих scoring/reporting scripts и исторических report headers, чтобы найти места, где Source BACC/proxy или внутренние агрегаты могут быть ошибочно названы BA1/BA2/official score. Не открывать predictions/raw/cache/Target; читать только код и текстовые отчёты. Любые исправления — только в новой документации/отдельном патче после перечисления конкретных мест, без изменения исторических артефактов.

**Решение W0095: ACCEPT — documentation contract established; official aggregation remains OPEN; no training authorization.**


## Correction note — Q112 lead retained as partial evidence (29.12.2026)

A prior project handoff records the substance of Q112 as: macro Balanced Accuracy over the seven classes is computed per Pack, then averaged across the four Packs. This is relevant evidence and must not be silently discarded.

However, the exact primary Q112 source row and its scope were not present in the MOX-scoped files opened during W0095. The shared organizer inventory 1–115 is explicitly an archive of multiple participants, and W0050 warns that row ownership cannot be inferred. Therefore:
- retain the Q112 wording as a **PARTIAL / PROVISIONAL aggregation clue** in the project evidence register;
- it supports the hypothesis that Pack-level seven-class BA is calculated before an equal average over four Packs;
- it does **not yet establish** how BA1 and BA2 map to source/other sensor, how A→B and B→A directions combine, whether each direction is a separate BA component, or how options (1)–(3) affect official T;
- do not claim R1 fully resolved from Q112 alone;
- before freezing the scoring adapter, recover the exact Q112 row/source and confirm whether the statement applies to both BA1 and BA2 or to a different reporting metric.

This correction supersedes the earlier sentence in this report that said no Q112 resolution was found: the correct status is **Q112 partial clue recorded; provenance/scope and BA1/BA2-direction mapping still require verification**.
