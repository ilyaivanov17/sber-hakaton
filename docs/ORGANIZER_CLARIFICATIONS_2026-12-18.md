# Разъяснения организаторов — 18.12.2026

**Источник:** ответы, полученные командой на вводной конференции 18 декабря 2026 года. Это запись ответов организаторов, переданных пользователем; она не заменяет официальное положение хакатона.

## Зафиксированные ответы

| № | Тема | Ответ организаторов | Следствие для проекта |
|---:|---|---|---|
| 1 | Состав классов | Air является полноценным седьмым целевым классом; отсутствие аналита детектируется как отдельное событие. | Использовать 7 Pack-scoped классов: `air`, `Analyte_1` … `Analyte_6`. Air нельзя оставлять только фоном или control-only записью. |
| 2 | Target data / adaptation | Предпочтительнее всего перенос без показа модели синхронных пар. Затем — калибровка на одном аналите; далее на нескольких; наименее предпочтительна калибровка по синхронным парам всех аналитов. Причина — эксплуатационная сложность. | Основной baseline — strict zero-shot: target features/labels не используются при fit. Другие режимы не включать в основной результат без отдельного согласования и отчёта. Ответ задаёт приоритет подходов, а не формальный полный список разрешённых/запрещённых методов. |
| 3 | Синхронность test | Тест второго сенсора будет включать измерения, синхронные с обучающей выборкой первого сенсора, чтобы общие фоновые шумы/примеси воздуха были одинаковыми. | Cross-sensor evaluation — paired measurement evaluation: исходный сенсор участвует в обучении, соответствующий синхронный target-сенсор — в тесте. Pair ID нужен для evaluator/alignment, но не должен передаваться модели или использоваться для target adaptation. |
| 4 | Направления | Проверяется возможность переноса в обоих направлениях и в разных доменах; важен принцип переносимости, а не победа на одном домене. | Раздельно оценивать A→B и B→A для каждого Pack/domain. Единая формула агрегирования по четырём экспериментам пока не уточнена. |
| 5 | Облачные вычисления | В ответе на вводной конференции ранее сообщалось, что аренда ВМ, Kaggle и Colab допустима при условии локального финального запуска. | **Исторический ответ superseded официальным Положением:** конкурсное обучение и проверка должны выполняться локально; внешние сервисы/облачные вычисления для этих этапов запрещены. Не использовать Q5 как разрешение на внешний compute в конкурсном цикле. |
| 6 | `example_run.ipynb` / preprocessing | Это внутренние артефакты организаторов; код pipeline не планируется предоставлять. Нужно самостоятельно воспроизвести processing по описанию, потенциально найти улучшения. | Не блокировать работу ожиданием notebook. Реализовать заново по доступному описанию и проверять все неоднозначности. Повторная сверка 20.12.2026 подтвердила, что baseline sign задан как air−p2; открытым остаётся mapping UserLabel phases purge/analyte/air к physical p1/p2/p3. |
| 7 | Непарные записи | Непарные измерения можно использовать при обучении классификатора на одном сенсоре; для тестирования переносимости их использовать не следует из-за различий фоновых шумов. | Unpaired source records допустимы в source-only training. Unpaired target records исключить из primary paired transfer TEST. Для первого baseline можно использовать paired-only train/test, затем отдельно оценить добавление unpaired source-only TRAIN. |
| 8 | Пустые каналы | Некоторые сенсоры могут иметь активное вещество не на всех дорожках; пустые каналы — нормальная ситуация. | Не требовать непустые R1–R17 для каждого Pack. Сохранять channel validity masks и проверять их корректно; не считать пустой канал ошибкой сам по себе. |
| 9 | Split | Каждая команда самостоятельно выбирает разбиение. | Не заявлять, что команда использует единый официальный split. Протокол и seed должны быть задокументированы и воспроизводимы. |
| 10 | Дополнительные входные признаки | **Да, допускается использовать** BME688_H, BME688_T, BME688_P и другие дополнительные environmental parameters (ответ в сводной таблице пользователя от 18.12.2026; отдельный комментарий/носитель ответа не указан). | Использование auxiliary/environmental fields разрешено. Это снимает organizer-level запрет, но не означает, что поля уже включены в preprocessing/model contract: отдельно проверить наличие, числовое качество, единицы/семантику и доступность на каждом сенсоре в deployment; определить обработку duplicate Timestamp и не использовать pairing/target information. |

## Дополнение по официальным baseline-документам (20.12.2026)

Повторная сверка исходных документов закрывает два вопроса, ранее ошибочно оставленные в follow-up:

- **Compensation sign:** конкурсное задание, стр. 3, и pipeline description §5 задают `(p1+p3)/2−p2`, то есть `air−p2`. Технический слайд стр. 6 показывает `p2−p2_air`, но примечание отсылает за точным знаком предоставляемого baseline к `data_preprocessing_pipeline.md`. Поэтому baseline sign не открыт.
- **Interpolation domain:** pipeline description §4 прямо задаёт cubic interpolation сопротивления R(T), затем `G=1/R`. Legacy conductance-first reconstruction не является альтернативной спецификацией организаторов. Boundary conditions/точная numerical parity закрытым transform-кодом остаются не подтверждены.
- **Filter parameters:** baseline задаёт Butterworth first order, `fs=40`, `fc=1`. Открытым остаётся resampling/time-base при observed cadence 100/50 ms и production Timestamp-gap boundary.

Техническое изображение физического процесса (air → air+analyte → air) не даёт само по себе однозначного соответствия с dataset UserLabel annotations `purge → analyte → air`; это отдельный вопрос, не следует выводить его из sign формулы.

## Технические решения команды

1. **Class order:** `air`, `Analyte_1`, `Analyte_2`, `Analyte_3`, `Analyte_4`, `Analyte_5`, `Analyte_6`; mapping всегда Pack-scoped, например `Pack_1::air`.
2. **Target-data policy:** strict zero-shot для основного baseline. Ни target TRAIN, ни target labels, ни paired target features, ни unsupervised alignment/calibration не используются при fit.
3. **Paired test:** target TEST record synchronised with a source TRAIN measurement. Matching key remains evaluator metadata; source/target feature tensors are opened independently and model API receives one sensor only.
4. **Unpaired records:** first benchmark uses the paired subset on both sides for direction-to-direction comparability. A second, clearly separated variant may add unpaired source-only measurements to TRAIN, because organizers explicitly allowed that. Never add unpaired target records to the paired TEST.
5. **Reporting:** keep per-Pack × direction results separate. Do not invent aggregation across the “four experiments” until organizer specifies which four and how to aggregate.
6. **Channel availability:** use masks/validity-aware transforms; absent sensor channels are not automatically discarded as corrupted samples.

## Remaining uncertainties requiring follow-up

- **Q10 — permission resolved:** организаторы разрешают дополнительные environmental inputs, включая BME688_H/T/P. Остаётся инженерная проверка их покрытия, единиц/семантики и наличия на обоих сенсорах в deployment; это не является открытым вопросом о допустимости.

- Exact definition of the “four experiments” and the final aggregation formula for Balanced Accuracy.
The Pack-pair mapping was confirmed by Q14 on 20.12.2026; explicit experiment-to-physical-sensor A/B mapping remains open.
- Exact label convention and physical interpretation for air measurements containing background impurities.
- Mapping of observed UserLabel phases `purge/analyte/air` to physical `p1/p2/p3`, including treatment of repeated phase blocks and multiple Cycle values.
- Whether target sensor calibration/adaptation methods below the zero-shot priority are allowed in a separate optional track; not relevant to the zero-shot baseline.

## Scope of current implementation update

This clarification set changes the new PyTorch-native runtime from six to seven classes and creates a separate competition protocol config. Historical EXP-001–013, their six-class configs, caches and metrics remain historical and are not rewritten.


## Статус вопроса № 10

**Ответ получен в переданной пользователем сводной таблице:** «Да допускается использовать». Использование BME688_H/T/P и других environmental parameters в качестве model inputs разрешено организаторами. Комментарий к Q10 в таблице пуст, поэтому отдельный формат/канал подтверждения не приписывается.

Разрешение не означает автоматическое включение всех дополнительных колонок. Перед реализацией проверить field coverage и числовое качество по Pack/sensor/class, единицы и семантику, наличие на обоих сенсорах в deployment и поведение при duplicate Timestamp. Dataset-wide duplicate audit ранее обнаружил отличия BME688 в 2 650 653 duplicate groups; текущий grouped numeric contract намеренно сосредоточен на MOX R1–R17 и chip temperatures и не задаёт aggregation policy для BME. До такого аудита BME остаётся разрешённым, но ещё не интегрированным candidate input; MOX/chip-temperature path сохраняется как проверенная основа. Strict zero-shot сохраняется: никакой target-side fit/calibration или cross-sensor joint feature construction.


## Дополнение: ответы организаторов от 20.12.2026 (вопросы №11–17)

| № | Тема | Ответ / статус | Следствие для проекта |
|---:|---|---|---|
| 11 | Агрегация BA₁/BA₂ | **Ответ не получен.** Поле ответа пустое. | Не вычислять официальный итоговый score; публиковать BA отдельно по Pack и направлению. |
| 12 | Target data / adaptation | Организаторы предпочитают перенос без показа синхронных пар. Далее по возрастанию эксплуатационной сложности: примеры одного аналита, нескольких аналитов, синхронные пары для всех аналитов. | Это ранжирование практической ценности, а не исчерпывающий формальный список разрешённых/запрещённых процедур. Primary остаётся strict zero-shot; target calibration/adaptation не включать без отдельного прямого подтверждения. |
| 13 | Cycle=1 и три фазы | Cycle=1 исторически сложилось и в этих экспериментах не имеет отдельного смыслового значения. Фазы задаются UserLabel: продувка, аналит, воздух; иногда аналитом выступает воздух. | Не трактовать Cycle=1 как номер одного из трёх физических циклов. Сохранять UserLabel как отдельную ось; mapping на физические p1/p2/p3 требует отдельной интерпретации. |
| 14 | Пары экспериментов Pack | Подтверждены: Pack_1 — exp150/exp151; Pack_2 — exp161/exp165; Pack_3 — exp167/exp168; Pack_4 — exp171/exp172. Синхронные эксперименты имеют одинаковые временные метки. В обозначении curiosity-1v17.150: curiosity-1 — стенд, 17 — номер чипа. | Считать перечисленные пары Pack подтверждёнными. Это само по себе не задаёт явное соответствие каждого experiment физическим обозначениям sensor A/B в нашем коде; его следует документировать отдельно. Для синхронности подтверждены одинаковые timestamps. |
| 15 | Отложенная выборка и объединение результатов | **Ответ не получен.** Поле ответа пустое. | Не считать текущую трактовку source held-out / paired target TEST и aggregation официальной; запросить точный hidden/deferred test protocol и формулу объединения. |
| 16 | Сдача без готовых весов | Организаторы ответили «да» на возможность сдать решение без готовых весов при условии полного переобучения из исходных данных. | Можно не передавать заранее обученные weights, если submitted code обеспечивает полное локальное переобучение из исходных данных. |
| 17 | Среда и время обучения | Ожидается Linux (вероятно Ubuntu 24/26), Python >=3.10. Достаточно указать точные версии Python и зависимостей; установочные пакеты прикладывать не нужно. Минуты-десятки минут обучения допустимы; сутки — нет. | Фактический train/inference environment ориентирован на Linux. Наша локальная разработка и проверки остаются Windows-only по решению пользователя; Linux runtime не проверялся и это нужно явно обозначать. |

**Статус после ответов 20.12.2026:** Q11 и Q15 без ответа; Q12 разъясняет предпочтительный порядок, но не является полной нормативной policy; Q13 и Q14 закрыты в пределах приведённого ответа; Q16 и Q17 отвечены. Пары Pack подтверждены, явное соответствие experiment→sensor A/B остаётся отдельным вопросом.


## Официальное Положение хакатона — технические требования (актуализация 21.12.2026)

Источник: [`Положение_хакатона_Сколтех_Сбер_ценные_призы.pdf`](../Положение_хакатона_Сколтех_Сбер_ценные_призы.pdf), раздел «Технические требования». Актуальный текст раздела предоставлен пользователем из официального PDF.

- ОС: Windows 10–11 или Ubuntu 22.04 и выше.
- Python 3.11 и выше; x64; оперативная память до 32 GB.
- Обучение локально; PyTorch и/или TensorFlow. Допускаются готовые модели с локальным inference.
- Внешние сервисы при обучении и проверке запрещены.
- Требуется повторное обучение с воспроизводимым результатом; сохранять seeds, конфигурации и версии библиотек.
- Техническая шкала — до 200 баллов (см. п. 9.3 Положения).

Эта спецификация заменяет более раннюю рабочую интерпретацию Q17 (Ubuntu 24/26, Python >=3.10) и ограничивает более ранний ответ Q5 про допустимость облачного compute: для конкурсного обучения и проверки действует требование локального выполнения без внешних сервисов. Python 3.10 остаётся в истории диагностических Windows-тестов, но не является соответствующей конкурсной средой. Фактический Windows 11 x64 + Python 3.12.1 тестовый путь соответствует ОС/архитектуре/минимуму Python; RAM ≤32 GB ещё не подтверждён измерением. Ubuntu/Linux runtime проекта пока не проверялся, но не требуется при использовании разрешённой Windows-среды.
