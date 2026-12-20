# Разъяснения организаторов — 18.12.2026

**Источник:** ответы, полученные командой на вводной конференции 18 декабря 2026 года. Это запись ответов организаторов, переданных пользователем; она не заменяет официальное положение хакатона.

## Зафиксированные ответы

| № | Тема | Ответ организаторов | Следствие для проекта |
|---:|---|---|---|
| 1 | Состав классов | Air является полноценным седьмым целевым классом; отсутствие аналита детектируется как отдельное событие. | Использовать 7 Pack-scoped классов: `air`, `Analyte_1` … `Analyte_6`. Air нельзя оставлять только фоном или control-only записью. |
| 2 | Target data / adaptation | Предпочтительнее всего перенос без показа модели синхронных пар. Затем — калибровка на одном аналите; далее на нескольких; наименее предпочтительна калибровка по синхронным парам всех аналитов. Причина — эксплуатационная сложность. | Основной baseline — strict zero-shot: target features/labels не используются при fit. Другие режимы не включать в основной результат без отдельного согласования и отчёта. Ответ задаёт приоритет подходов, а не формальный полный список разрешённых/запрещённых методов. |
| 3 | Синхронность test | Тест второго сенсора будет включать измерения, синхронные с обучающей выборкой первого сенсора, чтобы общие фоновые шумы/примеси воздуха были одинаковыми. | Cross-sensor evaluation — paired measurement evaluation: исходный сенсор участвует в обучении, соответствующий синхронный target-сенсор — в тесте. Pair ID нужен для evaluator/alignment, но не должен передаваться модели или использоваться для target adaptation. |
| 4 | Направления | Проверяется возможность переноса в обоих направлениях и в разных доменах; важен принцип переносимости, а не победа на одном домене. | Раздельно оценивать A→B и B→A для каждого Pack/domain. Единая формула агрегирования по четырём экспериментам пока не уточнена. |
| 5 | Облачные вычисления | Аренда ВМ, Kaggle и Colab допустимы, если обучение не зависит от внешнего сервиса и решение можно запустить локально без интернета. | Допускается внешний compute для разработки/обучения; финальный train/inference path должен быть воспроизводим локально и offline. |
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
- Explicit approval of the current candidate exp-pair map for each Pack; the conference answer confirms synchronised test data in principle, not the concrete mapping exp150/151, exp161/165, exp167/168, exp171/172.
- Exact label convention and physical interpretation for air measurements containing background impurities.
- Mapping of observed UserLabel phases `purge/analyte/air` to physical `p1/p2/p3`, including treatment of repeated phase blocks and multiple Cycle values.
- Whether target sensor calibration/adaptation methods below the zero-shot priority are allowed in a separate optional track; not relevant to the zero-shot baseline.

## Scope of current implementation update

This clarification set changes the new PyTorch-native runtime from six to seven classes and creates a separate competition protocol config. Historical EXP-001–013, their six-class configs, caches and metrics remain historical and are not rewritten.


## Статус вопроса № 10

**Ответ получен в переданной пользователем сводной таблице:** «Да допускается использовать». Использование BME688_H/T/P и других environmental parameters в качестве model inputs разрешено организаторами. Комментарий к Q10 в таблице пуст, поэтому отдельный формат/канал подтверждения не приписывается.

Разрешение не означает автоматическое включение всех дополнительных колонок. Перед реализацией проверить field coverage и числовое качество по Pack/sensor/class, единицы и семантику, наличие на обоих сенсорах в deployment и поведение при duplicate Timestamp. Dataset-wide duplicate audit ранее обнаружил отличия BME688 в 2 650 653 duplicate groups; текущий grouped numeric contract намеренно сосредоточен на MOX R1–R17 и chip temperatures и не задаёт aggregation policy для BME. До такого аудита BME остаётся разрешённым, но ещё не интегрированным candidate input; MOX/chip-temperature path сохраняется как проверенная основа. Strict zero-shot сохраняется: никакой target-side fit/calibration или cross-sensor joint feature construction.
