# План этапов: PyTorch-only pipeline и журнал работ

**Актуальность:** 18.12.2026  
**Репозиторий:** `ilyaivanov17/sber-hakaton`  
**Рабочая ветка:** `exp011-model-development`  
**Статус:** PT-001–PT-003 и PT-005A–PT-005C2 завершены и локально проверены; PT-005D (fold/dataset/single-fold transfer inference integration) реализован, локальная проверка ожидается; PT-004 заблокирован до получения официального preprocessing reference. Архитектура: [PYTORCH_ONLY_ARCHITECTURE.md](PYTORCH_ONLY_ARCHITECTURE.md).

> **Этот файл — единственная точка правды о текущем этапе инженерной миграции.**  
> `docs/PROJECT_STATUS.md` остаётся источником фактов о завершённых исследованиях и метриках. Этот файл отвечает на вопросы: что делаем сейчас, что уже завершили, что заблокировано, что делать следующим и какие правила нельзя нарушать.

## 1. Как не терять контекст между сессиями

### В начале каждой рабочей сессии

1. Проверить, что работа ведётся в `exp011-model-development`, не в `main`.
2. Прочитать `AGENTS.md`, этот файл, `docs/PROJECT_STATUS.md` и `docs/CHATGPT_HANDOFF.md`.
3. Прочитать исходный код и тесты, относящиеся к **текущей задаче**.
4. Продолжать только задачу, указанную в разделе «Текущая задача». Не начинать параллельно следующий этап, пока критерии текущего этапа не выполнены или явно не зафиксирован блокер.

### В конце каждой рабочей сессии

Обязательно обновить этот файл:
- статус текущего этапа и задачи;
- какие файлы реально изменены;
- какие проверки действительно выполнены и их результат;
- какие вопросы или блокеры остались;
- ровно один следующий конкретный шаг.

Не отмечать задачу выполненной по намерению или по написанному коду. Статусы проверок фиксировать отдельно: `not run`, `compile passed`, `unit tests passed`, `smoke passed`, `full run passed`, `reviewed`. Не утверждать, что локальная команда выполнена, пока нет реального лога пользователя или доступного подтверждения запуска.

### Правило восстановления

Если содержание чата расходится с этим файлом или файлами репозитория, сначала сверить ветку, коммиты, файлы и логи. Не восстанавливать статус по памяти ассистента. Не просить пользователя повторно сообщать сведения, которые уже зафиксированы в репозитории.

## 2. Зафиксированное техническое решение

Пользователь выбрал **PyTorch как единственный численный и ML framework всего финального проекта**, а не только нейросетевой модели.

В финальном вычислительном pipeline:
- PyTorch выполняет все численные операции и операции с тензорами: фильтрацию, интерполяцию, вычисление проводимости, компенсацию, маски, признаки, нормализацию, отбор признаков, обучение, inference и метрики.
- Python Standard Library используется для файлового ввода-вывода, CSV/JSON, конфигураций, логирования, CLI и управления экспериментами.
- NumPy, pandas, SciPy и scikit-learn не используются в финальном вычислительном pipeline.
- Не использовать мосты через NumPy: `torch.from_numpy()`, `.numpy()`, `np.load()` и аналогичные пути не должны оставаться в финальном train/inference path.
- Формат новых численных артефактов — PyTorch tensors / `.pt`, если отдельный формат не обоснован и не согласован.

Это более строгое внутреннее требование проекта. Официальное соответствие выбранного подхода всё ещё ожидает письменного подтверждения организаторов.

## 3. Неизменяемые ограничения

1. Работать только в `exp011-model-development`; `main` не менять.
2. Исторические EXP-001–013 не переписывать. В частности, EXP-012 и EXP-013 остаются архивными PyTorch/NumPy research runs и не объявляются полностью PyTorch-only.
3. Не менять `src/preprocessing.py`, существующий baseline NPZ cache и результаты старых экспериментов до отдельного parity-протокола и решения о миграции.
4. Официальный `example_run.ipynb` и transform-классы пока не получены. Текущий preprocessing — реконструкция по текстовому описанию, не подтверждённая копия.
5. Не угадывать знак компенсации: в конкурсном описании записано `air - analyte`, а на техническом слайде есть обратная запись. Этот вопрос остаётся открытым.
6. До письменного подтверждения организаторов не использовать target TRAIN, target labels, paired-unlabeled target records, калибровку по target, pseudo-labeling, CORAL, DANN или другую target adaptation.
7. Единица наблюдения — measurement/sample. Не допускать попадания парных A/B записей одного измерения в разные folds.
8. Основной исследовательский протокол остаётся leave-one-acquisition-date-out внутри каждого Pack; все fit/tune операции только на разрешённом TRAIN. A→B и B→A — разные направления; A→A/B→B — диагностические controls.
9. Не загружать raw CSV, cache/NPZ, sample-level predictions, training history, checkpoints или секреты в GitHub.
10. Не использовать `git add .` или `git add -A`; не удалять неизвестные/untracked файлы пользователя. Перед staging проверить `git status --short`, `git diff --check` и точный список staged-файлов.
11. После изменения Python-кода выполнить `py_compile` и соответствующие тесты; smoke/full run отмечать только после фактического запуска.
12. Не запускать новые модельные переборы ради метрики. На этом этапе задача — инженерная миграция и проверяемость, а не повышение BA.

## 4. Этапы работ

| Этап | Содержание | Статус | Условие завершения |
|---|---|---|---|
| 0 | Создать постоянный план, журнал и ссылки из входных документов | **DONE** | План доступен из AGENTS/README/status/handoff/context |
| 1 | Аудит зависимостей финального пути, архитектура модулей, tensor/API contracts и матрица тестов | **DONE** | Спецификация и dependency map опубликованы в `PYTORCH_ONLY_ARCHITECTURE.md` |
| 2 | Реализовать базовые численные примитивы на PyTorch: contracts, source-TRAIN-only normalization, BA/macro metrics, confusion matrix | **DONE** | Пользователь подтвердил py_compile и 23/23 tests в Python 3.12 / PyTorch 2.16.0+cu135; оба CUDA-теста реально прошли |
| 3 | Реализовать metadata CSV и sensor-isolated `.pt` storage/loader | **DONE** | Пользователь подтвердил `py_compile` и 37/37 focused tests в Windows venv (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True), включая все 3 CUDA-specific tests; старый NPZ cache не затронут |
| 4 | Реализовать preprocessing на PyTorch в отдельном модуле: segmentation, temperature filtering, interpolation, conductance, compensation, masks | **BLOCKED: official reference** | Получен оригинальный notebook/transform code или письменное достаточно точное описание; проведён parity audit промежуточных результатов |
| 5 | Собрать новый source-only PyTorch train/validation/inference runner без NumPy-мостов | **IN PROGRESS (PT-005D)** | Source-only train/checkpoint + fold-aware sensor-isolated dataset и target-TEST-only inference integration |
| 6 | Проверить воспроизводимость и качество после parity | **BLOCKED: stages 4–5** | Unit/smoke/full checks; контроль метрик на одинаковых folds; per-Pack/per-direction/per-class review; отчёт о различиях |
| 7 | Подготовить финальную сборку и документацию сдачи | NOT STARTED | Чистая установка, локальный запуск, зафиксированные версии/seeds/configs, модельные артефакты и отчёт |

**Важно:** этап 4 заблокирован только в части подтверждения parity с официальной реализацией. Не подменять отсутствие оригинала предположением, что реконструкция уже совпадает. Можно подготовить интерфейсы и независимые синтетические тесты, явно помечая их как provisional.

## 5. Текущая задача

**ID:** PT-005D  
**Этап:** 5 — fold/dataset/single-fold transfer inference integration  
**Статус:** IMPLEMENTED; USER VERIFICATION PENDING

### Основание

PT-005A–PT-005C2 теперь завершены и локально проверены пользователем:
- PT-005A: py_compile passed; 49/49 tests OK.
- PT-005B: py_compile passed; 57/57 tests OK, включая 4 CUDA-specific tests.
- PT-005C1: py_compile passed; 68/68 tests OK; source-only normalizer/class weights, validation-only early stopping и same-seed CPU repeatability проверены на synthetic tensors.
- PT-005C2: py_compile passed; 81/81 tests OK, включая 5 реально выполненных CUDA-specific tests. Checkpoint restore на CUDA прошёл.

PT-004 (raw-signal preprocessing) остаётся **BLOCKED: official reference**. PT-005D использует исключительно synthetic .pt features; real MOX cache и raw CSV не читаются.

### Цель PT-005D

Соединить валидированный FoldPlan, per-sensor feature IO, source-only training и single-sensor inference в один проверяемый one-fold transfer path. Доказать, что A→B и B→A используют только source TRAIN выбранного сенсора и target TEST выбранного сенсора, а target labels недоступны загрузчику и prediction API.

### Контракт dataset/inference

- load_sensor_by_reference() открывает один файл выбранного сенсора по безопасному относительному пути без необходимости читать весь manifest row или class label.
- load_source_train_batch() формирует labels только из FoldPlan.train_class_labels, проверяет явный Pack-scoped class_order и загружает только TRAIN tensors выбранного source sensor.
- load_target_test_batch() принимает только FoldPlan.test_sample_ids, возвращает TargetTestBatch(sample_ids, features) без поля labels и открывает только выбранный target sensor. Код dataset не обращается к manifest class_label и пути противоположного сенсора.
- run_transfer_inference() сначала загружает source TRAIN и завершает train_source_model(); лишь после этого загружает target TEST, применяет source-TRAIN normalizer и вызывает predict_classes(). Target labels, target TRAIN и paired target sensor не входят в API.
- Prediction result хранит target TEST sample IDs и CPU torch.int64 class indices; class meanings остаются в явном Pack-scoped class order training artifact.
- A→A/B→B controls намеренно не входят в transfer runner; одинаковый source/target sensor отклоняется.
- Synthetic integration tests используют Mapping guard, падающий при чтении class_label, и отсутствующие opposite-sensor/source-TEST/target-TRAIN files. Отдельно проверяются A→B и B→A, mismatch preprocessing version и CUDA inference.

### Изменённые файлы

- src/torch_native/io.py — label-free load_sensor_by_reference(); прежний manifest loader использует общий безопасный path.
- src/torch_native/dataset.py — SourceTrainBatch, TargetTestBatch, source TRAIN / target TEST loaders.
- src/torch_native/inference.py — one-fold run_transfer_inference().
- src/torch_native/__init__.py — публичные exports нового API.
- tests/torch_native/test_io.py — path-safe и label-free reference-loader test.
- tests/torch_native/test_inference.py — 7 synthetic dataset/inference tests, включая A→B, B→A и CUDA.

### Границы текущей задачи

- Это one-fold integration helper, не полный outer/inner CV orchestrator и не CLI.
- В runner не реализован inner-date validation/tuning; он выполняет фиксированный TrainingConfig без validation.
- Он не вычисляет outer TEST метрики и не принимает target labels.
- Checkpoint save/load реализован отдельно в PT-005C2; текущий helper возвращает TrainingResult и predictions в памяти.
- PT-004 official preprocessing parity и официальная политика target data остаются отдельными блокерами до real-data evaluation.

### Локальная проверка

GitHub source review выполнен. Пользовательские py_compile/unit tests PT-005D ещё не запускались. После добавления ожидается **89 focused tests**, из них **6 CUDA-specific tests** в CUDA-enabled среде.

**Следующий шаг:** выполнить git pull --ff-only, py_compile перечисленных runtime-модулей и тестов, затем полный python -m unittest discover -s tests\torch_native -v; ожидается 89/89 OK.

## 5.1. Закрытая задача PT-003

**Этап:** 3 — metadata CSV и sensor-isolated `.pt` IO  
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- `src/torch_native/io.py` — Standard Library manifest CSV, path validation, атомарные save/load для sensor tensors.
- `src/torch_native/__init__.py` — экспорт публичного IO API.
- `tests/torch_native/test_io.py` — 14 новых IO tests.
- `tests/torch_native/test_dependency_policy.py` охватывает новый IO module.
- Каждый sample/sensor хранится отдельно в `.pt`; загрузка выполняется через `torch.load(..., map_location="cpu", weights_only=True)`.
- Loader выбранного сенсора не открывает и не требует наличия файла второго сенсора.
- Legacy NPZ cache, raw CSV, `src/preprocessing.py`, старые scripts и historical experiments не изменялись.

### Acceptance criteria

- [x] Manifest CSV использует Python Standard Library; Unicode round-trip проверен.
- [x] Sensor A/B сохраняются в отдельных детерминированных и path-safe `.pt` файлах.
- [x] Payload и tensor schema валидируются при загрузке с `weights_only=True`.
- [x] Duplicate IDs, missing fields, invalid status, reused paths, cross-Pack labels и unsafe paths отклоняются.
- [x] Загрузка одного сенсора не требует наличия файла другого сенсора.
- [x] Dependency-policy test запрещает banned imports и NumPy bridges в новом runtime package.
- [x] Пользовательский `py_compile` прошёл без ошибок.
- [x] Все focused unit tests прошли в пользовательском Windows venv.

### Фактическая проверка пользователя

Пользователь прислал полный лог запуска после `git pull --ff-only` до commit `8f36a69` на `exp011-model-development`:

- Python 3.12; PyTorch `2.16.0+cu135`; `torch.cuda.is_available()` → `True`.
- `py_compile` для всех перечисленных runtime-модулей и тестов, включая `io.py` и `test_io.py`, завершился без ошибок.
- `python -m unittest discover -s tests\torch_native -v`: **37 tests, OK**.
- Все 14 IO tests прошли; все 3 CUDA-specific tests реально выполнились и завершились успешно.
- Это подтверждает unit/compile acceptance для PT-003. Smoke/full project run, preprocessing parity и model training в рамках этого этапа не выполнялись.

### Ограничения

PT-003 не строит cache из raw CSV и не реализует preprocessing. Он принимает готовые feature tensors. Неподтверждённый preprocessing остаётся отдельным блокером PT-004.

## 5.2. Закрытая задача PT-002

PT-002 выполнена. Пользователь предоставил фактический лог запуска в локальном Windows CMD:
- branch: `exp011-model-development`;
- Python environment: `%LOCALAPPDATA%\\sber-hakaton-pytorch-venv\\Scripts\\python.exe`;
- PyTorch: `2.16.0+cu135`, CUDA available: `True`;
- `py_compile` для всех новых модулей и тестов завершился без ошибок;
- `python -m unittest discover -s tests\\torch_native -v`: **23 tests, OK**; оба CUDA-specific tests выполнены и прошли;
- никаких локальных full project tests, real-data runs или model training для PT-002 не запускалось.

Untracked user files observed before pull (`git`, `py`, local reports, predictions, training histories) остаются пользовательскими и не изменяются. Не добавлять и не удалять их автоматически.

## 5.3. Закрытая задача PT-005A

**Этап:** 5 — fold-plan integrity  
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация и гарантии

- src/torch_native/folds.py: FoldPlan и read_fold_assignments().
- tests/torch_native/test_folds.py: 12 synthetic tests.
- Parser читает metadata rows и date-fold CSV; не открывает .pt tensors.
- Проверяет Pack/sample/date/split consistency, cohort completeness, duplicate IDs, exactly-once TEST assignment across folds и шесть TRAIN classes.
- Возвращаемый FoldPlan содержит TRAIN labels, но для TEST хранит только sample IDs; TEST class_label из CSV не читается.

### Фактическая проверка пользователя

Пользователь подтвердил в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True):
- py_compile для folds.py и test_folds.py завершился без ошибок.
- Полный python -m unittest discover -s tests\torch_native -v: 49 tests, OK.
- Все 12 fold tests прошли, включая тест отсутствующих колонок после исправления тестового DictWriter helper; все 3 существующих CUDA-specific tests также прошли.

PT-005A не подтверждает official split approval и не меняет блокировку PT-004.

## 5.4. Закрытая задача PT-005B

**Этап:** 5 — single-sensor MLP model contract
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- src/torch_native/model.py: MLPClassifier, архитектура 3600 → 128 → 64 → 6, GELU, Dropout 0.20; predict_classes() для одного сенсора.
- tests/torch_native/test_model.py: 8 synthetic tests.
- Модель валидирует feature contract, возвращает конечные logits [N,6], не принимает парный сенсор или labels для inference и восстанавливает исходное train/eval state после prediction.
- Нормализация и preprocessing в модели отсутствуют; вызывающий код обязан применять source-TRAIN-only normalizer.
- Один synthetic AdamW/CrossEntropy optimizer step проверяет backward, finite gradients и обновление весов.

### Фактическая проверка пользователя

Пользователь подтвердил в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True):
- py_compile для __init__.py, model.py и test_model.py завершился без ошибок.
- Полный focused suite: 57 tests, OK.
- Все 4 CUDA-specific tests прошли, включая MLP forward/backward/inference на CUDA.

Synthetic model tests не являются real-data smoke, training evaluation или подтверждением preprocessing parity.

## 5.5. Закрытая задача PT-005C1

**Этап:** 5 — source-only MLP training loop
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- src/torch_native/training.py: TrainingConfig, EpochRecord, TrainingResult, train_source_model().
- Training использует только переданный source TRAIN и optional inner validation. Внешний TEST/target отсутствует в API.
- Normalizer и class weights fit только по source TRAIN; validation нормализуется уже fitted state и используется только для Balanced Accuracy early stopping/best epoch.
- AdamW + CrossEntropyLoss, seeded CPU torch.Generator для minibatch order; при отсутствии validation выполняется заранее заданное max_epochs.
- tests/torch_native/test_training.py: 11 synthetic tests.

### Фактическая проверка пользователя

Пользователь подтвердил в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True):
- py_compile для __init__.py, training.py и test_training.py завершился без ошибок.
- Полный focused suite: 68 tests, OK; все 4 CUDA-specific tests прошли (CUDA-specific test coverage находится в metrics, IO, model и normalization; training loop проверялся синтетически на CPU).

PT-005C1 не запускает real MOX training и не снимает блокировку PT-004.

## 5.6. Закрытая задача PT-005C2

**Этап:** 5 — safe inference checkpoint  
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- src/torch_native/checkpoint.py: versioned inference checkpoint schema v1, atomic save/load, загрузка только с weights_only=True.
- Checkpoint фиксирует model architecture ID, model state, source-TRAIN NormalizerState, Pack/class/sensor/preprocessing identity, TrainingConfig, aggregate epoch history и best epoch.
- Caller обязан явно подтвердить Pack, порядок классов, сенсор и preprocessing version. Несовпадение или повреждённая схема/state отклоняются.
- Это inference artifact, не resumable training snapshot: optimizer state не сохраняется.
- tests/torch_native/test_checkpoint.py: 13 synthetic tests.

### Фактическая проверка пользователя

Пользователь выполнил git pull --ff-only, py_compile и полный focused unittest в Windows CMD:
- Python 3.12; PyTorch 2.16.0+cu135; CUDA доступна.
- py_compile завершился без ошибок.
- python -m unittest discover -s tests\torch_native -v: **81 tests, OK**.
- Все **5 CUDA-specific tests** реально выполнились и прошли, включая CUDA checkpoint save/load и inference.

Smoke/full real-data run не выполнялись; PT-004 preprocessing parity остаётся заблокированным.

## 6. Предварительный эскиз архитектуры

Детальная и актуальная спецификация модулей, API и тестов находится в [PYTORCH_ONLY_ARCHITECTURE.md](PYTORCH_ONLY_ARCHITECTURE.md). Эскиз ниже сохранён как краткая схема; при расхождении приоритет у отдельной спецификации.

```text
src/torch_native/
    __init__.py
    contracts.py       # shape/dtype/schema validation
    folds.py            # validated Pack-scoped date-fold plan; no TEST labels exposed
    model.py            # single-sensor MLP model contract
    io.py              # stdlib CSV/JSON input and metadata
    preprocessing.py   # torch-only signal operations (after parity spec)
    normalization.py   # source-TRAIN-only statistics
    metrics.py         # BA, macro precision/recall, confusion matrix
    dataset.py         # sensor-specific tensor dataset
    training.py        # source-only train/validation loop
    checkpoint.py      # planned safe checkpoint save/load
    inference.py       # single-sensor inference

tests/torch_native/
    test_contracts.py
    test_model.py
    test_folds.py
    test_io.py
    test_preprocessing.py
    test_normalization.py
    test_metrics.py
    test_dataset.py
    test_training.py
    test_checkpoint.py
    test_checkpoint.py  # planned
```

Не обязательно создавать все эти файлы сразу. На каждом этапе добавлять только то, что требуется для текущего закрываемого контракта.

### Предварительные численные контракты

- Один готовый feature sample: `float32 [36, 100]`, если parity audit не потребует уточнения.
- Batch: `float32 [N, 36, 100]`.
- В текущем layout validity masks расположены в строках 17 и 35; signal rows должны нормализоваться отдельно, маски — оставаться бинарными и неизменёнными.
- Labels для классификации: `torch.int64 [N]`; mapping классов задаётся отдельно внутри каждого Pack.
- Нормализационные statistics fit только на valid points исходного source TRAIN соответствующего fold. TEST/target не участвуют в fit; binary masks не нормализуются.
- Окончательные dtype для промежуточной обработки сигналов, детали фильтра/интерполяции и компенсации фиксировать только после PT-001 и parity specification.

## 7. Что уже завершено до миграции

- EXP-011: исторический sklearn research reference.
- EXP-012: PyTorch source-only MLP, но вычислительные части используют NumPy.
- EXP-013: PyTorch source-only top-2, наследует NumPy-based helpers; улучшения transfer относительно EXP-012 нет.
- Внутренние date-blocked folds и A/B pairing задокументированы. Это внутренний протокол, не подтверждённый официальный hidden-test split.

Подробные результаты и ограничения находятся в `docs/PROJECT_STATUS.md` и соответствующих `experiments/` документах. Здесь не дублировать все таблицы метрик.

## 8. Журнал изменений плана

| Дата | Изменение | Основание |
|---|---|---|
| 18.12.2026 | Создан единый поэтапный план PyTorch-only миграции и правило обновления после каждой рабочей сессии | Пользователь попросил работать последовательно и устранить потерю контекста между чатами |
| 18.12.2026 | PT-001 закрыт: проверены реальные импорты и путь CSV → NPZ → EXP-012/013 → prediction/metrics; опубликована архитектура, tensor contracts и test matrix | Фактический аудит исходников в ветке; код/кэш не менялись |

## 9. Формат записи после каждой сессии

Добавлять новую строку в журнал, а разделы 4–5 обновлять по фактическому результату:

| Дата | Task ID | Что изменено | Проверки (фактический результат) | Статус / следующий шаг |
|---|---|---|---|---|
| 18.12.2026 | PT-001 | Создана `docs/PYTORCH_ONLY_ARCHITECTURE.md`; подтверждены зависимости и data flow; согласован per-sensor `.pt` cache contract и test matrix | GitHub source audit завершён; локальные тесты не запускались; production code/cache не менялись | DONE; следующий шаг PT-002: contracts, normalization, metrics на PyTorch |
| 18.12.2026 | PT-002 | Созданы PyTorch-native contracts, normalization, metrics и 21 unit/dependency test; старый pipeline/cache не менялись | Изолированная проверка: py_compile passed; 23 tests total, 21 passed и 2 CUDA-specific tests skipped (CPU-only environment), Python 3.13 / PyTorch 2.10.0+cpu. Проверка в пользовательском Windows venv с CUDA ожидается | IMPLEMENTED; user env check pending; следующий шаг — локальная проверка |
| 18.12.2026 | PT-002 user verification | Пользователь выполнил pull, py_compile и focused unittest в Windows CMD; рабочие untracked файлы не тронуты | Python 3.12 / PyTorch 2.16.0+cu135; CUDA=True; py_compile без ошибок; 23/23 tests OK, включая CUDA tests | DONE; следующий шаг PT-003: sensor-isolated `.pt` IO |
| 18.12.2026 | PT-003 implementation | Добавлены `src/torch_native/io.py`, exports и 14 IO tests; cache и legacy preprocessing не менялись | GitHub source review выполнен; py_compile и локальные tests ещё не запускались | IMPLEMENTED; user verification pending |
| 18.12.2026 | PT-003 user verification | Пользователь выполнил `git pull --ff-only`, затем py_compile всех PT-002/PT-003 модулей и focused unittest после обновления ветки | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; CUDA=True; py_compile без ошибок; **37/37 tests OK**, включая 14 IO tests и все 3 CUDA-specific tests | DONE; следующий этап PT-004 заблокирован до получения официального preprocessing reference |
| 18.12.2026 | PT-005A implementation | Добавлены `src/torch_native/folds.py`, exports и 12 synthetic fold-integrity tests; work plan, architecture и handoff переключены на проверку PT-005A; PT-004 остался заблокирован | GitHub source review; пользовательские py_compile/unit tests ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — проверить parser локально в Windows venv |

| 18.12.2026 | PT-005A user verification / fixture fix | Пользователь выполнил pull, py_compile и 49 focused tests. 48 tests passed; `test_rejects_missing_required_columns` завершился ERROR внутри test helper: DictWriter получил лишний key `test_date` при заголовке без этого столбца. Исправлен helper `test_folds.py`: `extrasaction="ignore"`, чтобы сформировать намеренно malformed CSV и проверить parser | Реальный пользовательский лог: py_compile без ошибок; unittest — 49 run, 1 error, остальные 48 OK. Исправление опубликовано commit a96c33bb8ee3e8f57755be56ecfbb4eadc97c979; новый локальный прогон ещё не выполнен | PT-005A IMPLEMENTED; retest pending; следующий шаг — pull + py_compile + 49/49 retest |

| 18.12.2026 | PT-005A user verification | Пользователь повторил py_compile и focused unittest после исправления test fixture | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; py_compile без ошибок; 49/49 tests OK, включая 12 fold tests и 3 CUDA-specific tests | DONE; следующий шаг PT-005B: single-sensor MLP model contract |
| 18.12.2026 | PT-005B implementation | Добавлены src/torch_native/model.py, exports и 8 synthetic model tests: forward, validation, one-step train, prediction, determinism, CUDA | GitHub source review; пользовательские py_compile/unit tests ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка полного focused suite (57 tests) |

| 18.12.2026 | PT-005B user verification | Пользователь выполнил py_compile для model.py/exports/tests и полный focused unittest после pull | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; py_compile без ошибок; **57/57 tests OK**, включая 4 CUDA-specific tests, в том числе CUDA MLP forward/backward/inference | DONE; следующий шаг PT-005C1: source-only training loop |
| 18.12.2026 | PT-005C1 implementation | Добавлены src/torch_native/training.py, exports и 11 synthetic training tests: source-only normalizer/class weights, seeded batch order, optional validation-BA early stopping | GitHub source review; py_compile/unit tests для новых файлов ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка focused suite (68 tests) |

| 18.12.2026 | PT-005C1 user verification | Пользователь выполнил py_compile и полный focused unittest после pull | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; py_compile без ошибок; **68/68 tests OK**, включая все 4 CUDA-specific tests, source-only normalizer/class weights, validation early stopping и repeatability tests | DONE; следующий шаг PT-005C2: safe inference checkpoint schema/save-load |
| 18.12.2026 | PT-005C2 implementation | Добавлены src/torch_native/checkpoint.py, public exports и 13 synthetic checkpoint tests; безопасный payload primitive+tensors only, schema validation, weights_only=True, identity gate и atomic save | GitHub source review; py_compile/unit tests для новых файлов ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка focused suite (81 tests) |
| 18.12.2026 | PT-005C2 user verification | Пользователь выполнил git pull --ff-only, py_compile и полный focused unittest в Windows CMD | Python 3.12 / PyTorch 2.16.0+cu135; CUDA=True; py_compile без ошибок; **81/81 tests OK**, включая все 5 CUDA-specific tests | DONE; следующий шаг PT-005D: synthetic fold/dataset/transfer inference integration |
| 18.12.2026 | PT-005D implementation | Добавлены label-free sensor reference loader, source TRAIN / target TEST batches и one-fold A→B/B→A inference runner; добавлены synthetic leakage tests | GitHub source review; локальные py_compile/unit tests ещё не запускались; ожидается 89 tests, 6 CUDA-specific | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка полного focused suite |
