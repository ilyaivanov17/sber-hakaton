# План этапов: PyTorch-only pipeline и журнал работ

**Актуальность:** 18.12.2026  
**Репозиторий:** `ilyaivanov17/sber-hakaton`  
**Рабочая ветка:** `exp011-model-development`  
**Статус:** PT-001, PT-002 и PT-003 завершены и локально проверены; PT-004 заблокирован до получения официального preprocessing reference. Архитектура: [PYTORCH_ONLY_ARCHITECTURE.md](PYTORCH_ONLY_ARCHITECTURE.md).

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
| 5 | Собрать новый source-only PyTorch train/validation/inference runner без NumPy-мостов | NOT STARTED | Синтетический end-to-end test; разрешённые source-only данные; fold integrity; inference работает с одним входным сенсором |
| 6 | Проверить воспроизводимость и качество после parity | **BLOCKED: stages 4–5** | Unit/smoke/full checks; контроль метрик на одинаковых folds; per-Pack/per-direction/per-class review; отчёт о различиях |
| 7 | Подготовить финальную сборку и документацию сдачи | NOT STARTED | Чистая установка, локальный запуск, зафиксированные версии/seeds/configs, модельные артефакты и отчёт |

**Важно:** этап 4 заблокирован только в части подтверждения parity с официальной реализацией. Не подменять отсутствие оригинала предположением, что реконструкция уже совпадает. Можно подготовить интерфейсы и независимые синтетические тесты, явно помечая их как provisional.

## 5. Текущая задача

**ID:** `PT-004`  
**Этап:** 4 — PyTorch-native preprocessing  
**Статус:** BLOCKED: official reference

### Цель PT-004

Реализовать preprocessing signals на PyTorch в отдельном модуле, сохранив подтверждённое поведение официального pipeline: segmentation, temperature filtering, interpolation, conductance, compensation и validity masks.

### Блокеры и условия старта

- Оригинальный `example_run.ipynb` и исходные transform-классы организаторов пока не представлены.
- Точный алгоритм segmentation и границы сегментов не подтверждены.
- Настройки и порядок Butterworth filtering, cubic interpolation и расчёта conductance требуют source/parity audit.
- В конкурсном описании компенсация записана как `air - analyte`, а на техническом слайде встречается обратный знак. Выбирать один вариант догадкой нельзя.
- Официальное соответствие PyTorch-only подхода также ожидает письменного ответа организаторов.

До снятия блокеров допустимы только анализ полученного reference и подготовка явно provisional интерфейсов/синтетических тестов. Не объявлять такую реализацию parity-совместимой и не менять legacy preprocessing или baseline cache.

**Следующий шаг:** получить у организаторов оригинальный notebook/transform code либо письменную спецификацию, однозначно задающую segmentation, filtering, interpolation, conductance и знак/порядок compensation; затем выполнить parity audit.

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

## 6. Предварительный эскиз архитектуры

Детальная и актуальная спецификация модулей, API и тестов находится в [PYTORCH_ONLY_ARCHITECTURE.md](PYTORCH_ONLY_ARCHITECTURE.md). Эскиз ниже сохранён как краткая схема; при расхождении приоритет у отдельной спецификации.

```text
src/torch_native/
    __init__.py
    contracts.py       # shape/dtype/schema validation
    io.py              # stdlib CSV/JSON input and metadata
    preprocessing.py   # torch-only signal operations (after parity spec)
    normalization.py   # source-TRAIN-only statistics
    metrics.py         # BA, macro precision/recall, confusion matrix
    dataset.py         # tensor dataset / .pt serialization
    model.py           # PyTorch model definition
    training.py        # train/validation loop
    inference.py       # single-sensor inference

tests/torch_native/
    test_contracts.py
    test_io.py
    test_preprocessing.py
    test_normalization.py
    test_metrics.py
    test_dataset.py
    test_training.py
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
