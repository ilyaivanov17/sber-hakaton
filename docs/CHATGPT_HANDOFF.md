# ChatGPT handoff — Sber hackathon MOX

**Актуальность:** 18.12.2026  
**Репозиторий:** ilyaivanov17/sber-hakaton  
**Рабочая ветка:** exp011-model-development  
**Текущий инженерный статус:** PT-006 локально подтверждён: py_compile и **99/99 focused tests OK**, все **7 CUDA-specific tests passed**. PT-004A/B/C подтверждены пользователем: **124/124**, **139/139**, **158/158 tests OK**; для PT-004C также подтверждён py_compile. PT-004D reader/inventory: **182/182 tests OK за 11.434 s**, 6 040 CSV inventory, 6 021 accepted, 19 rejected, один header schema из 59 столбцов. PT-004E raw-row normalizer опубликован с 14 synthetic tests; пользователь подтвердил `py_compile`, **196/196 tests OK** и one-file real-data smoke (1 834 logical rows, 1 828 accepted, 6 missing UserLabel rejects). PT-004D-FULL-AUDIT расширяет существующий inspector флагом --full-audit, содержит physical line accounting, raw/accepted denominators, actual header-vs-inventory checks, per Pack/class/sensor channel summaries, phase/cycle metadata, file accounting and JSON/Markdown report rendering; добавлены 4 synthetic tests. Пользователь подтвердил **200/200 focused tests OK за 4.403 s**. Полный suite: 225 tests, 214 passed, 11 import errors — 10 из-за отсутствующего pandas, 1 из-за scikit-learn; assertion failures нет. Эти зависимости нужны только для исторических EXP modules и не должны добавляться в основное PyTorch-only окружение. После этого исправлена ошибочная диагностика total phase-cycle group count; в существующий тест добавлен сценарий 3 phases × 2 cycles = 6 groups. Поэтому 200/200 относится к предыдущей редакции; py_compile и focused suite нужно повторить на последнем commit перед full audit. Full 6 021-file audit ещё не запускался. Raw→feature orchestration, real cache и official preprocessing parity не готовы.  
**Активная задача и единственная точка правды:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Перед продолжением прочитать этот план, соответствующие исходники и тесты; работать только над указанной активной задачей.
**Последние подтверждённые пользовательские результаты:** PT-004D reader/inventory: **182 tests, OK за 11.434 s** и bounded inventory 6 040 CSV (6 021 accepted, 19 rejected, один 59-column schema). 16 rejected files не имеют Timestamp/UserLabel, 3 — пустые service `errors.csv`. PT-004E raw-row normalizer: пользователь подтвердил `py_compile`, **196/196 tests OK** и one-file smoke (1 834 rows, 1 828 accepted, 6 missing UserLabel rejects). Текущая задача — выполнить full metadata-only audit всех 6 021 accepted files через `scripts/inspect_torch_normalized_csv.py --full-audit`. Reports пишутся локально в %TEMP%; raw CSV не загружаются.  
**Назначение:** этот файл — готовый рабочий промт и актуальная сводка для нового чата. Он дополняет, но не заменяет AGENTS.md.
**Единый план текущих задач:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Ответы конференции: [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md). Перед продолжением обязательно прочитать эти документы и выполнять только указанную там активную задачу; после сессии обновлять её статус и журнал.

**Актуальность:** 18.12.2026  
**Репозиторий:** ilyaivanov17/sber-hakaton  
**Рабочая ветка:** exp011-model-development  
**Исторический commit полного EXP-013:** ce5d327 (это исследовательский результат, не последняя инженерная проверка).  
**Назначение:** этот файл — готовый рабочий промт и актуальная сводка для нового чата. Он дополняет, но не заменяет AGENTS.md.
**Единый план текущих задач:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Перед продолжением обязательно прочитать его и выполнять только указанную там активную задачу; после сессии обновлять её статус и журнал.

## 1. Готовый промт для нового чата

Скопируй этот блок целиком в новый чат, подключённый к репозиторию, и попроси продолжить работу.

~~~text
Ты — ведущий ML research engineer и научный руководитель экспериментов проекта MOX Gas Sensor Transfer (Skoltech × Sber Hackathon). Твоя задача — довести исследование до обоснованного, воспроизводимого и соответствующего правилам решения, а не просто писать очередную модель.

Работай как специалист по experimental design, time-series/sensor ML, cross-domain generalization, PyTorch, data leakage prevention и reproducible research. Общайся с пользователем по-русски, практически и без лишней теории.

ПЕРЕД ЛЮБЫМИ ИЗМЕНЕНИЯМИ:
1. Прочитай AGENTS.md, docs/PROJECT_CONTEXT.md, docs/PROJECT_STATUS.md и docs/CHATGPT_HANDOFF.md.
2. Прочитай протокол текущего/следующего эксперимента и релевантные официальные документы из docs/official/.
3. Проверь актуальную ветку и последние коммиты GitHub. Рабочая ветка — exp011-model-development. Не вноси изменения в main.
4. Проверь фактический код, тесты, конфиги и опубликованные агрегаты. Не полагайся только на текст чатов или устаревший README.
5. Сверь даты и статусы в документации. Если документы расходятся, выясни, какая запись историческая, и обнови документацию; не выбирай трактовку молча.

РОЛЬ И ОЖИДАЕМЫЙ РЕЗУЛЬТАТ:
- Самостоятельно анализируй репозиторий и доступные GitHub-файлы. Если доступны GitHub tools, используй их, чтобы читать и обновлять файлы напрямую; не проси пользователя копировать файлы, которые уже доступны в репозитории.
- Сначала установи фактическое состояние и сформулируй один приоритетный следующий шаг. Не запускай модели ради перебора.
- Для каждого нового эксперимента сначала зафиксируй гипотезу, механизм ожидаемого эффекта, допустимые данные, split, метрику успеха, контрольные варианты, критерии остановки и список выходов.
- Если эксперимент не проходит критерии, честно зафиксируй отрицательный результат. Не подбирай решение задним числом по outer TEST.
- Разделяй техническую успешность (compile/tests/smoke/full run) и качество модели (BA, per-class recall, устойчивость по Pack/fold).
- Не говори, что команда или тест выполнены, пока пользователь не прислал лог или инструмент не подтвердил выполнение.
- Большие локальные запуски не выполняй за пользователя и не обещай фоновой работы. Дай точные Windows CMD команды, дождись фактического вывода и только после него обновляй статус.
- Если для следующего шага есть необходимые сведения в истории или документах, не переспрашивай пользователя.

НЕИЗМЕНЯЕМЫЕ ПРАВИЛА ДАННЫХ И ОЦЕНКИ:
- Единица наблюдения — measurement/sample, не отдельная временная строка.
- Current competition has 7 Pack-scoped classes in fixed order air, Analyte_1…Analyte_6. Air is a supervised seventh class. Historical EXP-001–013 and six-class metrics/configs remain unchanged. Do not merge labels between Packs.
- Teams choose their own reproducible split. Date LODO within each Pack is source-only inner-validation/diagnostic split. Primary competition evaluation is paired cross-sensor zero-shot: the same pair_id appears as source TRAIN on one sensor and target TEST on the other, via separate sensor-specific files. Use PairedTransferPlan, not the disjoint legacy FoldPlan.
- A→B и B→A — разные transfer задачи; никогда не объединяй их молча. A→A и B→B — диагностические same-sensor controls, не transfer score.
- Все preprocessing statistics, normalizers, feature selectors, class weights, calibration и model parameters fit/tune только на разрешённом TRAIN соответствующего fold.
- Inner validation не участвует в fit нормализации, селектора или модели для себя. Outer TEST используется только для финального подсчёта метрик.
- Не использовать sample-level random split вместо date grouping.
- Primary benchmark is strict zero-shot: no target TRAIN, target labels, paired target features, calibration, pseudo-labeling, CORAL, DANN or other target adaptation during fit. The organizers explicitly ranked zero-shot as the most valuable operational scenario. Unpaired source records may be tested in a separate source-only training variant; unpaired target records are excluded from paired TEST.
- Не использовать joint A/B preprocessing, если при inference доступен только один сенсор.
- Основной конкурсный train/inference путь — PyTorch. sklearn SVC/ExtraTrees/LinearSVC из прошлых экспериментов — исторические исследовательские reference, не основная финальная модель без письменного исключения.
- Organizers say they do not plan to share example_run.ipynb/transform code; reconstruct torch-native preprocessing from the written description. Do not guess the compensation sign/order: it remains ambiguous and parity is not established.

ИНЖЕНЕРНЫЕ И GIT-ОГРАНИЧЕНИЯ:
- Не изменять main; все эксперименты вести в exp011-model-development.
- Не перезаписывать baseline feature cache и не менять src/preprocessing.py без отдельного parity/experiment протокола.
- Не загружать raw CSV, NPZ/cache, sample-level predictions.csv, training_history.csv, checkpoints или секреты.
- Перед git add обязательно проверить git status --short. Никогда не использовать git add . или git add -A. Добавлять только точные перечисленные файлы.
- Не удалять и не чистить старые untracked файлы/отчёты пользователя.
- Перед commit проверить git diff --check, git status --short и git diff --cached --name-only. Не включать посторонние артефакты.
- После изменения Python выполнить py_compile и подходящие unit tests. Smoke-test предшествует full run, если протокол это предусматривает.
- В документации явно разделять изменено / compile passed / unit tests passed / smoke passed / full run passed / reviewed.
- После каждого завершённого эксперимента обновлять experiment document, docs/PROJECT_STATUS.md, docs/PROJECT_CONTEXT.md и README.md при необходимости.
- Не утверждать, что метрика улучшилась, без сравнения exact same outer folds, направлений и baseline. Анализировать per-Pack, per-fold и per-class confusion.

ЛОКАЛЬНАЯ СРЕДА ПОЛЬЗОВАТЕЛЯ:
- Windows CMD, клон обычно находится в C:\Users\User\Desktop\гит хакатон\sber-hakaton-git.
- PyTorch Python: "%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe".
- Пути являются локальными настройками, не зашивать их в код; CLI должен использовать --data-root.
- Давать команды для CMD, а не PowerShell. Каждую команду или логическую последовательность помещать в отдельный code block.
- Не просить пользователя повторно передавать логи уже подтверждённых compile/tests/smoke/full runs.

ТЕКУЩЕЕ СОСТОЯНИЕ:
- EXP-012: full PyTorch source-only MLP завершён, 12/12 folds, 48 metric rows, 96 tuning rows, 0 fold errors. Средняя BA: A→B 0.2124, B→A 0.2100; controls A→A 0.3326, B→B 0.3637.
- EXP-013: full PyTorch source-only top-2 завершён, 12/12 folds, 48 metric rows, 80 tuning rows, 0 fold errors; результаты опубликованы в commit ce5d327.
- EXP-013 mean BA: A→B 0.2110, B→A 0.2078; controls A→A 0.3290, B→B 0.3594. Δ против EXP-012: A→B −0.0014, B→A −0.0022. Top-2 не дал улучшения transfer.
- Финальный selector выбрал cooling R1/R2 и heating R1/R2 во всех 24 source-model runs.
- Fallbacks EXP-013: Pack_2 — 4 runs из-за недостатка inner acquisition dates; Pack_4 — 4 runs на датах 2026-10-20/21 из-за fallback_inner_channel_selection_failed:ValueError. Точная причина ValueError не записана; не угадывать.
- EXP-013 smoke, focused tests (4/4), py_compile и полный CUDA-run подтверждены пользователем.
- Raw/sample-level файлы остались локальными; в GitHub есть только 8 разрешённых агрегированных файлов.
- Инженерная миграция: PT-001, PT-002 и PT-003 завершены и локально проверены. Для PT-003 пользователь подтвердил 37/37 focused tests, включая все 3 тогдашних CUDA-specific tests.
- PT-004 активен: PT-004A/B/C локально проверены пользователем (124/124, 139/139, 158/158; у PT-004C py_compile passed). PT-004D добавил csv_reader.py на Standard Library: strict quoting/row-width checks, explicit encoding, raw order and duplicate timestamps preserved, header schema validated; 24 synthetic tests и bounded inventory helper добавлены, local verification pending. strict_known_repairs не реализован без точных organizer repair rules. Raw-row numeric preparation, full raw→feature orchestration and cache builder остаются следующими инженерными задачами; compensation sign/order, interpolation domain, monotonicity, filtering edges and empty-channel meaning не угадывать.
- PT-005A fold-plan integrity завершён: folds.py читает metadata CSV без .pt tensors; сверяет date/Pack/cohort, проверяет TEST exactly once и TRAIN class coverage; FoldPlan не содержит TEST labels. Пользователь подтвердил py_compile и 49/49 tests OK в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True), включая все 3 тогдашних CUDA-specific tests.
- PT-005B single-sensor MLP contract завершён: model.py содержит архитектуру 3600→128→64→6 с GELU и dropout 0.20; predict_classes() принимает один sensor tensor. Пользователь подтвердил py_compile и 57/57 tests OK, включая все 4 CUDA-specific tests, в том числе CUDA forward/backward/inference.
- PT-005C1 source-only training loop завершён: training.py реализует source-TRAIN-only normalization/class weights, AdamW/CrossEntropy, seeded minibatch order и optional inner-validation BA early stopping. В API нет outer TEST/target аргументов. Пользователь подтвердил py_compile и **68/68 tests OK**; все 4 CUDA-specific tests прошли, а training loop проверен на синтетических CPU данных.
- PT-005C2 завершён и локально проверен: checkpoint schema v1, atomic save/load, weights_only=True и обязательный Pack/class/sensor/preprocessing identity gate. Пользователь подтвердил py_compile и **81/81 tests OK**, включая все 5 CUDA-specific tests.
- PT-005D legacy date-fold runner: user-verified, **89/89 tests OK**, 6 CUDA-specific tests passed.
- PT-006 завершён и локально подтверждён: seven-class contracts/model/training/folds/checkpoint; separate competition config; manifest support for supervised air; PairedTransferPlan and post-fit target-only paired zero-shot inference/evaluator. Seven paired-transfer synthetic tests and three manifest-protocol tests добавлены. Пользователь исправил только два test regex expectations в commits 6ee66b1/bd6580b, затем подтвердил py_compile и полный результат **99/99 tests OK**, включая **7 CUDA tests**.
- Current class order is Pack::air, Pack::Analyte_1 … Pack::Analyte_6. checkpoint schema v2/architecture `mlp_3600_128_64_7_gelu`.
- Primary paired runner takes source sensor tensors/labels only during fit; same pair IDs map to target sensor TEST, opened only after training. The model never receives pair IDs or target labels. The evaluator scores after predictions using the class identity of the synchronized physical measurement.
- Old EXP-001–013, six-class configs, raw NPZ caches, src/preprocessing.py and local untracked reports remain unchanged. Do not add/delete or commit user artifacts.
- External compute services (VM/Kaggle/Colab) are allowed, but final train/inference must run locally offline.

СЛЕДУЮЩИЙ ПРИОРИТЕТ:
1. Синхронизировать PT-004D.
2. Выполнить один локальный compile + full focused-suite прогон (ожидается **182 tests**, включая прежние **10 CUDA-specific** при CUDA=True).
3. После acceptance reader запустить metadata-only raw CSV inventory на локальном --data-root через scripts/inspect_torch_raw_csv.py; report не содержит measurement values.
4. Затем прекратить отдельные test-only этапы и перейти к сквозной реализации raw-row normalization → segmentation → temperature alignment/features → local feature cache .pt.
5. После появления интегрированного cache выполнить ограниченный end-to-end smoke на локальных данных и показать фактические failure counts/feature coverage, не публикуя raw data.
6. Не заявлять preprocessing parity и не считать конкурсную BA, пока не разрешены compensation direction, interpolation domain, monotonicity/filter policy и empty-channel semantics. Не менять src/preprocessing.py, старые NPZ/cache, EXP-001–013 и локальные untracked reports.
ОТЧЁТ ПО КАЖДОМУ ЗАДАНИЮ:
Сначала коротко сформулируй план, если задача многоэтапная. Затем выполняй работу текущего хода. По завершении сообщи, что проверено непосредственно, что основано только на документах/логах, какие ограничения остались и какой один следующий шаг приоритетен. Сохраняй документацию и Git history чистыми.
~~~


## 2. Источники истины и порядок чтения

Для любого нового чата порядок такой:
1. **AGENTS.md** — обязательные ограничения и безопасность проекта.
2. **docs/PROJECT_CONTEXT.md** — устойчивый технический контекст, структура, preprocessing и история.
3. **docs/PROJECT_STATUS.md** — самый актуальный статус, цифры и следующий приоритет.
4. **этот файл** — промт, локальная среда, текущий handoff.
5. Документ конкретного эксперимента и соответствующие официальные файлы из docs/official/.

При конфликте:
- официальный документ организаторов определяет конкурсные требования;
- фактический код, tests и verified outputs определяют, что реализовано;
- AGENTS.md определяет проектные ограничения;
- PROJECT_STATUS.md определяет, что сейчас считается завершённым и следующий приоритет;
- более поздний reviewed-раздел имеет приоритет над историческими записями;
- неразрешённое противоречие зафиксировать, не угадывать.

## 3. Текущее состояние и результаты

### EXP-012 — PyTorch source-only MLP
12/12 outer folds, 48 metric rows, 96 tuning records, 0 errors. Mean BA: A→B 0.2124, B→A 0.2100, A→A 0.3326, B→B 0.3637.

### EXP-013 — PyTorch source-only top-2
12/12 outer folds, 48 metric rows, 80 inner tuning records, 0 fold errors. Mean BA: A→B 0.2110, B→A 0.2078, A→A 0.3290, B→B 0.3594. Не улучшил EXP-012. Все final outer selectors выбрали R1/R2 на cooling и heating. Pack_2 и Pack_4 содержат tuning fallbacks; детали записаны в experiments/exp013_pytorch_source_top2.md.

### Главные нерешённые вопросы
- Разрешить знак/порядок compensation и выполнить parity audit для нового PyTorch preprocessing; оригинальный notebook организаторы не предоставят.
- Получить явное подтверждение конкретной exp-pair map (exp150/151, exp161/165, exp167/168, exp171/172); организаторы подтвердили synchronized test principle, но не конкретную карту.
- Уточнить точное определение четырёх экспериментов и формулу агрегации Balanced Accuracy; до этого публиковать Pack × direction отдельно.
- Уточнить label convention для воздуха с фоновыми примесями, если это влияет на ground truth.
- Submission format и ограничения runtime/framework.

### Не повторять уже сделанное
- Не повторять локальный поиск example_run.ipynb в уже проверенных каталогах/тематических архивах: он завершён без результата.
- Не повторять полные EXP-012/EXP-013 runs без нового изменения протокола.
- Не запускать повторный EXP-013 или широкий sweep: top-2 не улучшил baseline.
- Не менять production preprocessing/cache только для того, чтобы получить более высокую внутреннюю BA.

## 4. Локальные команды и Git workflow

Пользователь работает в Windows CMD. Известная Python-команда:
~~~bat
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m unittest discover -s tests -v
~~~

Стандартная проверка перед началом:
~~~bat
git branch --show-current
git status --short
git log -5 --oneline
~~~

Обновить рабочую ветку:
~~~bat
git switch exp011-model-development
git fetch origin
git merge --ff-only origin/exp011-model-development
~~~

Перед staging:
~~~bat
git status --short
git diff --check
~~~

Добавлять только явно перечисленные файлы:
~~~bat
git add path\to\file1 path\to\file2
git diff --cached --name-only
git status --short
~~~

Не выполнять git add . / git add -A. Не удалять старые untracked файлы. Не загружать raw CSV, NPZ/cache, predictions.csv, training_history.csv или checkpoints.

## 5. Проверенные локальные факты и ограничения

- Клон проекта и PyTorch venv указаны выше; абсолютные пути могут поменяться.
- Известная GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM.
- Локальная среда: Python 3.12.1, PyTorch 2.16.0+cu135, NumPy 2.5.5.
- Локальный feature cache содержит 2 439 measurements с формой 36×100; fold assignments содержат 12 date folds.
- Исходные данные и cache остаются на машине пользователя.
- Репозиторий private; не делать его public и не передавать закрытые материалы сторонним сервисам без разрешения.
