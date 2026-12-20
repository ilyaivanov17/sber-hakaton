# EXP-012 — PyTorch source-only transfer baseline

**Статус на 18.12.2026:** полный EXP-012 выполнен на CUDA: 12/12 outer folds, 48 metric rows, 96 tuning records, 0 fold errors. py_compile и unit tests (10/10) пройдены; one-fold smoke и полный прогон успешны. Подробный review результатов — в разделе 14. Этот эксперимент реализует source-only PyTorch train/inference baseline в рамках технических требований хакатона.

## 1. Основание и границы

Конкурсное задание, раздел «Техническая среда», требует «PyTorch и/или TensorFlow»; п. 6.2 Положения повторяет требование локального обучения на PyTorch и/или TensorFlow. Проект выбирает PyTorch. SVC/ExtraTrees/LinearSVC из EXP-001/011 остаются исследовательскими reference, не основной финальной моделью.

EXP-012 — строго source-only. Он не использует:
- target TEST labels;
- unlabeled target measurements для fit/normalization/statistics;
- paired target calibration/adaptation;
- outer TEST для выбора архитектуры, эпох, threshold или hyperparameters.

Официальный preprocessing и hidden-test protocol пока не подтверждены, поэтому результаты EXP-012 будут внутренней исследовательской оценкой, не official score.

## 2. Цель

Проверить, может ли небольшая PyTorch-модель извлечь переносимые признаки из уже построенного локального feature cache и обеспечить воспроизводимый train/inference path в соответствии с framework requirement.

Первая цель — честный baseline с минимальным числом параметров и контролируемым обучением, а не большой архитектурный поиск.

## 3. Данные и внешний split

- Источник признаков: локальный paired feature cache, каждая сторона имеет форму `(36, 100)`.
- Первичный вариант: `baseline_full` — все 36 каналов, flatten до 3 600 для MLP.
- 12 текущих leave-one-acquisition-date-out folds внутри каждого Pack.
- Классы остаются pack-scoped: `Pack_n::Analyte_1..Analyte_6`.
- Парные A/B samples остаются в одном split.
- A→B и B→A оцениваются отдельно; A→A/B→B — диагностические controls.
- Все измерения одного sample остаются единицей наблюдения; строки временного ряда не дробятся между split.

Текущие folds — исследовательский split проекта, не подтверждённый официальный hidden test.

## 4. Модельный кандидат

### 4.1 MLP baseline

Вход: `(N, 36, 100)`, flatten внутри модели в `(N, 3600)`.

Предварительная компактная архитектура-кандидат:
- Linear(3600, 128);
- GELU или ReLU;
- Dropout;
- Linear(128, 64);
- GELU или ReLU;
- Dropout;
- Linear(64, 6).

Варианты ширины/dropout должны быть зафиксированы заранее и ограничены небольшим grid. Архитектуру и параметры нельзя выбирать по outer TEST.

### 4.2 Возможный следующий кандидат — 1D-CNN

Только после review MLP:
- вход `(N, 36, 100)`;
- 1–2 компактных Conv1d блока по температурной оси;
- pooling;
- небольшая классификационная head на 6 классов.

CNN — отдельный predeclared candidate, не повод расширять grid после просмотра outer TEST.

## 5. Нормализация и маски

- Никаких sklearn estimators / sklearn preprocessing в compliant train/inference path.
- Нормализация рассчитывается NumPy или PyTorch только по source TRAIN текущего fold.
- 34 signal channels стандартизируются только по валидным точкам, mask channels (индексы 17 и 35 внутри двух блоков по 18) сохраняются как бинарные и не стандартизируются.
- Выходы вне валидных позиций остаются нулевыми после нормализации.
- Для target TEST применяются статистики source TRAIN без повторной подгонки по target batch.
- Порядок каналов и masks берётся из существующего документированного feature format, не меняется в этом эксперименте.

Перед кодом добавить unit tests на train-only stats, маски, finite values и точное сохранение входной формы.

## 6. Обучение и выбор параметров

- CrossEntropyLoss с class weights, вычисленными только по source TRAIN текущего fold (или unweighted loss как заранее объявленный comparator).
- Оптимизатор AdamW.
- Seed зафиксирован; Python, PyTorch, NumPy, device и deterministic flags логируются.
- Для Pack/fold с достаточным количеством acquisition dates — inner leave-one-date-out CV внутри outer TRAIN. Validation dates исключены из fit normalization, model weights, class weights и любого feature selection.
- Для split с одной доступной acquisition date — внутреннее date-CV не проводится; использовать заранее фиксированный fallback (архитектура, optimizer params и число эпох заданы до outer run). Никакого случайного sample-level split.
- Early stopping разрешён только по inner validation, никогда по outer TEST. Для fallback без inner validation — фиксированное число эпох.
- Приоритетная метрика выбора — macro recall / balanced accuracy на inner validation, согласованно заданная до запуска.
- Ограничить число кандидатов и сохранить все inner scores/configs.

## 7. Outer evaluation

Для каждого outer fold и направления:
1. Собрать labeled source TRAIN и только соответствующие target TEST features.
2. Рассчитать нормализацию только по source TRAIN.
3. Выбрать параметры исключительно по inner date-grouped CV, если доступна; иначе применить predeclared fallback.
4. Обучить модель заново на всём source TRAIN согласно выбранному конфигу.
5. Один раз предсказать outer TEST.
6. Сохранить BA, macro precision, macro recall, confusion matrix, train/test counts, best epoch и training metadata.

Outer TEST labels разрешено использовать только после завершения fit для расчёта метрик.

## 8. Reproducibility

- Первый smoke-test выполняется на CUDA, если она доступна; на локальной машине пользователя PyTorch уже обнаружил NVIDIA GeForce RTX 3060 Laptop GPU и успешно выполнил матричное умножение на cuda:0.
- Устанавливаются Python/NumPy/PyTorch seeds и deterministic settings PyTorch; minibatch order формируется отдельным seeded torch.Generator.
- Зафиксировать версии, OS, CPU/GPU device, число потоков, batch size, learning rate, weight decay, epochs, patience и architecture в run_metadata.json.
- PyTorch не гарантирует полную воспроизводимость между версиями, платформами и CPU/GPU. Повторяемость проверять на одной и той же зафиксированной среде/device; cross-platform equality не заявлять.

## 9. Planned outputs

- `report.md`;
- `metrics_summary.csv`;
- `metrics_by_fold.csv`;
- `confusion_matrix.csv`;
- `training_history.csv` (aggregate by epoch, no sample-level data);
- `tuning_by_fold.csv`;
- `fold_errors.csv`;
- model checkpoints — локально, публиковать только после проверки размера/правил.

`predictions.csv`, raw CSV, feature NPZ/cache остаются локальными. В GitHub публиковать только разрешённые агрегаты и код.

## 10. Условия успешного завершения

- MLP smoke проходит на одном outer fold;
- тесты подтверждают train-only normalization и отсутствие date leakage;
- повтор одного и того же fold с одинаковым seed/device даёт ожидаемую воспроизводимость;
- полный run обрабатывает все 12 folds без ошибок;
- все метрики разбираются по Pack и direction, не объединяются в произвольный единый transfer score;
- SVC/ExtraTrees сравниваются только как historical reference, не меняют framework compliance;
- production preprocessing не изменяется.

## 11. Проверенная локальная среда (18.12.2026)

Пользователь подготовил отдельное окружение вне репозитория:

- Python 3.12.1, путь `%LOCALAPPDATA%\sber-hakaton-pytorch-venv`;
- PyTorch `2.16.0+cu135`;
- CUDA runtime `13.5`, `torch.cuda.is_available() == True`;
- NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM;
- NumPy `2.5.5`;
- матричное умножение 2048×2048 успешно выполнено на `cuda:0`; все результаты конечные; NumPy bridge работает.

Сам по себе `nvidia-smi` показывал драйвер 621.47 и CUDA UMD 13.5. Отдельный CUDA Toolkit не устанавливался: используется CUDA-зависимая PyTorch wheel и входящие в неё runtime-библиотеки.

### Проверка локального feature cache

По выводу пользователя от 18.12.2026:
- manifest существует; 2 439 записей со статусом ok/cached;
- fold assignment существует; 7 838 строк и 12 уникальных outer folds;
- отсутствующих sample_id в кэше — 0;
- первый NPZ существует; `X_A` и `X_B` имеют форму `(36, 100)`, все значения конечные.

### Запуск из Windows CMD

После `git pull` в корне репозитория:

```bat
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m py_compile scripts\mox_exp012_pytorch.py tests\test_exp012_pytorch.py
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m unittest discover -s tests -p test_exp012_pytorch.py -v
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" scripts\mox_exp012_pytorch.py --max-folds 1 --device cuda --out reports\exp012_pytorch_source_only_smoke
```

Сначала проверить compile, все EXP-012 unit tests и один smoke-fold. Full run не запускать, пока smoke не завершится без ошибок и не будут просмотрены `report.md`, `metrics_by_fold.csv`, `tuning_by_fold.csv` и `fold_errors.csv`.

Полный запуск после review smoke:

```bat
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" scripts\mox_exp012_pytorch.py --device cuda --out reports\exp012_pytorch_source_only
```

Скрипт использует только стандартную библиотеку Python, NumPy и PyTorch; он не импортирует pandas или scikit-learn. Исходные CSV и NPZ cache не пересчитываются. Предсказания sample-level остаются локальными.

Источники:
- Конкурсное задание: `docs/official/Challenge_final_Задание.txt`, раздел «Техническая среда».
- Положение: `docs/official/Положение_хакатона_Сколтех_Сбер_ценные_призы.txt`, п. 6.2 и 7.5.
- PyTorch reproducibility: https://pytorch.org/docs/stable/notes/randomness.html


## 12. Реализация EXP-012 в репозитории

Добавлены:
- `scripts/mox_exp012_pytorch.py` — source-only MLP runner;
- `tests/test_exp012_pytorch.py` — unit tests нормализации, масок, date split, архитектуры и метрик.

Predeclared candidates отличаются dropout (0.20 / 0.35); архитектура фиксирована: 3600→128→64→6, GELU, AdamW. По inner date-grouped CV выбирается dropout и median best epoch; при неполном inner CV применяется первый фиксированный candidate и заданное число эпох. Нормализация обучается отдельно в каждом inner/outer source TRAIN и затем только применяется к validation/TEST. A→B/B→A — transfer; A→A/B→B — диагностические controls.

Наличие файлов в GitHub не означает, что они уже выполнены локально. До фактического запуска статус остаётся: код добавлен, compile/tests/smoke pending.


## 13. One-fold CUDA smoke-test (18.12.2026)

Пользователь локально подтвердил:
- `py_compile` прошёл;
- EXP-012 unit tests: 10/10 OK;
- один outer fold `Pack_1_leave_date_2026-10-06` завершился на CUDA без ошибок;
- 4 metric rows (A→B, A→A, B→A, B→B), 8 tuning records, fold_errors=0;
- для A использован inner date-grouped CV из 2 folds и 8 final epochs; для B — 2 inner folds и 11 final epochs; оба направления выбрали predeclared `mlp_dropout_020`.

| Direction | Balanced Accuracy | Macro Precision | Epochs |
|---|---:|---:|---:|
| A→B | 0.2681 | 0.1809 | 8 |
| A→A (control) | 0.2742 | 0.2577 | 8 |
| B→A | 0.2700 | 0.2549 | 11 |
| B→B (control) | 0.2376 | 0.2504 | 11 |

Cross-sensor BA выше шести-классового uniform reference 0.1667, но per-class recall очень неоднороден. Для A→B recall по Analyte_1…6: примерно 0.000, 0.000, 0.971, 0.000, 0.238, 0.400. Для B→A: примерно 0.364, 0.455, 0.000, 0.190, 0.571, 0.040. В обоих направлениях модель почти не распознаёт несколько классов; результаты одного fold нельзя считать свидетельством устойчивого переноса.

Вывод smoke-test: техническая корректность runner подтверждена на одном fold; качество пока ограничено и требует полного заранее заданного 12-fold outer evaluation. Не выбирать модель, менять архитектуру или делать вывод о переносе по этому одному fold. Full run остаётся следующим шагом; sample-level predictions локальные.


## 14. Полный 12-fold запуск и review результатов (18.12.2026)

### 14.1 Технический результат

Пользователь выполнил полный запуск из Windows CMD с параметрами --device cuda --out reports/exp012_pytorch_source_only.

Итог:
- 12/12 outer folds завершены;
- 48 metric rows: по 4 направления на каждый fold;
- 96 inner tuning records;
- fold_errors.csv содержит только заголовок, ошибок — 0;
- устройство: NVIDIA GeForce RTX 3060 Laptop GPU, CUDA;
- Python 3.12.1, PyTorch 2.16.0+cu135, CUDA runtime 13.5, NumPy 2.5.5;
- seed 42, deterministic algorithms включены, AdamW, MLP 3600→128→64→6 с GELU;
- агрегированные outputs: metrics_summary.csv, metrics_by_fold.csv, confusion_matrix.csv, tuning_by_fold.csv, fold_errors.csv, run_metadata.json, report.md.

Агрегированные отчёты опубликованы в рабочей ветке; sample-level predictions.csv, training_history.csv, raw data, NPZ cache и checkpoints не публиковались.

### 14.2 Balanced Accuracy

Средние по outer folds для каждого Pack:

| Pack | A→B transfer | B→A transfer | A→A control | B→B control |
|---|---:|---:|---:|---:|
| Pack_1 (3 folds) | 0.1982 | 0.2232 | 0.3292 | 0.2905 |
| Pack_2 (2 folds) | 0.1863 | 0.2003 | 0.2913 | 0.2981 |
| Pack_3 (4 folds) | 0.2581 | 0.2309 | 0.4471 | 0.4643 |
| Pack_4 (3 folds) | 0.1832 | 0.1755 | 0.2109 | 0.3466 |
| **Все folds (12)** | **0.2124** | **0.2100** | **0.3326** | **0.3637** |

Ориентир случайного сбалансированного угадывания для 6 классов — 0.1667. Средние transfer BA выше него примерно на 0.044–0.046, но абсолютный уровень остаётся низким. Same-sensor controls выше transfer в каждом Pack. Усреднённый разрыв control − transfer составляет около 0.120 для A→A против A→B и 0.154 для B→B против B→A.

Transfer неоднороден по Pack: лучший A→B — Pack_3 (0.2581), худший — Pack_4 (0.1832); лучший B→A — Pack_3 (0.2309), худший — Pack_4 (0.1755). Внутри отдельных дат также есть колебания; например, A→B варьирует от 0.137 до 0.328 в Pack_1–3, а среднее скрывает нестабильность.

### 14.3 Классовые ошибки

Pooled recall по confusion matrix показывает, что средняя BA скрывает выраженные классовые провалы:

- **A→B:** Analyte_4 распознаётся крайне плохо во всех Pack (recall примерно 0.00–0.05). Analyte_2 также слаб в Pack_1/3/4; Analyte_3 — наиболее узнаваемый класс в Pack_1–3, но его recall снижается до 0.19 в Pack_4.
- **B→A:** Analyte_2 и Analyte_4 остаются проблемными в Pack_2–4 (recall от 0.00 до 0.15). Analyte_6 имеет высокий recall в Pack_1 и Pack_3, но только 0.13 в Pack_4.
- Набор слабых классов меняется с направлением и Pack. Следовательно, нельзя интерпретировать небольшой прирост над 0.1667 как равномерное распознавание всех шести аналитов.

### 14.4 Ограничение inner CV в Pack_2

Оба outer folds Pack_2 для обоих source sensors выполнены с fallback_fewer_than_two_train_dates: inner_folds=0, фиксированный predeclared candidate mlp_dropout_020, 50 эпох. Это предусмотренный протоколом fallback, не runtime error. Но эти 4 metric rows не прошли inner-CV выбор dropout/epoch и потому менее сопоставимы с Pack_1/3/4, где tuning выполнялся по date-grouped inner CV. Не трактовать Pack_2 как tuned result.

### 14.5 Сопоставление с EXP-011 ExtraTrees

Исторический EXP-011 baseline_full ExtraTrees остаётся research reference:

| Pack | A→B ExtraTrees | A→B PyTorch MLP | B→A ExtraTrees | B→A PyTorch MLP |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2606 | 0.1982 | 0.2360 | 0.2232 |
| Pack_2 | 0.2070 | 0.1863 | 0.1457 | 0.2003 |
| Pack_3 | 0.2659 | 0.2581 | 0.2473 | 0.2309 |
| Pack_4 | 0.1822 | 0.1832 | 0.1781 | 0.1755 |

PyTorch MLP не улучшил A→B относительно ExtraTrees в трёх Pack и практически сравнялся только в Pack_4. В B→A явное преимущество MLP видно в Pack_2, в остальных Pack значения близки или ниже. Сводно MLP не демонстрирует универсального выигрыша над историческим ExtraTrees. ExtraTrees при этом не становится финальным кандидатом автоматически: EXP-012 создавался для PyTorch framework path, а official preprocessing/scoring и submission rules всё ещё не подтверждены.

### 14.6 Вывод и следующий приоритет

1. **Технический критерий EXP-012 пройден:** source-only PyTorch runner завершил все outer folds без ошибок на CUDA.
2. **Качество переноса пока недостаточно:** A→B/B→A лишь умеренно выше uniform reference, существенно уступают same-sensor controls и имеют тяжёлые class-specific failures.
3. **Универсальная направленная модель не подтверждена:** качество зависит от Pack, даты, направления и класса.
4. **Не менять архитектуру по результатам одного сводного score и не запускать широкий hyperparameter sweep.** Сначала получить/сверить официальный preprocessing notebook и transform code, подтвердить соответствие reconstructed 36×100 features, class mapping, hidden-test protocol и target-data policy.
5. Следующий исследовательский шаг после preprocessing parity — локализовать sensor/domain shift по температурным каналам и validity masks, затем объявить один узкий predeclared PyTorch кандидат и оценить его тем же date-grouped protocol. Target adaptation по-прежнему не использовать без явного разрешения организаторов.

Все результаты остаются внутренней исследовательской оценкой, не official competition score.
