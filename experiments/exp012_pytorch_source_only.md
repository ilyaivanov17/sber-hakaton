# EXP-012 — PyTorch source-only transfer baseline

**Статус:** PyTorch runner и unit-тесты добавлены в ветку; локальные compile/tests и smoke-test ожидают выполнения. Пользовательское окружение PyTorch/CUDA и целостность локального feature cache предварительно проверены. Этот эксперимент переводит основную обучаемую модель на framework, указанный в технических требованиях хакатона.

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
