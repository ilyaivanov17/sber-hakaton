# EXP-012 — PyTorch source-only transfer baseline

**Статус:** протокол запланирован; код и локальные тесты ещё не созданы. Этот эксперимент переводит основную обучаемую модель на framework, указанный в технических требованиях хакатона.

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

- Начальный run — CPU, если он приемлем по времени; так проще получить повторяемый reference на одной платформе.
- Установить Python/NumPy/PyTorch seeds, seed DataLoader generator и deterministic settings PyTorch где поддерживаются.
- Зафиксировать версии, OS, CPU/GPU device, число потоков, batch size, learning rate, weight decay, epochs, patience и architecture.
- PyTorch предупреждает, что полная воспроизводимость не гарантируется между версиями, платформами и CPU/GPU. Требование эксперимента — повторяемость на одной и той же зафиксированной среде/device; cross-platform equality не заявлять.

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

## 11. Предварительная локальная подготовка

До установки PyTorch проверить доступные версии Python, Windows build, CPU/GPU, RAM и наличие уже установленного torch. На момент планирования локальный CMD использует Python 3.15 (это видно из пути к pip в предыдущем выводе пользователя). Официальный PyTorch 2.14 release notes объявляют Windows wheels для Python 3.15; install command нужно выбирать для CPU или соответствующей CUDA-конфигурации только после аудита локального устройства.

Источники:
- Конкурсное задание: `docs/official/Challenge_final_Задание.txt`, раздел «Техническая среда».
- Положение: `docs/official/Положение_хакатона_Сколтех_Сбер_ценные_призы.txt`, п. 6.2 и 7.5.
- PyTorch 2.14 release notes: https://pytorch.org/blog/pytorch-2-14-release-blog/
- PyTorch reproducibility: https://pytorch.org/docs/stable/notes/randomness.html
