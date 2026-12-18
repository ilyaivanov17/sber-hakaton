# EXP-013 — PyTorch source-only top-2 channel selection

**Статус:** полный эксперимент завершён и reviewed; результаты опубликованы в reports/exp013_pytorch_source_top2/ (commit ce5d327 на exp011-model-development). 12/12 outer folds, 48 metric rows, 0 fold errors. EXP-013 не показал улучшения cross-sensor transfer относительно EXP-012.

## Гипотеза

EXP-009 показал небольшой сигнал в пользу сокращения числа физических каналов: source-TRAIN-only train_top2 улучшил cross-sensor SVC BA в 6 из 8 сочетаний Pack × направление, но выигрыш был небольшим и не универсальным. EXP-012 использовал все 17 каналов на cooling и heating. Проверяем, поможет ли PyTorch MLP меньше переобучаться на сенсор-специфичные или шумные каналы.

## Предварительно зафиксированный метод

- Два канала выбираются отдельно для cooling и heating.
- Для каждого физического канала рассчитывается score по source TRAIN: диапазон шести class medians / медиана within-class IQR измерительных median-значений.
- Требуется не менее 3 валидных grid points на measurement и 5 measurements на каждый класс.
- Селекция использует только признаки и метки source TRAIN. Один и тот же выбранный physical channel ID применяется к source TRAIN, source TEST и target TEST.
- В каждом inner fold каналы заново выбираются только на inner TRAIN; inner validation не участвует в выборе.
- После inner tuning селектор переобучается на полном outer source TRAIN.
- Для каждой фазы сохраняются два signal rows и исходная binary validity mask. Остальные signal rows обнуляются. Активны 600 позиций из исходного тензора 36×100.
- Нормализация остаётся source-TRAIN-only; class-weighted CrossEntropy, MLP 128→64, GELU, AdamW, seed и inner leave-one-date-out protocol наследуются из EXP-012.
- Нет target TRAIN, paired-target calibration, target label leakage или joint A/B feature selection.
- Baseline EXP-012 и production feature cache не изменяются.

## Критерий оценки

Сравнить с EXP-012 на тех же 12 outer folds и по четырём раздельным направлениям. Главные метрики — mean Balanced Accuracy и per-fold delta для A→B и B→A; A→A/B→B остаются диагностическими controls. Отдельно проверить per-class recall, устойчивость выбранных каналов и результаты fallback folds Pack_2.

Успех не объявляется по одному среднему числу. Кандидат рассматривается как улучшение только при положительном переносном эффекте без крупной деградации отдельных Pack/направлений и без ошибок протокола.

Это исследовательский тест на реконструированных 36×100 features. Он не подтверждает корректность preprocessing организаторов и не является официальным конкурсным score.

## Запуск в Windows CMD

После git pull сначала выполнить:

"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m py_compile scripts\mox_exp013_pytorch_top2.py tests\test_exp013_pytorch_top2.py

Затем focused tests:

"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m unittest discover -s tests -p test_exp013_pytorch_top2.py -v

Smoke на одном outer fold:

"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" scripts\mox_exp013_pytorch_top2.py --max-folds 1 --device cuda --out reports\exp013_pytorch_source_top2_smoke

При успешном smoke выполнить полный запуск:

"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" scripts\mox_exp013_pytorch_top2.py --device cuda --out reports\exp013_pytorch_source_top2

## Выходы

- report.md
- metrics_summary.csv
- metrics_by_fold.csv
- confusion_matrix.csv
- tuning_by_fold.csv
- selected_channels_by_fold.csv
- fold_errors.csv
- run_metadata.json
- predictions.csv и training_history.csv (локально, не коммитить)

Коммитить только агрегаты и audit: report.md, metrics_summary.csv, metrics_by_fold.csv, confusion_matrix.csv, tuning_by_fold.csv, selected_channels_by_fold.csv, fold_errors.csv, run_metadata.json. Не загружать raw CSV, NPZ cache, predictions, training history или checkpoints.


## Технический smoke-check (18.12.2026)

Пользователь подтвердил:
- py_compile для runner и focused tests — успешно;
- focused unit tests — 4/4 OK;
- один outer fold на CUDA завершён: 4 metric rows, 0 fold errors;
- использованы mlp_dropout_020, inner date-grouped CV с top-2 selection; source A и source B завершили обучение и inference;
- в первом fold source-A и source-B выбрали cooling R1/R2 и heating R2/R1.

Smoke-check подтверждает техническую работоспособность. Он не даёт оснований судить об улучшении BA по одному fold. Следующий шаг — заранее заданный полный 12-fold run без изменения протокола.


## Полный запуск и review результатов (18.12.2026)

### Технический результат

Пользователь подтвердил полный CUDA-run:
- 12/12 outer folds завершены;
- 48 metric rows (A→B, A→A, B→A, B→B для каждого fold);
- fold_errors = 0;
- 80 записей inner tuning для folds, где inner CV удалось выполнить;
- устройство: NVIDIA GeForce RTX 3060 Laptop GPU;
- Python 3.12.1, PyTorch 2.16.0+cu135, NumPy 2.5.5, seed 42;
- полный run metadata опубликован.

Агрегаты опубликованы в GitHub, рабочая ветка exp011-model-development, commit ce5d327. Опубликованы только:
- report.md;
- metrics_summary.csv;
- metrics_by_fold.csv;
- confusion_matrix.csv;
- tuning_by_fold.csv;
- selected_channels_by_fold.csv;
- fold_errors.csv;
- run_metadata.json.

Файлы predictions.csv и training_history.csv остались локальными. Raw CSV, NPZ/cache и checkpoints не публиковались.

### Balanced Accuracy

| Pack | A→B | B→A | A→A control | B→B control |
|---|---:|---:|---:|---:|
| Pack_1 (3 folds) | 0.1982 | 0.2547 | 0.3292 | 0.2696 |
| Pack_2 (2 folds) | 0.1729 | 0.2003 | 0.2790 | 0.2981 |
| Pack_3 (4 folds) | 0.2581 | 0.2092 | 0.4471 | 0.4776 |
| Pack_4 (3 folds) | 0.1865 | 0.1641 | 0.2046 | 0.3323 |
| **Все 12 folds (среднее по fold)** | **0.2110** | **0.2078** | **0.3290** | **0.3594** |

Сравнение transfer BA с EXP-012 на тех же outer folds:

| Pack | Δ A→B | Δ B→A |
|---|---:|---:|
| Pack_1 | 0.0000 | +0.0315 |
| Pack_2 | −0.0134 | 0.0000 |
| Pack_3 | 0.0000 | −0.0217 |
| Pack_4 | +0.0033 | −0.0115 |
| **Все folds** | **−0.0014** | **−0.0022** |

EXP-012 reference: A→B 0.2124, B→A 0.2100, A→A 0.3326, B→B 0.3637. EXP-013: A→B 0.2110, B→A 0.2078, A→A 0.3290, B→B 0.3594.

**Вывод:** top-2 не улучшил общий cross-sensor transfer; оба направления по среднему BA немного снизились. Отдельный плюс B→A в Pack_1 не переносится на остальные Pack. Не считать EXP-013 новым лучшим кандидатом и не заменять им EXP-012.

### Каналы и tuning

В 24 финальных source-model runs (12 outer folds × 2 source sensors) финальный outer-TRAIN selector во всех случаях выбрал:
- cooling: R1 и R2;
- heating: R1 и R2.

Внутренние selection audit также в основном ранжируют эти же каналы; порядок первого и второго места может меняться. Следовательно, adaptive selector практически свёлся к фиксированному R1/R2 набору и не показал устойчивого преимущества от динамического отбора.

Ограничения tuning:
- Pack_2: 4 source-model runs использовали fallback_fewer_than_two_train_dates; inner_folds=0, фиксированные 50 эпох. Это заранее предусмотренный fallback из-за недостатка acquisition dates.
- Pack_4, даты 2026-10-20 и 2026-10-21: 4 source-model runs использовали fallback_inner_channel_selection_failed:ValueError; inner_folds=0, 50 эпох.
- В runner fallback перехватывает ValueError/RuntimeError и сохраняет тип исключения, но не исходное сообщение. Поэтому точная первопричина Pack_4 по опубликованному логу не установлена. Нельзя утверждать, что это точно недостаток валидных каналов, пока не добавлена диагностика исходного исключения.
- Полный outer evaluation завершился без fold errors, но fallback runs не прошли обычную inner-CV настройку.

### Решение и следующий приоритет

1. EXP-013 завершён как отрицательный/нейтральный результат по основной гипотезе: сокращение до top-2 не улучшило transfer BA.
2. Не расширять grid и не запускать широкий перебор моделей по итоговым outer TEST.
3. Не менять production preprocessing, baseline feature cache и EXP-012.
4. Следующий приоритет — получить ответы организаторов и найти официальный example_run.ipynb / transform code, затем провести parity audit с реконструированным src/preprocessing.py.
5. Только после закрытия preprocessing parity и официальных вопросов о split, scoring и inference/target-data policy проектировать один узкий заранее зафиксированный PyTorch эксперимент.
6. Target adaptation, paired target calibration, target TRAIN и target labels остаются запрещёнными проектным протоколом до явного подтверждения организаторов.

Полные агрегаты: reports/exp013_pytorch_source_top2/. Сводное сравнение с EXP-012 также внесено в docs/PROJECT_STATUS.md и docs/CHATGPT_HANDOFF.md.

Текущая оценка остаётся внутренним исследовательским результатом на реконструированных 36×100 features, а не официальным конкурсным score.
