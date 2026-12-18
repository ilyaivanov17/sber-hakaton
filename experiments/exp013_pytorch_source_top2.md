# EXP-013 — PyTorch source-only top-2 channel selection

**Статус:** runner и протокол опубликованы; локальная компиляция, unit tests и smoke-test ещё не выполнялись.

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
