# EXP-009 — абляция каналов с отбором только по TRAIN

**Статус:** пользователь подтвердил локальные compile/tests/smoke/full run 18.12.2026 (50/50 unit tests, 12/12 folds, 288 metric rows, 58 536 predictions, 0 errors); анализ метрик и baseline parity ещё ожидают review.  
**Мотивация:** EXP-008 показал устойчивое лидерство R1/R2 по fold-TRAIN ranking и почти нулевую вариативность/амплитуду большинства каналов в реконструированном feature cache. EXP-009 проверяет, влияет ли удаление слабых каналов на реальную Balanced Accuracy.

## 1. Варианты

В одном и том же date-blocked fold сравниваются:
- **baseline_full:** исходный вектор 3 600 значений без изменений;
- **train_top2:** два канала с наибольшим TRAIN score отдельно для cooling/heating;
- **train_all_scored:** все каналы с конечным TRAIN score отдельно для cooling/heating (не менее двух). Это позволяет проверить, добавляет ли, например, R11 дополнительную информацию в Pack_3 у сенсора B, не навязывая третий канал остальным группам.

Отбор выполняется отдельно для каждой комбинации Pack × fold × direction × phase по данным source sensor TRAIN. Скоринг совпадает по смыслу с EXP-008: диапазон шести class medians, делённый на медианный within-class IQR по measurement medians. Для каждого класса требуется не менее пяти валидных TRAIN measurements. Если для фазы нельзя получить минимум два канала с конечным score, этот вариант явно записывается как ошибка, а не молча заменяется другим.

Для каждого выбранного канала на target sensor применяется тот же номер канала. Маска соответствующей фазы сохраняется; target-side значения и labels не участвуют в выборе.

## 2. Обучение и оценка

- Тот же feature cache, 12 primary date-blocked folds, SVC RBF параметры из configs/baseline_protocol.json.
- Направления A_to_B и B_to_A — transfer; A_to_A и B_to_B — controls.
- StandardScaler обучается только на source TRAIN для каждого варианта/fold.
- Dummy_prior включён как feature-independent control.
- baseline_full должен воспроизвести сохранённый EXP-001 metrics_by_fold.csv; скрипт печатает число совпавших строк и maximum absolute BA delta.
- Ожидается 12 × 4 направления × 3 feature variants × 2 модели = 288 metric rows и 58 536 prediction rows для полного набора.

Production preprocessing, baseline feature cache и старые отчёты не изменяются.

## 3. Команды Windows CMD

Из корня репозитория:

    py -m py_compile scripts\mox_exp009_channel_ablation.py tests\test_exp009_channel_ablation.py
    py -m unittest discover -s tests -p test_exp009_channel_ablation.py -v

Smoke на одном полном fold:

    py scripts\mox_exp009_channel_ablation.py --max-folds 1 --out reports\exp009_channel_ablation_smoke

Полный запуск:

    py scripts\mox_exp009_channel_ablation.py --out reports\exp009_channel_ablation

Полный запуск проверяет baseline parity по умолчанию через reports/baseline/model_results_with_controls/metrics_by_fold.csv. При другом расположении baseline можно задать --baseline-metrics.

## 4. Выходы

Локально создаются:
- metrics_summary.csv;
- metrics_by_fold.csv;
- predictions.csv;
- confusion_matrix.csv;
- selected_channels_by_fold.csv;
- fold_errors.csv;
- report.md.

Не коммитить predictions.csv, raw CSV или NPZ. После full run проверить: 288 metric rows, 0 errors, 96 baseline_full comparison rows и baseline max BA delta 0.0. Затем сравнить train_top2 и train_all_scored с baseline по Pack, направлению и каждому fold.

## 5. Интерпретация

Кандидат на дальнейшее рассмотрение — только вариант, который:
1. воспроизводит baseline_full точно;
2. улучшает cross-sensor BA в нужных Pack/направлениях, а не только same-sensor controls;
3. не даёт ухудшений, скрытых средним по всем Pack;
4. показывает устойчивый выигрыш на date folds, а не на одной дате.

Top-k ablation остаётся исследовательским. Даже если метрика вырастет, нельзя менять production preprocessing до проверки исходного notebook организаторов, физической карты A/B пар и разрешённого inference protocol.


## 6. Локальная проверка выполнения (18.12.2026)

Подтверждённые пользователем результаты:
- compile: успешно;
- focused tests: 6/6; полный suite: 50/50;
- smoke на одном fold: 24 metric rows, 3 480 predictions, 0 errors;
- full: 12 folds, 288 metric rows, 58 536 predictions, 0 errors.

Перед содержательным выводом проверить `report.md`: скрипт должен сопоставить 96 строк `baseline_full` с сохранённым EXP-001 baseline и показать max absolute BA delta 0.0. Если reference не найден или число строк/дельта иные, сначала разобраться с parity. Затем сравнить `train_top2` и `train_all_scored` по Pack, направлению и каждому fold; среднее по всем Pack не является достаточным критерием.
