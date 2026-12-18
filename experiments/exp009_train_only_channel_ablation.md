# EXP-009 — абляция каналов с отбором только по TRAIN

**Статус:** локальный full run и содержательный review завершены 18.12.2026: 50/50 unit tests, 12/12 folds, 288 metric rows, 58 536 predictions, 0 errors; baseline parity exact. Результат exploratory, production baseline не меняется.  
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
- full: 12 folds, 288 metric rows, 58 536 predictions, 0 errors;
- baseline parity: 96 matched `baseline_full` rows, max absolute BA delta = 0.0.

Пользователь передал `report.md`, `metrics_by_fold.csv` и `selected_channels_by_fold.csv` summaries. Fold-level review и численные результаты приведены ниже.

## 7. Results review (18.12.2026)

### Средняя cross-sensor BA

| Pack | A→B baseline → top-2 | B→A baseline → top-2 |
|---|---:|---:|
| Pack_1 | 0.1667 → 0.1750 | 0.2340 → 0.2488 |
| Pack_2 | 0.1639 → 0.1667 | 0.1639 → 0.1777 |
| Pack_3 | 0.1667 → 0.1806 | 0.1829 → 0.1961 |
| Pack_4 | 0.1624 → 0.1624 | 0.1761 → 0.1761 |

Средняя BA выше baseline в 6 из 8 комбинаций Pack × направление. Однако на fold-level A→B даёт 5 улучшений, 2 ухудшения и 5 равенств; B→A — 7 улучшений, 2 ухудшения и 3 равенства. Все Pack_4 fold scores совпали с baseline. При 2–4 folds на Pack это exploratory evidence, а не точная оценка ожидаемого выигрыша.

### Same-sensor controls

Для A→A top-2 выше baseline в 1 fold, ниже в 8 и равен в 3. Для B→B — выше в 2, ниже в 6, равен в 4. Наиболее заметная просадка — Pack_3 B→B, fold 2026-10-17: delta top-2 = −0.0951. Поэтому top-2 не является универсально лучшей feature representation: сокращение может слегка поддерживать межсенсорный transfer, но ухудшать same-sensor discrimination.

### Стабильность выбора каналов и all-scored

Top-2 выбирает R1/R2 во всех folds для обеих фаз, обоих source sensors, всех Pack и направлений. `train_all_scored` совпадает с top-2 кроме Pack_3 при source sensor B: в каждом из четырёх folds он добавляет R11 для cooling и heating (800 vs 600 features). Средняя Pack_3 B→A BA: top-2 0.1961, all-scored 0.1884; Pack_3 B→B: top-2 0.5078, all-scored 0.5117. Дополнительный R11 не улучшает B→A и даёт лишь небольшое среднее изменение B→B при нестабильных отдельных folds.

### Вывод и ограничения

EXP-009 подтверждает точную воспроизводимость `baseline_full` и показывает небольшое улучшение средней cross-sensor BA в Pack_1–3, наиболее заметное в Pack_3. Но абсолютные значения остаются низкими и близкими к random baseline 0.1667; fold-level результаты смешанные; same-sensor controls часто ухудшаются; число folds на Pack мало. Нельзя объявлять `train_top2` победителем или переносить его в production.

Следующий диагностический шаг — сравнить baseline_full и train_top2 по confusion matrix, per-class recall и ошибочным class pairs именно для A→B/B→A. Это позволит понять, восстанавливает ли ablation конкретные классы, или небольшое изменение macro BA обусловлено неустойчивыми fold-level сдвигами. До выяснения официального preprocessing, физических A/B pairings и inference availability baseline/cache/schema остаются неизменными.
