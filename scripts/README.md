# Скрипты

Сюда загружать исполняемые файлы `.py`, которые можно запускать из PowerShell.

Добавить сюда:
1. `inspect_mox_dataset.py` — инвентаризация CSV и качества колонок.
2. `mox_pair_diagnostics.py` — предварительный подбор пар и сравнение каналов.
3. `mox_strict_sync_check.py` — строгая проверка взаимно-однозначного выравнивания строк, фаз и Cycle. Скрипт извлекает Cycle из отдельной колонки или, если её нет, из части `UserLabel` после первой запятой согласно описанию официального preprocessing pipeline.

Правила:
- скрипт должен иметь docstring с назначением и аргументами;
- не зашивать абсолютные пути к компьютеру;
- не менять исходные CSV;
- выводить отчёты в отдельную папку;
- в README фиксировать точную команду запуска и версию скрипта.

Текущие диагностические скрипты запускаются локально на датасете; сами CSV в репозиторий не добавляются.

## 7-class competition entrypoints (20.12.2026)

- `diagnose_pack4_support.py` — read-only stage audit для Pack_4 `no_feature_support`: sweep bounds, raw/filtered/monotonic temperature ranges, per-phase grid support, R1/R2 status/support, pairwise intersections и loss stage. Пример:
  ```bat
  py scripts\diagnose_pack4_support.py --data-root "<DATASET_ROOT>" --record Pack_4__Analyte_1__20261019_191139:A --record Pack_4__Analyte_1__20261019_191139:B
  ```
- `run_7class_transfer_eval.py` — source-domain date-blocked CV и strict zero-shot target evaluation для MLP и compact 1D CNN; target features загружаются только после source fit. `--save-checkpoints <LOCAL_DIR>` сохраняет transfer checkpoint-ы и `checkpoint_manifest.json` (локально; `.pt` не коммитятся). Полный запуск и артефакты описаны в корневом [README.md](../README.md#7-class-competition-pipeline-20122026).
- `predict_7class_checkpoint.py` — offline inference без повторного обучения: загрузка MLP/CNN checkpoint + normalizer, проверка Pack/source sensor/canonical class order/preprocessing version, raw CSV (`--csv`/`--csv-list`) или sensor-level feature cache (`--cache-dir`). Raw CSV требует фазовых/цикловых аннотаций, ожидаемых pipeline, включая `UserLabel`; отсутствующие аннотации не угадываются. Cache mode читает только `sensor_feature_manifest.csv`, не читает target labels и по умолчанию выбирает все записи checkpoint Pack + target sensor (не только paired TEST); `--sample-ids-file` ограничивает инференс явно переданным набором ID. Выход — локальный predictions CSV.
- `build_torch_cache.py` — локальный raw CSV → `.pt` feature cache с `M_feature`, manifests и metadata; `--eligible-only` ограничивает primary CV cohort.

## exp014 failure / domain-shift research (21.12.2026)

Новые read-only/reproducible скрипты (подробности и фактические команды — в `reports/exp014_domain_shift_research_20261221/README.md`):

- `analyze_7class_transfer_failures.py` — confusion matrices, prediction distributions, per-class metrics и seed-error stability по существующим seed 42/43/44 prediction CSV.
- `analyze_7class_domain_shift.py` — label-free feature/mask/temperature shift + post-hoc class-conditional/separability/support-error diagnostics по локальным кэшам.
- `explore_strict_feature_transforms.py` — strict zero-shot screening label-free per-sample transforms (identity/zscore/center/l2/minmax/robust/rank) с обучением только на source.
- `evaluate_target_batch_alignment.py` — **отдельный не-strict режим** transductive target-batch mean/std alignment на сохранённых checkpoint-ах; не смешивать со strict zero-shot.
- `evaluate_label_free_ensembles.py` — majority-vote ансамбли seed/model по существующим predictions; label-free, без target fitting.
- `build_experiment_comparison.py` — сводная таблица экспериментов и контекстных агрегатов.
- Конфигурация исследования: `configs/exp014_domain_shift_experiments.json`.

## M6–M12 research entrypoints (22.12.2026)

These scripts reproduce research-only comparisons. They do not change the strict-zero-shot production default or P8 inference.

- `run_m6_supervised_fewshot.py` — supervised few-shot head/prototype evaluation; keep separate from strict zero-shot scores.
- `run_m7_same_sensor.py`, `run_m7_transfer.py` — compact shape/relative/mask representation controls and transfer evaluation.
- `run_m8_same_sensor.py`, `run_m8_pair_aware.py` — phase-preserving multi-view pilot; the tested Pack_4 pilot was negative and stopped.
- `run_m9_4_one_analyte_calibration.py`, `run_m9_uda_comparison.py` — fixed one-analyte corrections and unlabeled adaptation studies.
- `build_m10_physics_features.py`, `run_m10_physics_benchmark.py` — 255 physics-aware features and same-/cross-sensor baselines.
- `run_m11_pds_transfer.py` — cross-Pack PDS study (NO-GO in the tested setup).
- `run_m12_ensemble.py` — seed-42 M0/M7/M10 heterogeneous ensemble audit; requires existing local feature caches, checkpoints and report manifests. Its sample-level audit output is local-only.
- `run_p7_adaptation_modes.py` — shared P7 loader and adaptation-mode utilities imported by the M12 runner.

The detailed verdicts and protocol caveats are in [EXP-014 M9–M12 research summary](../docs/EXP014_M9_M12_RESEARCH_SUMMARY.md). Do not publish raw data, caches, checkpoints or sample-level audit CSVs.
## P7 follow-up entrypoints (21.12.2026)

- `predict_7class_checkpoint.py` — unified offline inference; `--mode M0` (default strict), `M2` (unlabeled target-batch z-score, не strict), `M3` (one-analyte few-shot с явным `--calibration-manifest`); `--metadata-out` сохраняет порядок/IDs/режим; калибровочные строки исключаются из evaluation. Notebook: `notebooks/p7_inference_modes.ipynb`.
- `p7_followup_adc_ablation.py` — контролируемое сравнение `exclude_points` vs `clip` для Pack_2/Pack_4 (support, temperature coverage, separability, BA, per-class recall).
- `p7_followup_raw_cache_consistency.py` — raw→cache rebuild consistency на существующих sample IDs и объяснение расхождения raw eta² vs cache eta².
- `configs/p7_adc_exclude.json` — диагностический config исключения ADC out-of-range; production config не изменён.


## Полная строгая проверка

Запускайте обновлённый `mox_strict_sync_check.py` без параметра `--max-pairs-per-group`, чтобы проверить все предварительно сопоставленные пары:

```powershell
py mox_strict_sync_check.py "C:\ПУТЬ\К\Датасеты для хакатона" --out mox_strict_sync_report_full --row-tolerance-sec 1
```

Команда выше — шаблон; замените путь на локальный. Для короткого smoke-test допустим `--max-pairs-per-group 3`, но такой отчёт содержит только выборку и не заменяет полную проверку.

В версии скрипта от 17.12.2026 Cycle извлекается из встроенного поля `UserLabel` после первой запятой, если отдельной колонки `Cycle` в CSV нет. После запуска загрузите четыре выходных файла в `reports/strict_sync/`, заменив тестовый отчёт.


## Baseline: manifest, features, training

Run commands from the repository root in Windows CMD or PowerShell.

Install the additional dependencies and run the synthetic preprocessing tests:

```bat
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
```

Regenerate the metadata manifest and date folds from the complete strict-sync report:

```bat
py scripts\mox_prepare_manifest.py --input reports\strict_sync\row_alignment_1to1.csv --config configs\baseline_protocol.json --out reports\baseline
```

First run a feature-extraction smoke test on 12 paired measurements:

```bat
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-samples 12
```

If the smoke test produces feature tensors of shape (36, 100) and no errors, process all eligible samples:

```bat
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона"
```

Then train/evaluate the first bidirectional baseline:

```bat
py scripts\mox_train_baseline.py
```

Feature arrays are written only to data/processed/baseline_features, which is ignored by Git. Do not upload raw CSV files or the NPZ cache. Upload only feature_report.md, feature_errors.csv (if non-empty), and aggregated model reports/metrics after review.

IMPORTANT: src/preprocessing.py is an independent reconstruction of the documented transform sequence. The organizers' original notebooks/example_run.ipynb and transform source code are not currently in this repository. Compare the output on several files against the official implementation before interpreting SVC metrics as a faithful official-pipeline baseline. If the official notebook is available, add it to docs/official or notebooks (without raw data) and use it to validate this reconstruction.


## Same-sensor diagnostic controls (added after EXP-001 baseline)

The current `mox_train_baseline.py` also evaluates two controls using the same date-blocked folds:

- `A_to_A`: train on sensor A TRAIN samples, test on sensor A TEST samples.
- `B_to_B`: train on sensor B TRAIN samples, test on sensor B TEST samples.

These controls are diagnostic only and are not cross-sensor transfer scores. If same-sensor scores are substantially higher than A_to_B/B_to_A, a sensor-domain shift is likely. If same-sensor scores are also near chance, inspect label quality, feature construction and within-sensor class separability before attempting domain adaptation. The feature cache is reused; there is no need to rerun feature extraction.

## Диагностика межсенсорного сдвига признаков

После построения кэша признаков запустите read-only диагностику парных тензоров A/B:

```bat
py scripts\mox_feature_shift_diagnostics.py
```

По умолчанию скрипт читает `data/processed/baseline_features/feature_manifest.csv` и NPZ-файлы из `data/processed/baseline_features/cache/`, а результаты записывает в `reports/feature_shift/`.

Основные выходы:
- `report.md` — краткая сводка масок и каналов с наибольшим относительным сдвигом;
- `feature_shift_by_channel.csv` — парные различия по каждому из R1–R17 отдельно для cooling/heating;
- `feature_shift_by_temperature.csv` — профиль различий по 100 температурным точкам;
- `feature_shift_masks.csv` — покрытие и несовпадение validity masks;
- `feature_shift_errors.csv` — ошибки чтения кэша.

Скрипт не использует классовые метки, не обучает модель, не подбирает калибровку и не изменяет кэш. Это описательная диагностика. Не использовать её сводные различия для калибровки на TEST: любые параметры адаптации должны оцениваться только внутри TRAIN каждого fold и после уточнения правил организаторов.

## Аудит температурных диапазонов исходных сегментов

Для проверки причин несовпадения масок запустите аудит исходных CSV:

```bat
py scripts\mox_temperature_range_audit.py --data-root "ПУТЬ_К_ПАПКЕ_С_ДАТАСЕТОМ"
```

По умолчанию аудит берёт все eligible-измерения Pack_4 и по 12 равномерно выбранных контрольных измерений из Pack_1, Pack_2 и Pack_3. Для каждого сенсора A/B и каждого сегмента он сохраняет диапазоны температуры, количество строк, количество точек нагрева/охлаждения и покрытие канонической сетки 168–395 °C.

Результаты сохраняются в `reports/temperature_audit/`:
- `temperature_audit_summary.csv` — сводка по сегментам и направлениям;
- `temperature_audit_paired.csv` — попарное сравнение A и B;
- `temperature_audit_detail.csv` — подробности;
- `temperature_audit_errors.csv` — ошибки чтения.

Скрипт читает исходные CSV локально; сырые измерения не копируются в отчёты. Для быстрого smoke-test можно указать `--max-pack4 5 --controls-per-pack 2`.


## Совместная диагностика нагрева/охлаждения A/B

После температурного аудита запустите диагностический эксперимент (он не меняет основной preprocessing):

    py scripts\mox_joint_direction_diagnostics.py --data-root "ПУТЬ_К_ПАПКЕ_С_ДАТАСЕТОМ"

По умолчанию обрабатываются все eligible-пары Pack_4 и по 12 равномерно выбранных контрольных пар Pack_1–3. Скрипт взаимно-однозначно сопоставляет строки A/B по Timestamp и сравнивает текущий независимый выбор самого длинного heating/cooling run с несколькими диагностическими вариантами совместного окна: исходная температура и медианное сглаживание (5/11 строк), пороги 0.20/0.05 °C на шаг, а также требование однонаправленного движения обоих сенсоров.

Smoke-test:

    py scripts\mox_joint_direction_diagnostics.py --data-root "ПУТЬ_К_ПАПКЕ_С_ДАТАСЕТОМ" --max-pack4 5 --controls-per-pack 2

Выходы в reports/joint_direction_diagnostics/:
- report.md — параметры запуска;
- joint_direction_summary.csv — медианы по Pack/варианту/направлению;
- joint_direction_candidates.csv — показатели каждого сегмента и сравнение с текущими independent runs;
- joint_direction_errors.csv — ошибки пар.

Это только диагностический эксперимент. Он не меняет production preprocessing и не предлагает финальное использование пары A/B на этапе inference.


## Независимый выбор температурного направления для одного сенсора

В обновлённом \`mox_joint_direction_diagnostics.py\` добавлены варианты \`ind_*\`: каждый сенсор выбирает свой heating/cooling-интервал, используя только собственную температурную кривую. Это важная проверка перед deployment, где второго сенсора может не быть.

После \`git pull\` выполните smoke-test:

    py scripts\mox_joint_direction_diagnostics.py --data-root "ПУТЬ_К_ПАПКЕ_С_ДАТАСЕТОМ" --max-pack4 5 --controls-per-pack 2

Сравните в \`joint_direction_summary.csv\`:
- \`mean_med11_t005\` — совместное направление по средней температуре A/B;
- \`ind_med11_t005\` — независимый выбор на каждом датчике после медианного сглаживания 11 строк и порога 0.05 °C/шаг;
- \`ind_raw_t020\` — контроль, близкий к текущему независимому правилу;
- \`ind_med11_t020\` — сглаживание с прежним порогом.

Для независимых вариантов \`median_selected_rows_A/B\` и \`median_selected_duration_A/B_sec\` показывают длину и длительность отдельно для каждого сенсора. \`median_overlap_grid_pct\` показывает температурное пересечение A/B, а \`median_temporal_overlap_rows\` — пересечение выбранных интервалов по времени.

Это диагностический анализ. Он не меняет production preprocessing и не переиспользует парный датчик на этапе классификации.


## Длинные независимые сглаживающие окна (follow-up)

Smoke-test показал, что \`ind_med11_t005\` не всегда даёт согласованные интервалы A/B, особенно в Pack_4. Добавлены независимые варианты \`ind_med21_t005\`, \`ind_med41_t005\`, \`ind_med81_t005\` (медианные окна 21/41/81 строк при пороге 0.05 °C на шаг). В подробный CSV также добавлены начала/концы выбранных временных интервалов отдельно для A и B.

Запуск прежний:

    py scripts\mox_joint_direction_diagnostics.py --data-root "ПУТЬ_К_ПАПКЕ_С_ДАТАСЕТОМ" --max-pack4 5 --controls-per-pack 2

Сравните независимые варианты по температурному покрытию, пересечению и временным границам A/B. Большое окно может повышать устойчивость, но также может чрезмерно сглаживать реальные переходы; не считать лучший smoke-test автоматически production-настройкой.


## Выбор независимого участка по максимальному перепаду температуры

Поскольку увеличение сглаживающего окна с 11 до 21/41/81 строк почти не меняло independent-интервалы Pack_4, добавлен другой критерий выбора. Новые варианты \`ind_span_med11_t020\`, \`ind_span_med11_t005\`, \`ind_span_med21_t005\` выбирают для каждого сенсора отдельно непрерывный однонаправленный участок с максимальным перепадом температуры между концами, а не участок с максимальным количеством строк. Минимальная длина — три точки; при одинаковом перепаде выбирается более длинный участок.

Запуск прежний:

    py scripts\mox_joint_direction_diagnostics.py --data-root "ПУТЬ_К_ПАПКЕ_С_ДАТАСЕТОМ" --max-pack4 5 --controls-per-pack 2

Сравните новые \`ind_span_*\` с \`ind_med11_t005\` и парным диагностическим ориентиром \`mean_med11_t005\`. Это экспериментальный критерий, не production preprocessing.


## Исправление max-span diagnostics

В версии от 18.12.2026 исправлена распаковка пар независимых интервалов для режима \`independent_span\`. Также summary/report теперь перезаписываются при любом исходе выполнения, чтобы исключить старые агрегаты рядом с пустой выборкой. После \`git pull\` повторить smoke-test. Предыдущий запуск с 0 result rows считать невалидным.


## Калибровка температурной шкалы между сенсорами (EXP-002 diagnostic)

Новый скрипт `mox_temperature_calibration_diagnostics.py` проверяет, можно ли перевести температуру источника в шкалу парного датчика. Он не использует метки веществ для обучения калибровки и не меняет production preprocessing.

Протокол:
- Leave-one-acquisition-date-out отдельно внутри каждого Pack.
- Для каждого fold преобразование обучается только на парных, неразмеченных TRAIN-измерениях.
- TEST-дата используется только для оценки; пары из TEST не участвуют в обучении калибровки.
- Отдельно проверяются A→B и B→A.
- Сравниваются identity, глобальная affine-калибровка, direction-specific affine и direction-specific isotonic mapping.
- На отложенных сегментах считаются MAE/RMSE температуры, корреляция, временное пересечение выбранных heating/cooling runs и пересечение температурных диапазонов.

Сначала выполнить smoke-test на 12 измерениях каждого Pack:

```bat
git pull
py -m py_compile scripts\\mox_temperature_calibration_diagnostics.py
py scripts\\mox_temperature_calibration_diagnostics.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-samples-per-pack 12
```

Если smoke-test проходит без ошибок и summary содержит результаты по всем четырём Pack, выполнить полный прогон:

```bat
py scripts\\mox_temperature_calibration_diagnostics.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона"
```

Результаты сохраняются в `reports/temperature_calibration/`:
- `report.md` — сводка протокола и метрик;
- `temperature_calibration_summary.csv` — агрегаты по Pack, направлению и варианту;
- `temperature_calibration_by_segment.csv` — результаты каждого тестового сегмента;
- `temperature_calibration_errors.csv` — ошибки загрузки/обработки.

ВАЖНО: калибровка обучается на парных TRAIN A/B температурах. Она применима на одиночном сенсоре только при условии, что такое парное неразмеченное калибровочное множество доступно и разрешено правилами хакатона. Это диагностический эксперимент, не финальный алгоритм и не изменение production preprocessing.


### Поправка методики оценки температурной калибровки (18.12.2026)

После первого smoke-test выявлено, что временные интервалы нагрева/охлаждения повторно выбирались на уже преобразованной температурной кривой. Это могло искусственно менять временные границы после нелинейной калибровки (особенно isotonic). Исправлено: исходные интервалы теперь выбираются по некалиброванным кривым источника и цели, а после этого калибровка меняет только температурные значения источника. Таким образом, temporal IoU не должен зависеть от типа отображения; меняется только температурное пересечение.

Добавлены unit-тесты в `tests/test_temperature_calibration.py`, проверяющие неизменность выбранных временных индексов для heating и cooling. Результаты первого smoke-test относятся к предыдущей версии метрики. После `git pull` нужно повторно выполнить unit-тесты и smoke-test, затем заменить отчёты в `reports/temperature_calibration/`. Полный прогон до этой повторной проверки не запускать.


## Классификация с температурной калибровкой — EXP-002

После полного температурного аудита добавлен `mox_train_temperature_calibrated_baseline.py`. Он проверяет не только MAE температур, но и влияет ли калибровка на cross-sensor Balanced Accuracy.

Протокол на каждом date-blocked fold:
- Для A→B и B→A калибровка обучается только на парных неразмеченных TRAIN-измерениях.
- Исходные heating/cooling runs выбираются по температуре исходного датчика; калибровка меняет только температурную координату последующей интерполяции.
- Признаки source TRAIN пересчитываются с калибровкой.
- Признаки target TEST берутся из неизменённого baseline feature cache.
- StandardScaler и SVC обучаются только на source TRAIN.
- Сравниваются `identity`, `affine_direction`, `isotonic_direction`; модельные варианты — SVC RBF и Dummy prior.
- Используются те же Pack-scoped классы и те же date folds, что и в EXP-001.

Сначала unit-тесты и smoke-test: по одному измерению на каждый класс внутри каждой даты:

```bat
git pull
py -m unittest discover -s tests -v
py -m py_compile scripts\\mox_train_temperature_calibrated_baseline.py
py scripts\\mox_train_temperature_calibrated_baseline.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --smoke-per-class-date 1 --out reports\\temperature_calibrated_baseline_smoke
```

При ожидаемой полноте всех 12 date folds smoke-test выберет 72 измерения, даст 144 строки метрик и 864 предсказания. Проверяйте, что ошибок 0 и что в summary присутствуют все Pack, направления и варианты.

Только после проверки smoke-test запускайте полный эксперимент:

```bat
py scripts\\mox_train_temperature_calibrated_baseline.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона"
```

Выходы в `reports/temperature_calibrated_baseline/`:
- `report.md` — протокол и сводные метрики;
- `metrics_summary.csv` и `metrics_by_fold.csv` — BA, macro precision/recall;
- `predictions.csv` и `confusion_matrix.csv` — проверяемые ошибки классификации;
- `calibration_parameters_by_fold.csv` — параметры только train-fold калибровок;
- `fold_errors.csv` — ошибки запуска.

ВАЖНО: метод использует парные неразмеченные показания обоих сенсоров из TRAIN для настройки координаты source-сенсора. Это допустимо только при подтверждении правил организаторами. Результаты остаются исследовательскими до проверки официальной реализации preprocessing и соответствия пар экспериментов.


---

## Актуальный статус EXP-002 и joint-direction diagnostics — 18.12.2026

### EXP-002: полный запуск завершён

Полный запуск выполнен для 2 439 paired measurements:
- 12/12 date folds;
- 144 metric rows;
- 29 268 prediction rows;
- 0 fold/feature/model errors.

Актуальные результаты находятся в reports/temperature_calibrated_baseline_full/. Вывод: identity совпадает с прежним baseline, affine и isotonic не дают устойчивого выигрыша. См. experiments/exp002_temperature_calibrated_classification.md и docs/PROJECT_STATUS.md.

### Joint-direction diagnostics: актуальный smoke-test

После исправления распаковки independent_span smoke-test завершился:
- 11 пар (5 Pack_4 и по 2 контрольные пары Pack_1–3);
- 990 candidate rows;
- 0 pair-level errors.

Это только smoke-test. Полный independent diagnostic после последнего исправления ещё требуется выполнить:

~~~bat
py scripts\mox_joint_direction_diagnostics.py --data-root "<DATA_ROOT>"
~~~

Результаты сохраняются в reports/joint_direction_diagnostics/. Анализировать independent-варианты отдельно от mean/both: совместные варианты используют оба сенсора и могут быть только диагностическим ориентиром, если на inference доступен один сенсор.

После каждого нового full-run обновить docs/PROJECT_STATUS.md и соответствующий review_*.md. Не заменять результаты smoke-test полными результатами и наоборот.


## EXP-003: нативные температурные кривые Pack_4

Новый скрипт `mox_pack4_trace_diagnostics.py` исследует каждый сенсор на полном собственном очищенном сегменте: выбор heating/cooling run больше не ограничен предварительно сопоставленными строками A/B. Сопоставление по Timestamp используется только после независимого выбора — для анализа температурного смещения и временного пересечения.

Smoke-test:

```bat
git pull
py -m py_compile scripts\mox_pack4_trace_diagnostics.py
py -m unittest discover -s tests -p test_pack4_trace_diagnostics.py -v
py scripts\mox_pack4_trace_diagnostics.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-measurements 5 --trace-samples 2
```

Полный прогон после успешного smoke-test:

```bat
py scripts\mox_pack4_trace_diagnostics.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона"
```

Выходы в `reports/pack4_trace_diagnostics/`: агрегаты, метрики по паре/сегменту, список всех кандидатных монотонных runs и SVG-графики температурных кривых для пар с наименьшим heating overlap. Скрипт не копирует исходные CSV, не меняет feature cache и не обучает модель. Полный протокол: `experiments/exp003_pack4_temperature_trace_diagnostics.md`.


## EXP-004: per-sensor sweep selector и относительная температурная координата

В preprocessing добавлены экспериментальные параметры, при этом вызов по умолчанию сохраняет baseline selector и абсолютную шкалу. Экспериментальные режимы запрещено записывать в baseline feature cache.

Два варианта:
- med11 absolute: independent median11 / threshold 0.05 °C/sample / longest run, интерполяция по абсолютной температуре;
- med11 relative: тот же независимый selector, затем собственный min/max каждого sweep линейно переводится на сетку 168–395 °C.

Smoke-build по 12 измерений:

~~~bat
git pull
py -m py_compile src\preprocessing.py
py -m py_compile scripts\mox_build_features.py
py -m unittest discover -s tests -v
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-samples 12 --direction-selector med11_t005_longest --temperature-coordinate absolute --out data\processed\exp004_med11_absolute
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-samples 12 --direction-selector med11_t005_longest --temperature-coordinate relative --out data\processed\exp004_med11_relative
~~~

Проверить оба feature_report.md: 12 processed/cached, errors=0. Затем выполнить те же две команды без --max-samples 12 для всех 2 439 CV-eligible измерений.

Повторная оценка тем же SVC RBF / Dummy, теми же folds:

~~~bat
py scripts\mox_train_baseline.py --feature-dir data\processed\exp004_med11_absolute --out reports\exp004_med11_absolute
py scripts\mox_train_baseline.py --feature-dir data\processed\exp004_med11_relative --out reports\exp004_med11_relative
~~~

Сравнивать A_to_B и B_to_A отдельно в каждом Pack; A_to_A/B_to_B — диагностические controls. Полный протокол, критерии и список файлов для публикации: experiments/exp004_relative_temperature_features.md. Не загружать NPZ caches или predictions.csv автоматически.


**Важно:** кэш, построенный с `--max-samples 12`, предназначен только для проверки feature extraction. Не запускайте trainer на этом кэше: он требует все samples из fold assignments. Полный feature build для 2 439 samples обязателен перед CV evaluation. Trainer теперь проверяет полноту manifest и сообщает число отсутствующих samples до обучения.


## EXP-005 — acquisition session integrity audit

Run from the repository root in Windows CMD:

```bat
py -m py_compile scripts\mox_exp005_session_integrity.py
py -m unittest discover -s tests -v
py scripts\mox_exp005_session_integrity.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --out reports\exp005_session_integrity
```

The script reads only each source CSV's Timestamp column. It writes metadata-only A/B intervals, chronology gaps, time-gap candidate sessions, fold/session overlap and embargo class-coverage summaries. Candidate sessions are not confirmed physical sessions. See `experiments/exp005_session_integrity_audit.md`.


## EXP-006 — temporal embargo sensitivity

This separate runner does not modify the primary baseline trainer or cache. It repeats SVC/Dummy evaluation with the same folds and filters only TRAIN records that are within a selected time distance of any TEST interval. Run 0 minutes as a reproduction control, then 30 and 60 minutes:

```bat
py -m py_compile scripts\mox_train_embargo.py tests\test_exp006_embargo.py
py -m unittest discover -s tests -v
py scripts\mox_train_embargo.py --embargo-minutes 0 --out reports\exp006_embargo_00
py scripts\mox_train_embargo.py --embargo-minutes 30 --out reports\exp006_embargo_30
py scripts\mox_train_embargo.py --embargo-minutes 60 --out reports\exp006_embargo_60
```

This tests local temporal adjacency only. It does not hold out full multi-day candidate sessions and must not be described as session-independent CV. See experiments/exp006_temporal_embargo.md.
