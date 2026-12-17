# EXP-004 — независимая температурная координата и повторная cross-sensor CV

## Цель

Проверить, улучшает ли cross-sensor classification альтернативное per-sensor представление температурных sweep-ов Pack_4 и остальных Pack. EXP-003 показал, что независимый longest-run на полном потоке сенсора всё ещё оставляет низкий температурный overlap в Pack_4, а подбор лучшей пары монотонных runs даёт небольшой верхний предел.

EXP-004 сравнивает два варианта признаков при неизменном SVC RBF и том же протоколе 12 date-blocked folds. Это проверка preprocessing, а не подбор гиперпараметров модели.

## Варианты

### EXP-004A — med11 absolute

- Каждый сенсор независимо сглаживает собственный T_mean centered median window=11.
- Cooling/heating run выбирается по производной сглаженной температуры с порогом 0.05 °C/sample.
- Выбирается самый длинный непрерывный run.
- Интерполяция сохраняет абсолютную температурную координату и canonical grid 168–395 °C.
- Это измеряет эффект более устойчивого selector без изменения шкалы температуры.

Output cache: data/processed/exp004_med11_absolute/

### EXP-004B — med11 relative

Выбор run такой же, как в EXP-004A, но после выбора каждый отдельный per-sensor sweep линейно переводится из собственного min/max в 168–395 °C перед interpolation.

- Преобразование делается отдельно для каждого сенсора, направления и сегмента.
- Второй сенсор, метка класса, paired calibration и TEST-fold statistics не используются.
- Все участки приводятся к общей относительной координате, поэтому validity masks должны покрывать почти всю сетку; краевые эффекты фильтра могут убрать несколько точек.
- Нормализация использует полный текущий measurement, поэтому предполагает, что на inference доступен весь measurement.

Это гипотеза, а не доказанное решение: относительная координата может уменьшить межсенсорное расхождение, но также стереть физически значимый абсолютный температурный эффект.

Output cache: data/processed/exp004_med11_relative/

## Защита baseline

Production/default вызов preprocessing не меняется: selector=baseline, coordinate=absolute. Experimental options запрещено записывать в data/processed/baseline_features; builder завершится с ошибкой, если выбран экспериментальный режим и указан baseline output directory.

Raw CSV, NPZ feature caches и prediction dumps остаются локальными и не загружаются в GitHub.

## Запуск в Windows CMD

Из корня репозитория.

### 1. Обновить код и проверить тесты

~~~bat
git pull
py -m py_compile src\preprocessing.py
py -m py_compile scripts\mox_build_features.py
py -m py_compile scripts\mox_train_baseline.py
py -m unittest discover -s tests -v
~~~

### 2. Smoke-test feature builder

Сначала по 12 измерений:

~~~bat
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-samples 12 --direction-selector med11_t005_longest --temperature-coordinate absolute --out data\processed\exp004_med11_absolute
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --max-samples 12 --direction-selector med11_t005_longest --temperature-coordinate relative --out data\processed\exp004_med11_relative
~~~

Проверить оба локальных feature_report.md: 12 processed/cached, errors=0. В relative-кэше медианное покрытие validity masks должно быть близко к полной сетке (не обязательно ровно 100 из-за edge effects).

### 3. Полный feature build

Повторить те же команды без --max-samples 12:

~~~bat
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --direction-selector med11_t005_longest --temperature-coordinate absolute --out data\processed\exp004_med11_absolute
py scripts\mox_build_features.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --direction-selector med11_t005_longest --temperature-coordinate relative --out data\processed\exp004_med11_relative
~~~

Ожидается 2 439 feature pairs в каждом cache и 0 errors. Smoke-build caches автоматически пропускаются как cached. Если success count меньше 2 439 или есть ошибки, не переходить к model evaluation: сначала разобраться с feature_errors.csv.

### 4. Повторное обучение/оценка

Используется тот же trainer, тот же SVC RBF и прежние folds. Это даёт контролируемое сравнение preprocessing с EXP-001.

~~~bat
py scripts\mox_train_baseline.py --feature-dir data\processed\exp004_med11_absolute --out reports\exp004_med11_absolute
py scripts\mox_train_baseline.py --feature-dir data\processed\exp004_med11_relative --out reports\exp004_med11_relative
~~~

Ожидаются 12 folds, 96 model/direction fold results (SVC + Dummy), 0 fold errors для каждого варианта. Сравнить metrics_summary.csv и metrics_by_fold.csv с reports/baseline/model_results_with_controls/.

## Критерии интерпретации

- Основная оценка — отдельно A_to_B и B_to_A внутри каждого Pack; не усреднять направления без явной оговорки.
- A_to_A и B_to_B — диагностические controls, не перенос.
- Важно сравнить cross-sensor BA с Dummy_prior и identity baseline, а также посмотреть, не выросла ли BA только за счёт same-sensor controls.
- Улучшение должно быть заметно в нескольких folds, а не обеспечиваться одним удачным TEST date.
- Pack_1–3 являются обязательными guardrails: улучшение Pack_4 ценой большого ухудшения остальных Pack не считается общим решением.
- Все результаты остаются исследовательскими до проверки официального preprocessing и подтверждения inference/paired-data rules.

## Что отправить в GitHub

После завершения обоих прогонов отправить только агрегированные результаты и документацию, например:
- reports/exp004_med11_absolute/report.md
- reports/exp004_med11_absolute/metrics_summary.csv
- reports/exp004_med11_absolute/metrics_by_fold.csv
- reports/exp004_med11_absolute/confusion_matrix.csv
- reports/exp004_med11_absolute/fold_errors.csv
- аналогичные файлы для exp004_med11_relative
- feature_report.md и feature_errors.csv можно отправить только если они небольшие; NPZ cache не загружать.

Не добавлять predictions.csv без отдельной причины; перед git add обязательно проверить git status --short и размеры файлов.

## Дальнейшая модельная настройка

Если один вариант признаков покажет устойчивый cross-sensor выигрыш, следующий эксперимент отдельно сравнит несколько значений SVC C/gamma и несколько подходящих классификаторов с заранее заданным поиском/validation-протоколом. До этого менять hyperparameters преждевременно: текущий EXP-004 должен изолировать эффект новых признаков.


## Важное замечание о smoke-test

Нельзя запускать `mox_train_baseline.py` на кэше, построенном с `--max-samples 12`. Эти первые 12 строк manifest — только smoke-test feature extraction (в текущей сортировке это первые измерения Pack_1), а trainer требует features для **всех sample_id, упомянутых в fold_assignments.csv**. До полного feature build trainer закономерно не сможет обработать folds. Сначала завершить оба полных feature build на всех 2 439 измерениях и проверить в каждом `feature_report.md`: attempted=2439, processed/cached=2439, errors=0. Только после этого запускать два trainer commands.

В trainer добавлена предварительная проверка полноты cache: при недостающих sample_id он завершится с понятной ошибкой до fold loop, вместо создания 12 пустых fold results.
