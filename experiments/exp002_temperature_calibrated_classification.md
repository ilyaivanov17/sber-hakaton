# EXP-002 — калибровка температурной координаты и cross-sensor классификация

## Цель

Проверить, приводит ли перевод температурной координаты исходного MOX-сенсора в шкалу парного целевого сенсора к улучшению классификации на целевом сенсоре.

Температурный аудит на 2 439 парных измерениях показал заметный межсенсорный температурный сдвиг. Direction-specific affine/isotonic mapping уменьшали температурную MAE во многих пакетах, однако это само по себе не доказывает улучшение классификации. EXP-002 проверяет именно Balanced Accuracy, macro precision/recall и confusion matrix.

## Единица наблюдения и разбиение

- Единица наблюдения — одно парное измерение A/B.
- Четыре независимых задачи, по одной на каждый Pack.
- Используются те же leave-one-acquisition-date-out folds, что и в EXP-001.
- A и B одного парного измерения всегда находятся в одном split.
- Одинаковые номера Analyte внутри разных Pack не объединяются.
- Никакие строки тестовой даты не участвуют в fitting temperature mapping.

## Калибровка

Для каждого fold и transfer direction:
- A→B: подбирается mapping температуры A в координату B.
- B→A: подбирается mapping температуры B в координату A.
- Mapping обучается только на парных, неразмеченных TRAIN-измерениях.
- Для mapping используются timestamp-aligned temperature traces всех трёх сегментов; analyte labels при fitting не передаются.
- Сравниваются три варианта: identity, direction-specific affine, direction-specific isotonic.

Параметры каждого fold записываются в calibration_parameters_by_fold.csv.

## Преобразование признаков

- Для source TRAIN исходные heating/cooling runs выбираются на некалиброванной температуре source-сенсора — это сохраняет те же временные окна, что и базовый pipeline.
- После выбора run mapping применяется к температурной координате перед интерполяцией проводимости на сетку 168–395 °C.
- Три сегмента компенсируются тем же правилом (air + purge)/2 − analyte.
- Для target TEST используется существующий baseline feature cache без калибровки: целевой сенсор находится в своей естественной температурной координате.
- Для identity используется тот же feature cache и те же признаки EXP-001.
- StandardScaler и SVC fit выполняются только на source TRAIN.

Таким образом, эксперимент изолирует влияние координатной калибровки признаков на cross-sensor классификацию. Он не меняет production preprocessing и не переписывает исходные CSV/NPZ.

## Метрики и выходы

Для каждого Pack, fold, направления и варианта:
- balanced accuracy;
- macro precision;
- macro recall;
- confusion matrix;
- sample-level predictions;
- параметры калибровки, обученные в TRAIN.

Дополнительно сохраняется Dummy prior как baseline контроля.

Основные файлы результата:
- reports/temperature_calibrated_baseline/metrics_summary.csv
- reports/temperature_calibrated_baseline/metrics_by_fold.csv
- reports/temperature_calibrated_baseline/predictions.csv
- reports/temperature_calibrated_baseline/confusion_matrix.csv
- reports/temperature_calibrated_baseline/calibration_parameters_by_fold.csv
- reports/temperature_calibrated_baseline/fold_errors.csv

## Smoke-test и полный запуск

Smoke-test выбирает по одному sample на каждый Pack/date/class с параметром --smoke-per-class-date 1. При полном составе 12 folds ожидается 72 measurements, 144 metric rows и 864 predictions. Smoke-test не является оценкой качества.

Полный запуск обрабатывает все 2 439 CV-eligible пар.

## Критические ограничения

1. Метод использует парные неразмеченные записи целевого сенсора в TRAIN для оценки температурного mapping. До применения в финальном решении необходимо подтвердить у организаторов, что такой paired-unlabeled calibration разрешён.
2. Mapping и cross-validation используют предварительные пары exp150↔151, exp161↔165, exp167↔168, exp171↔172. Их надо подтвердить.
3. Реализация preprocessing восстановлена по Markdown, оригинальный notebook организаторов не доступен. Числа остаются исследовательскими до проверки официальной реализации.
4. Улучшение температурной MAE не гарантирует улучшения Balanced Accuracy. Если классификация не улучшается, калибровка не считается успешным решением.
5. Нельзя выбирать разные настройки по тестовым fold метрикам и затем заявлять эти же fold результаты как независимую оценку. После выбора гиперпараметров потребуется отдельная финальная validation/test стратегия или protocol от организаторов.

## Статус

Скрипт добавлен в репозиторий; unit-test и локальный smoke-test должны быть пройдены до полного запуска. Финальные результаты классификации пока отсутствуют.
