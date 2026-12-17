# EXP-002 — калибровка температурной координаты и cross-sensor классификация

## Цель

Проверить, приводит ли перевод температурной координаты исходного MOX-сенсора в шкалу парного целевого сенсора к улучшению классификации на целевом сенсоре.

Температурный аудит показал межсенсорный температурный сдвиг. Direction-specific affine/isotonic mapping уменьшали температурную MAE во многих пакетах, однако это само по себе не доказывает улучшение классификации. EXP-002 измеряет Balanced Accuracy, macro precision/recall и confusion matrix.

## Единица наблюдения и разбиение

- Единица наблюдения — одно парное измерение A/B.
- Четыре независимые задачи, по одной на каждый Pack.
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

- Для source TRAIN исходные heating/cooling runs выбираются на некалиброванной температуре source-сенсора — это сохраняет временные окна базового pipeline.
- После выбора run mapping применяется к температурной координате перед интерполяцией проводимости на сетку 168–395 °C.
- Три сегмента компенсируются тем же позиционным правилом, что и в EXP-001.
- Для target TEST используется существующий baseline feature cache без калибровки.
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

Основные выходы полного запуска:
- reports/temperature_calibrated_baseline_full/report.md
- reports/temperature_calibrated_baseline_full/metrics_summary.csv
- reports/temperature_calibrated_baseline_full/metrics_by_fold.csv
- reports/temperature_calibrated_baseline_full/confusion_matrix.csv
- reports/temperature_calibrated_baseline_full/calibration_parameters_by_fold.csv
- reports/temperature_calibrated_baseline_full/fold_errors.csv

## Smoke-test и полный запуск

Smoke-test выбирает по одному sample на каждый Pack/date/class с параметром --smoke-per-class-date 1. При полном составе 12 folds ожидается 72 measurements, 144 metric rows и 864 predictions. Smoke-test подтверждает работоспособность скрипта, но не является оценкой качества.

Полный запуск обрабатывает все 2 439 CV-eligible пар:

~~~bat
py scripts\mox_train_temperature_calibrated_baseline.py --data-root "<DATA_ROOT>" --out reports\temperature_calibrated_baseline_full
~~~

## Фактический результат — 18.12.2026

- Selected/loaded paired measurements: 2 439 / 2 439.
- Processed folds: 12 / 12.
- Metric rows: 144.
- Prediction rows: 29 268.
- Fold/feature/model errors: 0.
- Identity совпал с исходным EXP-001 на всех 24 SVC fold scores.

SVC_RBF mean balanced accuracy по Pack и направлению:

| Pack | Direction | Identity | Affine | Isotonic |
|---|---|---:|---:|---:|
| Pack_1 | A→B | 0.1667 | 0.1667 | 0.1667 |
| Pack_1 | B→A | 0.2340 | 0.1926 | 0.1996 |
| Pack_2 | A→B | 0.1639 | 0.1903 | 0.1768 |
| Pack_2 | B→A | 0.1639 | 0.1667 | 0.1667 |
| Pack_3 | A→B | 0.1667 | 0.1667 | 0.1667 |
| Pack_3 | B→A | 0.1829 | 0.1784 | 0.1632 |
| Pack_4 | A→B | 0.1624 | 0.1713 | 0.1632 |
| Pack_4 | B→A | 0.1761 | 0.1705 | 0.1760 |

На 24 fold-level SVC оценках:
- affine: 6 лучше identity, 11 равны, 7 хуже; среднее изменение BA −0.0031;
- isotonic: 6 лучше identity, 11 равны, 7 хуже; среднее изменение BA −0.0062.

**Вывод:** устойчивого выигрыша нет. Affine слегка улучшает A→B в Pack_2/Pack_4, но ухудшает B→A в Pack_1/Pack_3/Pack_4. Isotonic также не даёт последовательного улучшения. Простую температурную калибровку не следует включать в основной pipeline как доказанное решение межсенсорного domain shift.

Полный report и CSV — в reports/temperature_calibrated_baseline_full/. Объёмный predictions.csv для этого EXP-002 не закоммичен; основные агрегированные результаты сохранены.

## Критические ограничения

1. Метод использует парные неразмеченные записи целевого сенсора в TRAIN для оценки температурного mapping. До применения в финальном решении необходимо подтвердить у организаторов, что такой paired-unlabeled calibration разрешён.
2. Mapping и cross-validation используют предварительные пары exp150↔151, exp161↔165, exp167↔168, exp171↔172. Их надо подтвердить.
3. Реализация preprocessing восстановлена по Markdown; оригинальный notebook организаторов не доступен. Числа остаются исследовательскими до проверки официальной реализации.
4. Улучшение температурной MAE не гарантирует улучшения Balanced Accuracy. Если классификация не улучшается, калибровка не считается успешным решением.
5. Нельзя выбирать настройки по TEST fold метрикам и затем заявлять эти же fold результаты как независимую оценку. После выбора гиперпараметров потребуется независимая финальная validation/test стратегия или protocol от организаторов.

## Статус

**Full-run завершён 18.12.2026.** Это диагностический эксперимент с отрицательным/неубедительным результатом для классификации. Он не меняет production preprocessing.
