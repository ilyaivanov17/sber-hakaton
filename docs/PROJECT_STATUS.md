# Текущий статус проекта

**Дата актуализации:** 18.12.2026  
**Проверенная ветка:** main  
**Коммит с результатами полного joint-direction diagnostics:** `7b31b7c`  
**Следующая официальная дата загрузки решения по текущему README:** 11.01.2027 23:59 МСК; защита — 30.01.2027. Сверить даты с последней версией положения.

Подробный устойчивый контекст: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## 1. Краткое резюме

Инфраструктура данных, строгая синхронизация, feature extraction и baseline-оценка уже созданы. Но перенос классификации A↔B пока не продемонстрирован: cross-sensor Balanced Accuracy близка к 0,1667 (ориентир для шести классов), хотя same-sensor controls в части Pack существенно выше.

EXP-002 (температурная калибровка классификатора) не дал устойчивого улучшения. Полный joint-direction diagnostic завершён: независимый выбор окон выглядит приемлемо на контрольных парах Pack_1–3, но не решает проблему температурного overlap Pack_4, особенно для heating. Совместное окно по средней температуре A/B даёт высокий overlap, но использует оба сенсора и допустимо только при соответствующем inference-сценарии.

Главные приоритеты остаются прежними: подтвердить пары/семантику меток и официальный preprocessing, выяснить доступность одного или двух сенсоров при inference, затем отдельно проверить альтернативные признаки на том же CV protocol. Baseline не менять.

## 2. Выполнено

- Инвентаризированы 6 021 CSV-файл и около 19,1 млн строк.
- Выполнена строгая взаимно-однозначная синхронизация 2 876 предварительных пар файлов; ошибок — 0.
- Сформированы metadata manifest и 12 date-blocked folds для 2 439 CV-eligible пар.
- Реализован и протестирован базовый preprocessing reconstruction; построено 2 439 парных feature tensors (36×100), ошибок — 0.
- Выполнен EXP-001: bidirectional cross-sensor SVC и same-sensor controls; 96 строк метрик, 19 512 predictions, 0 fold errors.
- Выполнена диагностика feature shift, validity masks, temperature ranges и выбора heating/cooling участков.
- Выполнен полный EXP-002: 2 439 paired measurements, 12/12 folds, 144 metric rows, 29 268 predictions, 0 errors.
- Joint-direction smoke-test после исправления max-span: 11 пар, 990 candidate rows, 0 errors.
- **Выполнен полный joint-direction diagnostic:** 571 парное измерение, 51 390 candidate rows, 0 pair-level errors; timestamp tolerance 1 sec. Результаты опубликованы в reports/joint_direction_diagnostics/.
- Пользовательский запуск `py -m py_compile scripts\\mox_joint_direction_diagnostics.py` завершился без ошибок.
- Unit suite ранее запускался пользователем успешно: 5 тестов прошли. Полный joint-direction запуск не является повторным запуском unit suite.

## 3. Ключевые численные результаты

### EXP-001: cross-sensor и same-sensor controls

SVC_RBF mean Balanced Accuracy:

| Pack | A→B | B→A | A→A control | B→B control |
|---|---:|---:|---:|---:|
| Pack_1 | 0.1667 | 0.2340 | 0.3739 | 0.3843 |
| Pack_2 | 0.1639 | 0.1639 | 0.3408 | 0.2345 |
| Pack_3 | 0.1667 | 0.1829 | 0.4383 | 0.5512 |
| Pack_4 | 0.1624 | 0.1761 | 0.1854 | 0.3059 |

Исходные таблицы:
- reports/baseline/model_results_with_controls/metrics_summary.csv
- reports/baseline/model_results_with_controls/metrics_by_fold.csv

### EXP-002: температурная калибровка классификации

Полный запуск завершён без ошибок. SVC_RBF:

| Pack / direction | Identity | Affine | Isotonic |
|---|---:|---:|---:|
| Pack_1 A→B | 0.1667 | 0.1667 | 0.1667 |
| Pack_1 B→A | 0.2340 | 0.1926 | 0.1996 |
| Pack_2 A→B | 0.1639 | 0.1903 | 0.1768 |
| Pack_2 B→A | 0.1639 | 0.1667 | 0.1667 |
| Pack_3 A→B | 0.1667 | 0.1667 | 0.1667 |
| Pack_3 B→A | 0.1829 | 0.1784 | 0.1632 |
| Pack_4 A→B | 0.1624 | 0.1713 | 0.1632 |
| Pack_4 B→A | 0.1761 | 0.1705 | 0.1760 |

Identity полностью воспроизводит baseline на 24 соответствующих SVC fold scores. Относительно identity affine: 6 оценок лучше, 11 равны, 7 хуже; mean delta −0,0031. Isotonic: 6 лучше, 11 равны, 7 хуже; mean delta −0,0062. Вывод: устойчивого улучшения нет; temperature calibration пока не кандидат на final pipeline.

Полный отчёт: reports/temperature_calibrated_baseline_full/report.md.

### Joint-direction diagnostic: полный прогон 571 пар

Метрика overlap — доля сетки 168–395 °C, покрытая пересечением выбранных температурных диапазонов A и B; это не процент совпадения строк по времени. Независимые варианты выбирают своё окно по температурному ряду каждого сенсора, но диагностика выполняется на timestamp-matched строках A/B.

Для `ind_med11_t005`:

| Pack | Групп | Cooling median / p10 | Heating median / p10 | Zero-overlap cooling / heating |
|---|---:|---:|---:|---:|
| Pack_1 | 36 | 82.44% / 77.19% | 81.45% / 81.11% | 0% / 0% |
| Pack_2 | 36 | 81.56% / 77.75% | 82.27% / 78.24% | 0% / 0% |
| Pack_3 | 36 | 91.01% / 80.16% | 94.74% / 91.27% | 0% / 0% |
| Pack_4 | 1 605 | 42.63% / 23.80% | 31.56% / 1.30% | 1.74% / 8.97% |

Pack_1–3 представлены 12 контрольными парами на Pack, не полной выборкой. Pack_4 включает 535 eligible-пар; 1 605 строк summary — это 535 пар × 3 сегментные группы.

В Pack_4 проблема стабильна во всех трёх группах (аналит, воздух, продувка): медианный overlap около 41.6–42.7% cooling и 31.4–31.7% heating. При `ind_med11_t005` медианное покрытие температурной сетки диапазоном A/B: cooling 77.92% / 44.86%, heating 74.96% / 41.01%. Медианная длина выбранных окон A/B — 239/129 строк cooling и 232/124 heating.

`ind_span_med11_t005` не дал существенного улучшения (42.64% cooling, 31.75% heating). Порог `t020` существенно хуже в Pack_4: median overlap 18.69% cooling и 0% heating; zero-overlap 17.76% / 66.04%.

Совместный ориентир `mean_med11_t005` даёт в Pack_4 92.50% cooling и 93.68% heating median overlap, без нулевых пересечений, но выбирает единое окно по средней температуре A/B. Это paired-sensor вариант, не single-sensor rule.

Подробный разбор: [review_2026-12-18.md](../reports/joint_direction_diagnostics/review_2026-12-18.md). Основные файлы:
- reports/joint_direction_diagnostics/report.md
- reports/joint_direction_diagnostics/joint_direction_summary.csv
- reports/joint_direction_diagnostics/joint_direction_candidates.csv

Вывод: не менять production preprocessing и baseline. Новый метод выбора окна пока не подтверждён как общее решение для всех Pack и не оценивался как классификатор.

## 4. Блокирующие вопросы

1. Подтвердить у организаторов карту физических пар exp150/151, exp161/165, exp167/168, exp171/172.
2. Подтвердить семантику Analyte_1…Analyte_6 внутри каждого Pack и между сенсорами.
3. Получить официальный example_run.ipynb / исходный preprocessing и сверить реконструкцию src/preprocessing.py.
4. Подтвердить, разрешены ли paired-unlabeled TRAIN records целевого сенсора для калибровки/domain adaptation.
5. Уточнить фактические условия inference: доступен только один сенсор или доступна пара A/B? От этого зависит допустимость joint preprocessing.
6. Проверить, какая метрика и какой hidden-test protocol используются организаторами.

## 5. Приоритетный план

### P0 — подтвердить ограничения задачи

Получить ответы организаторов на вопросы о парах, метках, официальной предобработке и допустимых данных target sensor. Уточнить, какие сенсоры доступны в момент inference. Не делать метод, который использует недоступные или запрещённые во время inference данные.

### P1 — разобрать Pack_4 temperature traces

Полный joint-direction diagnostic завершён. Подготовлен отдельный скрипт и протокол EXP-003: [exp003_pack4_temperature_trace_diagnostics.md](../experiments/exp003_pack4_temperature_trace_diagnostics.md). Он выбирает runs на полном собственном потоке каждого сенсора, а timestamp matching оставляет только для post-hoc сравнения. Скрипт и четыре unit-теста добавлены в main, но **ещё не запускались в локальном окружении с исходными данными**. Следующий шаг — smoke-test на 5 парах, затем полный прогон 535 eligible-пар.

Следующий анализ — пары и фазы Pack_4:
- построить paired temperature-vs-time traces отдельно для групп аналит/воздух/продувка;
- проверить смещения температурных диапазонов, длительности и фазовые сдвиги A/B;
- отдельно изучить heating-сегменты с нулевым или низким overlap;
- выяснить, сколько строк теряется из-за timestamp matching и влияет ли это на границы выбранных run.

Не делать вывод о физической причине до анализа самих кривых и подтверждения официального preprocessing.

### P2 — проверить официальный preprocessing

Сверить одни и те же CSV и промежуточные выходы с notebook организаторов. Особое внимание: порядок первых трёх групп, разбор UserLabel/Cycle, правило выбора длиннейшего run, фильтрация T_mean, интерполяция и знак компенсации. Не менять основной pipeline до сопоставления.

### P3 — отдельный эксперимент признаков и модели

Только после P0–P2:
- завести отдельный экспериментальный вариант preprocessing, не перезаписывая baseline;
- если inference single-sensor, проверять independent selector на полном потоке одного сенсора, не используя pair matching;
- если paired-sensor preprocessing разрешён, отдельно проверить `mean_med11_t005` как paired-вариант;
- перестроить отдельный feature cache;
- обучить и оценить на тех же 12 date folds;
- сравнить с EXP-001 identity и same-sensor controls;
- затем исследовать многомерную domain adaptation, если остаётся доказанный shift.

### P4 — стабилизация решения

После появления честного выигрыша: зафиксировать зависимости, чистую установку, end-to-end инструкцию, финальную модель/сборку, отчёт с метриками и презентацию.

## 6. Локальные команды и безопасность Git

Команды выполняются из корня репозитория. Сырые CSV и NPZ-кэш не загружать в GitHub. Перед добавлением отчётов обязательно проверять `git status --short` и размеры файлов. Обычно сохранять report.md, metrics_summary.csv, metrics_by_fold.csv, calibration_parameters_by_fold.csv, confusion_matrix.csv и fold_errors.csv; `predictions.csv` добавлять только при осознанной необходимости.

После каждого эксперимента обновлять этот файл и соответствующий protocol/review.
