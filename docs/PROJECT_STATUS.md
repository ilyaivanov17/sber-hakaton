# Текущий статус проекта

**Дата актуализации:** 18.12.2026  
**Проверенная ветка:** main  
**Последний известный commit до этой документационной правки:** 00d197bb1e6b3f494a94da30c46011c9b2174977  
**Следующая официальная дата загрузки решения по текущему README:** 11.01.2027 23:59 МСК; защита — 30.01.2027. Сверить даты с последней версией положения.

Подробный устойчивый контекст: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## 1. Краткое резюме

Инфраструктура данных, строгая синхронизация, feature extraction и baseline-оценка уже созданы. Но перенос классификации A↔B пока не продемонстрирован: cross-sensor Balanced Accuracy близка к 0,1667 (ориентир для шести классов), хотя same-sensor controls в части Pack существенно выше.

Простая калибровка температуры не решила проблему. Следующий приоритет — подтвердить корректность пар/меток и официального preprocessing, а затем разобраться с выбором heating/cooling интервалов и межсенсорными различиями признаков. Не стоит сейчас добавлять сложные модели без этих проверок.

## 2. Выполнено

- Инвентаризированы 6 021 CSV-файл и около 19,1 млн строк.
- Выполнена строгая взаимно-однозначная синхронизация 2 876 предварительных пар файлов; ошибок — 0.
- Сформированы metadata manifest и 12 date-blocked folds для 2 439 CV-eligible пар.
- Реализован и протестирован базовый preprocessing reconstruction; построено 2 439 парных feature tensors (36×100), ошибок — 0.
- Выполнен EXP-001: bidirectional cross-sensor SVC и same-sensor controls; 96 строк метрик, 19 512 predictions, 0 fold errors.
- Выполнена диагностика feature shift, validity masks, temperature ranges и выбора heating/cooling участков.
- Выполнен полный EXP-002: 2 439 paired measurements, 12/12 folds, 144 metric rows, 29 268 predictions, 0 errors.
- После исправления max-span diagnostics пройден smoke-test joint-direction script: 11 пар, 990 candidate rows, 0 errors.
- Unit suite ранее запускался пользователем успешно: 5 тестов прошли. Текущий commit после последнего изменения документации отдельно ещё не проверялся.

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

### Диагностика сегментации и температурного overlap

Feature shift report показал медианное совместное покрытие validity masks 66–78% в Pack_1–3 и 0% в Pack_4 по текущей независимой реконструкции.

Для Pack_4:
- старый independent longest-run: около 18,7% температурного overlap cooling и 0% heating;
- совместный mean_med11_t005 на выборке 571 pair: около 92,5% cooling и 93,7% heating;
- joint mean использует обе температуры и не является deployable single-sensor rule;
- последний independent smoke после bugfix: 11 pairs, 990 rows, 0 errors. Для ind_med11_t005 Pack_4 overlap 58,8% cooling и 41,2% heating; 20% heating segments имеют нулевой overlap.

Полный независимый прогон после последнего bugfix ещё не зафиксирован. См. reports/joint_direction_diagnostics/.

## 4. Блокирующие вопросы

1. Подтвердить у организаторов карту физических пар exp150/151, exp161/165, exp167/168, exp171/172.
2. Подтвердить семантику Analyte_1…Analyte_6 внутри каждого Pack и между сенсорами.
3. Получить официальный example_run.ipynb / исходный preprocessing и сверить реконструкцию src/preprocessing.py.
4. Подтвердить, разрешены ли paired-unlabeled TRAIN records целевого сенсора для калибровки/domain adaptation.
5. Уточнить фактические условия inference: доступен только один сенсор или доступна пара A/B? От этого зависит допустимость joint preprocessing.
6. Проверить, какая метрика и какой hidden-test protocol используются организаторами.

## 5. Приоритетный план

### P0 — подтвердить ограничения задачи

Получить ответы организаторов на вопросы о парах, метках, официальной предобработке и допустимых данных target sensor. Не делать метод, который использует недоступные или запрещённые во время inference данные.

### P1 — закончить диагностику независимого выбора температурного окна

Последний smoke-test joint-direction после bugfix прошёл. Следующий запуск — полный, с актуальной версией скрипта:

~~~bat
git pull
py -m py_compile scripts\mox_joint_direction_diagnostics.py
py scripts\mox_joint_direction_diagnostics.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона"
~~~

В последнем отчёте сравнить все independent-варианты отдельно от joint mean/both ориентиров. В первую очередь оценивать температурное и временное пересечение, нулевые overlap сегменты, p10, длину/длительность выбранных интервалов и устойчивость между Pack. Не считать совместный вариант final preprocessing.

### P2 — проверить официальный preprocessing

Сверить несколько одних и тех же CSV и промежуточные выходы с notebook организаторов. Особое внимание: порядок первых трёх групп, разбор UserLabel/Cycle, правило выбора длиннейшего run, фильтрация T_mean, интерполяция и знак компенсации. Не менять основной pipeline до сопоставления.

### P3 — отдельный эксперимент признаков и модели

Только после P0–P2:
- завести отдельный экспериментальный вариант preprocessing, не перезаписывая baseline;
- перестроить отдельный feature cache;
- обучить и оценить на тех же 12 date folds;
- сравнить с EXP-001 identity и same-sensor controls;
- затем исследовать многомерную domain adaptation, если остаётся доказанный shift.

### P4 — стабилизация решения

После появления честного выигрыша: зафиксировать зависимости, чистую установку, end-to-end инструкцию, финальную модель/сборку, отчёт с метриками и презентацию.

## 6. Локальные команды и безопасность Git

Команды выполняются из корня репозитория. Сырые CSV и NPZ-кэш не загружать в GitHub. Перед добавлением отчётов обязательно проверять git status --short и размеры файлов. Обычно сохранять report.md, metrics_summary.csv, metrics_by_fold.csv, calibration_parameters_by_fold.csv, confusion_matrix.csv и fold_errors.csv; predictions.csv добавлять только при осознанной необходимости.

После каждого эксперимента обновить этот файл и соответствующий protocol.
