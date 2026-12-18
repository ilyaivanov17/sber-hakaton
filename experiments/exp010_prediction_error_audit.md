# EXP-010 — prediction-level error transition audit

**Статус на 18.12.2026:** протокол и read-only код подготовлены; локальный запуск на полном EXP-009 output ожидается. Численные результаты EXP-010 пока не измерены.

## 1. Вопрос исследования

Проверить, действительно ли train_top2 исправляет ошибки отдельных измерений относительно baseline_full, или средний прирост Balanced Accuracy в части Pack/direction объясняется перераспределением неверных предсказаний между классами. Отдельно оценить train_all_scored.

EXP-010 — только аудит уже сохранённых OOF predictions. Новые модели не обучаются. Preprocessing, feature cache, baseline metrics и production code не меняются.

## 2. Входы и ключи

Локальный input directory по умолчанию: reports/exp009_channel_ablation/.

Обязательные файлы:
- predictions.csv;
- metrics_by_fold.csv;
- confusion_matrix.csv;
- selected_channels_by_fold.csv.

Основной prediction key: pack × fold_id × direction × variant × model × sample_id. Сравнение вариантов проводится отдельно внутри одинаковых Pack, fold, direction и model. test_date берётся из metrics table по ключу Pack/fold.

Варианты: baseline_full, train_top2, train_all_scored. Направления: A_to_B, B_to_A, A_to_A, B_to_B. Balanced Accuracy сравнивается отдельно для каждой модели; основной интерес — SVC_RBF и cross-sensor directions.

## 3. Integrity gate — до любых выводов

Скрипт должен остановить сравнение, если найдено любое из условий:
1. Дубликат prediction key или повтор sample_id в разных TEST folds для одной Pack/direction/variant/model.
2. Один sample_id относится к нескольким Pack или имеет противоречивый true_label.
3. Не совпадают набор вариантов, sample_id или true_label между baseline и любым ablation вариантом в одной группе.
4. Labels не принадлежат собственному пространству Pack::Analyte_1…6 или в TEST fold отсутствует ожидаемый класс.
5. Prediction groups не соответствуют metrics rows один-к-одному, число predictions отличается от n_test, или recalculated Balanced Accuracy расходится с metrics table.
6. Confusion matrix не содержит ровно 36 ячеек на группу (включая нули) либо её counts не совпадают с sample-level predictions.
7. Selected-channel audit неполон или не соответствует source sensor, phase, channel index/name, размеру варианта либо scope source_sensor_labeled_TRAIN_only.

При нарушении integrity скрипт записывает integrity_checks.csv и блокирующий report.md, возвращает ненулевой exit code и не формирует аналитические сравнения. Исправлять нужно первопричину; нельзя молча пересекать sample IDs или игнорировать расхождения.

## 4. Аналитические таблицы

### 4.1 Per-fold × per-class recall

Для каждой комбинации Pack, test_date, fold, direction, variant, model и класса:
- support — число TEST measurements с данным true_label;
- correct — число верных предсказаний этого класса;
- recall = correct / support;
- test_class_share = support / число TEST measurements;
- predicted_count и predicted_class_share.

### 4.2 True vs predicted distribution

Для каждого класса сохраняются true_count, predicted_count, true_share, predicted_share и predicted_minus_true_share. Положительная разница указывает на over-prediction класса на данной fold/date. Среднее по folds не подменяет per-fold таблицу.

### 4.3 Sample-level transitions

Для baseline и каждого нового варианта строится one-to-one join по sample_id. Каждая пара получает ровно одну категорию:
- wrong_to_correct;
- correct_to_wrong;
- wrong_to_same_wrong;
- wrong_to_different_wrong;
- correct_to_correct.

Переход между двумя разными ошибочными классами не считается исправлением. В отчёте приводятся counts и shares по fold и pooled OOF. Также фиксируются число baseline ошибок, ошибок варианта и net change в числе правильных измерений.

### 4.4 Confusion-pair changes

Ошибочная пара — off-diagonal true_label → predicted_label. Для каждой fold и pooled OOF сравниваются counts baseline и variant; тип изменения: reduced, increased, new_error (baseline count = 0), disappeared (variant count = 0), unchanged. Pooled counts — сумма observations по folds, не среднее по датам.

Отдельно проверяются Pack_3 A→B, Pack_3 B→A и Pack_2 A→B, перечисленные в разделе 8 протокола EXP-009.

### 4.5 Reconciliation Balanced Accuracy

Balanced Accuracy пересчитывается отдельно из sample-level predictions каждого Pack/fold/direction/variant/model и сопоставляется со значением в metrics_by_fold.csv. Допуск абсолютной разницы: 1e-12. Дополнительно проверяется равенство числа predictions и n_test. Любое расхождение блокирует интерпретацию переходов.

## 5. Выходы (локально)

В reports/exp010_prediction_error_audit/:
- per_fold_class_recall.csv;
- class_distribution.csv;
- error_transitions.csv;
- confusion_pair_changes.csv;
- integrity_checks.csv;
- balanced_accuracy_reconciliation.csv (дополнительная таблица);
- report.md.

CSV с предсказаниями, confusion details и другие большие локальные результаты не добавлять в GitHub. Не загружать raw CSV и NPZ cache.

## 6. Команды Windows CMD

Из корня репозитория после git pull:

~~~bat
py -m py_compile scripts\mox_exp010_prediction_error_audit.py tests\test_exp010_prediction_error_audit.py
py -m unittest discover -s tests -p "test_exp010_prediction_error_audit.py" -v
py scripts\mox_exp010_prediction_error_audit.py --input-dir reports\exp009_channel_ablation --out reports\exp010_prediction_error_audit
~~~

Полный тестовый suite:

~~~bat
py -m unittest discover -s tests -v
~~~

Полный аудит запускается только после успешных focused tests. Это read-only операция; smoke на искусственных fixtures не заменяет выполнение на реальном локальном EXP-009 output.

## 7. Критерии интерпретации

- Проверить все четыре Pack и оба направления отдельно; A→A/B→B — диагностические controls, не transfer score.
- Считать реальные исправления по wrong_to_correct и реальные новые ошибки по correct_to_wrong. wrong_to_different_wrong остаётся ошибкой.
- Рассматривать одновременно fold-level BA, распределение пяти transitions, per-class recall/support и confusion-pair changes.
- Искомый признак содержательного улучшения — положительный net correct count и рост BA в нескольких folds, без того чтобы результат определялся одной датой или одним Pack. Даже это будет exploratory evidence, а не доказательство deployment benefit.
- Если top-2 главным образом меняет неверный predicted class, вывод — перераспределение ошибок. Если сигнал сосредоточен на одной дате, следующий вопрос — date/session sensitivity. Если Pack_4 не реагирует, его нельзя включать в общие заявления об эффективности.
- При 2–4 folds на Pack выводы об устойчивости ограничены; не оценивать неопределённость как если бы folds были многочисленными независимыми датами.

## 8. Сценарии, требующие отдельной проверки

- **Pack_3 A→B:** baseline направлял ошибки многих true classes в Analyte_6; проверить, уменьшаются ли эти пары у top-2, и какие ошибки появляются в Analyte_5.
- **Pack_3 B→A:** проверить изменения Analyte_6 и Analyte_5, включая true Analyte_6 → predicted Analyte_5 и true Analyte_4 → predicted Analyte_6.
- **Pack_2 A→B:** проверить, подтверждается ли перенос predicted mass с Analyte_1 на Analyte_2 на уровне folds, а не только pooled counts.

## 9. Ограничения и запреты

Pooled OOF recall вычисляется по суммарным confusion counts и отличается от среднего recall по folds. Сравнение следует сначала вести на уровне Pack/fold/date. Labels разных Pack не объединяются.

Нельзя использовать target TEST labels для обучения, подбора каналов, scaler, порогов или гиперпараметров. Нельзя менять production preprocessing, перезаписывать data/processed/baseline_features или baseline metrics. До review фактического локального отчёта новый модельный эксперимент не начинать.

## 10. Источники и документальные расхождения

Фактические поля CSV и ключи сверены с scripts/mox_exp009_channel_ablation.py; шесть pack-scoped классов и date-blocked folds сверены с configs/baseline_protocol.json. README в ветке main содержит устаревшую отметку о незавершённом EXP-005, тогда как PROJECT_STATUS, PROJECT_CONTEXT и EXP-009 protocol фиксируют более позднее состояние. Для текущего статуса приоритет отдан поздним документам и фактическому коду; статус README будет приведён к ним без изменения официальных правил хакатона.

**Текущий результат:** протокол фиксирует только план проверки. Полные EXP-010 данные ещё не запускались и никаких численных выводов о top-2 на уровне samples пока нет.
