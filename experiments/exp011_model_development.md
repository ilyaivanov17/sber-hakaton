# EXP-011 — date-aware model development

**Статус:** протокол и код подготовлены; локальная компиляция, unit tests, smoke и full run выполняются после переключения на ветку \`exp011-model-development\`.

## 1. Цель

Перейти от диагностических экспериментов к сравнению классификаторов на уже построенном feature cache. Проверить, можно ли улучшить cross-sensor transfer относительно SVC RBF, не меняя preprocessing, разбиения и производственный baseline.

EXP-011 — исследовательский эксперимент. Он не меняет \`src/preprocessing.py\`, исходный cache, EXP-001 baseline или предыдущие отчёты.

## 2. Внешняя оценка

- Используются те же 12 leave-one-acquisition-date-out folds внутри каждого Pack из EXP-001/009.
- В каждом внешнем fold все параметры окончательной модели обучаются только на source TRAIN; outer TEST используется один раз для оценки.
- A_to_B и B_to_A считаются отдельно. A_to_A и B_to_B остаются same-sensor controls.
- Пространства классов Pack-scoped: \`Pack_n::Analyte_1..6\`; классы разных Pack не смешиваются.
- StandardScaler находится внутри sklearn Pipeline и обучается только на соответствующей тренировочной части.
- TEST labels не участвуют ни в подборе гиперпараметров, ни в выборе каналов.

## 3. Feature variants

Сравниваются два заранее заданных варианта:

1. \`baseline_full\` — исходная матрица 36×100, flatten в 3 600 признаков.
2. \`train_top2\` — по два канала отдельно для cooling/heating, выбранные только на размеченных source TRAIN данных; сохраняются две phase validity masks, итого 600 признаков.

Для внутренней CV выбор \`train_top2\` пересчитывается заново только на inner TRAIN каждого split. Нельзя выбрать каналы на полном outer TRAIN и затем использовать их для внутренней validation: это привело бы к утечке меток validation.

## 4. Модели

- \`SVC_RBF_baseline\` — точный контроль EXP-001: исходные C, gamma и class_weight из \`configs/baseline_protocol.json\`.
- \`SVC_RBF_tuned\` — RBF SVC, подбор C из \`{0.1, 1, 10, 100}\` (плюс baseline C) и gamma из \`{scale, 1e-4, 1e-3, 1e-2}\` (плюс baseline gamma).
- \`LinearSVC_fixed\` — линейный SVM с заранее фиксированным C=1 и class_weight balanced; внутренний перебор отключён, чтобы не выполнять сотни дорогих liblinear fit-вызовов.
- \`ExtraTrees\` — 300 деревьев, max_features=sqrt, min_samples_leaf=2, class_weight balanced; параметры заранее фиксированы, без поиска.

## 5. Внутренний подбор параметров

Для каждого outer fold × source sensor × feature variant:

- Даты acquisition извлекаются из timestamp suffix \`sample_id\` (\`YYYYMMDD_HHMMSS\`).
- Внутри outer TRAIN применяется GroupKFold с исключением целой acquisition date.
- \`SVC_RBF_tuned\` выбирает параметры по macro recall над шестью pack-scoped классами; \`LinearSVC_fixed\` и \`ExtraTrees\` используют заранее заданные параметры.
- \`train_top2\` selector заново обучается по inner TRAIN каждой внутренней итерации.
- Для финального outer fit \`train_top2\` заново выбирается по всему outer TRAIN.
- Если в outer TRAIN меньше двух acquisition dates, либо хотя бы один inner split не поддерживает все шесть классов/корректный top-2 selection, поиск параметров RBF отключается с записью причины и используются EXP-001 C/gamma. \`LinearSVC_fixed\` всегда использует заранее заданный C=1; \`ExtraTrees\` остаётся фиксированным.
- ExtraTrees остаётся заранее заданным контрольным альтернативным алгоритмом.

Таким образом, отсутствие внутренней возможности подбора не приводит к использованию outer TEST или случайного sample-level split.

## 6. Метрики и integrity controls

Главная метрика — Balanced Accuracy; дополнительно сохраняются macro precision, macro recall, confusion matrix, sample-level predictions и выбранные параметры.

Обязательные проверки при review:
- 12 outer folds, 384 metric rows (12 × 4 directions × 2 variants × 4 model choices), если все folds завершились;
- 0 fold errors;
- \`baseline_full\` + \`SVC_RBF_baseline\` должно точно воспроизвести EXP-001 на совпадающих 48 строках SVC_RBF (max |ΔBA| = 0);
- tuning records для RBF должны показывать только outer TRAIN даты и inner validation даты; фиксированные модели не используют inner validation;
- все 6 классов присутствуют в outer TRAIN и TEST;
- для Pack без inner date CV должен быть отмечен fallback, без подмены на случайный sample split.

Результаты остаются exploratory: по Pack всего 2–4 внешние даты, а preprocessing и правила inference пока не подтверждены организаторами.

## 7. Локальные команды Windows CMD

Из корня репозитория:

~~~bat
git fetch origin
git switch exp011-model-development
git pull
py -m py_compile scripts\mox_exp011_model_development.py tests\test_exp011_model_development.py
py -m unittest discover -s tests -p test_exp011_model_development.py -v
py -m unittest discover -s tests -v
~~~

Smoke на одном внешнем fold:

~~~bat
py scripts\mox_exp011_model_development.py --max-folds 1 --out reports\exp011_model_development_smoke
~~~

Полный запуск после успешного smoke:

~~~bat
py scripts\mox_exp011_model_development.py --out reports\exp011_model_development
~~~

Входы по умолчанию:
- \`data/processed/baseline_features/\`;
- \`reports/baseline/fold_assignments.csv\`;
- \`configs/baseline_protocol.json\`;
- \`reports/baseline/model_results_with_controls/metrics_by_fold.csv\`.

## 8. Локальные выходы и публикация

Скрипт создаёт:
- \`report.md\`;
- \`metrics_summary.csv\`;
- \`metrics_by_fold.csv\`;
- \`tuning_by_fold.csv\`;
- \`selected_channels_by_fold.csv\`;
- \`confusion_matrix.csv\`;
- \`predictions.csv\`;
- \`fold_errors.csv\`.

\`predictions.csv\`, NPZ и raw CSV не загружать. После review публиковать \`report.md\`, \`metrics_summary.csv\`, \`metrics_by_fold.csv\`, \`tuning_by_fold.csv\`, \`selected_channels_by_fold.csv\`, \`confusion_matrix.csv\` и \`fold_errors.csv\` только после проверки размера и отсутствия чувствительных/raw данных.
