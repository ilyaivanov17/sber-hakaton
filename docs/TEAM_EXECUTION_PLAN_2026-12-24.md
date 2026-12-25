# План совместной работы команды — 24.12.2026

## Актуальный статус выполнения — 25.12.2026

**I-01 и I-02 (ML/M18 track владельца репозитория) завершены.** Этот блок supersedes снимок состояния от 24.12.2026 в разделе 2 и формулировки ниже, где M18 Source CV/Final ещё указаны как ожидающие запуска.

### I-01 — закрыто
- Общий versioned 14-feature contract: `m18_humidity_feature_schema_v2_h_available_contract`; builder и оба runners используют канонический порядок.
- Checkpoint schema v3 проверяет version, architecture и exact feature order; legacy v2/unversioned weights отклоняются.
- Synthetic/integration/checkpoint tests: **9/9 passed**.
- Реальный feature rebuild подтвердил неизменность humidity CSV SHA-256: `ca49401f26f41242bf5f70202af1e1fc41bdc0858f58993774f7a0bea3ea0422`.

### I-02 — закрыто
- Полный `nested_pack_date_grouped_3fold_v1`: M13 и M18 по **72/72** outer metrics, M18 — **216** inner metrics; duplicate keys — 0; metric/prediction parity — PASS.
- Fold-local H-gate: **12/12** для A→B и **12/12** для B→A; source gate — PASS.
- Source CV mean BACC: M13 **0.437603**, M18 **0.587424** (Δ **+0.149821**); macro-F1 Δ **+0.160389**.
- M18 Final: target BACC M13 **0.297723**, M18 **0.406282** (Δ **+0.108559**); gain положителен во всех 4 Packs, двух направлениях, 8 контекстах и 3 seeds.
- Target prediction coverage/hash audit пройден до чтения labels; 5,154 labels загружены только после записи и проверки трёх prediction hashes. Fallback тесты missing/zero/constant/partial humidity прошли.
- Research verdict — **GO**; **Production GO — false**. M0 production defaults, preprocessing и P8 не изменены. 0.90 BACC ещё не достигнут.

### Что остаётся второму разработчику
- M14 class-index correction и tests;
- M16 dead-code cleanup и targeted tests;
- read-only technical audit с конкретными findings и reproductions;
- отдельный PR для этих независимых исправлений.
  
Не редактировать параллельно M13/M18 Source CV runners, nested splitter или target-label access path без согласования: эти части прошли полный run и audit. Сначала review PR #5, затем отдельная интеграция независимого PR второго разработчика.

Полные экспериментальные artifacts остаются локальными и не включаются в Git. Подробный результат записан в `docs/PROJECT_STATUS.md` на ветке PR #5.



> Рабочий план для двух разработчиков. Документ дополняет проектные mission/status-документы и фиксирует ближайший инженерный цикл: исправить подтверждённые дефекты, привести Source CV к независимой оценке и только затем повторно оценивать M18. Это не изменение production-протокола и не разрешение на использование target labels.

## 1. Цель ближайшего этапа

Подготовить воспроизводимую и методологически корректную версию strict zero-shot 7-class cross-sensor pipeline:

- классы: `air`, `Analyte_1`–`Analyte_6`;
- направления оценивать раздельно: A → B и B → A;
- целевой сенсор не использовать для обучения, early stopping, выбора признаков, порогов или гиперпараметров;
- target labels открывать только на отдельном post-inference scoring этапе после фиксации предсказаний и их hashes;
- M0 сохранять в качестве production/reference baseline до отдельного решения по результатам независимой оценки.

Цель исследования — повышать cross-sensor Balanced Accuracy, ориентир проекта — 0.90. Этот ориентир не является основанием ослаблять protocol или принимать методологически недостоверные результаты.

## 2. Снимок состояния на 24.12.2026

### Подтверждено локальными проверками владельца репозитория

- Рабочее окружение владельца: Python 3.12.1, PyTorch 2.16.0+cpu; CUDA в этом окружении недоступна.
- Полный набор `tests/torch_native`: 352 теста обнаружено, 0 failures, 10 CUDA-тестов пропущено из-за отсутствия CUDA.
- Отдельные тесты M18: 6/6 passed.
- Dependency-policy test исправлен локально: checker должен контролировать runtime package `src/torch_native`, а не запрещать NumPy в test fixtures.
- Это изменение dependency checker и результаты регрессии пока являются локальным состоянием рабочей ветки владельца; они не входят в этот документационный PR автоматически.

### Подтверждённые открытые инженерные вопросы

1. **M18 feature contract:** `HUMIDITY_FEATURES` включает `h_available`, но builder сериализует `humidity_available`. Функции `humv()` в M18 runners читают имена из `HUMIDITY_FEATURES`; поэтому последний модельный признак может приходить как `None` и превращаться в ноль. Отдельная gating/fallback логика читает `humidity_available`, поэтому её работоспособность не доказывает корректность 14-го входа модели.
2. **M18 Source CV:** текущий runner передаёт оцениваемый fold в `train_m18(..., validation=...)` для early stopping и затем оценивает модель на том же fold. Такой результат является early-stopping validation score, а не независимой outer-fold оценкой.
3. **M13 Source CV:** аналогичная проблема использования outer validation fold для выбора эпохи отмечена в M13 runner. Для честного сравнения M13 и M18 нужен общий nested protocol.
4. **M14 class index:** поле/критерий `A2_delta` использует индекс 1, хотя canonical class order начинается с `air` под индексом 0; `Analyte_2` имеет индекс 2. Ошибка маркировки не меняет ранее зафиксированный общий NO-GO M14, но искажает class-specific интерпретацию.
5. **M16 dead code:** в `scripts/run_m16_final.py` обнаружен пустой цикл с `pass`, который не участвует в фактическом выполнении.
6. **Target-data isolation:** в ряде research runners target cohorts загружаются до завершения source training. Прямое использование target данных в optimizer не установлено, но последовательность доступа архитектурно усложняет аудит. Требуется read-only review и отдельный план рефакторинга.
7. **Data paths:** в ряде research scripts остаются абсолютные Windows paths. Нужна инвентаризация и предложение единого CLI-подхода.

### Исторический результат, не считать новым подтверждением

M18 ранее показала mean target BACC 0.406691 против M13 0.301011 (+0.105680). Это результат прежней реализации и прежнего evaluation workflow. Он остаётся историческим исследовательским ориентиром, но не подтверждает исправленную feature contract и не заменяет независимую Source CV. После изменения входного признака/протокола M18 требуется переобучить и повторно оценить.

## 3. Владельцы и разделение ответственности

| Участник | Основная зона | Основной результат |
|---|---|---|
| Ilya (владелец репозитория) | M18 feature contract, M13/M18 Source CV, повторный M18 run | Проверенный ML-кандидат и сопоставимое сравнение с M0 |
| `oayaivaivb` (второй разработчик) | M14 class-index fix, M16 cleanup, read-only technical audit | Отдельный PR с точечными исправлениями и отчётом по рискам |
| Оба | Code review, интеграция, regression, итоговая документация | Проверенная общая ветка после PR review |

Разделение выбрано так, чтобы разработчики не редактировали одновременно одни и те же M13/M18 runners. Второй разработчик не должен самостоятельно менять M13/M18 Source CV, пока владелец работает над этим кодом.

## 4. Задачи Ilya — ML / M18 track

### I-01. Исправить M18 feature contract

**Файлы в области задачи:**

- `src/torch_native/m18_humidity.py`
- `scripts/build_m18_humidity_features.py`
- `scripts/run_m18_source_cv.py`
- `scripts/run_m18_final.py`
- `tests/torch_native/test_m18_humidity.py`

**Что сделать:**

- выбрать единое каноническое имя признака availability и одинаково применять его в builder, serialized CSV, обоих runners и model feature order;
- сохранить 14-мерный контракт либо явно версионировать изменение размерности; не менять порядок признаков молча;
- обеспечить, чтобы availability был явным корректным значением 0/1, а не отсутствующим полем;
- сохранить согласованную работу fallback для отсутствующих, пустых, all-zero и недостоверных humidity данных;
- проверить обработку отсутствующих BME688 columns, как требует organizer clarification;
- не считать старые M18 checkpoints совместимыми автоматически: новая feature schema должна иметь явную версию/идентификатор; повторное обучение обязательно.

**Обязательные тесты:**

- builder/serialized-row → row parser → 14-value list → humidity tensor;
- available row передаёт availability=1 в нужную позицию;
- unavailable row передаёт availability=0;
- absent column / empty value / all-zero policy не создают NaN и сохраняют ожидаемый fallback;
- порядок и размерность признаков сверяются с `HUMIDITY_FEATURES`.

**Готово, когда:** integration test проверяет путь builder → serialized feature row → обе M18 runners → 14-value tensor; versioned schema validator проверяет exact feature order and `h_available` semantics; M18 Final checkpoint metadata rejects legacy v2 weights and accepts only the new schema version. Local synthetic integration/schema/legacy-checkpoint tests: 9/9. Real-data versioned rebuild must preserve the humidity CSV SHA-256 before this gate is recorded fully closed.

### I-02. Реализовать независимый nested Source CV для M13 и M18

**Protocol version:** `nested_pack_date_grouped_3fold_v1`.

**Файлы в области задачи:**

- `src/torch_native/nested_source_cv.py` — общий детерминированный splitter и epoch selector;
- `src/torch_native/target_eval.py` — label-free target IDs/feature metadata и отдельный post-hash label reader;
- `src/torch_native/m18_humidity.py` — versioned humidity feature schema and fail-closed legacy checkpoint metadata validator;
- `scripts/preflight_m13_nested_source_cv.py` — no-training preflight для source cohorts, 24 outer plans, nested folds, target-ID-only inventory и 72 expected metrics;
- `scripts/run_m13_multipack_source_training.py`;
- `scripts/run_m18_source_cv.py`;
- `scripts/run_m18_final.py` — fail-closed guard против исторического M13 output;
- `scripts/build_m18_humidity_features.py` — явный `--out` для изолированного нового run;
- `configs/m13_multipack_source_training.json`;
- `configs/m18_optional_humidity_transfer.json`;
- `tests/torch_native/test_nested_source_cv.py`;
- `tests/torch_native/test_target_label_access.py`.

**Зафиксированная процедура:**

1. Сохранить существующие 12 outer groups `(Pack, measurement_date)` из `fold_assignments.csv`; для конкретного outer run все sample IDs этой группы составляют outer TEST, все остальные source IDs — outer TRAIN.
2. Только внутри outer TRAIN отсортировать уникальные `(Pack, measurement_date)` groups и детерминированно распределить их round-robin по трём inner validation buckets. Group целиком остаётся в одном bucket; случайное sample-level разбиение запрещено.
3. Для каждого inner fold обучать модель на inner TRAIN; inner validation используется только для early stopping / выбора best epoch. Normalizer, class weights и M18 humidity scaler fit только на соответствующем inner TRAIN.
4. Если все три inner folds валидны и в каждом inner TRAIN и validation есть все семь классов, выбрать **lower median** из трёх `best_epoch`.
5. Если inner split невозможно валидировать (менее трёх outer-TRAIN groups или неполный набор классов в любом inner train/validation), использовать заранее объявленный фиксированный fallback — **30 epochs**. Причина fallback сохраняется в run metadata; outer TEST не используется для выбора fallback.
6. Переинициализировать модель и refit на полном outer TRAIN ровно выбранное число эпох; normalization и humidity scaler fit заново только на полном outer TRAIN. Не передавать outer TEST в training API.
7. Один раз выполнить inference и scoring на outer TEST после refit. Сохранить per-sample outer predictions и метрики по direction, Pack/date fold, seed и class.
8. M13 и M18 используют одинаковые outer/inner group assignments и seeds. M18 runner повторно строит split и сравнивает его с M13 manifest; расхождение останавливает запуск.
9. M18 `H_delta` signal gate для каждого outer fold вычисляется только на соответствующем outer TRAIN и только по available/reliable humidity rows. При fail M18 не обучается на этом fold, а outer-test prediction берётся из соответствующего corrected M13 model. Для source GO минимум **6 из 12 outer folds в каждом направлении** должны пройти H gate; это не позволяет модели получить GO, если она только повторяет M13 fallback.
10. M18 runner validates exact outer/inner group assignments, M13/M18 metric keys and per-sample outer-test prediction IDs; mismatch stops the run.
11. For the later all-source M13 refit, each direction/seed uses the lower median of that direction/seed's outer-fold `refit_epochs`; these values were selected only by inner validation. M18 Final follows the same rule, using only folds whose outer-TRAIN H gate passed. No outer-test metric or target data enters final epoch selection.
12. The all-source M18 H gate is computed separately by direction on available/reliable source humidity rows and is evaluated only after nested Source CV; it controls eligibility of the later full-source M18 Final refit.
13. Before inference, target evaluation CSVs and paired feature manifests are read through ID/technical-metadata-only readers; target `class`/`class_label` values are not extracted. M13 reads measurement metadata/eligibility first and extracts `run_type` only for sample IDs selected into the source TRAIN plan; rows outside that source ID set do not have `run_type`/`class_label` extracted. The M18 humidity builder must not read `class_label` or produce class-separability diagnostics. After all M13/M18/fallback prediction CSVs are written and SHA-256 hashes persisted, a separate scoring function loads target labels and validates exact key coverage.

**Обязательные тесты и проверки:**

- outer TEST IDs не попадают в inner train/validation и остаются неизменными до финального scoring;
- все inner splits group-disjoint, детерминированы и полностью лежат внутри outer TRAIN;
- outer TEST не передаётся в early stopping / fit preprocessing / scaler / class weights;
- refit использует новый model instance и только outer TRAIN;
- M13/M18 имеют одинаковые outer fold, inner validation groups и seeds;
- invalid inner splits используют только predeclared 30-epoch fallback;
- M18 fail-closed отклоняет M13 artifacts без версии `nested_pack_date_grouped_3fold_v1`;
- M18 source metric keys и per-sample outer-test prediction IDs совпадают с corrected M13;
- M18 outer-TRAIN H gate проходит минимум на 6/12 folds отдельно для A→B и B→A;
- all-source M13/M18 final refit epochs выводятся из outer-fold refit epochs, выбранных исключительно на inner validation;
- до фиксации prediction hashes ни один target class/class_label не извлекается из P5 evaluation CSV, paired feature manifest или humidity feature builder; из measurement manifest `run_type` извлекается только для sample IDs, заранее отобранных в source TRAIN; post-hash scoring проверяет точное покрытие sample keys.

**Ожидаемые локальные output directories (не коммитить):**

- M13: `artifacts/m13_nested_source_cv_20261224/`;
- M18 humidity + Source CV + последующий Final: `artifacts/m18_optional_humidity_transfer_20261224_nested_cv/`.

**Execution order:** (1) run `python scripts/preflight_m13_nested_source_cv.py` in the P5 clean environment; it must report `PREFLIGHT_PASS`, 24 valid direction/fold plans, complete seven-class outer TEST and 72 expected metric rows, without target feature/label access; (2) run the full M13 runner without `--smoke`; (3) after M13 full-matrix audit, rebuild humidity features with `python scripts/build_m18_humidity_features.py --out artifacts/m18_optional_humidity_transfer_20261224_nested_cv`; validate 5,752 unique `(sample_id, sensor)` feature rows and the availability/schema contract; (4) run `python scripts/run_m18_source_cv.py --threads 8` without reducing folds/seeds. M18 runner must verify exact M13/M18 metric-key, inner-split and per-sample outer-test prediction parity before accepting the source gate.

**Готово, когда:** focused tests/compile проходят; M13 preflight reports `PREFLIGHT_PASS`; M13 run is `COMPLETE` with 72 outer + 216 inner rows and clean protocol/label-isolation audit; M18 confirms identical splits, runs its fold-local H gate and nested Source CV, and matches M13 metric keys and per-sample prediction IDs. M13 pooled research GO is evaluated independently: its current result is NO-GO (M2 gain below +0.02 and both A2/A5 recall slightly below P5), but this does not block the separately predeclared M18 source-only hypothesis test. M18 Final / target evaluation remains blocked until complete M18 source gate and the separate I-01 feature-schema/checkpoint-compatibility gate pass. Smoke/partial matrices never permit M18 Final.

### I-03. Повторить M18 research experiment

Source-only Nested CV можно запускать после успешной I-01 builder/parser integration validation и полного M13 Nested Source CV из I-02: он обучает новые M18 models from scratch и не использует historical M18 checkpoints. **M18 Final / target inference запускать только после отдельного закрытия I-01 feature-schema/checkpoint-compatibility gate и успешного M18 source gate.**

- заново сформировать humidity features по зафиксированной схеме;
- выполнить nested Source CV и проверить заранее объявленный source gate;
- при успешном gate переобучить M18 для strict zero-shot target inference;
- сохранить configs, seeds, environment, feature schema/version, input hashes, checkpoint hashes и prediction hashes;
- сравнить с M0 на том же зафиксированном evaluation cohort, в разрезе Pack, direction, seed и class recall;
- target labels использовать только после фиксации predictions/hashes, для post-hoc scoring;
- отдельно проверить fallback при отсутствии/непригодности humidity;
- вынести решение research GO/NO-GO по заранее записанным критериям.

**Готово, когда:** есть воспроизводимый report, M0 comparison, per-class recall, направления/Pack breakdown, checks и явный GO/NO-GO. M0 production не меняется автоматически даже при положительном результате.

## 5. Задачи второго разработчика — M14 / maintenance track

### D-01. Исправить M14 A2 class index

**Файлы:**

- `scripts/run_m14_thermal_dynamics_transfer.py`
- тест в `tests/torch_native/` или соответствующем test package.

**Что сделать:**

- сверить canonical class order из `src/torch_native/contracts.py`;
- исправить обращение к per-class recall для `Analyte_2`: индекс 2 при `air`=0;
- проверить все A1/A2/A5 и похожие class-specific индексы/названия в decision logic;
- добавить тест с искусственными per-class recall массивами, в котором ожидаемые delta для Analyte_1 и Analyte_2 различаются;
- обновить ошибочную class-specific формулировку/таблицу, не переписывая исторические факты.

**Важно:** не менять общий M14 NO-GO без нового полного расчёта. В отчёте явно указать, что исправлена class attribution, а не получено новое качество модели.

**Готово, когда:** regression test подтверждает правильное сопоставление имени класса и индекса.

### D-02. Удалить dead code из M16

**Файл:** `scripts/run_m16_final.py`.

- удалить только пустой цикл/блок с `pass`;
- не менять порядок фактического обучения, inference и scoring;
- выполнить `py_compile` и релевантные тесты/smoke, если для runner есть тестовая обвязка;
- в PR показать минимальный diff.

**Готово, когда:** diff не содержит несвязанных изменений, а фактическая логика runner не меняется.

### D-03. Read-only аудит порядка доступа к target data

**Предварительно проверить:**

- `scripts/run_m13_multipack_source_training.py`
- `scripts/run_m14_thermal_dynamics_transfer.py`
- `scripts/run_m17_source_cv.py`
- `scripts/run_m18_source_cv.py`
- `scripts/run_m19_source_cv.py`
- соответствующие loaders/plans в `src/torch_native/`.

**Отчёт должен ответить:**

- когда загружаются source features и labels;
- когда загружаются target features;
- когда становятся доступны target labels;
- какие функции получают target objects;
- есть ли путь из target cohort в optimizer, scaler fit, early stopping, model selection или calibration;
- какие tests уже проверяют отсутствие такого пути;
- какой минимальный refactor создаст явную границу между source fit, target inference и post-hoc scoring.

Не делать массовый refactor и не менять M13/M18 runners в рамках этой задачи: это область работы владельца. Сначала подготовить audit note/отдельный PR с выводами и рекомендацией.

**Готово, когда:** каждый вывод подкреплён ссылкой на файл/функцию и различает подтверждённую утечку от архитектурного риска. Сам факт ранней загрузки target cohort не называть доказанной утечкой без проверки downstream call graph.

### D-04. Инвентаризация hardcoded data paths

Read-only проверить research scripts, включая, но не ограничиваясь:

- `scripts/build_m18_humidity_features.py`
- `scripts/audit_m15_class_separability.py`
- `scripts/audit_stage2b_timestamp_alignment.py`
- `scripts/audit_stage2c_clock_alignment.py`
- `scripts/audit_stage2d_paired_temperature.py`
- `scripts/audit_stage2e_temperature_timing.py`
- `scripts/audit_stage2f_cross_pack_thermal.py`
- `scripts/m14_mapping_preflight.py`
- `scripts/m19_phase_segmentation_audit.py`
- `scripts/run_m14_thermal_dynamics_transfer.py`.

Для каждого найденного пути указать: файл/строка, назначение, текущий default, существует ли CLI override, предлагаемое имя параметра (например, `--data-root`). Не менять все scripts автоматически.

**Готово, когда:** есть краткая таблица инвентаризации и приоритет безопасной миграции.

## 6. Общие задачи

### T-01. Подключение второго разработчика

- [ ] Владелец репозитория приглашает `oayaivaivb` через Settings → Collaborators.
- [ ] Выдаётся Write access, необходимый для push собственных branches и открытия PR.
- [ ] Второй разработчик принимает приглашение.
- [ ] Проверяется доступ к репозиторию и возможность создать branch/push.
- [ ] Владелец передаёт ссылку на этот план и правила проекта.

Приглашение и Write access не считаются выполненными до принятия приглашения и проверки прав.

### T-02. Git workflow

Предлагаемые ветки:

- владелец: `fix/audit-corrections-20261224` (существующая локальная рабочая ветка владельца);
- второй разработчик: `fix/m14-a2-index-20261224`;
- документационный PR этого плана: `docs/team-execution-plan-20261224`.

Правила:

- основа новых веток — актуальный `origin/main`;
- не делать прямой push в `main`; все изменения через Pull Request;
- один PR — одна связанная задача или небольшой логически цельный набор исправлений;
- до staging проверять `git status --short`, затем добавлять только явные пути;
- не использовать `git add .` или `git add -A`;
- не использовать `git reset`, `git clean`, force push или массовое удаление untracked outputs;
- не коммитить raw CSV/data, feature caches, NPZ/NPY, checkpoints/weights, training history, sample-level predictions, временные логи и большие диагностические dumps;
- не переписывать и не удалять локальные untracked reports владельца;
- не редактировать чужие файлы без согласования; если задача затрагивает общий runner, сначала согласовать ownership и последовательность merge.

### T-03. Локальная среда второго разработчика

- [ ] Установить совместимую локальную среду проекта на поддерживаемой ОС и Python согласно актуальным требованиям репозитория/хакатона.
- [ ] Установить PyTorch и только необходимые зависимости из актуальных dependency files.
- [ ] Не использовать виртуальное окружение владельца по абсолютному локальному пути.
- [ ] Проверить импорт PyTorch, версию Python/PyTorch и доступность устройства.
- [ ] Запустить focused tests для своей задачи.
- [ ] Запустить полный `tests/torch_native` перед PR или объяснить, почему полный запуск невозможен.

Raw datasets, локальные caches и checkpoints передаются вне Git и только если это разрешено правилами хакатона и владельцем данных. Не загружать их в публичный GitHub.

### T-04. Проверки каждого PR

Минимальный checklist:

- [ ] `git diff --check` проходит.
- [ ] Все изменённые Python-файлы проходят `py_compile`.
- [ ] Добавлены regression/integration tests на исправленный дефект.
- [ ] Focused tests проходят.
- [ ] Полный `tests/torch_native` проходит либо отклонения описаны.
- [ ] Проверены Git diff и список staged files.
- [ ] В PR указаны изменённые файлы, причина, tests/commands, фактический результат и известные ограничения.
- [ ] Нет raw data, caches, checkpoints и sample-level predictions.
- [ ] Нет изменений production defaults без отдельного решения.

## 7. Последовательность и контрольные точки

| Этап | Ответственный | Условие перехода |
|---|---|---|
| 0. GitHub access + локальная среда | Владелец + второй разработчик | Write access принят; оба могут работать в отдельных branches |
| 1A. M18 schema fix + test | Владелец | CSV-to-tensor integration test проходит |
| 1B. M14 index fix + M16 cleanup | Второй разработчик | Focused tests/compile проходят; PR готов |
| 1C. Target isolation + path inventory | Второй разработчик | Read-only audit note с файлами/строками и предложениями |
| 2. Nested Source CV | Владелец | Tests доказывают, что outer fold не участвует в selection |
| 3. Nested M13/M18 source evaluation | Владелец | Одинаковые folds/seeds; независимые outer scores |
| 4. Corrected M18 final evaluation | Владелец | Gate пройден; predictions/hashes зафиксированы до scoring |
| 5. Review + integration | Оба | PR reviewed; regression пройдена на интегрированной ветке |
| 6. Status/docs refresh | Владелец + второй разработчик | Документы отражают фактически выполненные checks и результаты |

Этапы 1A и 1B могут идти параллельно. Этап 2 нельзя считать закрытым до согласования протокола и regression tests. Этап 4 зависит от завершения этапов 1A и 2–3.

## 8. Критерии итогового принятия M18

M18 остаётся research-only, пока одновременно не выполнены условия:

1. Feature contract и checkpoint schema/version однозначны.
2. Source CV nested и outer folds не участвуют в выборе эпох/гиперпараметров.
3. M13 baseline пересчитан тем же протоколом, что и M18.
4. Предобработка, normalizer и humidity scaler fit только на source TRAIN каждого outer fold.
5. Target labels и eval metrics не участвуют в выборе модели или порогов.
6. Target predictions и hashes фиксируются до открытия target labels.
7. Метрики представлены по Pack, direction, seed и каждому из семи классов, а не только одним средним BACC.
8. Проверены missing/empty/all-zero humidity и fallback.
9. Результат воспроизводим из зафиксированных configs, seeds и входных hashes.

Даже при выполнении research gate перевод в production — отдельное решение после review. M0 остаётся production baseline до такого решения.

## 9. Что не входит в ближайший цикл

- Не запускать новые M20/M21 или широкие hyperparameter sweeps до исправления M18 contract и evaluation protocol.
- Не менять production preprocessing, M0 checkpoints, P8 default или submission inference по результатам одного исследования.
- Не переименовывать исторические метрики и не переписывать старые отчёты задним числом.
- Не считать исторический M18 BACC 0.406691 независимой оценкой.
- Не объединять A → B и B → A в одно число без явного правила агрегации.
- Не ослаблять strict zero-shot ограничения ради улучшения метрики.

## 10. Рабочий журнал

Обновлять этот раздел после каждого закрытого PR/этапа.

| Дата | Задача | Ответственный | PR/commit | Проверки | Статус |
|---|---|---|---|---|---|
| 2026-12-24 | Начальный план работ опубликован как draft PR | Ilya | См. PR с этим документом | GitHub main inspected; документ создан отдельно от main | In review |
| 2026-12-24 | I-01 M18 feature contract: общий parser, builder CSV contract, оба runner и integration test; real-data rebuild 5,752 rows | Ilya | PR #5; commits `df03bcb`, `78aeabc` | P5 `py_compile`; M18 tests 8/8; `git diff --check`; real CSV: 5,752 rows, 0 invalid, 0 duplicate keys, h_available=1 во всех строках | Implementation validated; schema-version/checkpoint compatibility gate remains |
| 2026-12-24 | I-02 nested Source CV M13/M18: shared 3-fold Pack/date splitter, lower-median epoch selection, outer TRAIN refit, outer TEST scoring; M18 fold-local H gate + label isolation | Ilya | PR #5; `fix/audit-corrections-20261224` | M13: preflight PASS, 72 outer + 216 inner metrics and clean audit; M18: 9/9 schema/humidity tests, source run active with per-fold atomic JSON records | M13 complete; M18 full 72-run source evaluation in progress; Final is conditionally launched only after full matrix + H-gate GO + feature-data hash parity |
| — | M14 index fix | `oayaivaivb` | — | — | Not started |
| — | M16 dead-code cleanup | `oayaivaivb` | — | — | Not started |
| — | Target isolation/path audit | `oayaivaivb` | — | — | Not started |
| 2026-12-24 | Corrected M18 Nested Source CV and conditional Final | Ilya | PR #5; local output only | M18 source 72-run matrix; 216 inner records; independent M13 parity; versioned schema rebuild preserves input CSV SHA-256; Final only if both M18 gates pass | Source run active; autonomous post-run gate/schema/final audit process started; M18 Final never runs on a source NO-GO |

---

**Принцип работы:** сначала correctness и независимая оценка, затем model improvement. Ни один результат не считается проверенным без сохранённого лога/артефакта тестирования и ясного указания, где и на какой версии кода он получен.
