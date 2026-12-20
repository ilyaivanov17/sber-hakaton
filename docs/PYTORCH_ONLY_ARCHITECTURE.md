# Архитектура финального PyTorch-only pipeline

**Дата:** 18.12.2026  
**Статус:** PT-001–PT-003, PT-005A–PT-005D и PT-006 локально проверены. PT-004A/B/C подтверждены пользователем: 124/124, 139/139 и 158/158 tests; для PT-004C подтверждён py_compile. PT-004D Standard Library raw CSV reader реализован и опубликован с 20 tests; локальная проверка pending. Полный raw→feature path и official preprocessing parity ещё не готовы.
**Рабочая ветка:** `exp011-model-development`  
**Связанный план:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md)

## Текущая конкурсная постановка после ответов организаторов (18.12.2026)

Эта секция имеет приоритет над историческими шестиклассовыми примерами PT-001–PT-005D ниже. Ответы организаторов полностью записаны в [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md).

- **Классы:** семь Pack-scoped classes в фиксированном порядке: air, Analyte_1, Analyte_2, Analyte_3, Analyte_4, Analyte_5, Analyte_6. Один Pack даёт class indices 0..6. Air — supervised target class.
- **Model:** input float32 [N,36,100]; logits float32 [N,7]; current MLP 3600→128→64→7, GELU, dropout 0.20. Checkpoint schema v2, architecture ID mlp_3600_128_64_7_gelu.
- **Source validation:** leave-one-acquisition-date-out remains available for source-only inner validation/diagnostics. A/B files of one physical measurement remain one measurement unit in this source-side split.
- **Competition transfer:** paired zero-shot in both directions. The same pair ID intentionally appears in source TRAIN and target TEST, but the model sees separate sensor-specific files: fit sees source sensor tensor/label only; target sensor tensor is opened only after fit; no target label or paired target tensor is passed to the model.
- **Pair IDs are evaluator metadata only.** The evaluation-only scorer may use the chemical identity of the synchronized physical measurement after predictions are fixed. The inference result itself contains predictions and pair IDs but no target labels.
- The legacy `inference.py` + `FoldPlan` runner (PT-005D) remains available for source-date-disjoint diagnostics only. The competition's paired TEST must use `paired_transfer.py` + `PairedTransferPlan`; do not apply the old disjoint FoldPlan to it.
- **Unpaired source measurements** may be used for an explicitly separate source-only training variant. Unpaired target records are excluded from primary paired TEST. The first implementation is paired-only.
- **No pooled result** across the organizer's "four experiments" until their exact definitions and aggregation rule are clarified. Report Pack × direction independently.
- **Current candidate sync mapping** (exp150/151, exp161/165, exp167/168, exp171/172) remains provisional; the organizer confirmed synchronous test principle, not this exact file map.
- **Data count estimate:** 2,876 candidate paired rows, including 430 air; one air record is on excluded Pack_4 date 2026-10-22, leaving 429 eligible air rows. With 2,439 eligible analyte rows, the expected 7-class metadata cohort is 2,868 before feature extraction failures.
- **Current verification:** PT-006 focused suite is user-verified at 99/99, including 7 CUDA tests. PT-004A is user-verified at 124/124 tests. PT-004B adds 15 synthetic tests; expected total is 139 tests (9 CUDA-specific), local compile/test run pending. All PT-006/PT-004A tests are synthetic. No new 7-class real-data score exists. Historical EXP-001–013 and six-class caches/reports remain unchanged.
- Organizers do not plan to provide example_run.ipynb or transform code. Build the preprocessing port from the written description, but do not claim parity while compensation sign/order is unresolved.

## 1. Область действия

Эта спецификация описывает новый финальный train/inference pipeline. Она **не требует переписывать исторические исследовательские эксперименты EXP-001–013** и диагностические скрипты. Их код и результаты сохраняются как архив исследований.

В финальном решении разрешены:
- **PyTorch** — все численные операции, тензоры, фильтрация, интерполяция, признаки, нормализация, обучение, inference и метрики;
- **Python Standard Library** — чтение/запись файлов, CSV/JSON, строки и идентификаторы, конфигурации, CLI, даты, логирование, тестовый runner и orchestration.

В финальном вычислительном пути запрещены:
- NumPy, pandas, SciPy и scikit-learn;
- преобразования через NumPy: `torch.from_numpy()`, `.numpy()`, `np.load()`;
- скрытая зависимость от этих библиотек через импорт старых `scripts/mox_exp012_pytorch.py` или `src/preprocessing.py`.

Текущее `requirements.txt` относится к сложившимся исследовательским и диагностическим workflow: в нём есть NumPy/pandas/SciPy/scikit-learn, но нет PyTorch. Не изменять его в PT-001/PT-002. При подготовке финального окружения отдельно создать и проверить минимальный manifest зависимостей, содержащий PyTorch и не содержащий запрещённые пакеты.

## 2. Фактическая карта текущего пути и зависимостей

| Текущий компонент | Фактические технологии и поведение | Решение для нового pipeline |
|---|---|---|
| `scripts/mox_prepare_manifest.py` | Python Standard Library: `csv`, `json`, `re`, collections. Создаёт measurement manifest и date-blocked fold assignments. | Можно повторно использовать его форматы/правила после проверки контрактов; численные операции и структуры обучения в новом runtime должны быть torch-native. |
| `scripts/mox_build_features.py` | pandas читает manifest и записывает CSV; NumPy проверяет массивы и создаёт NPZ; вызывает `src/preprocessing.py`. | Новый loader/cache builder: Standard Library + PyTorch; отдельный per-sensor `.pt` файл. |
| `src/preprocessing.py` | NumPy + pandas + SciPy (`butter`, `filtfilt`, `interp1d`). Независимая реконструкция официального preprocessing. | Не изменять. Переносить отдельно по tracked письменному описанию и PT-004 audit; не объявлять parity без разрешения спорных деталей. |
| `scripts/mox_exp012_pytorch.py` | PyTorch MLP, но NumPy используется в splits, validation, нормализации, метриках, массиве признаков, seeds, NPZ loading и конвертации `torch.from_numpy()/tensor.numpy()`. | Оставить историческим результатом. Новый runner не импортирует этот модуль. Переносить поведение осознанно в отдельные torch-native компоненты. |
| `scripts/mox_exp013_pytorch_top2.py` | NumPy selector и преобразования; импортирует helpers EXP-012. | Не переносить selector в минимальный финальный baseline: EXP-013 не улучшил transfer BA относительно EXP-012. Возможный отдельный research extension — только по новой гипотезе. |
| `tests/test_exp012_pytorch.py`, `tests/test_exp013_pytorch_top2.py` | Синтетические проверки, зависящие от NumPy. | Не переписывать исторические tests. Создать независимый suite `tests/torch_native/` на `unittest` + PyTorch. |
| `requirements.txt` | NumPy/pandas закреплены; SciPy и scikit-learn без закреплённых версий; PyTorch отсутствует. | Сохранить для исторических workflow до подготовки отдельного проверенного final environment manifest. |

### Прослеженный путь данных

1. `mox_prepare_manifest.py` читает strict synchronization report и формирует одну запись на paired measurement, с `sample_id`, Pack, классом, датой, путями A/B и качественными флагами. Затем создаёт date-blocked fold assignments.
2. `mox_build_features.py` для каждой записи открывает CSV сенсора A и B отдельно, вызывает reconstructed preprocessing и сохраняет оба массива `X_A`/`X_B` в одном NPZ.
3. `mox_exp012_pytorch.py` читает metadata CSV стандартной библиотекой, но признаки грузит из NPZ в NumPy arrays. В каждом outer fold обучается отдельно для source sensor A и B, а target sensor загружается для outer TEST prediction. Inner CV — leave-one-date-out внутри outer TRAIN.
4. `fit_normalizer()` собирает статистики отдельно по signal rows и валидным точкам phase masks. Маски не нормализуются; invalid positions после нормализации становятся нулями.
5. MLP выдаёт logits формы `[N, 7]`; обучение использует weighted CrossEntropy и AdamW. Validation macro recall выбирает epoch/config. Metrics и отчёты далее снова идут через NumPy/Standard Library.
6. EXP-013 наследует большую часть пути EXP-012 и добавляет source-TRAIN-only top-2 selector. Он не включается в первый финальный baseline.

## 3. Архитектура нового pipeline

Предлагаемая структура. Создавать модули постепенно; не создавать пустые файлы заранее.

```text
src/torch_native/
    __init__.py
    contracts.py        # формы, dtype, mask и label validation
    normalization.py    # только source-TRAIN statistics
    metrics.py          # confusion matrix, BA, macro precision/recall
    folds.py            # date-fold validation; TRAIN labels only, no TEST labels exposed
    io.py               # Standard Library CSV/JSON + torch serialization
    dataset.py           # sensor-specific tensors and dataset access
    preprocessing/
        __init__.py
        spec.py           # immutable versioned PreprocessingSpec + SHA-256 identity (implemented)
        csv_reader.py     # strict Standard Library CSV parsing; known UserLabel repair pending local rule/spec
        segmentation.py  # torch-native longest directional sweep (partial implementation)
        filtering.py      # torch-only first-order Butterworth filter (implemented; explicit policies; user verified)
        interpolation.py  # torch-only not-a-knot cubic interpolation (implemented; user verified)
        features.py       # conductance, explicit compensation, masks and [36,100] layout (partial implementation)
    reproducibility.py  # random + torch seeds and deterministic options
    model.py             # PyTorch model
    training.py          # fit, inner validation, early stopping
    checkpoint.py        # versioned safe inference checkpoint
    inference.py         # predict from one sensor input only

scripts/
    inspect_torch_raw_csv.py  # metadata-only raw CSV structure inventory (implemented)
    build_torch_cache.py
    train_torch.py
    predict_torch.py

tests/torch_native/
    test_contracts.py
    test_normalization.py
    test_metrics.py
    test_folds.py
    test_io.py
    test_preprocessing.py
    test_filtering.py
    test_interpolation.py
    test_csv_reader.py
    test_training.py
    test_inference.py
    test_dependency_policy.py
```

Первоначальные contracts/normalization/metrics, модель и paired-transfer runner уже реализованы и локально проверены. Текущий незакрытый путь — ingestion и сборка raw→feature cache; модульный reader не является сквозной preprocessing реализацией.

## 4. Tensor и metadata contracts

### Feature tensor

Текущий подтверждённый внутренним кодом layout одного сенсора:

- Один measurement: `torch.float32 [36, 100]`.
- Batch: `torch.float32 [N, 36, 100]`.
- Cooling: signal rows `0..16`, validity mask row `17`.
- Heating: signal rows `18..34`, validity mask row `35`.
- Всего 34 signal rows и 2 binary mask rows.
- Все tensor values должны быть конечными.
- Маски должны содержать только 0/1 (проверка с допуском не больше `1e-6`).
- Invalid signal positions должны быть нулевыми после preprocessing и после нормализации.
- Cache tensor хранится на CPU; перенос на CPU/CUDA device происходит явно на границе обучения/inference. Внутренние вычисления не меняют смысл layout.

Этот контракт относится к текущему reconstructed feature layout. Если официальный preprocessing задаёт иные details, расхождение сначала фиксируется parity audit, а не исправляется молча.

### Labels и sample identity

- Current competition labels: `torch.int64 [N]`, диапазон `0..6`; historical six-class EXP-001–013 use their archived `0..5` mapping.
- Current mapping задаётся явно для одного Pack: `Pack::air`, `Pack::Analyte_1` … `Pack::Analyte_6`, в canonical order. Нельзя объединять семантику классов между Pack.
- `sample_id` идентифицирует одну paired measurement unit. Дата извлекается/проверяется по metadata, а не из временных строк сырых сигналов во время обучения.
- A и B имеют один `sample_id`. В source-side validation они остаются одной measurement unit и идут в один fold. В paired transfer evaluation тот же `sample_id` намеренно относится к source TRAIN (один sensor file) и target TEST (другой sensor file); для этого сценария используется отдельный `PairedTransferPlan`, а не disjoint `FoldPlan`.
- Fold plan содержит Pack, fold id, test date, sample ids и роли TRAIN/TEST. Проверяются дубликаты, пересечение TRAIN/TEST, один Pack и одна TEST date на fold, соответствие даты sample_id и наличие всех 7 классов в текущем конкурсном source-side протоколе.

### Model / training / inference

- Model input: `float32 [N, 36, 100]` одного сенсора.
- Current competition model logits: `float32 [N, 7]` (historical six-class checkpoints are incompatible).
- Class labels: `int64 [N]`.
- Inference API принимает ровно один готовый tensor сенсора. Он не требует paired measurement второго сенсора.
- Current model: MLPClassifier in src/torch_native/model.py, fixed MLP 3600 → 128 → 64 → 7, GELU and default dropout 0.20. Its width derives from the seven-class shared contract; synthetic tests include an AdamW/CrossEntropy update. Historical PT-005B was six-class.
- predict_classes(model, features) accepts exactly one validated single-sensor batch, does not take labels or a paired sensor, checks model/input device, runs in eval/inference mode and restores the caller's prior train/eval state.
- The model does not fit or apply normalization and does not preprocess raw signals. Callers must fit fit_normalizer() on source TRAIN only, then pass the normalized sensor tensor. Class mapping remains external and Pack-scoped.
- Class weights вычисляются по source TRAIN. Inner validation используется только для выбора заранее заданной конфигурации/epoch. Outer TEST — только для независимой оценки.

## 5. Хранение данных без чтения target TRAIN

### Важное архитектурное решение

**Не хранить A и B в одном новом `.pt` archive.** При `torch.load()` парного словаря обе сенсорные tensor-переменные попадут в память, даже если вызывающий код попросил только одну. Это усложняет доказательство, что target TRAIN не читался.

Новый feature cache должен хранить сенсоры раздельно, например:

```text
data/processed/torch_native/
    feature_manifest.csv
    cache/
        <sample_id>__A.pt
        <sample_id>__B.pt
```

Manifest остаётся metadata-only CSV, читается `csv.DictReader` и содержит относительные `feature_file_A`/`feature_file_B`, `sample_id`, `pack`, `class_label`, `measurement_date`, статус и версию preprocessing/schema.

Каждый sensor-specific `.pt` содержит только:
- `schema_version`;
- `sample_id`;
- `sensor` (`A` или `B`);
- `features` — CPU tensor `float32 [36,100]`;
- `preprocessing_version` / identifier.

Точные имена полей и version number закрепить при реализации IO. Для загрузки использовать CPU map-location и безопасный режим загрузки PyTorch, поддерживаемый закреплённой версией; загружать только доверенные файлы собственного cache.

### Реализованный sensor-isolated IO contract (PT-003)

Feature manifest содержит следующие обязательные колонки:

`sample_id, pack, class_label, measurement_date, feature_file_A, feature_file_B, preprocessing_version, status`.

- CSV читается/пишется через Python Standard Library; UTF-8 with BOM is supported.
- `feature_file_A` и `feature_file_B` — разные относительные POSIX-пути внутри cache root.
- Файловое имя генерируется из SHA-256 от `sample_id` и суффикса сенсора: `cache/<hash>__A.pt` и `cache/<hash>__B.pt`.
- Status допускает `ok` и `cached`; sample_id и все пути уникальны.
- Пути абсолютного вида, с drive prefix, backslash или `..` отклоняются; разрешённый путь после resolve обязан оставаться внутри cache root.
- Manifest и tensor files записываются через временный файл и atomic replace; overwrite по умолчанию запрещён.

Один `.pt` payload имеет **ровно** следующие ключи:

```python
{
    "schema_version": 1,
    "sample_id": "<stable measurement id>",
    "sensor": "A",  # or "B"
    "preprocessing_version": "<explicit version>",
    "features": torch.float32 CPU tensor [36, 100],
}
```

Загрузка использует `torch.load(map_location="cpu", weights_only=True)`, проверяет schema/sample/sensor/preprocessing version и затем валидирует tensor contract. API `load_sensor_from_manifest(root, row, sensor)` выбирает и открывает только один файл. Загрузка A не проверяет наличие, не делает stat и не открывает файл B. Это позволяет соблюдать source-only feature access на уровне IO.

Реализация находится в `src/torch_native/io.py`; тесты — `tests/torch_native/test_io.py`. Этот IO слой принимает уже сформированные tensors и **не запускает preprocessing**.

### Изоляция TRAIN / TEST

- Реализованный folds.py формирует TRAIN и TEST IDs без чтения каких-либо .pt sensor tensors.
- Для A→B загружаются A TRAIN; файл B TRAIN не открывается вообще. Для B→A — симметрично.
- Target sensor features открываются только для TEST inference в соответствующем направлении.
- Source sensor TEST можно читать только для отдельного same-sensor diagnostic control.
- Test labels должны использоваться только evaluator-ом после фиксации предсказаний; не передавать их в normalizer, selector, tuning или model fit.
- Это более строгая реализация правил проекта. Она не заменяет официальное подтверждение target-data policy.

### MLP model contract (PT-005B)

- src/torch_native/model.py реализует MLPClassifier: Flatten(3600) → Linear(128) → GELU → Dropout(0.20) → Linear(64) → GELU → Dropout(0.20) → Linear(7). Архитектура повторяет shape/topology EXP-012, но модуль не импортирует исторический script.
- Dropout принимает только конечное число в диапазоне [0, 1); базовая конфигурация фиксирована на 0.20, расширенного hyperparameter grid нет.
- forward(features) валидирует float32 [N,36,100] и маски через общий contract; выдаёт конечные logits [N,7].
- predict_classes(model, features) получает только один sensor batch. Он проверяет общий device, включает eval/inference mode на время предсказания и восстанавливает исходное состояние модели.
- Модель не выполняет preprocessing или нормализацию; fit/apply нормализатора остаётся обязанностью вызывающего training/inference code. Class mapping хранится отдельно и всегда Pack-scoped.
- Synthetic tests проверяют logits, shape/mask/dropout rejection, optimizer step с finite gradients, повторяемую инициализацию и CUDA forward/backward/inference. Эти проверки подтверждают программный контракт, не transfer quality и не official preprocessing parity.
- PT-005B model module itself does not include training orchestration. PT-005C1 adds a one-run source-only training loop and optional inner-validation early stopping; PT-005C2 adds the safe inference checkpoint format. Outer-fold/inner-date orchestration, dataset integration and CLI are still not implemented.
### Source-only training loop (PT-005C1)

- Public API: train_source_model(source_train_features, source_train_labels, *, pack, class_order, sensor, preprocessing_version, config, validation_features, validation_labels, device). The API deliberately has no outer TEST/target arguments.
- TrainingConfig fixes one run's max_epochs, batch_size, AdamW learning_rate/weight_decay, dropout, patience, min_delta and seed; every field is validated before training.
- All seven current competition classes (air + six analytes) must occur in source TRAIN. The Pack-scoped class_order must use the canonical seven-label order.
- Normalizer fit is performed only on source_train_features. Optional inner validation is transformed by the fitted source state; it never contributes to normalizer statistics.
- Inverse-frequency class weights are calculated from source_train_labels using PyTorch equality and integer reductions, not NumPy or bincount.
- A dedicated seeded CPU torch.Generator controls minibatch permutation. Model initialization and dropout use the configured torch seed. Exact repeatability is asserted for repeated CPU runs in one fixed environment.
- Optional validation computes seven-class Balanced Accuracy only for early stopping/best-epoch selection. Validation must contain all seven classes. With no validation, exactly max_epochs are executed and no early stopping occurs.
- TrainingResult returns the model in eval mode, source-TRAIN NormalizerState, Pack/sensor/preprocessing identity, config, epoch records and best epoch. It does not serialize files or read a dataset.
- 11 synthetic tests cover fixed-epoch fit, validation-only early stopping, source-only normalization, class/Pack contracts, same-seed repeatability, prediction and invalid settings. Local user test results are pending.
- This is one-fold training infrastructure, not an outer-fold runner. Checkpoint safe-save/load, inner-date-fold orchestration and CLI remain separate follow-up tasks.

### Safe inference checkpoint (PT-005C2)

- Public API: `save_training_checkpoint(path, result, overwrite=False)` and `load_training_checkpoint(path, expected_pack, expected_class_order, expected_sensor, expected_preprocessing_version, device='cpu')`.
- Checkpoint schema v2 stores only dense CPU tensors and primitive Python values in a plain dictionary: MLP state_dict, NormalizerState tensors, explicit model architecture ID, Pack/class/sensor/preprocessing identity, TrainingConfig, aggregate epoch history and best epoch.
- No custom model/dataclass objects, optimizer instances, NumPy arrays, raw measurements, sample-level predictions/features or labels are serialized.
- Load always calls `torch.load(path, map_location='cpu', weights_only=True)`; exact top-level/metadata/state keys, supported architecture ID and model/normalizer tensor layout, shape, dtype, device and finiteness are checked before reconstruction.
- Caller must explicitly match Pack, exact class order, sensor A/B and preprocessing_version. Any mismatch rejects the checkpoint.
- Model and normalizer are moved to the explicitly requested device after validation; model is returned in eval mode.
- Save writes a temporary file in the destination directory and atomically replaces the target. Existing file overwrite is prohibited by default.
- This is an inference artifact, not a resumable training snapshot: optimizer state is deliberately absent. Checkpoint stores only aggregate epoch history.
- 13 synthetic tests cover round-trip predictions/state, direct weights_only load, validation-history round-trip, overwrite policy, identity mismatch, schema/payload/tensor corruption and CUDA round-trip. User confirmed py_compile and 81/81 total focused tests OK, including all 5 CUDA-specific tests.


### Fold dataset and single-fold transfer inference (PT-005D)

- io.py now provides load_sensor_by_reference(feature_root, expected_sample_id, relative_path, expected_sensor, expected_preprocessing_version). It performs safe relative-path resolution and tensor payload validation without requiring access to the full manifest row or its label.
- dataset.py exposes two distinct data structures: SourceTrainBatch(sample_ids, class_labels, features, labels) and TargetTestBatch(sample_ids, features). The target structure has no label field by design.
- Source labels are encoded only from the aligned FoldPlan.train_class_labels; source feature loading accesses only the selected source sensor path for train_sample_ids.
- Target loading accesses only test_sample_ids and the selected target sensor path. The dataset loader does not access manifest class_label values or the opposite-sensor path. It validates Pack/date/status/preprocessing identity before opening the selected file.
- inference.py exposes run_transfer_inference(): load source TRAIN → fit train_source_model() → load target TEST → apply the source-TRAIN normalizer → call single-sensor predict_classes(). It does not accept target labels, target TRAIN features, validation labels or paired target sensor tensors.
- The runner requires distinct sensors, so it is limited to transfer directions A→B and B→A. Same-sensor diagnostics are outside this helper.
- Synthetic tests use a Mapping guard that raises on any manifest class_label access and intentionally omit source TEST and target TRAIN tensor files. A→B, B→A, preprocessing mismatch, label-free target batches, path safety and CUDA inference are covered.
- This is a one-fold integration helper only. Inner-date validation/tuning, outer-fold orchestration, TEST metric evaluation and CLI remain follow-up work. No real MOX data or feature cache was loaded.



### Fold-plan loader (PT-005A)

Реализация находится в src/torch_native/folds.py; публичный API — read_fold_assignments(path, feature_manifest_rows), результат — неизменяемый FoldPlan.

- CSV parser сверяет fold_id, Pack, test_date, sample_id и split с measurement_date из feature metadata.
- Проверяет повторные sample IDs внутри fold, одинаковый sample cohort во всех folds Pack и ровно одно TEST-появление каждого sample в полном date-blocked наборе.
- В каждой TRAIN части текущего source-date validation протокола должны присутствовать все семь canonical Pack-scoped class_label; TRAIN labels также сверяются с feature manifest. Исторический six-class fold config сохранён отдельно. После перехода на 7 классов эти тесты ждут локальной повторной проверки.
- FoldPlan содержит train_sample_ids, train_class_labels и test_sample_ids. В нём нет поля для test_class_labels; значение class_label из строки TEST намеренно игнорируется.
- Loader работает только с metadata rows и CSV. Он не вызывает load_sensor_tensor/load_sensor_from_manifest и не читает ни source, ни target .pt files.
- 12 synthetic tests покрывают корректный round-trip, отсутствие TEST labels в API, duplicate/unknown IDs, Pack/date/role mismatch, неполный cohort и неполное покрытие классов TRAIN. Результат локальной проверки пользователя пока ожидается.

## 6. Численные алгоритмы, которые нужно сохранить при переносе

### Normalization (первая очередь PT-002)

Сохранить поведение EXP-012:
- fit только на source TRAIN текущего fold;
- для каждого из 34 signal rows брать значения только в valid grid positions своей фазы;
- mean и population standard deviation (`ddof=0`) вычислять в `torch.float64`, затем сохранять statistics как `torch.float32 [36]`;
- строки масок 17/35 не стандартизовать; в state для них оставить mean=0, scale=1;
- если std не finite или `<= 1e-8`, использовать scale=1;
- при apply нормализовать только signal rows, invalid positions занулять, mask rows сохранять неизменными;
- apply не переоценивает statistics и не мутирует input.

### Metrics (первая очередь PT-002)

Сохранить определение EXP-012:
- confusion matrix: строки = true class, столбцы = predicted class;
- `C × C` integer counts, где C задан явно; в текущей конкурсной задаче C=7, в исторических шести-классовых EXP — C=6;
- class recall = diagonal / true support; Balanced Accuracy = mean class recall;
- class precision = diagonal / predicted support; при нулевом predicted support precision этого класса = 0;
- macro precision = mean class precision;
- в основном семиклассовом evaluation true support каждого класса должен быть положительным; иначе evaluation должен вернуть явную ошибку/flag, а не молча менять число классов.

Реализация: построить вектор bin indices `0..C*C-1`, сравнить его с `y_true * C + y_pred` через broadcasting и выполнить integer `sum(dim=0)`, затем reshape `[C,C]`. Аналогично считать поддержку классов через equality matrix. Не использовать CUDA `torch.bincount` в deterministic mode. Внешний отчёт может переводить финальные scalar/tensor values в Python primitives для `csv`/`json`; никаких NumPy conversions.

### Top-2 feature selector

Не включать в первый финальный baseline. EXP-013 на тех же 12 folds не улучшил EXP-012: mean transfer BA изменился с 0.2124 до 0.2110 в A→B и с 0.2100 до 0.2078 в B→A. Если selector понадобится для отдельной гипотезы, все medians/quantiles/ranking/apply операции реализовать на PyTorch и проверять source-TRAIN-only scope.

## 7. Matrix проверок

| Модуль | Unit / regression tests | Негативные и граничные случаи |
|---|---|---|
| `contracts.py` | rank/shape/dtype, finite values, binary mask rows, correct row layout, pack-scoped label mapping | пустой batch, неверный размер, NaN/Inf, mask=0.5, label вне 0..6, unknown class, неправильный device/dtype |
| `normalization.py` | source-only mean/std; valid-mask-only fit; apply to separate tensor; masks unchanged; invalid positions zero | empty TRAIN, no valid points in phase/channel, constant channel, non-finite input, zero/negative scale, input not mutated |
| `metrics.py` | known confusion matrix; row/column orientation; BA, macro precision/recall; output totals | shape mismatch, empty labels, out-of-range class, missing true class, class never predicted |
| `folds.py` / `paired_transfer.py` | source date FoldPlan; paired ID alignment; source-only TRAIN; target TEST loaded only after fit; seven-class coverage; label-free inference; post-prediction evaluator | duplicate/unknown IDs, wrong Pack/date/sensor, missing class, same-sensor transfer, target-label access, missing selected sensor file |
| `model.py` | single-sensor [N,36,100] forward; finite [N,7] logits; one-step synthetic optimizer update; inference mode restoration; deterministic initialization; CPU/CUDA smoke | invalid shape/masks/dropout, invalid logits, wrong device for inference |
| `training.py` | source-only normalizer/class weights; finite epoch loss/gradients; fixed epoch mode; inner-validation BA early stopping; seeded same-device repeatability; single-sensor prediction | missing TRAIN/validation class, Pack/class mismatch, unpaired validation arguments, invalid config, malformed feature tensors |
| `checkpoint.py` | safe weights_only round-trip; model/normalizer restoration; Pack/class/sensor/preprocessing identity gate; atomic save; CPU/CUDA restore | wrong task identity, schema/keys/state corruption, invalid normalizer/history, overwrite denied |
| `io.py` / `dataset.py` | sensor-specific .pt round trip; label-free reference loading; FoldPlan-aligned source TRAIN labels; selected-sensor source TRAIN and target TEST batches | unsafe path, missing file/key, wrong sensor/sample id, schema mismatch, corrupted tensor, manifest class_label access, target TRAIN/source TEST file access |
| `preprocessing/*` | sweep order, direction/run boundaries, filter golden vectors, interpolation reference points, conductance, compensation and masks | missing segments, tied runs, non-monotonic temperature, insufficient grid support, missing/invalid resistance, edge behaviour |
| `inference.py` / `paired_transfer.py` | legacy date-fold runner and paired zero-shot runner; A→B/B→A; target files loaded after source fit; post-prediction paired evaluator; CPU/CUDA output | same-sensor control, target-label access, wrong pair identity, target data before fit, wrong schema/preprocessing |
| dependency guard | AST scan only allowlisted imports in final modules; reject banned module imports and NumPy bridges | aliased imports, from-imports, dynamic direct calls if detectable |

### Дополнительные правила тестов

- Новые tests используют только Python Standard Library `unittest` и PyTorch.
- Синтетические unit tests не требуют raw dataset, NPZ cache, network, GPU или сторонних численных пакетов.
- Golden vectors для filter/interpolation должны быть получены из оригинального организаторского implementation или documented parity run. Пока эталон отсутствует, эти tests не могут заявлять official parity.
- Для CPU/CUDA проверить согласованный numerical tolerance, но не обещать bitwise equality между устройствами без фактического подтверждения.
- Отдельный AST/dependency test должен проверять и новые runtime modules, и final entrypoints, а не исторические experiment files.

## 8. Что можно реализовывать до ответа организаторов

**Можно сейчас:**
- tensor contracts and validators;
- source-TRAIN-only normalization;
- confusion matrix / Balanced Accuracy / macro metrics;
- Pack-scoped label encoding;
- fold-plan validation;
- reproducibility utilities;
- sensor-specific `.pt` IO и synthetic tests;
- MLP train/inference scaffold на synthetic tensors.

**Нельзя считать окончательно реализованным без official preprocessing reference/parity:**
- полный raw CSV interpretation;
- выбор/порядок сегментов, разрешение неоднозначных случаев;
- temperature filtering details;
- cubic interpolation edge behaviour;
- compensation sign and exact validity-mask logic;
- утверждение, что новый feature cache совпадает с official baseline.

Все предварительные реализации preprocessing должны иметь отдельный статус `provisional / parity not established` и не подменять текущий baseline.

## 9. Критерий готовности PT-001

PT-001 закрывается, когда:
1. dependency map подтверждена по фактическим исходникам;
2. tensor, label, fold, metric и model contracts зафиксированы;
3. выбран sensor-isolated cache format, не провоцирующий загрузку target TRAIN;
4. сформирована test matrix;
5. зафиксировано, что можно реализовывать до официального preprocessing reference.

PT-001 завершён этой спецификацией. Код, старый cache, requirements и результаты экспериментов не изменялись.
