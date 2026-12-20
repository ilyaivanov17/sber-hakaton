# PT-004 — спецификация validity masks и пустых MOX-каналов

**Дата:** 19.12.2026  
**Этап:** P2.2 — feature-level missing/validity contract  
**Статус:** семантика масок зафиксирована как проектный контракт; 20.12.2026 реализованы явно конфигурируемые fill/clip variants, sidecar cache, mask-aware loader, нормализация/модель/обучение/inference с `M_feature`, eligibility `no_feature_support` и Pack-specific gap config (см. раздел 11); official policies, full cache/training и official parity остаются открытыми.
**Связанные документы:** [decision register](PT004_PREPROCESSING_DECISION_REGISTER.md), [organizer clarifications](ORGANIZER_CLARIFICATIONS_2026-12-18.md), [competition mission](COMPETITION_MISSION.md).

## 1. Зачем разделяются маски

Одна булева маска не может одновременно отвечать на три разных вопроса:

1. Было ли для канала прочитано конечное числовое сопротивление?
2. Попало ли это сопротивление в допустимый ADC-диапазон?
3. Можно ли использовать конкретное значение канала на конкретной точке конечной температурной сетки после segmentation, interpolation и compensation?

В документах и коде эти понятия ранее назывались общим словом «validity». Ниже каждому уровню назначена собственная семантика. Маски не являются target labels и не должны зависеть от класса измерения.

## 2. Канонический порядок и размерности

- Канонический набор сенсорных каналов: `R1, R2, …, R17`.
- Порядок channel index неизменен во всех stages и одинаков для sensor A и sensor B.
- Число температурных grid points: 100.
- Направления sweep: cooling и heating.
- В текущем feature tensor сохраняется документированный layout `X: float32 [36, 100]`: 17 signal rows + одна общая temperature-support mask row для cooling, затем 17 signal rows + одна такая же mask row для heating.
- Отдельная поканальная маска конечных признаков имеет размер `M_feature: bool [2, 17, 100]`, где оси — (cooling/heating, R-channel, temperature grid).
- Маски на raw timestamp-level имеют размер `[N, 17]`, где N — число unique Timestamp groups конкретного measurement.

## 3. Уровень raw resistance: три независимых понятия

### 3.1. Observed numeric mask

`M_observed[n,c]` истинна тогда и только тогда, когда parser получил конечное числовое значение сопротивления для timestamp n и канала c.

- Включает конечные числовые значения как внутри, так и вне ADC-диапазона.
- Не включает отсутствующее поле/пустой token и значения, которые не удалось разобрать в конечное число.
- Не заменяет `ResistanceStatus`: состояния MISSING и INVALID должны оставаться различимыми.
- В текущем `NumericTimestampRecord` отдельного поля observed mask нет; оно может быть выведено из `resistance_ohm is not None` или статуса VALID/BELOW_ADC_MIN/ABOVE_ADC_MAX.

### 3.2. ADC in-range mask

`M_adc[n,c]` истинна только при конечном числовом сопротивлении в закрытом диапазоне:

`1.0 Ω ≤ R[n,c] ≤ 10,400,000.0 Ω`.

Это ровно семантика текущего `resistance_valid_mask`: она означает **ADC in-range**, а не общую пригодность признака. Значения на обеих границах диапазона считаются in-range.

### 3.3. Out-of-range diagnostic mask и status

`M_out_of_range = M_observed AND NOT M_adc`.

Маска помечает конечные значения ниже ADC minimum или выше ADC maximum. Исходное числовое значение сохраняется до применения явно выбранной feature policy.

`ResistanceStatus` остаётся источником различения:
- `VALID` — конечное значение внутри диапазона;
- `MISSING` — отсутствует значение или используется один из зарегистрированных missing tokens;
- `INVALID` — непарсящееся или не конечное числовое значение;
- `BELOW_ADC_MIN` — конечное значение ниже нижней границы;
- `ABOVE_ADC_MAX` — конечное значение выше верхней границы.

Observed mask не следует определять как «CSV cell не пустая»: текстовый мусор не является числовым наблюдением. Статус INVALID сохраняет причину, по которой непустая ячейка не стала observed numeric value.

## 4. Уровень температурной сетки: общая и поканальная маски

### 4.1. Shared temperature-support mask

`M_temperature[d,j]` — общая маска покрытия температурной сетки для направления sweep d и grid index j.

- Размер: `[2, 100]`.
- В текущем `[36,100]` tensor это строки 17 и 35 (с нулевой индексацией: 17 и 35).
- Для compensated block она формируется пересечением температурного покрытия всех трёх фазовых curves, участвующих в компенсации.
- Она зависит от температурной поддержки сегментов, а не от наличия конкретного R-канала.
- Её нельзя трактовать как утверждение, что все 17 сопротивлений валидны в данной точке.

Это уточняет уже реализованный смысл `features.py`: маска `CompensatedBlock.mask` — общая маска пересечения переданных phase/sweep masks.

### 4.2. Per-channel feature-usable mask

`M_feature[d,c,j]` отвечает на отдельный вопрос: пригоден ли компенсированный сигнал канала c для направления d на температурной точке j.

Маска истинна только если одновременно выполнены условия:

1. Точка входит в общую `M_temperature[d,j]`.
2. Для каждого из трёх phase inputs, участвующих в compensation, канал имеет достаточную поддержку из принятых числовых измерений.
3. После применения явно выбранных ADC, missing/invalid и monotonicity policies для каждой phase curve остаётся не менее `interpolation_min_points` разных температурных точек; текущая документированная величина — 4.
4. Целевая температура находится внутри фактически поддержанного интервала данной channel/phase curve; экстраполяция за границу не считается usable.
5. Интерполяция и итоговая компенсация дают конечное числовое значение.

Иными словами, для каждого канала и grid point итоговая поканальная маска — пересечение поддержки канала во всех фазовых кривых, участвующих в компенсации, и общей temperature-support mask.

Missing/invalid запись в одной точке не делает автоматически непригодным всё измерение или весь канал: оставшиеся точки могут обеспечить достаточную поддержку. Если поддержки недостаточно, соответствующие grid points получают `false`. Полностью отсутствующий канал имеет `false` по всей своей поканальной маске.

**Зависимость от открытых policies:** конкретное решение о том, допустимо ли клиповать out-of-range значение перед использованием или исключать его, остаётся отдельной политикой пункта 9 decision register. `M_feature` вычисляется по фактически принятому и fingerprinted правилу; маска не должна скрывать, было ли значение clipped. Правило interpolation domain и monotonicity также должно быть заполнено до генерации production mask.

## 5. Пустые каналы и сохранение измерения

Организаторы подтвердили, что пустые каналы нормальны, если чувствительное вещество нанесено не на все дорожки. Следствия проекта:

- Отсутствие одного или нескольких R-каналов само по себе **не является причиной отбросить measurement**.
- Полностью пустой канал сохраняет свою позицию в каноническом порядке R1–R17; его `M_observed`, `M_adc` и `M_feature` будут all-false для соответствующего набора данных.
- Частично пустой канал обрабатывается поканально; валидность других каналов не меняет.
- Нельзя заполнять отсутствующие каналы нулевым сопротивлением, копировать соседний канал или восстанавливать значения из другого сенсора.
- Нельзя автоматически сдвигать номера каналов, чтобы уплотнить список активных дорожек.
- Любой будущий Pack-specific subset должен быть заранее задан в versioned config, содержать одинаковые channel IDs и порядок для A/B и быть закреплён до evaluation. Нельзя выбирать разные каналы для A и B или подбирать список по target TEST performance/statistics.

### Наблюдения из dataset audit

В полном аудите:
- 11 каналов `R3–R10` и `R13–R15` полностью пусты во всех принятых CSV;
- активность каналов различается по Pack; ранее зафиксированные кандидаты по наблюдаемым данным: Pack_1 — R1, R2, R11, R12, R16, R17; Pack_2/3 — R1, R2, R11, R12; Pack_4 — R1, R2;
- все 13,855,216 numeric timestamp groups имеют хотя бы один missing R-cell; всего missing R-cells — 200,027,089;
- 3,279,804 groups имеют хотя бы один out-of-range value; out-of-range R-cells — 4,869,891.

Эти списки — описание наблюдаемой доступности в текущем dataset audit, **не** утверждённая карта активных каналов отдельно для каждого сенсора и не готовый channel-selection config. Перед выбором subset требуется подтвердить channel identity/availability A↔B без подбора по target measurements.

## 6. Как маски должны сопровождать feature tensor

Проект сохраняет два различных представления:

**Совместимый signal tensor**
- `X: float32 [36,100]` остаётся в существующем порядке и с двумя shared temperature-support rows.
- Shared mask rows 17 и 35 не переопределяются как per-channel validity.

**Поканальная mask sidecar**
- `M_feature: bool [2,17,100]` хранится рядом с X в feature record/cache.
- Эта маска обязательна для audit и доступна model input path: 20.12.2026 `dataset`/`paired_transfer` loaders возвращают `feature_masks`, `normalization` использует её для fit/apply, `training`/`inference` передают её в mask-aware `MLPClassifier`; legacy X-only путь сохранён для старых вызовов/checkpoint.
- Если `M_feature[d,c,j] = false`, signal value в соответствующей позиции X должен иметь детерминированный finite sentinel (предлагаемый форматный sentinel — 0.0), а истинное значение sentinel определяется только вместе с маской. Ноль не считается измерением нулевого сопротивления или нулевой проводимости.
- Модель должна получать маску отдельно от X либо использовать эквивалентный mask-aware input operation. Нельзя считать, что одна shared row в X сообщает поканальные пропуски.

**Важно:** это проектное предложение интерфейса feature record. 20.12.2026 оно реализовано как local cache contract: `X` остаётся в прежнем schema/format, `M_feature` пишется отдельным `cache_masks/..._mask.pt` sidecar, `load_sensor_feature_record` возвращает пару `(X, M_feature)`, а ML path потребляет маску end-to-end (см. раздел 11). Full cache/training на реальном датасете не запускались; mask-aware модель — проектная реализация, не official parity.

## 7. Что остаётся UNKNOWN

Эта спецификация не выбирает за организаторов/первичный pipeline:
- fill/imputation policy для MISSING и INVALID;
- clip vs reject/exclude policy для finite out-of-range resistance;
- interpolation domain (resistance или conductance) и monotonicity policy;
- exact handling of a channel that has fewer than four valid points;
- окончательное правило выбора Pack-specific channel subset и подтверждение одинаковой физической карты A/B;
- официальную финальную совместимость mask-aware модели с конкурсным input contract (проектная реализация добавляет flattened `M_feature` к flattened X; это не подтверждено организаторами).

Пока эти значения не подтверждены организатором/первоисточником, production preprocessing и official parity остаются незакрытыми. 20.12.2026 добавлены явно именованные configurable variants и provisional config; они входят в pipeline fingerprint и cache identity, но не объявляются official. Нельзя запускать full cache или 7-class training, пока provisional policies не reviewed; smoke-прогон и повторяемость описаны в разделе 11 и в work plan.

## 8. Required tests before implementation acceptance

1. Полностью пустой канал: три raw masks all-false, feature mask all-false; measurement остаётся в numeric inventory.
2. Частично пропущенный канал: missing points не сдвигают channel index; другие каналы не затрагиваются.
3. INVALID token и MISSING token имеют разные statuses, но оба не являются observed finite numeric values.
4. Finite values ниже/выше ADC limits: observed=true, ADC-in-range=false, out-of-range=true; raw numbers не теряются.
5. Значения ровно 1.0 Ω и 10,400,000.0 Ω считаются in-range.
6. Точка за пределом temperature support: shared mask=false и feature mask=false, без extrapolation.
7. Не менее четырёх допустимых distinct-temperature points: interpolation eligibility проверяется; меньше четырёх — false/error согласно отдельно выбранной short-support policy.
8. Channel with support in only one/two of three compensation phase curves: compensated feature mask false для этого канала.
9. Один общий temperature mask и разные channel masks: проверить, что форма X остаётся [36,100], sidecar имеет [2,17,100] и маски не подменяют друг друга.
10. A/B channel order equality, no target-statistic-based channel selection, no cross-sensor imputation.
11. Все emitted numeric values finite; masked-out placeholders детерминированы и согласованы с sidecar.
12. Feature fingerprint меняется при изменении любой mask/fill/channel-selection policy.

## 9. Граница готовности P2.2

**Документационная часть P2.2:** зафиксированы определения observed, ADC in-range, out-of-range, shared temperature-support и per-channel feature-usable masks; определено поведение пустых каналов и требование к одинаковому A/B channel order.

**Инженерная часть P2.2 (обновление 20.12.2026):** реализованы shared/per-channel masks, configurable missing/out-of-range policies, mask sidecar cache, deterministic zero sentinel, mask-aware loader, mask-aware normalizer/model/training/inference, eligibility `no_feature_support` и Pack-specific gap config; synthetic regression tests и bounded real-data smoke выполнены. Остаются: официальное подтверждение fill/clip/production policies, официальная совместимость mask-aware architecture с конкурсным input contract, full cache/training и official preprocessing parity.

## 10. Implementation update — 20.12.2026 (provisional)

- **Код:** `pipeline.py` (raw-grouped→feature), `cache_builder.py` (paired manifest→cache), `scripts/build_torch_cache.py` (CLI), `configs/pt004_provisional_pipeline.json`, `io.py` (mask sidecar save/load + mask-aware record loader), `contracts.py` (`M_feature` contract).
- **Реализованные policy variants:** `missing_resistance_policy ∈ {exclude_points, fill_adc_max}`, `out_of_range_policy ∈ {exclude_points, clip}`; `filter_application`, `filter_edge_policy`, `short_filter_policy`, `filter_min_samples`, `interpolation_domain`, `monotonicity_policy`, `compensation_direction`, `csv_repair_policy`, `sweep_tie_break_policy` остаются явными полями `PreprocessingSpec`; `max_timestamp_gap_ms` (scalar или явный Pack→cutoff map) обязателен на уровне pipeline config; map резолвится per-Pack и unknown Pack fail closed.
- **Provisional config (не official):** `reject_malformed`; `zero_phase_filtfilt`/`steady_state`/`skip`/`min=6`; фильтр применяется к выбранному directional sweep в исходном Timestamp порядке; grid 168–395 °C/100; `resistance` + not-a-knot; `drop_non_increasing`; `air_minus_cycle2`; `missing=exclude_points`; `out_of_range=clip`; Pack-specific gap map `Pack_1–3=1000 ms, Pack_4=500 ms`; sentinel `0.0`. Все значения входят в SHA-256 pipeline fingerprint; полный fingerprint пишется в `cache_metadata.json`, per-Pack resolved identities — в `preprocessing_version` manifest и metadata.
- **Семантика `M_feature` в реализации:** true только при shared temperature support, поддержке канала во всех трёх phase curves, ≥4 принятых точках на channel/phase, целевом grid point внутри accepted support interval каждой phase и конечных interpolation/compensation значениях; иначе X-значение равно `0.0`. Полностью пустой канал остаётся all-false и не сдвигает R1–R17. `fill_adc_max` считает synthetic fills принятыми только для частично наблюдаемого канала; полностью пустой канал всё равно false. `clip` считает clipped out-of-range значения принятыми в support. Это явно записанные provisional variants, не официальные правила.
- **Cache contract:** `X float32 [36,100]` в прежнем feature schema; `M_feature bool [2,17,100]` в `cache_masks/`; `feature_manifest.csv` содержит только classification-eligible пары; `feature_ineligible_manifest.csv` содержит технически обработанные пары со статусом `no_feature_support`; `feature_mask_manifest.csv` и `cache_metadata.json` несут mask paths, policy config, per-Pack gap/versions, fingerprint и counts. `load_sensor_feature_record` не открывает артефакты противоположного сенсора и по умолчанию отвергает no-support. Labels используются только как manifest metadata; target statistics для preprocessing/feature selection не применяются.
- **Проверки (актуально на 20.12.2026, после PT-004G):** `py_compile` новых/изменённых файлов — exit 0; новый focused suite `test_mask_aware_pipeline.py` (6 tests) и `test_feature_eligibility_and_gap.py` (5 tests); обновлены inference/paired/feature-pipeline tests; полный `tests\\torch_native` — **263/263 OK (16.733 s)**; bounded real smoke на 4 Pack × A/B (8 файлов): 8/8 sensor technical `feature_ready`, 3 eligible pairs + 1 `no_feature_support` pair. Детали — раздел 11, [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md), [PROJECT_STATUS.md](PROJECT_STATUS.md). Full cache/training не запускались; official parity не заявлена.

## 11. PT-004G code review fixes — mask-aware ML path, eligibility, Pack-specific gap (20.12.2026)

- **M_feature через ML path:** `dataset.load_source_train_batch`/`load_target_test_batch` и paired loaders возвращают `feature_masks [N,2,17,100]`; `normalization.fit_normalizer`/`apply_normalizer` принимают optional `feature_mask`; статистики игнорируют sentinel zeros, а apply сохраняет `0.0` в mask-false позициях; `training.train_source_model` принимает `feature_mask`/`validation_feature_mask`, валидирует support и строит mask-aware модель; `run_transfer_inference`/`run_paired_transfer_inference` передают source/target masks раздельно. Strict zero-shot и sensor isolation не изменены: target masks загружаются только после fit, labels не читаются loader'ами.
- **Model/checkpoint:** legacy `MLPClassifier` остаётся 3600-input X-only; mask-aware вариант (`use_feature_mask=True`) добавляет flattened `M_feature` к flattened X (7000 input; architecture `mlp_7000_128_64_7_gelu`). Checkpoint schema 2 поддерживает обе архитектуры; старые X-only checkpoints загружаются без изменений.
- **Eligibility:** технический успех (`status=FEATURE_READY`) отделён от `classification_eligible = M_feature.any()`. Pipeline result имеет `has_feature_support`, `no_feature_support`, `eligibility_status`, `diagnostic_codes`; cache builder пишет no-support в diagnostics (`status=no_feature_support`, `technical_status=feature_ready`) и в `feature_ineligible_manifest.csv`, сохраняя X/mask artifacts для audit; main `feature_manifest.csv` содержит только eligible. Source/target/pair loaders и training отвергают no-support; paired plan пропускает `no_feature_support` rows.
- **Pack-specific gap:** main config задаёт `max_timestamp_gap_ms_by_pack = {Pack_1:1000, Pack_2:1000, Pack_3:1000, Pack_4:500}` и `gap_cutoff_policy=provisional_diagnostic_10x_cadence` (не official; из P1 diagnostic 10× audit). `FeaturePipelineConfig.resolve_for_pack` fail-closed для неизвестного Pack; cache builder резолвит gap per row, пишет per-Pack resolved versions в manifest/mask manifest/metadata; `cache_metadata.json` содержит `resolved_gap_cutoffs_ms` и `pack_preprocessing_versions`. Scalar config/`--max-timestamp-gap-ms` остаются явным all-Pack diagnostic override.
- **Smoke:** bounded real cache на 4 pairs (Pack_1–4 × A/B): all 8 sensors technical `feature_ready`; Pack_1–3 pairs eligible in `feature_manifest.csv`; Pack_4 pair in `feature_ineligible_manifest.csv` из-за A sensor `M_feature` all-false (shared support 0); gap cutoffs 1000/500 (Pack_4), per-Pack versions `6c55bad8…` (Pack_1–3) и `394fc1d7…` (Pack_4). Loader отверг ineligible row; audit load with `require_feature_support=False` подтвердил all-false mask. Full cache/training не запускались.

## 12. Sensor-level versus paired eligibility — PT-004H (20.12.2026)

Eligibility is evaluated at two distinct levels and must not be conflated:

- Sensor-level eligibility: one sensor's cached X and M_feature are technically ready and the mask has at least one true point. This record may be used for source-only training on that sensor even when the paired sensor is missing, technically invalid, or has no feature support.
- Pair-level eligibility: both synchronized sensors are technically ready and both have feature support. Only these records enter feature_manifest.csv and the paired zero-shot transfer plan.
- Sensor manifest: sensor_feature_manifest.csv has one record per technically ready sensor, with independent X/mask references and status ok or no_feature_support. It intentionally contains no class labels; source labels are reattached from the validated source plan (now `SourceTrainPlan` from full measurements/fold assignments; historical `FoldPlan` still supported).
- Source-only loading: the selected sensor's missing/no-support rows are skipped independently. The batch is rejected if the remaining source TRAIN records no longer cover all seven classes. The opposite sensor path is not consulted.
- Paired loading: the paired manifest remains restricted to jointly eligible pairs, preserving synchronized A/B TEST semantics.

The sensor-level manifest changes data availability only; it does not change any provisional interpolation, filtering, compensation, missing/out-of-range, or timestamp-gap policy. It does not establish organizer approval or official preprocessing parity.

## 13. Source-only workflow integration — PT-004H follow-up (20.12.2026)

- **Source TRAIN plan (`source_plan.py`):** `SourceTrainPlan` holds only source sample IDs and labels. Builders use the full measurement manifest and/or original fold assignments, never the paired `feature_manifest.csv`: full plan, leave-one-date-out plans, and fold-derived plans. Labels come from validated measurement rows (`run_type` + matching `class_label`) or fold TRAIN rows; sensor manifest stays label-free. All seven canonical classes are required at plan construction and again after sensor filtering.
- **Historical six-class folds:** only unassigned rows explicitly identified as eligible air controls (`run_type=air`, `excluded_reason=control_only_not_supervised_class`) are added to TRAIN by date. A sparse-exclusion reason removes the entire Pack/date (including any air control) from full/LODO/fold source plans; unknown/empty eligibility metadata fails closed; unassigned primary-eligible supervised non-air rows cause an incomplete-split error. `include_unassigned_by_date=False` keeps strict fold-only semantics and `excluded_dates` filters dates. Fold TEST class labels are never read for source plan construction.
- **Sensor-manifest loading:** `load_sensor_source_train_batch` accepts `SourceTrainPlan` or `FoldPlan`, loads only the chosen sensor, includes eligible unpaired source records, skips missing/`no_feature_support` rows, and fails closed if any of the seven classes disappears. Opposite sensor and target labels are untouched.
- **Target TEST:** remains strictly paired from `feature_manifest.csv`; optional `build_paired_transfer_plan(target_dates=...)` filters synchronized pairs to target dates and rejects missing/excluded dates. Unpaired sensor records never enter target plans or evaluation.
- **Workflow:** `run_source_only_paired_transfer_inference` (and source-only mode of `run_paired_transfer_inference`) fits on the sensor-manifest source plan and only then loads paired target features/masks; `evaluate_source_only_paired_transfer_result` scores against the paired target plan. Results expose `source_sample_ids` and `source_plan_id`. At base `933e0ba`, the user reported full suite **270/270 OK (18.709 s)**. Later review commits add real Pack_4 sparse-date/air-control eligibility checks, unknown/empty eligibility fail-closed tests, and exact fold/target-date validation. These later changes still require local Windows reruns. No preprocessing policy or historical experiment was changed; full cache/training was not run.

## 14. Pack_4 no_feature_support — support-loss stage audit (20.12.2026)

- `scripts/diagnose_pack4_support.py` audited the five Pack_4 records from smoke `7class_28` with `shared_support=[0,0]` (Analyte_1 A, Analyte_3 A, Analyte_4 A/B, Analyte_5 A). All five have `feature_ready=true`, three segments in `purge, analyte, air` order, valid cooling/heating sweeps in every phase, accepted R1/R2 points (100% valid raw resistance, no missing/out-of-range/ADC), and `kept_n == raw_group_count`; Butterworth/monotonicity do not remove points. Every phase individually has nonzero temperature grid support.
- Support disappears at the **common temperature mask** (`loss_stage=three_phase_temperature_intersection_empty`): `purge ∩ analyte ∩ air` is empty for both cooling and heating. Pairwise overlaps may exist, but no temperature is shared by all three phases. `Chip_T0_C` and `Chip_T1_C` show the same disjointness individually; max in-sweep timestamp gap is ≤100 ms vs 500 ms cutoff; current config fingerprint matches the smoke cache metadata, and an independent raw recompute reproduces the diagnostics.
- Successful Pack_4 controls (Analyte_1 B, Analyte_2 A/B, Analyte_6 A/B, air) and Pack_1 control have nonzero common windows. The five failures are therefore real Pack_4 measurement/temperature-program characteristics under the provisional no-extrapolation policy, not a preprocessing bug; no config/cache/data change is justified.
- Regression added in `tests/torch_native/test_feature_eligibility_and_gap.py` (`test_disjoint_phase_temperature_windows_yield_no_feature_support`); full `tests/torch_native` — **273/273 OK (37.941 s)**. Diagnostic report: `reports/pt004h_pack4_support_diagnosis_20261220.json` (local untracked).
