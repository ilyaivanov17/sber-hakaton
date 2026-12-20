# PT-004 — реестр решений по preprocessing

## Актуальный статус решений и блокировок (20.12.2026; runtime/code HEAD 539accb56fc8f307be5d3ec599839358eafa6099; documentation refresh based on branch HEAD 3b6c7e09ff9c395f2bf0375122848cb833ee1a79)

**PT-004H source-only workflow integration:** DONE. Пользователь сообщил py_compile success, focused source-only workflow **6/6 OK** и полный tests/torch_native **272/272 OK** на code HEAD 539accb56fc8f307be5d3ec599839358eafa6099. Это пользовательские Windows CMD результаты, не независимое исполнение ассистентом.

**Два параметра baseline определены официальными материалами и больше не являются вопросами организаторам:**
1. **Compensation direction:** конкурсное задание, стр. 3, и pipeline description §5 задают `(p1 + p3)/2 - p2`, то есть `air - p2` для cooling и heating. Технический слайд показывает физическую разность `p2 - p2_air`, но его примечание направляет за точным знаком baseline к pipeline description. Q14 снимается с follow-up.
2. **Interpolation domain:** pipeline description §4 требует cubic interpolation сопротивления `R(T)`, затем `G(T)=1/R(T)`. Baseline domain — `resistance`. Legacy conductance-first implementation не меняет документированную спецификацию. Отдельный вопрос про domain снимается; boundary conditions и parity implementation остаются инженерными ограничениями.

**Четыре вопроса, ожидающих ответа организаторов** (письмо draft, не отправлено):
1. Конкретная карта пар и experiment → sensor A/B mapping, включая per-measurement pairing (Q12).
2. Агрегация BA по четырём экспериментам и направлениям; формула `T=100×(BA₁+BA₂)` уже задана (Q11).
3. Связь явно заданного `fs=40 Hz` с наблюдаемой Timestamp cadence, необходимость resampling и production gap boundary (уточнение Q17).
4. Mapping phase annotations `purge/analyte/air` на физические `p1/p2/p3`, повторные фазы и multi-Cycle semantics (уточнение Q16).

**Оставить открытыми:** filter time-base/resampling; production Timestamp-gap cutoff; concrete experiment-pair and sensor A/B mapping; final scoring aggregation; UserLabel-to-physical-phase mapping; repeated-phase/multi-Cycle semantics; remaining filter/interpolation implementation details; CSV repair; missing/invalid resistance handling and channel validity.

**Timestamp-gap policy:** статус **PROVISIONAL / diagnostic-only**. Текущая config содержит Pack_1–Pack_3 = 1 000 ms и Pack_4 = 500 ms как provisional diagnostic mapping. Это не official cutoff и не подтверждение допустимости пауз.

**Versioned config:** `configs/pt004_provisional_pipeline.json` уже содержит baseline-aligned `compensation_direction=air_minus_cycle2` и `interpolation_domain=resistance`. Не менять текущую config только ради повторного отражения этих же значений. Остальные параметры остаются provisional; новую versioned config готовить после фиксации решений, которые действительно меняют preprocessing contract.

**Другие статусы:** Q10 о допустимости BME688_H/T/P и других environmental inputs закрыт положительным ответом; Q13 о базовой семантике air отмечен как отвеченный по ранее сообщённой пользователем информации (background impurities without target analyte → air; mixture with target analyte → that analyte; дата/письменный источник не зафиксированы). Q15 target-adaptation остаётся отдельным необязательным вопросом, не блокирующим strict zero-shot baseline.

**Следующий gate:** получить ответы на четыре актуальных вопроса → внести только подтверждённые решения/неопределённости в этот register → проверить, какие поля новой versioned config реально должны измениться → bounded real-data smoke. Full cache/training остаются заблокированы до прохождения preprocessing/evaluation gates. Read-only BME/environmental audit — отдельная последующая задача, не ближайший шаг.

**Дата актуализации:** 20.12.2026
**Ветка:** exp011-model-development
**Статус:** реестр открыт; organizer parity не подтверждена. Пункты #11 (grouped numeric/annotation contract), #13 (наблюдаемый phase order + config guard), #16 (phase vs seven-class target clarification) и #17 (phase segmentation integration) переведены в **DECIDED как проектные решения**. 19.12.2026 фактически выполнен full-data integration validation grouped API по 6 021/6 021 accepted CSV: expected accounting и per-Pack/per-sensor shared aggregates совпали, 10/10 semantic guards прошли, 0 file errors/rejections; numeric checks по missing/out-of-range/masks выполнены; raw numeric preservation audit — **0 mismatches** на 13 855 216 группах (235 538 672 R-ячеек, 27 710 432 temperature values). 19.12.2026 реализована phase segmentation integration (`segment_timestamp_groups`): runtime guard порядка фаз и fail-closed для unknown phase в LABELED; 10 synthetic tests, torch-native suite 229/229 OK; full-data timestamp-gap and segmentation audit выполнен по 6 021/6 021 accepted CSV; P1 закрыт (см. [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md)). Порог 10× nominal cadence остаётся PROVISIONAL diagnostic policy, не production default. Остальные спорные policies (feature fill/clip, filter implementation/edge/short-series, interpolation boundary details, gap cutoff, sidecar model integration) остаются UNKNOWN/PROVISIONAL; compensation direction и interpolation domain уже определены официальным baseline; P2.3 phase/sweep code/test synchronization опубликована; пользователь подтвердил 245/245 torch-native tests OK и `py_compile` passed; bounded full-data readiness differential и exact-gap case review выполнены 20.12.2026. 20.12.2026 реализованы raw→feature orchestrator и cache builder с явными configurable variants и provisional config; partial coverage/formal results — [work plan](WORK_PLAN_PYTORCH_ONLY.md), [project status](PROJECT_STATUS.md); full cache/training не запускались, policies остаются UNKNOWN/PROVISIONAL. **PT-004G (20.12.2026):** M_feature подключена к loaders/normalizer/mask-aware model/training/inference/checkpoint; введены eligibility `no_feature_support` (main manifest eligible-only + `feature_ineligible_manifest.csv`, loaders/training reject no-support) и Pack-specific gap map (Pack_1–3 1000 ms, Pack_4 500 ms; provisional diagnostic); full suite 263/263 OK; full cache/training not run.

**PT-004H follow-up (20.12.2026):** source-only integration and review fixes are committed through HEAD 539accb56fc8f307be5d3ec599839358eafa6099. Пользователь сообщил Windows CMD py_compile success, focused source-only workflow **6/6 OK** и полный tests/torch_native **272/272 OK**. Базовый пользовательский прогон на 933e0ba был 270/270 с четырьмя test methods; последующие изменения закрыли Pack_4 sparse Pack/date exclusion (including air on that date), unknown/empty eligibility fail-closed, missing supervised TEST assignment and exact source-fold/target-date matching. Эти результаты — пользовательский лог, не independent test run by assistant. No preprocessing config changes; full cache/training not run at that stage. См. [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) и [validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §13.

**Обновление 20.12.2026 (final evaluation):** Pack_4 `no_feature_support` root cause установлен (common temperature mask; пять audited records; не bug); полный 7-class primary cache и evaluation выполнены: 48 source-CV + 32 strict-transfer runs, 0 errors; MLP выбран по source-domain CV; full suite **276/276 OK (47.451 s)**. Preprocessing/config не менялись; provisional policy и official aggregation/parity остаются open. См. [PROJECT_STATUS.md](PROJECT_STATUS.md) разделы 7-class cache/transfer и [report](../reports/competition_transfer_7class_eval_20261220/report.md).

## Как читать статусы

- **UNKNOWN** — решение не принято; в production/default путь такой параметр не допускается (fail-closed).
- **PROVISIONAL** — есть реализованная реконструкция или временный выбор, но organizer parity и/или формальное решение проекта отсутствуют.
- **PARTIALLY DECIDED** — семантические различия и контракт масок зафиксированы, но feature-value handling, model interface или реализация остаются открытыми.
- **DECIDED** — решение проекта зафиксировано в коде/документе и подкреплено проверкой; **это не означает** подтверждение организаторами, если нет отдельного письменного основания.

Фактические наблюдения PT-004D могут иметь статус **DECIDED как факт данных** (например, наблюдаемый порядок фаз). Это не то же самое, что утверждённый organizer contract.

## Связанные источники

- [2026.07.14 - data_preprocessing_pipeline.md](<../2026.07.14 - data_preprocessing_pipeline.md>) — tracked письменное описание default pipeline.
- [src/preprocessing.py](../src/preprocessing.py) — legacy-реконструкция; не изменяется.
- [src/torch_native/preprocessing](../src/torch_native/preprocessing/__init__.py) — PyTorch-native primitives.
- [PT004_PREPROCESSING_RECONSTRUCTION_AUDIT.md](PT004_PREPROCESSING_RECONSTRUCTION_AUDIT.md) — аудит расхождений.
- [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md) — подтверждённые ответы и открытые вопросы.
- [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) — статус этапа и следующий шаг.
- [configs/baseline_protocol.json](../configs/baseline_protocol.json) — исторический baseline protocol; `segments_expected_in_order` исправлен на наблюдаемый **purge → analyte → air**; regression guard — в `test_phase_order_contract.py`.
- [scripts/audit_duplicate_timestamp_conflicts.py](../scripts/audit_duplicate_timestamp_conflicts.py) — отдельный dataset-wide duplicate-Timestamp/UserLabel audit (Standard Library only); результаты — в `%TEMP%` и ниже в пункте 11.
- [tests/torch_native/test_duplicate_timestamp_conflict_audit.py](../tests/torch_native/test_duplicate_timestamp_conflict_audit.py) — synthetic regression test для нового audit-скрипта.
- [tests/torch_native/test_timestamp_group_normalization.py](../tests/torch_native/test_timestamp_group_normalization.py) — synthetic tests нового numeric/annotation contract.
- [tests/torch_native/test_phase_order_contract.py](../tests/torch_native/test_phase_order_contract.py) — regression guard наблюдаемого порядка фаз и `cycle=1`.
- Full-data grouped validation (19.12.2026): `%TEMP%\pt004d_grouped_full_validation_20261219.json` и `.md` — новые temp-отчёты, не перезаписывающие предыдущие audit-файлы.
- Raw numeric preservation validation (19.12.2026): `%TEMP%\pt004d_grouped_numeric_preservation_20261219.json` и `.md` — сравнение numeric payload с raw first row для всех numeric groups.

## Сводка

| № | Пункт | Статус | Краткое состояние |
|---:|---|---|---|
| 1 | Compensation direction | **DECIDED (official baseline specification)** | `(p1+p3)/2-p2`, sign `air-p2`; implementation parity отдельно не подтверждена |
| 2 | Interpolation domain | **DECIDED (official baseline specification)** | Cubic interpolation по R, затем reciprocal `G=1/R`; spline boundary details остаются reconstruction-specific |
| 3 | Monotonicity policy | **UNKNOWN** | reject vs drop_non_increasing |
| 4 | Filter application | **UNKNOWN** | causal vs forward-backward |
| 5 | Filter edge policy | **UNKNOWN** | steady-state/zero-state/reflect_pad |
| 6 | Short-series policy | **UNKNOWN** | reject vs skip |
| 7 | Filter fs / resampling | **PARTIALLY DECIDED** | `fs=40 Hz`, `fc=1 Hz` заданы baseline; resampling/time-base при cadence 100/50 ms не определён |
| 8 | Missing R channels / feature fill | **PROVISIONAL / variants implemented** | explicit `exclude_points` / `fill_adc_max` variants in `FeaturePipelineConfig`; primary provisional config uses `exclude_points`; official fill policy unresolved; fully empty channel stays all-false |
| 9 | ADC out-of-range values | **PROVISIONAL / variants implemented** | raw value + out-of-range diagnostic preserved; explicit `clip` / `exclude_points` variants implemented; primary provisional config uses `clip`; official policy unresolved; chosen variant is fingerprinted |
| 10 | Validity masks | **DECIDED (project contract; mask-aware ML path implemented 20.12.2026)** | observed, ADC in-range, shared/per-channel semantics documented; shared rows in X, sidecar cache, normalizer/model/training/inference consumption and eligibility `no_feature_support` implemented; official fill/clip policies pending |
| 11 | Duplicate Timestamp policy | **DECIDED (project contract)** | numeric один record на unique Timestamp + LABELED/UNLABELED/AMBIGUOUS; AMBIGUOUS без phase; legacy API сохранён; full 6 021 validation passed |
| 12 | UserLabel repair | **UNKNOWN** | strict_known_repairs не реализован; automatic label repair не выполняется |
| 13 | Phase order | **DECIDED (project, observed data + config guard)** | Наблюдаемый order `purge→analyte→air`, cycle=1; runtime guard реализован; соответствие физических p1/p2/p3 UserLabel annotations остаётся open |
| 14 | Channel-to-feature mapping | **PROVISIONAL** | fixed R1–R17 order; [36,100] X + [2,17,100] M_feature sidecar and mask-aware normalizer/model/training/inference implemented; Pack-specific subset / organizer input contract still not selected |
| 15 | Unknown nonempty UserLabel | **DECIDED (project implementation)** | unknown nonempty phase → AMBIGUOUS/no phase/Cycle + raw diagnostic; implemented at normalization boundary and covered by P2.3 tests |
| 16 | Process phase vs seven-class target | **DECIDED (project clarification)** | phase labels — роли сегментации; 7-class target — manifest `run_type` (Pack-scoped air + Analyte_1…6); маппинга phase→class нет |
| 17 | Phase segmentation integration | **DECIDED (project + full-data diagnostic validation)** | continuous LABELED blocks, gap boundaries, phase/Cycle guards, cooling/heating sweeps and numeric-record retention; full-data segmentation audited on 6 021 accepted CSV |
| 18 | Timestamp gap cutoff | **PROVISIONAL (diagnostic; Pack-specific config implemented 20.12.2026)** | 10× observed median cadence: 1 000 ms Pack_1–3, 500 ms Pack_4, 510 ms UNMAPPED; 6 020/6 021 files and 2 875/2 876 pairs ready; one severe Pack_4 A Analyte_6 record flagged; provisional pipeline config now uses explicit Pack map (Pack_1–3 1 000 ms, Pack_4 500 ms), not a production default |
| 19 | Auxiliary/environmental model inputs | **PARTIALLY DECIDED** | Q10 разрешает BME688_H/T/P и другие environmental inputs; до интеграции нужны coverage/semantics/deployment audit и duplicate-Timestamp policy (BME688 differ в 2 650 653 duplicate groups) |
| 20 | Phase/sweep selection contract | **DECIDED (project implementation)** | earliest tie-break in PreprocessingSpec v2 fingerprint; strict 0.2 °C; ≥4 samples; exact purge→analyte→air one-Cycle gate; unknown phase fail-closed; full suite 245/245 user-confirmed |
| 21 | PT-004 raw→feature pipeline / cache builder / PT-004G ML path / PT-004H source-only workflow | **IMPLEMENTED PROVISIONAL (project)** | explicit versioned config + SHA-256 fingerprint; baseline-aligned compensation/interpolation choices; filter/missing/out-of-range variants; shared+per-channel masks; mask-aware loaders/normalizer/model/training/inference/checkpoint; eligible main manifest + `feature_ineligible_manifest.csv`; source-only runner; bounded smoke/tests only; full cache/training and numeric parity with unavailable organizer code remain unverified |
| 22 | UserLabel → physical p1/p2/p3 mapping | **UNKNOWN** | Observed annotation order `purge→analyte→air`; technical diagram names physical cycles `air→air+analyte→air`; mapping and repeat/multi-Cycle behavior not confirmed |

---

## 1. Compensation direction

**Официальная спецификация baseline.** [Конкурсное задание](../official/Challenge_final_%D0%97%D0%B0%D0%B4%D0%B0%D0%BD%D0%B8%D0%B5.txt), стр. 3, прямо задаёт:
- cooling: `(p1c + p3c) / 2 - p2c`;
- heating: `(p1h + p3h) / 2 - p2h`;
- sign: `air - p2`.

[Pipeline description от 14.07.2026](<../2026.07.14 - data_preprocessing_pipeline.md>), §5, приводит ту же формулу через `(y_a + y_c)/2 - y_b` и поясняет, что фактический знак baseline — `air - p2`.

**Как читать технический слайд.** В [Technical description](../official/Technical_description_design_Описание_принципа_действи_системы.txt), стр. 6, показана схема `p2 - p2_air`. Однако примечание прямо говорит, что параметры и знак разности в предоставляемом baseline описаны отдельно в `data_preprocessing_pipeline.md`. Поэтому для воспроизведения именно baseline приоритетна его явная спецификация в конкурсном задании и подробном pipeline description. Слайд иллюстрирует физическую differential quantity с обратной ориентацией, а не переопределяет знак baseline.

**Текущее состояние кода.** `compensate_three_segments(...)` поддерживает оба направления (`air_minus_cycle2` и `cycle2_minus_air`); `PreprocessingSpec` требует явного выбора; текущая provisional config содержит `air_minus_cycle2`. Это соответствует документированному baseline. Само совпадение настройки не доказывает numerical parity всей reconstructed pipeline.

**Отдельная unresolved семантика.** Формула и знак baseline определены, но нельзя автоматически приравнять UserLabel annotations `purge/analyte/air` к физическим `p1/p2/p3`. Полный dataset audit показал порядок annotation groups `purge → analyte → air`, Cycle=1; техническая диаграмма показывает physical sequence `air → air+analyte → air`. Их точное соответствие запрошено отдельно (пункт 22). Не выводить смысл букв `a,b,c` из одних только phase-label names.

**Статус:** **DECIDED — official baseline formula/sign**. **Не означает:** подтверждение organizer code parity или закрытие phase-label-to-physical-cycle mapping.

---

## 2. Interpolation domain: resistance или conductance

**Официальная спецификация baseline.** [Pipeline description от 14.07.2026](<../2026.07.14 - data_preprocessing_pipeline.md>), §4, сначала задаёт кубическую интерполяцию значений сопротивления на температурную сетку, затем вычисление `G(T)=1/R(T)`. Следовательно, baseline interpolation domain — **resistance**.

**Расхождение с legacy reconstruction.** В legacy `src/preprocessing.py` conductance вычисляется до interpolation, то есть используется conductance-first порядок. Это различие реализации относительно письменного baseline, а не неопределённость в формулировке организаторов. Для baseline ориентироваться на resistance-first.

**Текущее состояние кода.** Torch-native `interpolate_resistance_segment(...)` поддерживает два явных варианта; `PreprocessingSpec` требует domain без неявного default; текущая provisional config задаёт `interpolation_domain=resistance`. Это отражает документированный baseline.

**Что не определено полностью.** Документы указывают тип interpolation как cubic, но не раскрывают точный spline boundary condition и все numerical details закрытого transform-класса. Выбранный в проекте `not_a_knot` остаётся reconstruction-specific параметром. Реализация должна быть явно версионирована; отсутствие исходного transform-кода не позволяет заявлять полную parity.

**Статус:** **DECIDED — official baseline interpolation domain/order**. Boundary behavior и exact numerical parity остаются отдельными инженерными ограничениями.

---

## 3. Monotonicity policy

**Текущая реализация.** [interpolation.py](../src/torch_native/preprocessing/interpolation.py) поддерживает `reject` (ошибка при неубывающей/немонотонной температуре) и `drop_non_increasing` (оставляет точки, превышающие предыдущий максимум). `PreprocessingSpec.monotonicity_policy` по умолчанию `None`. Legacy после фильтрации удаляет точки, не превышающие предыдущий максимум (с порогом `1e-8`).

**Письменное описание.** Требует строго монотонную temperature coordinate после фильтрации, но не определяет, отвергать участок или удалять точки.

**Противоречия.** Разница между `reject` и `drop_non_increasing` существенна; описание не задаёт repair policy; legacy придерживается удаления, что не подтверждено текстом.

**Известные данные.** PT-004D не запускал filtering/interpolation и не измерял немонотонность после фильтра; фактическая частота и edge behavior также не выбраны.

**Возможные решения.** `reject` (консервативно, ошибка вместо потери точек) или `drop_non_increasing` (совместимо с legacy); возможен отдельный diagnostic run по всем сегментам.

**Научные последствия.** Reject уменьшает число валидных измерений/сегментов; drop меняет температурные опоры и masks; последствия для X/T grid и модели различаются.

**Необходимый тест.** Synthetic filtered temperature с равными/убывающими соседними точками; проверить оба режима, ожидаемые source indices и masks; повтор на реальных сегментах как отдельный experiment, не production default.

**Статус:** **UNKNOWN**.

---

## 4. Filter application: causal или forward-backward

**Текущая реализация.** [filtering.py](../src/torch_native/preprocessing/filtering.py) поддерживает `causal` и `zero_phase_filtfilt`; выбор обязателен через `spec.filter_application`, default `None`. Legacy [src/preprocessing.py](../src/preprocessing.py) использует SciPy `filtfilt` (forward-backward).

**Письменное описание.** Задаёт Butterworth первого порядка, `fs=40`, `fc=1`, но не задаёт causal/zero-phase.

**Противоречия.** Legacy — `filtfilt`; новая реализация не claim parity; `zero_phase_filtfilt` в проекте — самостоятельная реконструкция, не SciPy-equivalent.

**Известные данные.** PT-004D filter не запускался; выбранная sampling frequency/cadence ещё не решена (пункт 7); edge behavior связан с пунктом 5.

**Возможные решения.** (a) causal — ближе к эксплуатационному online-сценарию, но имеет фазовую задержку; (b) zero-phase forward-backward — ближе к legacy/offline; (c) отдельный experiment с одинаковыми fold/test protocol. Решение не принято.

**Научные последствия.** Phase lag меняет alignment температуры с сопротивлением и маски; zero-phase меняет edges и использует будущие точки (что важно для offline, но не для online). Parity требует отдельного reference.

**Необходимый тест.** Synthetic impulse/step/sine с известными частотами; проверить causal vs zero-phase и edge behavior; сравнение с legacy допускается только как diagnostic, не как official parity.

**Статус:** **UNKNOWN**.

---

## 5. Filter edge policy

**Текущая реализация.** [filtering.py](../src/torch_native/preprocessing/filtering.py) поддерживает `steady_state`, `zero_state`, `reflect_pad` (reflect только для zero-phase, с обязательным `filter_pad_length`). Defaults в `PreprocessingSpec` — `None`. Legacy использует SciPy `filtfilt` с его внутренними defaults.

**Письменное описание.** Padding, initialization и edge behavior не описаны.

**Противоречия.** Реализации используют разные edge assumptions; выбор влияет на первые/последние точки сегмента; `reflect_pad` требует длины, которая не определена.

**Известные данные.** PT-004D не анализировал edges; на фактических сегментах точки у границ могут попадать в canonical grid и masks. Нужен отдельный audit/experiment.

**Возможные решения.** `steady_state`, `zero_state`, `reflect_pad` с явной длиной; выбор должен быть связан с filter application и описан в spec fingerprint. Возможно, для partial segments нужно отдельное правило.

**Научные последствия.** Edge bias/artefacts на границах temperature grid; invalid mask coverage; различие между Packs/segments.

**Необходимый тест.** Synthetic ramp/step, сравнение edge points для каждого режима и pad length; проверка finite/zero-fill/mask; golden reference отсутствует.

**Статус:** **UNKNOWN**.

---

## 6. Short-series policy

**Текущая реализация.** [filtering.py](../src/torch_native/preprocessing/filtering.py) поддерживает `short_filter_policy` (`reject` или `skip`) и `filter_min_samples`; spec по умолчанию `None`. Legacy пропускает фильтр, если длина сегмента `len <= 3 * max(len(a), len(b))` (для first-order это около 6), затем применяет monotonic guard.

**Письменное описание.** Поведение для коротких сегментов не описано.

**Противоречия.** Legacy имеет implicit skip; новая реализация не выбирает behavior; описание не задаёт minimum samples.

**Известные данные.** PT-004D short-series warning = 0, но это warning по числу unique Timestamp на файл в когорте, а не по длине отдельных phase segments; per-segment lengths не измерялись.

**Возможные решения.** `reject` (не использовать короткий сегмент), `skip` фильтра (как legacy), отдельный minimum и fallback. Выбор должен быть явным и версионированным.

**Научные последствия.** Пропуск фильтра меняет temperature artifacts; reject приводит к пропуску измерения/сегмента; для малых Pack это может уменьшить данные.

**Необходимый тест.** Synthetic short series разной длины; проверить reject/skip, ожидаемые warnings/исключения; отдельный dataset-wide audit segment lengths как diagnostic.

**Статус:** **UNKNOWN**.

---

## 7. Sampling frequency / resampling

**Текущая реализация.** `PreprocessingSpec` фиксирует `filter_sample_rate_hz=40.0`, `filter_cutoff_hz=1.0`; [filtering.py](../src/torch_native/preprocessing/filtering.py) строит коэффициенты bilinear по этим значениям. Legacy [src/preprocessing.py](../src/preprocessing.py) использует `FILTER_FS=40.0`. Явного resampling-параметра или шага в torch-native pipeline нет.

**Письменное описание.** Указывает `fs=40`, `fc=1` для Butterworth temperature filter; resampling не описан.

**Противоречия/неопределённость.** В representative samples фактические интервалы Timestamp существенно отличаются от 40 Гц; однако нельзя делать вывод о «правильной» частоте фильтра без полного временного протокола. Требуется отдельный анализ временных меток и, при необходимости, решение о resampling.

**Известные данные (dataset-wide interval audit, 19.12.2026).** Все 6 021/6 021 файлов имеют ≥2 unique Timestamp; всего **13 849 195** положительных интервалов. Overall: p50=100 ms, p95=100 ms, p99=110 ms, min=9 ms, max=7600 ms. Доминируют 100 ms (55.02%), 50 ms (31.67%), 51 ms (7.36%), 101 ms (1.05%), 49 ms (0.98%). По Pack: Pack_1 p50=100 ms (100 ms 68.55%, 51 ms 22.73%); Pack_2 p50=100 ms (100 ms 92.27%); Pack_3 p50=100 ms (100 ms 94.46%); Pack_4 p50=50 ms (50 ms 92.82%). Это интервалы между уникальными Timestamp, а не доказательство оптимального `fs`; полный аудит: `%TEMP%\pt004d_duplicate_conflict_audit_20261219.json` / `.md`.

**Возможные решения.** (a) использовать `fs=40` строго по описанию; (b) вычислять эффективную частоту по Timestamp; (c) явно resampling к 40 Гц; (d) отдельный параметр по Pack/файлу. Ни один вариант не выбран; фильтр не запускался на реальных данных.

**Научные последствия.** Неверный `fs` меняет effective cutoff и фазовые свойства фильтра; разные cadence между Pack могут смешивать домены. Это влияет на temperature alignment и parity.

**Необходимый тест.** Полный per-file interval distribution по Pack (см. новый audit); synthetic signals с известной частотой; проверить filter response; не делать вывод о правильной частоте только по частичной выборке.

**Статус:** **UNKNOWN** (data distribution — отдельный факт; policy — нет).

---

## 8. Missing R channels

**Текущая реализация.** [csv_reader.py](../src/torch_native/preprocessing/csv_reader.py) не требует R1–R17 на этапе чтения; [normalization.py](../src/torch_native/preprocessing/normalization.py) парсит R в float/None и считает missing/invalid, но не заполняет и не клипует. [features.py](../src/torch_native/preprocessing/features.py) требует finite tensor и применяет conductance/clip. Legacy [src/preprocessing.py](../src/preprocessing.py) заполняет missing/invalid R через `ADC_MAX` и клипует.

**Письменное описание.** Указывает, что непарсящиеся R заменяются на `10 400 000`; непосредственно вопрос пустых ячеек/отсутствующих колонок и per-channel mask не раскрыт. [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md) разрешает пустые каналы и требует сохранять validity masks, не выбрасывать измерение только из-за пустого канала.

**Противоречия.** Legacy явно заполняет missing/invalid через ADC_MAX; новый row normalizer оставляет None; описание не различает missing/invalid/empty channel достаточно строго.

**Известные данные.** PT-004D: 11 полностью пустых R-каналов во всех 6 021 файлах; R1, R2, R11, R12, R16, R17 частично заполнены; invalid (non-numeric) = 0; большие missing counts (например, по Pack_1 R1 644 555/3 890 562 ≈ 16,57%, R11 56,09%, R16 91,78%). Значения не заполнялись и не клипировались в audit.

**Новый numeric contract (19.12.2026).** `normalize_timestamp_groups` сохраняет missing R как `None`, invalid R как `None` + `ResistanceStatus.INVALID`; отсутствующие колонки — `MISSING`. Заполнение `ADC_MAX`/нулями не выполняется; per-channel status и masks доступны в `NumericTimestampRecord`. Feature-level fill policy этим не выбран.

**Full-data validation (19.12.2026).** 13 855 216 numeric groups; **13 855 216/13 855 216** групп имеют ≥1 missing R (100%), поскольку R3–R10 и R13–R15 пусты во всех группах. Всего **200 027 089** missing R cells; missing/invalid значения равны `None` (0 нарушений; заполнение 0/ADC_MAX не выполнялось), нефинитных R-значений 0. Numeric groups не удалялись из-за missing R или отсутствия/неоднозначности UserLabel. Feature-fill policy остаётся **UNKNOWN**.

**Возможные решения.** (a) ADC_MAX fill как legacy; (b) сохранять None и использовать per-channel masks; (c) отбрасывать channel/sample (противоречит ответу организаторов про пустые каналы при неаккуратном применении); (d) отдельные правила для absent column, blank cell, invalid numeric.

**Научные последствия.** ADC_MAX fill создаёт near-constant/conductance≈0 каналы; без fill features невозможны; per-channel masks меняют layout и loss; решение влияет на нормализацию и transfer между Pack с разным набором активных каналов.

**Необходимый тест.** Synthetic файл с пустой колонкой, пустой ячейкой, non-numeric и валидным значением; проверить выбранную политику, отсутствие NaN, masks и counts; сравнение с legacy — только diagnostic.

**Статус:** **UNKNOWN**.

---

## 9. ADC out-of-range values

**Текущая реализация.** `resistance_to_conductance` ([features.py](../src/torch_native/preprocessing/features.py)) клипует R в `[1, 10 400 000]` и conductance сверху в 1; [interpolation.py](../src/torch_native/preprocessing/interpolation.py) также клипует resistance. Legacy [src/preprocessing.py](../src/preprocessing.py) клипует R и G. `PreprocessingSpec` фиксирует границы.

**Письменное описание.** Явно задаёт clip R в `[1, 10 400 000]` и верхний cap conductance 1.

**Противоречия.** Текст и legacy согласованы; официальная parity не подтверждена, а сами значения `above ADC max` могут быть реальным насыщением, а не ошибкой. Нет решения, считать ли их клипом или отдельной validity-категорией.

**Известные данные.** PT-004D: 5 551 из 6 021 файлов имеют ≥1% raw records за пределами ADC-диапазона хотя бы в одном канале; 0 invalid non-numeric. Примеры: Pack_1 R12 688 719/3 890 562 (17,70%) выше max; R1 183 997 (4,73%); R11 338 106 (8,69%). В аудите ничего не клипировалось.

**Новый numeric contract (19.12.2026).** Числовые out-of-range значения сохраняются без clip; доступны `ResistanceStatus.BELOW_ADC_MIN/ABOVE_ADC_MAX`, `resistance_valid_mask` и `resistance_out_of_range_mask`. Решение о clip/validity на feature layer остаётся PROVISIONAL.

**Full-data validation (19.12.2026).** **3 279 804** группы (23.67%) имеют ≥1 out-of-range R-канал; все они также имеют ≥1 missing R. Всего **4 869 891** out-of-range R cell; raw значения сохранены вне границ ADC, 0 clipped; invalid non-numeric = 0; маски согласованы. Решение о feature-layer clip/validity остаётся **PROVISIONAL**.

**Возможные решения.** (a) clip по описанному правилу (реализовано в primitives); (b) считать out-of-range invalid/mask; (c) раздельно обработать saturation vs malformed; (d) проверить распределение и физическую причину до выбора.

**Научные последствия.** Clipping цензурирует значительную часть значений; влияет на conductance и веса признаков. Если out-of-range — реальное насыщение ADC, клип соответствует физическому ограничению, но всё равно должен быть документирован.

**Необходимый тест.** Synthetic значения ниже min, внутри, выше max; проверить clip и conductance cap; тест masks/validity; сравнение с legacy; golden reference для parity отсутствует.

**Статус:** **PROVISIONAL** — реализовано по тексту и legacy, но не оформлено как утверждённое проектное решение; official parity не заявлена.

---

## 10. Validity masks и пустые R-каналы

**Текущая реализация.** `NumericTimestampRecord` хранит 17 сопротивлений, `ResistanceStatus`, `resistance_valid_mask` и `resistance_out_of_range_mask`. Отдельного observed mask нет, но он выводим из value/status. `features.py` формирует одну общую маску по температурному покрытию трёх фаз и использует её как mask row в каждой из двух feature blocks. Текущий `PreprocessingSpec.channel_validity_policy` допускает только `shared_temperature_mask`; поканальный feature mask и его model consumption ещё не реализованы.

**Ответ организаторов.** Пустые каналы допустимы, если чувствительное вещество не нанесено на все дорожки. Команда может выбрать каналы, но одинаковые IDs должны использоваться на первом и втором чипе. Это не означает, что можно автоматически отбрасывать measurement или подменять отсутствующий канал другим.

**Данные.** В полном аудите 11 каналов R3–R10 и R13–R15 полностью пусты во всех принятых CSV. Наблюдаемые кандидаты активных каналов различаются по Pack: Pack_1 — R1/R2/R11/R12/R16/R17; Pack_2/3 — R1/R2/R11/R12; Pack_4 — R1/R2. Это не является подтверждённой sensor-specific A/B map. Все 13 855 216 groups имеют как минимум один missing R; всего 200 027 089 missing cells. 3 279 804 groups содержат out-of-range value; таких cells — 4 869 891.

**Зафиксированная семантика масок (P2.2).**
- `M_observed[N,17]`: true для конечного распарсенного numeric R, включая finite out-of-range; false для MISSING/INVALID. Сейчас выводится из `resistance_ohm is not None`; отдельное поле не хранится.
- `M_adc[N,17]`: true только для finite R в закрытом диапазоне [1, 10 400 000] Ω. Это текущий `resistance_valid_mask`; имя не следует трактовать как generic feature-valid.
- `M_out_of_range = M_observed AND NOT M_adc`; текущий `resistance_out_of_range_mask` сохраняет эту диагностику.
- `M_temperature[2,100]`: общая temperature-support mask, записывается в rows 17 и 35 существующего `[36,100]` tensor. Она отражает пересечение температурного покрытия трёх curves в compensation, не валидность 17 каналов.
- `M_feature[2,17,100]`: отдельная поканальная маска; true только при достаточной channel/phase support, температуре внутри интервала без extrapolation и конечном результате всех операций, после явных ADC/missing/monotonicity policies. Документированный минимум cubic support — четыре distinct-temperature points. Для compensation пересекается поканальная поддержка всех трёх phase inputs.

**Пустые каналы.** Measurement сохраняется; channel index не сдвигается; all-empty channel имеет all-false masks. Частичные missing values влияют только на соответствующий channel support. Никаких cross-sensor fills и копирования соседних каналов. Canonical order R1–R17 сохраняется. Возможный Pack-specific subset должен быть static/versioned и одинаковым по channel IDs/order для A/B; нельзя подбирать его по target TEST статистикам.

**Feature record.** Сохранить `X float32[36,100]` и две общие mask rows без изменения layout. Отдельно хранить `M_feature bool[2,17,100]` как sidecar и передавать её в mask-aware model path. Для false cells предусмотрен конечный zero sentinel в X, но только вместе с false mask; он не трактуется как реальное измерение. **Обновление 20.12.2026:** sidecar, mask-aware normalizer/MLP/training/inference и eligibility `no_feature_support` реализованы; legacy X-only model/checkpoint сохранены; cache builder пишет eligible main manifest и отдельный ineligible manifest. До официального подтверждения ADC fill/clip и production policies full cache/training не запускать.

Подробная формальная спецификация, размерности, edge cases и test matrix: [PT004 feature validity specification](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md).

**Остаётся UNKNOWN:** официальные fill/imputation для MISSING/INVALID; clip vs reject для out-of-range; конкретная Pack-specific channel list и подтверждение A/B physical mapping; официальная совместимость mask-aware architecture с конкурсным input contract. Проектная реализация mask-aware ML path, eligibility и Pack-specific gap уже добавлена (PT-004G, раздел 23); это не organizer-confirmed preprocessing parity.

**Статус:** **DECIDED (project semantic contract; mask-aware ML path and eligibility implemented 20.12.2026; official policies pending)**.

---

## 11. Duplicate Timestamp policy

**Текущая реализация.** [normalization.py](../src/torch_native/preprocessing/normalization.py): stable ascending sort по Timestamp, `duplicate_timestamp_policy="keep_first"`; duplicate rows опционально вынесены в diagnostics. Legacy [src/preprocessing.py](../src/preprocessing.py) сортирует и использует `drop_duplicates(..., keep="first")`. Это политика текущей реконструкции, не официально подтверждённый organizer code. С 19.12.2026 добавлен отдельный grouped path: `normalize_timestamp_groups` / `normalize_timestamp_groups_csv` возвращают один numeric record на unique Timestamp и отдельный annotation status; старый `normalize_raw_measurement_rows`/`RawRowNormalizationResult` сохранены для совместимости.

**Письменное описание.** Говорит удалить дубликаты по Timestamp, но не задаёт keep policy и не описывает обработку конфликтных labels.

**Противоречия.** Description не определяет, какую строку оставлять; keep_first — legacy-compatible выбор; при конфликтных UserLabel и различных R/температурах результат зависит от порядка строк.

**Известные данные (PT-004D + dataset-wide conflict audit, 19.12.2026).** PT-004D: 5 290 917 duplicate Timestamp rows; 13 808 437 accepted; 46 779 `missing_user_label`. Новый аудит по 6 021/6 021 файлам, file errors 0, даёт ровно те же **5 290 917** удаляемых duplicate rows (и те же per-Pack counts): **5 274 804** duplicate groups; 10 565 721 rows in groups; размеры 2 — 5 258 691, 3 — 16 113.

UserLabel: identical **5 270 403** (15 572 all-blank + 5 254 831 same nonblank); conflicting **4 401**; blank+nonblank **1 483**; multiple distinct nonblank **2 918**; first row blank **17 055**; ровно **1 483** группы, где keep-first сохраняет blank и отбрасывает nonblank; всего nonblank rows, отброшенных keep-first, **5 275 338** (в основном повторяющиеся одинаковые метки, не потеря уникальных фаз). R1–R17 differ **0**; chip temperatures differ **0** (включая Chip_T0_C/Chip_T1_C и Chip_T(R1)/Chip_T(R2)); BME688 differ **2 650 653**; control fields differ **46 785**; any auxiliary differ **2 673 970**; only auxiliary differ **2 671 209**; only UserLabel differs **1 640**; label+aux **2 761**; all compared fields identical **2 599 194**. Parsed phase-key conflicts — **4 401** (совпадает с raw conflict).

По Pack (conflicting / blank+nonblank / multiple nonblank / keep-first blank-loss / only aux): Pack_1 **28 / 9 / 19 / 9 / 16 413**; Pack_2 **1 235 / 421 / 814 / 421 / 763 787**; Pack_3 **3 135 / 1 052 / 2 083 / 1 052 / 1 888 026**; Pack_4 **3 / 1 / 2 / 1 / 2 983**. Полные breakdowns по sensor, experiment class и каналам — в JSON/Markdown-отчёте.

**Вывод по безопасности (факт, не policy decision).** Во всех 5 274 804 группах R1–R17 и температуры чипа идентичны, поэтому keep_first не меняет эти sensed-значения. Для фазовой разметки политика не нейтральна: **да, keep_first может отбросить непустую метку** — в 1 483 группах сохраняемая первая строка blank, а отбрасываемая nonblank; ещё 2 918 групп имеют несколько различных nonblank labels. Это может менять сегментацию и, следовательно, производные 36×100 features. Различия auxiliary columns есть в 2 673 970 группах (в 2 671 209 из них различаются только auxiliary). Для legacy row API это описание остаётся историческим; новый grouped path не использует label/phase строки legacy-способом.

**Реализованный grouped contract (19.12.2026).** `NumericTimestampRecord` содержит одну numeric запись на unique Timestamp: first-row `R1–R17` и chip temperatures, missing/invalid resistance как `None` + `ResistanceStatus`, out-of-range raw value без clip + диагностические masks. Auxiliary/control поля в этот numeric contract не включены, чтобы не распространять на них first-row предположение. `TimestampAnnotation` имеет статусы **LABELED / UNLABELED / AMBIGUOUS**: LABELED сохраняет canonical phase и cycle (известные алиасы `воздух/аналит/продувка` → `air/analyte/purge`); AMBIGUOUS не получает ни phase, ни cycle; UserLabel не восстанавливается. Расхождение normalized cycle при одинаковой phase также считается несогласованной annotation и даёт AMBIGUOUS; в текущем датасете таких групп нет. `AMBIGUOUS` не добавлен в `CLASS_NAMES`.

**Full-data integration validation (19.12.2026; фактически выполнен).** `normalize_timestamp_groups_csv` последовательно обработал ровно **6 021/6 021 accepted CSV** из inventory (6 040 всего; 19 rejected; 5 752 mapped; 269 explicitly UNMAPPED; 0 file errors). Фактические результаты: 19 146 133 logical rows; **13 855 216** unique/numeric groups; **LABELED 13 805 519**; **AMBIGUOUS 4 401** (1 483 blank+nonblank; 2 918 conflicting nonblank); **UNLABELED 45 296** (15 572 all-blank duplicate groups; 29 724 unique blank timestamps); rejected rows **0**; timestamp/temperature rejections **0**. LABELED unique/duplicate: 8 550 688 / 5 254 831; legacy equivalents: accepted 13 808 437, missing-label 46 779. Все ожидаемые агрегаты совпали; per-Pack и per-sensor shared aggregates совпали с PT-004D/conflict audit; 10/10 semantic guards pass; phase order purge→analyte→air во всех 6 021 файлах; все LABELED cycles = 1. Processing 714.6 s; peak working set 541 233 152 bytes. Отчёты: `%TEMP%\pt004d_grouped_full_validation_20261219.json` / `.md`. Partial smoke 8 файлов остаётся историческим; полный проход выполнен.

**Raw numeric preservation audit (19.12.2026; фактически выполнен).** Все 13 855 216 numeric groups (6 021/6 021 files, 0 file errors) сравнивались с независимым парсингом raw first row: timestamp, chip temperature values (27 710 432), R1–R17 values (235 538 672 cells), `ResistanceStatus`, valid mask и out-of-range mask. **0 mismatches** (raw_first_row_not_found=0; timestamp=0; temperature=0; resistance_value=0; resistance_status=0; valid_mask=0; out_of_range_mask=0; missing_expected_but_non_none=0). Processing 899.3 s; peak working set 553 218 048 bytes. Отчёт: `%TEMP%\pt004d_grouped_numeric_preservation_20261219.json` / `.md`. Это подтверждает, что numeric payload сохраняет исходные значения, missing остаётся None, а out-of-range значения не клипуются.

**Возможные решения.** (a) сохранить stable sort + keep_first; (b) при конфликтных labels оставлять строку с непустым label или отвергать конфликтную группу; (c) dedup по (Timestamp, UserLabel) / по отдельной фазе; (d) сохранять все строки и обрабатывать конфликты в segmentation. Проект выбрал отдельный grouped contract: numeric layer сохраняет один record на unique Timestamp, annotation layer получает LABELED/UNLABELED/AMBIGUOUS и не назначает phase для AMBIGUOUS; legacy row API сохранён.

**Научные последствия.** Duplicate rows составляют значительную долю; неправильный keep-first может удалить метку фазы или изменить R/температуру, если они различаются. Для R1–R17 и temperatures чипа равенство подтверждено dataset-wide audit; для phase/annotation и auxiliary semantics новые ограничения теперь реализованы в grouped contract.

**Необходимый тест.** Synthetic duplicate groups с разными комбинациями: exact duplicate, только aux, blank+nonblank label, несколько nonblank labels, R/chip differences; новый audit-скрипт + regression test; проверить counts и отсутствие raw values в отчёте. Реализовано: 16 synthetic tests нового grouped contract и 2 config tests; ограниченный real-data smoke — 8 файлов, 0 rejected, 7 AMBIGUOUS, phase first-appearance order purge→analyte→air во всех выбранных файлах; 19.12.2026 выполнен полный 6 021-файловый validation (см. выше и `%TEMP%`-отчёты).

**Статус:** **DECIDED (project contract; organizer parity не заявлена)** — numeric/annotation separation реализован, synthetic tests, ограниченный smoke и полный 6 021-файловый validation пройдены; legacy API сохранён; AMBIGUOUS не получает phase. Feature-level интеграция ambiguous points в будущую segmentation/compensation/testing остаётся открытой.

---

## 12. UserLabel repair

**Текущая реализация.** [csv_reader.py](../src/torch_native/preprocessing/csv_reader.py) поддерживает только `repair_policy="reject_malformed"`; при `strict_known_repairs` намеренно выбрасывает `NotImplementedError`, так как точные правила не опубликованы. Malformed quoting/row width fail-closed; строки с отсутствующими UserLabel/Cycle/температурой получают reason codes.

**Письменное описание.** Reference: EsmellRawDataset с `csv_repair="strict"` исправляет известные проблемы с неэкранированными UserLabel; неисправимые строки приводят к ошибке. Точные правила отсутствуют; [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md) говорит, что notebook/transform не предоставляются.

**Противоречия.** Legacy и описание ссылаются на repair, который не специфицирован; новый reader не выполняет эвристик. Полный PT-004D проход с `reject_malformed` дал 0 file errors и 46 779 missing-label rejects; это не доказывает отсутствие requirements для repair.

**Известные данные.** 6 021 accepted; 0 file errors; 46 779 `missing_user_label`; 19 rejected inventory — служебные CSV (16 без Timestamp/UserLabel, 3 пустых `errors.csv`). Точные malformed cases в данных не классифицированы как известные organizer repairs.

**Возможные решения.** (a) оставить fail-closed до получения правил; (b) реализовать известные repair rules после получения; (c) отдельный dataset-wide audit исходных malformed строк. Правила без ссылки на источник не добавлять.

**Научные последствия.** Неправильный repair может изменить метку/число строк; отказ может отбросить измерения. Влияет на accepted counts и сопоставимость с organizer features.

**Необходимый тест.** Synthetic unescaped comma/quoted UserLabel, malformed quotes, row width; fail-closed; после получения правил — exact fixture tests и сравнение с organizer reference.

**Статус:** **UNKNOWN**.

---

## 13. Phase order

**Текущая реализация.** Legacy [src/preprocessing.py](../src/preprocessing.py) группирует по `(UserLabel, Cycle)` в порядке первого появления и использует первые 3 группы; его константа `PHASE_ORDER = ("air", "analyte", "purge")` не используется в коде и не изменялась. [configs/baseline_protocol.json](../configs/baseline_protocol.json) теперь содержит `segments_expected_in_order = ["purge", "analyte", "air"]`; добавлен regression guard `tests/torch_native/test_phase_order_contract.py`. В первичном grouped-normalization audit отдельного phase-order/segmentation stage ещё не было; последующая P1/P2.3 реализация `segment_timestamp_groups` добавила continuous blocks и runtime order/Cycle guard (см. пп. 17 и 20).

**Письменное описание.** Группировка по `(UserLabel, Cycle)` и порядку первого появления; описание называет первые три группы «циклами 1–3», что не совпадает с данными.

**Противоречия.**
- Все 6 021/6 021 PT-004D файлов: ровно 3 группы, `cycle=1`, порядок первого появления **purge → analyte → air**.
- Описание всё ещё говорит «cycles 1–3»; `baseline_protocol.json` исправлен 19.12.2026 с air → analyte → purge на purge → analyte → air; organizer semantics отдельным документом не подтверждена.
- Позиционная формула `(first + third)/2 - second` при фактическом порядке даёт `(purge + air)/2 - analyte`; при другом порядке результат другой.
- Комментарии legacy используют индексы p1/p2/p3 как позиции, не по имени фазы.

**Известные данные.** PT-004D: 6 021/6 021 файлов, 3 groups, `cycle=1`, purge → analyte → air; missing phases = 0; incomplete cycles = 0; unknown phase labels = 0; 13 808 437 accepted rows. Full grouped validation 19.12.2026: 6 021/6 021 файлов, 13 805 519 LABELED groups; labeled phases purge 4 602 255, analyte 4 600 079, air 4 603 185 (сумма 13 805 519; соответствует accepted phase counts минус first-row phases 2 918 phase-conflict groups); все LABELED cycles = 1; first-appearance order purge→analyte→air и non-decreasing phase order во всех 6 021 файлах; 0 phase-order violations. Ограниченный smoke 8 файлов — исторический промежуточный шаг.

**Проверка consumers.** `segments_expected_in_order` не читается ни одним кодом/тестом; конфиг-потребители (`mox_prepare_manifest`, training/experiment scripts, `mox_exp008` для temperature range) используют другие ключи. `scripts/inspect_torch_normalized_csv.py` `EXPECTED_PHASES` — это presence set, а не chronology; legacy `PHASE_ORDER` не используется. Поэтому изменение значения конфигурации минимально и не меняет исполняемые consumers.

**Возможные решения.** Проект выбрал: (a) опираться на наблюдаемый порядок и добавить guard; (b) канонизировать phase aliases в annotation contract; (d) исправить `baseline_protocol.json` и закрепить guard. Последующее изменение: `segment_timestamp_groups` реализует named canonical phase blocks и runtime order/Cycle guard; phase-to-feature transforms всё равно должны адресовать фазы по имени, а не по позиции.

**Научные последствия.** Неправильный порядок меняет вычитаемую фазу и знак признаков; при данных этого датасета есть риск только при изменении схемы/новых файлах, поэтому guard обязателен. Организаторская семантика `air/analyte/purge` в этом контексте не подтверждена отдельным документом.

**Необходимый тест.** Synthetic файлы с альтернативными порядками и именами; проверить guard, маппинг ролей и compensation; реальные 6 021 файлов уже дают фактический порядок, но не laboratory reference. Config regression guard, synthetic segmentation tests и full 6 021 phase-order validation выполнены; P2.3 дополнил их exact-three-block/min-four readiness tests.

**Статус:** **DECIDED (project; observed data + config guard + full 6 021 order validation, 19.12.2026).** Это project contract для локальной реконструкции, не подтверждение organizer phase semantics. Runtime phase-order guard уже реализован в `segment_timestamp_groups`; последующая readiness synchronization и тесты описаны в пп. 17 и 20.

---

## 14. Channel-to-feature mapping

**Текущая реализация.** [contracts.py](../src/torch_native/contracts.py): `X [36,100]`; cooling rows 0–16 (+ shared temperature mask 17), heating rows 18–34 (+ shared temperature mask 35); legacy model flatten to 3600. `features.py` собирает shared temperature masks. **Обновление 20.12.2026:** `M_feature [2,17,100]` проходит через loaders/normalizer/training/inference; mask-aware `MLPClassifier` добавляет flattened mask к flattened masked X (7000 inputs), legacy 3600-input путь сохранён; checkpoint schema 2 поддерживает обе архитектуры. Подробности — [validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §11.

**Письменное описание.** 17 каналов R1–R17, две группы cooling/heating, общие mask rows, форма `(36, 100)`.

**Уточнение P2.2.** Empty channel не означает drop measurement. Маска в rows 17/35 — только общая temperature support; per-channel feature usability должна храниться отдельно как `[2,17,100]`. Значения для masked cells и способ передачи sidecar в модель должны быть согласованы до cache.

**Известные данные.** PT-004D: 11 полностью пустых R-каналов (R3–R10, R13–R15); активные каналы по Pack различаются: Pack_1 — R1, R2, R11, R12, R16, R17; Pack_2/3 — R1, R2, R11, R12; Pack_4 — R1, R2. Частично заполненные активные каналы тоже имеют missing. Feature cache нового pipeline не строился.

**Возможные решения.** (a) сохранить фиксированные 17 каналов и маскировать отсутствующие; (b) per-Pack active-channel mapping; (c) per-channel validity mask; (d) не менять layout до решения; (e) отдельно валидировать channel identity между A/B и Pack. Решение не выбрано.

**Научные последствия.** Изменение mapping меняет все 3600 входов и совместимость с checkpoint; cross-Pack переносы сравнивают разные активные каналы; shared masks смешивают temperature validity и channel presence.

**Необходимый тест.** Synthetic R values в известных позициях; проверить mapping rows/blocks/flatten; empty/partial channels; per-Pack masks; сохранить отсутствие NaN; сравнить с legacy как diagnostic.

**Статус:** **PROVISIONAL** — базовая форма `[36,100]` и canonical 17-channel order сохранены; per-channel sidecar задана документально, но Pack mapping/model/cache integration и organizer parity ещё не готовы.

---

## 15. Unknown nonempty UserLabel

**Текущая реализация.** Известные phase aliases (`воздух/аналит/продувка/air/analyte/purge`, casefold) канонизируются; unknown nonempty label сохраняется в `raw_user_labels`, а `_canonical_phase` возвращает stripped raw string. Поэтому при одинаковых unknown labels текущий код может выдать `LABELED` с raw phase; mixed unknown/known или blank+unknown дают `AMBIGUOUS`. В full 6 021 validation unknown nonempty phase labels = **0 groups / 0 rows**, поэтому guard 1 прошёл фактически, но **не является fail-closed code invariant** для будущих данных.

**Решение P2.3 (project policy).** Unknown nonempty phase не считается `LABELED`: нормализация должна возвращать `AMBIGUOUS` без phase/cycle, сохраняя исходную строку и diagnostic reason `UNKNOWN_PHASE_LABEL`. Это не удаляет numeric record. Существующая segmentation guard остаётся defense-in-depth для malformed внешних grouped objects. **Статус:** **PARTIALLY DECIDED** — семантика выбрана документально; normalizer и synthetic tests ещё не обновлены. В полном dataset audit unknown nonempty labels не наблюдались (0 groups/rows), поэтому full-data impact не ожидается по текущим фактам, но после implementation нужен focused/differential check.

---

## 16. Process phase vs seven-class classification target

**Разграничение (project clarification, DECIDED).**
- `UserLabel` phase (`purge`, `analyte`, `air`) — временная process-phase роль внутри measurement для будущей segmentation/compensation; это **не** seven-class target.
- Seven-class target contract: Pack-scoped classes `air`, `Analyte_1`…`Analyte_6`; источник — manifest `run_type`, а не phase label и не filename.

**Следствия.**
- Не маппить process-phase `air` в supervised class `air` и не выводить `Analyte_k` из phase `analyte`; class assignment остаётся за manifest.
- `AnnotationStatus` (`LABELED/UNLABELED/AMBIGUOUS`) — не class labels; `AMBIGUOUS` не входит в `CLASS_NAMES`; numeric groups с `AMBIGUOUS`/`UNLABELED` не получают класс через phase.
- Phase segmentation/compensation должна использовать canonical phase labels и явный guard порядка; seven-class training/inference остаётся на manifest `run_type`.
- Это project clarification, не подтверждение organizer phase semantics.

---

## 17. Phase segmentation integration (19.12.2026; P1 static-review fixes)

**Реализация.** `segment_timestamp_groups` строит continuous LABELED blocks по `(phase, cycle)`, с hard boundaries на phase/cycle changes, AMBIGUOUS/UNLABELED и timestamp gaps. Все исходные groups и numeric records сохраняются. Unknown phase в malformed LABELED annotation и LABELED без Cycle приводят к `PhaseSegmentationError`.

**P1 verification.** 10 synthetic tests; torch-native suite 229/229 OK на момент P1 closeout. Full-data timestamp-gap/segmentation audit прошёл по 6 021 accepted CSV с diagnostic 10× cadence cutoff; подробности в [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md). Это не означает, что новая P2.3 политика min-four-samples или unknown-label normalization уже реализована.

**P2.3 documented project contract.** См. [PT004 phase/sweep contract](PT004_PHASE_SWEEP_CONTRACT_2026-12-19.md): primary tie-break earliest; strict directional threshold ±0.2 °C; minimum 4 distinct temperature samples per sweep for cubic interpolation; exactly one ordered purge→analyte→air block triplet in one Cycle; split-phase and multi-cycle measurements remain diagnostic/non-ready; unknown nonempty labels are to become AMBIGUOUS at normalization boundary.

**Оставшиеся решения/реализация.** 10× gap cutoff остаётся PROVISIONAL diagnostic policy без production default. `PreprocessingSpec.sweep_tie_break_policy` currently remains None until synchronized to the documented earliest choice. `_build_segment` still needs explicit TOO_SHORT diagnostics; current `FEATURE_READY` only checks non-None bounds and does not enforce cubic's four-point minimum. Official phase/preprocessing parity is not confirmed.

---

## 18. Timestamp gap cutoff (19.12.2026)

**Наблюдения.** Dataset-wide read-only audit охватил 6 021/6 021 accepted CSV и интервалы только между соседними LABELED Timestamp внутри одной фазы и одного Cycle. Pack_1–3 имеют p50 100 ms для A/B; Pack_4 — p50 50 ms для A/B; UNMAPPED — p50 51 ms. Максимальный интервал — 7 600 ms в Pack_4 sensor A analyte phase. Полные distributions and Pack × sensor breakdown: [phase timestamp-gap audit](../reports/pt004d_phase_timestamp_gap_audit_20261219.md).

**Сравнение candidate policies.** Полный feature-ready impact audit использовал exact PhaseSegmentationResult.feature_ready property и сравнил baseline без практического time cutoff с multipliers 1.5×, 2×, 3×, 4×, 5× и 10×. При 10×: thresholds 1 000 ms для Pack_1–3, 500 ms для Pack_4 и 510 ms для UNMAPPED; feature-ready pairs 2 875/2 876 (99.9652%), файлы 6 020/6 021. Более низкие пороги теряют существенно больше paired records (5×: 13; 4×: 16; 3×: 23; 2×: 646; 1.5×: 1 443). См. [feature-ready policy audit](../reports/pt004d_feature_ready_gap_policy_audit_20261219.md).

**Project diagnostic choice.** Для завершения P1 выбран 10× median-cadence cutoff как консервативный diagnostic policy: он сохраняет почти все записи и выделяет одну measurement с крупной временной discontinuity. При cutoff 500 ms единственный flagged file — Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv; segment count 3→8, extra segments air +2/analyte +3, sweep completeness fails. Другие 269 UNMAPPED accepted files остаются feature-ready при 510 ms.

**Статус.** **PROVISIONAL (diagnostic only; Pack-specific config implemented 20.12.2026).** Номинальная cadence взята из эмпирического timestamp audit, а не из утверждённой acquisition specification. Это не organizer-confirmed rule и не production default. `max_timestamp_gap_ms` остаётся обязательным явным входом: provisional pipeline config задаёт Pack map `{Pack_1:1000, Pack_2:1000, Pack_3:1000, Pack_4:500}` с `gap_cutoff_policy=provisional_diagnostic_10x_cadence`; scalar config/`--max-timestamp-gap-ms` — явный all-Pack override. До production use нужно подтвердить допустимые pause/gap semantics по аппаратной/организаторской спецификации.

## 19. Дополнительные environmental signals как входные признаки

**Ответ организаторов (Q10, 18.12.2026, по сводной таблице пользователя):** «Да допускается использовать» BME688_H, BME688_T, BME688_P и другие environmental parameters.

**Статус:** **PARTIALLY DECIDED.** Допустимость использования разрешена. Engineering integration и пригодность каждого поля ещё не проверены; organizer permission не означает, что все auxiliary columns автоматически входят в model input.

**Проектное следствие.**
- Environmental inputs теперь являются разрешёнными кандидатами наряду с MOX R1–R17 и chip-temperature profile. Сохраняется sensor-isolated strict zero-shot: fit/tuning только на source TRAIN; target-side features могут использоваться только как обычные входы при target inference после fit, без target-side fit/calibration, синхронных A/B transforms, pair IDs или labels.
- До изменения production feature/cache contract проверить наличие каждого поля и долю finite/missing/non-numeric значений по Pack × sensor × class, единицы, диапазоны, временную семантику, одинаковость смысла между A/B и доступность в реальном deployment.
- **Duplicate Timestamp требует отдельной политики для auxiliary numeric values.** Dataset-wide duplicate audit зафиксировал различия BME688 в **2 650 653 duplicate groups** (R1–R17 и chip-temperature differences при этом были равны нулю). Текущий grouped numeric record сохраняет R/chip-temperature, но не задаёт BME aggregation/retention. Не применять молча keep-first/mean/last; сначала read-only исследовать количество raw rows в timestamp groups и значения BME, затем определить воспроизводимое per-field правило.
- Контролировать leakage: не включать metadata/контрольные поля, определённые после measurement или связанные с run_type, pairing, sensor mapping либо labels. Environmental signals не объединять между сенсорами; каждый CSV/сенсор обрабатывать независимо.
- Candidate environmental input set фиксировать явно в versioned PreprocessingSpec/feature fingerprint. Начать с отдельной ablation против MOX/chip-temperature reference; не выдавать её за уже реализованный primary pipeline до проверки доступности и preprocessing parity.

**Отложенная последующая задача.** Read-only BME/environmental-field inventory and duplicate-group audit across 6 021 accepted CSV, including per-Pack × sensor × class coverage, finite/missing/non-numeric values, basic ranges and within-Timestamp conflicts. This audit remains useful for a later environmental-input decision, but it is not the current next step. Do not choose keep-first/mean/last or change model inputs before a separate policy review.

---

## 20. Phase/sweep selection contract (P2.3, engineering synchronization completed 20.12.2026)

**Project decision set (not organizer confirmation).**
- Canonical phases: `purge → analyte → air`; aliases are case-insensitive after trim and limited to known English/Russian mappings in normalization.
- Unknown nonempty labels become `AMBIGUOUS`, with no phase/Cycle, preserved raw label and `UNKNOWN_PHASE_LABEL` reason; implemented at normalization boundary.
- Timestamp groups stay chronological. Phase/Cycle change, `AMBIGUOUS`, `UNLABELED`, and timestamp gap `>` explicit cutoff split continuous blocks; never merge across a boundary.
- Direction threshold: heating `ΔT > +0.2 °C`; cooling `ΔT < −0.2 °C`. Equal-to-threshold steps do not qualify. Chosen bounds include endpoints.
- The longest contiguous run wins. Equal-length ties use earliest start Timestamp (`sweep_tie_break_policy="earliest"`); this default is included in PreprocessingSpec schema v2 fingerprint. `latest` is diagnostic/research-only.
- Sweep detection and interpolation eligibility are separate. Cubic interpolation requires ≥4 distinct temperature samples; shorter detected runs retain diagnostic bounds/status `TOO_SHORT`, and absent runs are `MISSING`.
- One feature measurement must have exactly one continuous block each for purge/analyte/air, in this order, all carrying the same normalized Cycle; each block needs cooling and heating sweep with at least four samples.
- Split-phase and multi-cycle measurements are retained in diagnostics but are not converted into primary features; no automatic first-cycle choice, merging or cross-cycle averaging.
- `max_timestamp_gap_ms` remains an explicit argument with no production default; candidate 10× cadence is diagnostic-only.

**Implementation and evidence.** P2.3 normalization/segmentation/spec synchronization and regression tests were published. User confirmed full `tests\\torch_native` suite **245/245 OK (9.591 s)** after the CLI import-path fix. Full-data readiness differential covered 6 021 accepted files and 2 876 pairs; exact-gap inspection covered all 24 affected files and 30 events, 0 mismatches, 0 file errors. See [gap-policy audit](PT004D_GAP_POLICY_AUDIT_2026-12-20.md) and [exact-gap report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md).

**Статус:** **DECIDED (project implementation and local verification).** Organizer phase semantics and official preprocessing parity are not claimed. The production Timestamp gap rule remains unresolved (see Q17 in [organizer follow-up](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md)).

---

## 21. Full-data gap-policy differential audit under P2.3 (20.12.2026)

**Проверка завершена.** После реализации exact-three-phase-block / same-Cycle / min-four-sample readiness contract запущен `scripts/audit_feature_ready_gap_policies.py` на полном raw CSV dataset. Сравнение использовало непосредственно `PhaseSegmentationResult.feature_ready` и baseline без практического Timestamp gap cutoff.

**Coverage:** 6 040 inventory files; 6 021/6 021 accepted files evaluated; 5 752 accepted files mapped to manifest Pack/sensor and 269 UNMAPPED; 2 876/2 876 manifest pair rows evaluated under baseline and all six policies; 0 normalization rejects; 0 file errors. Baseline without practical time cutoff: 6 021/6 021 files and 2 876/2 876 pairs ready.

**Newly ineligible compared with no-cutoff baseline:**

| Policy | Files lost | Pairs lost | Pair retention |
|---|---:|---:|---:|
| 1.5× cadence | 2 593 | 1 443 | 49.8261% |
| 2× cadence | 680 | 646 | 77.5382% |
| 3× cadence | 24 | 23 | 99.2003% |
| 4× cadence | 16 | 16 | 99.4437% |
| 5× cadence | 13 | 13 | 99.5480% |
| 10× cadence | 1 | 1 | 99.9652% |

Pair losses are Pack-dependent: 1.5× loses all 793 Pack_1 pairs and all 643 Pack_4 pairs; 2× loses 438/793 Pack_1 and 207/643 Pack_4 pairs; 3× loses 1 Pack_1 and 22 Pack_4 pairs; 4× loses 16 Pack_4 pairs; 5× loses 13 Pack_4 pairs; 10× loses 1 Pack_4 pair. Packs 2 and 3 lose no pairs at 3× or above. Full ready counts, thresholds and coverage definitions are in [P2.3 gap-policy audit](PT004D_GAP_POLICY_AUDIT_2026-12-20.md).

**Interpretation / decision.**
- This run validates the P2.3 readiness implementation over all accepted raw CSV under explicitly parameterized cutoff scenarios.
- 1.5× and 2× produce large, strongly Pack-dependent losses. Multipliers 3×–10× preserve at least 99.2% of baseline-ready pairs overall, but still remove different records, primarily in Pack_4.
- **No production cutoff has been selected.** The 10× value remains provisional/diagnostic only; high retention is not evidence that the physical gap semantics are correct. `max_timestamp_gap_ms` remains an explicit input with no production default.
- Before a policy decision, inspect the concrete affected measurements at 3×/4×/5×/10× and the actual phase/Cycle gap durations, then resolve acquisition-pause semantics with organizer/hardware documentation where needed.
- No feature cache, training, inference, or target adaptation was performed. Official preprocessing parity is not claimed.

**Verification evidence:** user-confirmed `tests\\torch_native` suite 241/241 OK (5.982 s) and `py_compile` successful for the P2.3 source/test modules before this read-only full-data audit.

---

## 22. Exact Timestamp-gap case inspection under P2.3 (20.12.2026)

**Проверка завершена на всех затронутых файлах.** После исправления прямого CLI import path запущен `scripts/inspect_feature_ready_gap_cases.py` на локальном inventory и JSON P2.3 differential audit.

- User-confirmed `tests\\torch_native` full suite: **245/245 OK (9.591 s)**.
- Affected files inspected: **24/24**.
- Unique adjacent same-phase/Cycle Timestamp-gap events: **30**.
- Cumulative event counts by candidate policy: **3× — 30; 4× — 20; 5× — 17; 10× — 5**.
- Consistency mismatches against each file/policy's audit `added_segments_by_phase`: **0**.
- File errors: **0**.

Относительные gap bands (для каждого файла используются его Pack-specific nominal cadence): `(3×,4×]` — 10 events; `(4×,5×]` — 3; `(5×,10×]` — 12; `>10×` — 5. В сумме 30 уникальных gap events, расположенных в 24 файлах; несколько файлов содержат более одного gap.

**Что подтверждено:** timestamp-gap boundaries в raw normalized groups полностью объясняют добавленные сегменты по фазам, зарегистрированные предыдущим differential audit. Сравнение строгое (`gap_ms > threshold_ms`), только для соседних LABELED групп одинаковой phase и normalized Cycle; annotation/phase/Cycle transitions сами по себе не считаются time-gap events. Нулевые mismatch подтверждают согласованность inspector и segmentation audit на всех проверенных файлах.

**Чего результат не подтверждает:** физическую допустимость/недопустимость паузы определённой длительности; organizer/hardware rule; production gap cutoff; official preprocessing parity. 10× остаётся diagnostic-only, и никакой production default не выбран.

**Review точных строк завершён (20.12.2026).** Пользователь передал все 30 событий из локального JSON inspector: 24 файла, 199–7 600 ms, все Cycle 1; фазы purge/analyte/air — 10/8/12. Pack breakdown: Pack_4 — 28 (A — 25, B — 3), Pack_1 — 1, UNMAPPED — 1 (хотя path начинается с Pack_1; метаданные inspector оставлены UNMAPPED). Пять событий >10× сосредоточены в одном Pack_4 sensor-A Analyte_6 файле: 3 analyte gaps (901, 7 600, 7 501 ms) и 2 air gaps (4 050, 5 700 ms). Полная таблица UTC boundaries и CSV line pairs: [exact-gap inspection report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md). Многие более короткие Pack_4 gaps 199–450 ms близки к 4–9 × 50 ms cadence; совпадение с cadence grid не раскрывает причину пауз. Нужна acquisition/device specification или явная organizer clarification. **Production cutoff не выбран; 10× остаётся diagnostic-only.** Feature cache и training остаются заблокированы другими открытыми P2 policies.

Подробный безопасный агрегат: [PT-004D exact-gap inspection report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md).

---
## 23. PT-004G code review fixes — mask-aware ML path, eligibility, Pack gap map (20.12.2026)

- **M_feature end-to-end:** `dataset`/`paired_transfer` loaders возвращают `feature_masks [N,2,17,100]`; `fit_normalizer`/`apply_normalizer` принимают optional mask, исключают sentinel zeros из статистик и сохраняют zero sentinel в invalid positions; `train_source_model` принимает `feature_mask`/`validation_feature_mask`; mask-aware `MLPClassifier` (7000 inputs = flattened masked X + flattened M_feature) используется в training/inference; legacy 3600-input X-only модель/checkpoint сохранены. Checkpoint schema 2 поддерживает обе архитектуры (`mlp_3600_128_64_7_gelu`, `mlp_7000_128_64_7_gelu`).
- **Eligibility:** технический `feature_ready` отделён от `classification_eligible = M_feature.any()`. Pipeline result: `has_feature_support`, `no_feature_support`, `eligibility_status`, `diagnostic_codes`. Cache builder пишет no-support в diagnostics (`status=no_feature_support`, `technical_status=feature_ready`) и `feature_ineligible_manifest.csv`, сохраняя artifacts; main `feature_manifest.csv` только eligible. Loaders/training отвергают no-support; paired plan пропускает no_feature_support rows.
- **Gap config:** main provisional config использует `max_timestamp_gap_ms_by_pack` (Pack_1–3 1000 ms, Pack_4 500 ms) и `gap_cutoff_policy=provisional_diagnostic_10x_cadence`; unknown Pack fail closed. Cache builder резолвит cutoff per Pack; manifest/mask manifest/metadata получают per-Pack resolved versions; metadata — `resolved_gap_cutoffs_ms`, `pack_preprocessing_versions`. Pack map входит в SHA-256 fingerprint; base identity и per-Pack resolved identities различаются.
- **Checks:** py_compile exit 0; new `test_mask_aware_pipeline.py` 6/6 и `test_feature_eligibility_and_gap.py` 5/5; full `tests\torch_native` **263/263 OK (16.733 s)**; bounded real smoke 4 pairs/8 files: all technical feature_ready, 3 eligible pairs + 1 no_feature_support pair (Pack_4 A shared support 0), gap cutoffs 1000/500, loader rejection/audit load verified. Full cache/training не запускались. Детали — [validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §11, [work plan](WORK_PLAN_PYTORCH_ONLY.md) PT-004G, [project status](PROJECT_STATUS.md).

## Актуальные открытые вопросы и следующий шаг (20.12.2026)

Четыре актуальных organizer questions остаются без ответа и перечислены с draft письмом в [ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md): exact A/B experiment-pair mapping and measurement pairing; BA aggregation across four experiments and both directions; resampling/time-base and production Timestamp-gap semantics with baseline fs=40 Hz; mapping UserLabel phases `purge/analyte/air` to physical p1/p2/p3 plus repeated/multi-Cycle policy.

**Не являются открытыми вопросами:** compensation sign (baseline air−p2) и interpolation domain/order (cubic R(T), then G=1/R). Эти решения явно заданы исходными документами. Полная numerical parity с отсутствующим organizer transform code не доказана. Остаются provisional/unknown: resampling and production gap cutoff, physical phase mapping, filter implementation/edge/short-series, monotonicity, CSV repair, missing/invalid resistance handling, channel validity, spline boundary details and model-side policy. Timestamp-gap settings 1 000 ms (Pack_1–3) / 500 ms (Pack_4) в provisional config — **PROVISIONAL / diagnostic-only**, не official cutoff.

`configs/pt004_provisional_pipeline.json` уже содержит baseline-aligned compensation/interpolation choices; не менять его ради дублирования этих значений. Q10 permission for BME/environmental inputs is resolved; Q13 air semantics is answered per prior user-reported clarification without an attributed date/source; Q15 target adaptation remains optional and does not block strict zero-shot.

**Current next gate:** получить ответы на четыре актуальных вопроса, внести подтверждения/неопределённости в этот register, определить необходимость реальной новой config version и выполнить bounded real-data smoke после закрытия нужных policies. Full cache/training remain blocked. Read-only BME/environmental audit remains a separate later task, not the current priority.

Legacy [src/preprocessing.py](../src/preprocessing.py), EXP-001–013, old NPZ/cache and historical experiment reports are not modified by this decision register.


## 24. P3 seven-class metadata manifest and source-fold preflight (20.12.2026)

**P3 completed locally at code HEAD 910ebdb10618f097101f9afd129bd7639a8e9dd9.** User confirmed py_compile for scripts/mox_prepare_manifest.py and tests/torch_native/test_manifest_protocol.py; focused manifest protocol suite **3/3 OK**. The report writer was fixed to emit actual newline characters, with a regression assertion for a multi-line Markdown report.

The user generated the separate local-only output reports/competition_transfer_7class/ from the strict-sync metadata and configs/competition_transfer_protocol.json. Results:
- 2,876 candidate paired rows;
- 2,868 primary-CV rows;
- 429 supervised air rows;
- 8 rows excluded because Pack_4 / 2026-10-22 is sparse;
- 197 quality-warning rows retained for later analysis;
- 12 Pack/date folds, each with all seven classes in both TRAIN and TEST.

The local read_source_train_plans() call consumed the generated measurement/fold manifests and built 12 SourceTrainPlan objects. Each had all seven Pack-scoped classes and no TRAIN sample from its held-out date. TRAIN sizes: Pack_1 624/426/536; Pack_2 228/187; Pack_3 933/662/675/805; Pack_4 560/332/378.

**Interpretation:** P3 validates metadata generation, class coverage and date exclusion in source plans. It does not validate real feature tensors, paired target inference, organizer-approved pair mapping, evaluation aggregation or model quality. Candidate exp-pair map remains provisional. Local report/cache/artifacts remain user-owned and must not be overwritten or staged automatically.

**Next gate:** obtain the four pending organizer clarifications (experiment A/B and per-measurement pairing; BA aggregation; timestamp resampling/gap semantics; physical p1/p2/p3 mapping and repeat/multi-Cycle policy). Full cache and training remain blocked until the relevant preprocessing/evaluation decisions are resolved.
