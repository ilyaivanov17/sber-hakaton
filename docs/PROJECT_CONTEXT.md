# MOX Gas Sensor Transfer - Current project context

Last verified: 2026-12-27 / W0046 organizer transcript supplement. Repository: ilyaivanov17/sber-hakaton. Main: a04df4714ea844e38de31f34a296ab8f4c67b1e7. PR #8 remains open/unmerged at head 6c4d9506b445a3cd3cc8e2b3ed17c539cd4b379b. W0045/W0046 are published on `research/w0045-phase-residual-static-review-20261227`, latest commit 0c95068b2472013d487ed98895020663e5bc0ee6; draft PR #9 is stacked on PR #8: https://github.com/ilyaivanov17/sber-hakaton/pull/9. Current local working copy: separate worktree branch `research/w0045-phase-residual-static-review-20261227` at 0c95068b2472013d487ed98895020663e5bc0ee6. Original clone and its untracked artifacts are preserved. W0044 is read-only Source A-side selector evidence; W0046 clarifies Q40 organizer semantics, while executable event-mask validation remains open. Pack_3 official-roster membership remains unresolved only for official-coverage claims; local 1,025-pair cohort is fixed. W0036 experiment hold remains active.

## Current snapshot - W0046 (2026-12-27)

- Additional organizer ASR transcript has been incorporated; the Q&A register and W0046 supplement separate direct answers from pending scoring/calibration questions and unfulfilled promises.
- Q40 semantic meaning is now clarified: only informative V-shaped cooling/heating sweeps are target-eligible; gas replacement, ~300 °C service holds, short transition loops and unstable service segments are excluded. Ordinary monotonic V-sweep crossings near 300 °C remain eligible. ~175 °C was a setpoint description, not a universal lower cutoff; exact event boundaries remain unvalidated.
- BME remains optional, weakly informative and absent/all-zero tolerant. Per-Pack target batches contain all seven classes; expected size ~100+; batches are evaluated Pack-by-Pack, but per-file inference is the operational objective.
- Organizer-described target information modes: unlabelled target Pack (preferred), Pack plus a few labelled target samples, or Pack plus labelled synchronized examples. Exact allowed counts and official scoring mode remain unresolved.
- Common-frequency downsampling is allowed; exact anti-alias/resampling details are not specified. Pack-local analyte semantics remain mandatory.
- Q43/Q55/Q57 (official mode, BA aggregation and exact calibration rules), Q50 (OS), physical exp→A/B/p1-p2-p3 map and delivery of the promised two-chip dataset remain open/unconfirmed.
- W0036 hold remains: no candidate implementation/tests/training/inference/Target access/calibration/cache build/experiment. Q40 organizer semantics are clarified, but event-mask implementation/validation is still open.
- Current source: `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`; detail: `docs/W0046_ORGANIZER_TRANSCRIPT_SUPPLEMENT_2026-12-27.md`; event contract: `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`; pending questions: `docs/ORGANIZER_OPEN_QUESTIONS_MOX_W0046_2026-12-27.md`.

## Historical/current-previous snapshot - W0045 (2026-12-27)

- Selected one design-only candidate: three separate masked blocks (purge reference, analyte-minus-purge response, post-air-minus-purge recovery residual) on the same 128/64 GELU/dropout-0.20 MLP topology; matched control is PT-005 recomputed on identical raw observations and eligibility support.
- Owner-confirmed local Pack_3 Source working cohort: 1,025 paired IDs. Retain all 1,025 for local Source-only work; do not claim official 1,024-core membership. This is no longer a blocker to the local cohort.
- Static code review: baseline MLP consumes 7,000 inputs; the phase candidate draft consumes 20,400 (three 3,400-value blocks plus their masks). Dense-layer forward cost is 904,640 vs 2,619,840 MAC/sample (2.896x). This is an analytical count only, not a measured per-fit compute budget.
- The existing model, contracts, normalizer and trainer are fixed to baseline `[N,36,100]` + `[N,2,17,100]` interfaces. Candidate requires a separately versioned phase-input contract, Source-TRAIN-only normalizer and trainer/model adapter. No code change is authorized yet.
- W0036 hold remains: Q40 event-level eligibility, independent authorized Target validation for final KPI claims, complete preregistration and measured per-fit compute budget remain open. No implementation, tests, training, inference, Target access, cache build or experiment.
- Current design/status: `docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md`; W0044 evidence: `docs/W0044_SOURCE_A_Q40_SELECTOR_TRACE_AUDIT_2026-12-27.md`.

## Historical snapshot - W0044 (superseded by W0045)

- Dataset extraction: 6,021 CSV files; all four Pack filename sets match the prior extraction. No roster sidecar is included.
- Read-only W0044 Source A-side trace audit: 2,863 feature-ready files from the per-file metadata JSONL / 8,589 phases; exactly two smoothed 295–305 °C crossings per selected phase, no within-band reversals; maximum dwell 0.703 s.
- Duplicate caveat: 2,629,698 repeated-timestamp rows skipped by existing `keep_first`; 2,169 later rows differed on audited phase/mean-temperature fields. No policy change.
- Q40 remains not officially proven; Pack_3 exact 1,024-ID core remains blocked. No model experiment, Target access, training, inference, cache rebuild or preprocessing change. W0036 hold remains active.
- Full audit and scope: `docs/W0044_SOURCE_A_Q40_SELECTOR_TRACE_AUDIT_2026-12-27.md`.

## Historical snapshot — W0037 (superseded by W0044)
- PR #5/#6/#7 merged. PR #8 remains open against main and unmerged. The worktree snapshot previously showed 3,277 untracked paths; they remain preserved.
- PT-005 cache fingerprint unchanged: 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743. No rebuild; 4 workers selected by exact-parity benchmark.
- Actual EXP-025 run-bound Source CV: 72 fits, 12 date folds, 72 prediction files / 17,193 prediction rows; equal-weight 8-context mean run BACC 0.281841 and mean across 72 run rows 0.283834. A->B 0.303006; B->A 0.260676. Actual run is cross-sensor only; no same-sensor controls.
- EXP-026 matched common-ID control: 2,863 IDs; cross 0.283834 vs same 0.487901; paired delta -0.204068; cross lower in 71/72.
- EXP-027 Source diagnostic: 2,863 common-ready pairs, 78/112 primary cells repeatable. Only Pack_3/Pack_4 pass breadth (6/7 local classes each); overall 2/4 vs 3/4 required = NO-GO. Do not rerun or relax gates.
- EXP-028 corrected run-bound Source OOF decomposition complete. It used the actual EXP-025 aggregate metric files, EXP-026 2,863-ID confusion matrices and EXP-027 primary shift summaries. See docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md. Corrected local outputs: reports/exp028_source_oof_error_decomposition_final_20261227/.
- EXP-028 validated 72 actual run metric rows, 504 per-class rows, 24 date/direction summaries, 168 class/fold rows, 56 Pack/direction/class summaries, 1,176 confusion cells, 8 EXP-026 common-ID contexts and all 112 EXP-027 primary shift cells. Integrity summary SHA-256: 01b4d66039d0e19e3900fba315fd8e8a373cde5d2dd33b057138706296fb94ab.
- **Provenance erratum:** reports/exp025_pt005_pack_local_source_cv_20261225/summary.json belongs to a distinct 2,867-ID lineage (fingerprint 5cd080... / prereg SHA 174b8b80...). Its companion preflight says preflight_only=true/training_performed=false, while the summary claims training_performed=true and 72 fits / 144 OOF prediction sets; this conflict is unresolved. It is not the actual 2,868-ID run manifest. Actual EXP-025 aggregates are under artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/; EXP-026 supplies the separate same-sensor comparator.
- Organizer Q&A is a shared multi-participant register. Q13 confirms UserLabel order purge -> analyte -> air; Cycle=1 is historical. Q40 target restrictions, Q61 below-200 C eligibility, Q58 Pack-local chemistry and physical A/B mapping, and scoring/calibration aggregation remain blockers.
- M23 remains frozen/unimplemented/untrained. M0/PT-004/P8 defaults unchanged. PT-005 is not production-approved. No Target access, training, inference, calibration, transform fitting, clipping or cache rebuild occurred in W0035.
- Execution rules and progress-report format: docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md. W0035 runner passed py_compile; full regression was not rerun because this was a read-only aggregate and documentation task.

## W0037 data/physics root-cause review
- New evidence synthesis: docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md. No new experiment, raw CSV processing, cache read/rebuild, training or Target access.
- Confirmed ontology issue: old M13 pooled loader strips Pack prefix from Analyte suffixes; Q58 says suffixes need not be chemically equivalent. Keep Pack-local labels.
- PT-004 old Pack_4 selector failed the broad full-V diagnostic; PT-005 now uses a shared-trough paired V selector but exact Q40 boundary and Q61 below-200 eligibility remain unresolved.
- M_feature compensation removes separate absolute pre/post phase levels; M10 suggests useful phase/residual information exists within sensor, but that representation did not improve mean cross-sensor transfer.
- EXP-026 matched Source same/cross gap -0.204068; EXP-027 found heterogeneous shifts without a universal correction. R11/R12 support and ADC censoring are not uniform.
- No causal root has been isolated. EXP-029 and new model runs remain on hold.

## W0036 strategy decision
- Stop the sequence of diagnostics without a demonstrated path to Target performance. EXP-029 is explicitly NOT authorized; W0035's proposed next task is superseded.
- M18 remains best historical Target reference 0.406282. M20 Target 0.404075 and M22 Target 0.403021 did not improve it; Source CV gains did not translate to Target. M21 failed Source gate and was not Target-evaluated.
- EXP-025-028 are completed evidence, not a reason for another numbered diagnostic. EXP-026's matched Source same/cross gap is 0.487901 vs 0.283834; EXP-027 broad hypothesis is NO-GO; EXP-028 is descriptive, not causal.
- The local Target holdout is reused. Do not use it for repeated candidate selection. Resolve official scoring, Q40/Q61 feature eligibility, Q58 pack-local chemistry and physical A/B mapping before final candidate design.
- No new model run, Target access, preprocessing change, calibration, cache rebuild or production promotion until the W0036 decision gates pass. See docs/RESEARCH_STRATEGY_RESET_2026-12-27.md.

## Historical snapshot - W0033 (superseded by W0034)
- PR #5/#6/#7 merged. Existing untracked data/artifacts preserved.
- PT-005 cache fingerprint unchanged: 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743. No rebuild.
- EXP-026 read-only audit complete: cross Source BACC 0.283834 vs same-side 0.487901; paired delta -0.204068; cross lower in 71/72. Common-ID comparison: 2,863 IDs, delta -0.204003.
- EXP-027 Source diagnostic complete: 2,863 common-ready pairs, 112 pooled primary cells, 78 repeatable. Only Pack_3 and Pack_4 pass the Pack-level breadth gate (6/7 local classes each); Pack_1 and Pack_2 fail. The registered 3-of-4 Pack criterion was not met: broad hypothesis NO-GO.
- Primary common-mask coverage at >=200 C (median date-stratum summaries): P1 84.9%, P2 79.1%, P3 96.5%, P4 95.3%. Low-temperature <200 C is sensitivity-only.
- Outlier sensitivity did not change primary pooled medians/effects/signs/decisions. EXP-026 census grid_temp_c mismatches PT-005 grid for 13/13 flags; recompute from grid_index + config.
- The organizer Q&A is a shared multi-participant register. Q13 confirms UserLabel semantic order purge -> analyte -> air; Cycle=1 is historical. Q40 prohibits service zones for target use but allows research. Q61 below-200 C feature eligibility remains unanswered.
- Q58 forbids pooling local Analyte suffixes across Packs. Physical experiment-to-sensor A/B mapping remains missing. Q43/Q55/Q57 scoring/calibration and BA1/BA2 aggregation remain open.
- Actual EXP-025 run manifest binds to the original 2,868-ID prereg restored in this branch at its original path (SHA 3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684). Actual metrics are under artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/; PR #8 is open, not merged. The separate 2,867-ID summary lineage has conflicting preflight and summary training-status metadata and is not the actual run-metric source.
- M23 remains frozen/unimplemented/untrained. PT-005 not production-approved. M0/PT-004/P8 unchanged.
- No training, Target inference, calibration, clipping or production change in W0031-W0033. Latest integrated full suite remains 411 PASS / 0 FAIL / 0 ERROR / 10 CUDA SKIP; EXP-027 py_compile and run passed.
- Details: docs/EXP-026_AGGREGATE_AUDIT_2026-12-27.md; docs/ORGANIZER_QA_APPLICABILITY_2026-12-27.md; docs/EXP-027_SOURCE_DIAGNOSTIC_RESULTS_2026-12-27.md; docs/RESEARCH_WORKLOG.md W0031/W0032/W0033.

## Исторический snapshot — 21.12.2026

Кодовый baseline: 333829e; P4/P5 reports publication: 5115a4c; документация дополнительно синхронизирована после публикации. PR #1 в main открыт как Draft; main не изменялась.

- P4: full seven-class cache, 48 source-CV runs и 32 strict zero-shot transfer runs, 0 errors; агрегированные отчёты, confusion matrices и Pack_4 diagnosis опубликованы.
- P5: compliant Windows 11 x64 / Python 3.12.1 clean CPU-only venv; Python 3.10.20 — дополнительный диагностический прогон ниже конкурсного минимума. Full P4/P5 evaluation воспроизведён полностью, включая prediction/summary SHA-256.
- Pack_4 no-support подтверждён пустым общим температурным окном purge/analyte/air; preprocessing остаётся без изменений.
- MLP — provisional source-CV candidate (mean BA 0.4318 vs CNN 0.4023); cross-sensor target BA остаётся слабым (primary diagnostic mean около 0.2581); окончательный победитель не объявлен.
- Raw CSV, local feature caches, venv, checkpoints и sample-level predictions намеренно не коммитятся.
- Подтверждённые пары Pack: Pack_1 exp150↔exp151, Pack_2 exp161↔exp165, Pack_3 exp167↔exp168, Pack_4 exp171↔exp172. Физическое соответствие experiment→sensor A/B остаётся открытым.
- Q11/Q15 (score aggregation и held-out/deferred/hidden protocol) без ответа; Q12 задаёт предпочтение strict zero-shot, но не полную formal adaptation policy; Q13 разъясняет историческое значение Cycle=1; Q16 разрешает сдачу без ready weights при полном retraining; Официальное Положение (PDF в корне репозитория) требует Windows 10–11 или Ubuntu 22.04+, Python >=3.11, x64, RAM до 32 GB; local-only training/evaluation, no external services, reproducible retraining with seeds/configs/library versions. Эти требования supersede более ранний Q17 (Ubuntu 24/26, Python >=3.10).
- Локальная работа пользователя ведётся только в Windows. Windows 11 + Python 3.12.1 + x64 подтверждены; Python 3.10.20 не является compliant. Установленная RAM — 32 GB по подтверждению пользователя; независимый hardware inventory ассистентом не выполнялся; Ubuntu runtime не проверялся, но Windows официально разрешён.

## Исторический инженерный checkpoint PT-004 от 20.12.2026

- **PT-004H source-only workflow integration реализована** на code HEAD 539accb56fc8f307be5d3ec599839358eafa6099. SourceTrainPlan строится из полного measurement manifest / original fold assignments; eligible unpaired source records допустимы в source TRAIN; target TEST остаётся строго paired; target features загружаются только после source fit; fold inference требует точного совпадения target dates с source test date.
- **Пользователь подтвердил локальные проверки code HEAD:** py_compile завершился успешно; test_source_only_workflow — 6/6; полный tests/torch_native — 272/272 OK. Это результаты присланного пользователем Windows CMD лога, не независимый запуск ассистентом.
- **Raw→feature pipeline/cache builder и mask-aware ML path реализованы provisional.** Bounded smoke PT-004F/G: 4 manifest pairs / 8 sensor files, 8/8 technical feature-ready, 3 eligible pairs + 1 no_feature_support pair. Full cache не строился; training/inference и BA новой реализации не измерялись.
- **Официальные baseline choices сверены с исходниками:** compensation `(p1+p3)/2−p2` (`air−p2`); interpolation — cubic по сопротивлению R, затем reciprocal `G=1/R`; Butterworth fs=40 Hz, fc=1 Hz. См. конкурсное задание стр. 3 и [pipeline description](<../2026.07.14 - data_preprocessing_pipeline.md>) §§4–5.
- Технический слайд стр. 6 показывает `p2−p2_air`, но примечание отсылает за знаком baseline к pipeline description. Поэтому знак baseline уже не является открытым вопросом. При этом parity нашей реконструкции с закрытым example_run/transform code всё ещё не доказана.
Q13 confirms UserLabel semantic order purge -> analyte -> air; Cycle=1 is historical and is not a physical cycle index. The remaining implementation-level check is how this semantic order maps onto software aliases p1/p2/p3; inspect the actual feature-builder rather than inferring aliases from their names.
- Read-only BME/environmental audit — последующая отдельная задача. Q10 о разрешении BME688_H/T/P и других environmental fields уже закрыт положительным ответом.

## Неизменные правила оценки

- Competition task uses seven Pack-scoped classes in fixed order: air, Analyte_1…Analyte_6. Historical EXP-001–013 and six-class metrics/configs remain unchanged.
- Primary baseline is strict zero-shot: fit on source sensor only; no target TRAIN, target labels, paired target features, calibration or target adaptation during fit.
- A→B and B→A remain separate transfer tasks. A→A/B→B are diagnostic same-sensor controls.
- Measurement/sample is the unit of observation. Do not randomly split individual timestamp rows.
- Source-side LODO is inner-validation/diagnostic only; paired cross-sensor TEST is built from strict matched sensor-specific records.
- Target features are loaded only after source fit; labels are used only by the evaluator after predictions.

## 1. Задача

Проект выполняется для хакатона Сколтех × Сбер. Цель — разработать воспроизводимый preprocessing и/или ML-метод, который обучается на одном экземпляре MOX-газового сенсора и переносится на парный аналогичный сенсор с минимальной потерей качества.

Главный сценарий:
- A — один сенсор;
- B — второй сенсор;
- A→B — обучение на A, проверка на B;
- B→A — обучение на B, проверка на A.

Исторические EXP-001–013 использовали шесть классов Analyte_1…Analyte_6. По ответу организаторов от 18.12.2026 конкурсная задача включает также air как полноценный седьмой supervised class. Current canonical order: Pack::air, Pack::Analyte_1 … Pack::Analyte_6. Классы не объединяются между Pack.

## 2. Источники и качество подтверждения

В корне репозитория лежат официальные документы:
- Challenge_final_Задание.pdf — задание;
- Technical_description_design_Описание_принципа_действи_системы.pdf — техническое описание;
- Положение_хакатона_Сколтех_Сбер_ценные_призы.pdf — положение.

Также в корне лежит текстовое описание preprocessing: 2026.07.14 - data_preprocessing_pipeline.md.

Q13 confirms UserLabel semantic order purge -> analyte -> air; Cycle=1 is historical and is not a physical cycle index. The remaining implementation-level check is how this semantic order maps onto software aliases p1/p2/p3; inspect the actual feature-builder rather than inferring aliases from their names.

Пары экспериментов также предварительные:
- Pack_1: exp150 ↔ exp151;
- Pack_2: exp161 ↔ exp165;
- Pack_3: exp167 ↔ exp168;
- Pack_4: exp171 ↔ exp172.

Наличие одинаковых времён в именах файлов и высокая синхронизация строк не доказывают, что это официально утверждённые физические пары. Нужно подтверждение организаторов.

## 3. Данные и единицы наблюдения

Исходный датасет, по текущей инвентаризации:
- около 6 021 CSV-файла;
- около 19,1 млн строк;
- четыре пакета Pack_1…Pack_4.

Структура локального датасета ожидается примерно такой:

~~~text
<DATA_ROOT>/
  Pack_1/
  Pack_2/
  Pack_3/
  Pack_4/
~~~

Один measurement-файл Analyte_n — один sample. Парные файлы A/B одного запуска образуют один sample_id. Временные строки одного measurement не являются независимыми объектами train/test.

### Строгая синхронизация

Полная проверка от 17.12.2026:
- обработано 2 876 кандидатных пар файлов, ошибок — 0;
- сопоставлено one-to-one 9 073 133 строки;
- агрегированное покрытие строк: A — 99,9183%, B — 99,9004%;
- медианный абсолютный сдвиг p50 по файлам — 0,035 с, p95 — 0,087 с; максимальный сдвиг — 1 с;
- совпадение известных фаз UserLabel — 99,8207%.

Ограничения:
- у стороны B есть 269 дополнительных файлов Pack_1 без пары на стороне A;
- у одной пары Pack_4 / Analyte_6 на стороне B 518 строк без пары, покрытие B — 85,79%;
- 16 211 несовпадений фаз среди 9 043 420 строк с двумя известными фазами; основная концентрация расхождений — Pack_3 и границы переключения фаз.

Подробности: reports/strict_sync/review_2026-12-17.md.

### Основной CV-набор

После отбора primary-CV measurements:
- 2 439 парных измерений;
- feature extraction выполнен для всех 2 439, ошибок — 0;
- 12 date-blocked folds: Pack_1 — 3 даты, Pack_2 — 2, Pack_3 — 4, Pack_4 — 3;
- дата Pack_4 2026-10-22 исключена из primary CV по причине неполного состава классов/записей;
- классы остаются pack-scoped.

Основные файлы:
- reports/baseline/measurement_manifest.csv;
- reports/baseline/fold_assignments.csv;
- reports/baseline/fold_summary.csv;
- configs/baseline_protocol.json.

## 4. Текущий preprocessing и признаки

Основной код: src/preprocessing.py. Эталонное текстовое описание: 2026.07.14 - data_preprocessing_pipeline.md.

### UserLabel phase semantics and software indexing

The historical feature manifest (17.12.2026) found a consistent observed order `purge -> analyte -> air` on both sides in 2,427 successfully reprocessed measurements. Organizer Q13 subsequently confirmed that each measurement has three sequential thermal cycles: air purge, analyte exposure, then air purge. `UserLabel` identifies these phases in that order. `Cycle=1` is historical and has no separate physical-cycle meaning for these data.

The old `configs/baseline_protocol.json` expectation `air -> analyte -> purge` was corrected on 19.12.2026 to `purge -> analyte -> air`; regression guard: `tests/torch_native/test_phase_order_contract.py`. Q13 resolves the semantic phase order. It does **not** make every positional alias (`p1/p2/p3`) self-explanatory: inspect actual code and stored phase order rather than inferring software indices from their names. Twelve historical records marked `cached` were not covered by the original phase-order audit.

## 5. Протокол оценки

Основной протокол находится в configs/baseline_protocol.json и experiments/exp001_baseline_protocol.md.

- Split: leave-one-acquisition-date-out внутри каждого Pack.
- В каждом fold одна полная дата — TEST, остальные допустимые даты — TRAIN.
- Парные A/B файлы одного sample_id должны находиться в одном split.
- Scaler обучается только на source-side TRAIN.
- Для A→B: обучение на A TRAIN, тест на B TEST.
- Для B→A: обучение на B TRAIN, тест на A TEST.
- A→A и B→B — внутрисенсорные диагностические контроли.
- Главная метрика — balanced accuracy (BA); дополнительно macro precision, macro recall и confusion matrix.
- Dummy_prior — базовая модель контроля.
- При шести классах BA около 0,1667 соответствует уровню случайного/тривиального baseline в текущем протоколе.

Не объединять классы из разных Pack и не смешивать две transfer-направленности без явного описания.

## 6. Архитектура репозитория

~~~text
AGENTS.md                         инструкции AI/разработчикам
README.md                         краткая точка входа и ссылки
docs/PROJECT_CONTEXT.md           постоянный технический контекст
docs/PROJECT_STATUS.md            актуальный статус и следующие шаги
docs/official/                    официальные документы/ссылки
experiments/                      гипотезы и протоколы экспериментов
configs/                          JSON-конфиги протоколов
src/preprocessing.py              реконструкция preprocessing
scripts/                           CLI для диагностики и экспериментов
tests/                             синтетические unit/regression tests
reports/                           агрегированные выходы и интерпретации
data/raw/                          локальные исходные данные, Git ignored
data/processed/                    локальные feature caches, Git ignored
models/checkpoints/                локальные модели, Git ignored
~~~

### Главные скрипты

| Скрипт | Назначение |
|---|---|
| scripts/inspect_mox_dataset.py | Инвентаризация CSV и качества колонок |
| scripts/mox_pair_diagnostics.py | Предварительная диагностика пар файлов и каналов |
| scripts/mox_strict_sync_check.py | Полная взаимно-однозначная синхронизация строк, фаз и Cycle |
| scripts/mox_prepare_manifest.py | Metadata manifest и date folds |
| scripts/mox_build_features.py | Построение парных NPZ-признаков локально |
| scripts/mox_train_baseline.py | EXP-001 cross-sensor baseline и same-sensor controls |
| scripts/mox_feature_shift_diagnostics.py | Read-only сравнение признаков A/B и validity masks |
| scripts/mox_temperature_range_audit.py | Аудит температурных диапазонов исходных сегментов |
| scripts/mox_joint_direction_diagnostics.py | Диагностика выбора участков нагрева/охлаждения |
| scripts/mox_temperature_calibration_diagnostics.py | Диагностика temperature mapping |
| scripts/mox_train_temperature_calibrated_baseline.py | EXP-002: влияние temperature mapping на классификацию |

## 7. Что уже показали эксперименты

### EXP-001 — baseline и same-sensor controls

Полный результат: reports/baseline/model_results_with_controls/.

SVC_RBF, средняя BA по folds:

| Pack | A→B | B→A | A→A | B→B |
|---|---:|---:|---:|---:|
| Pack_1 | 0.1667 | 0.2340 | 0.3739 | 0.3843 |
| Pack_2 | 0.1639 | 0.1639 | 0.3408 | 0.2345 |
| Pack_3 | 0.1667 | 0.1829 | 0.4383 | 0.5512 |
| Pack_4 | 0.1624 | 0.1761 | 0.1854 | 0.3059 |

Итого: 96 metric rows, 19 512 predictions, 0 fold errors. В A→B качество почти случайное во всех Pack. В B→A есть небольшой сигнал в Pack_1 и Pack_3, но перенос в целом не продемонстрирован. Same-sensor controls заметно выше в Pack_1–3, что поддерживает гипотезу межсенсорного сдвига. В Pack_4 низкий A→A score указывает, что там могут быть и дополнительные проблемы.

### Feature shift diagnostic

Полный отчёт: reports/feature_shift/report.md и review_2026-12-17.md.

Медианное совместное покрытие validity masks (A и B одновременно):
- Pack_1: cooling 71%, heating 78%;
- Pack_2: cooling 66%, heating 74%;
- Pack_3: cooling 77%, heating 73%;
- Pack_4: cooling 0%, heating 0%.

В Pack_1–3 R1/R2 демонстрируют заметные парные различия по масштабу при часто высокой корреляции формы кривых. Большие относительные MAE R11/R12 нельзя интерпретировать: абсолютные значения сигналов близки к нулю.

### Температурный аудит и выбор участков

Отчёты:
- reports/temperature_audit/review_2026-12-17.md;
- reports/joint_direction_diagnostics/review_full_2026-12-18.md;
- reports/joint_direction_diagnostics/review_independent_smoke_2026-12-18.md;
- reports/joint_direction_diagnostics/review_max_span_experiment_2026-12-18.md;
- reports/joint_direction_diagnostics/review_max_span_bugfix_2026-12-18.md.

Ключевые наблюдения:
- В Pack_4 при независимом выборе самого длинного run по исходному правилу температурные диапазоны A/B почти не пересекаются: ранее оценено около 18,7% сетки для cooling и 0% для heating.
- Диагностический совместный режим mean_med11_t005 на 571 паре давал для Pack_4 около 92,5% cooling и 93,7% heating overlap. Но он использует температуру обоих сенсоров и не является одиночным inference-правилом.
- Более поздний independent smoke на 11 парах после обновления скрипта: 990 candidate rows, 0 errors. Для ind_med11_t005 Pack_4 median overlap 58,8% cooling и 41,2% heating; на heating 20% сегментов имеют нулевое пересечение. Для Pack_3 — 63,9% cooling и 76,4% heating.
- Варианты max-span после bugfix присутствуют в последнем smoke-выходе; их нужно оценить на полном наборе. Smoke на 11 парах не является доказательством улучшения.

Вывод: расхождение выбора участков — реальная диагностическая проблема. Совместное окно — полезный верхний ориентир, но нельзя использовать его как final preprocessing, если при инференсе будет только один сенсор. Нужен полный audit deployable independent-вариантов.

### EXP-002 — температурная калибровка и классификация

Полный результат: reports/temperature_calibrated_baseline_full/.

- 2 439 paired measurements загружены;
- 12/12 folds обработаны;
- 144 metric rows, 29 268 prediction rows;
- 0 errors.
- Identity воспроизводит исходный baseline на всех 24 SVC fold scores.
- Affine улучшил 6 fold scores, не изменил 11, ухудшил 7; среднее изменение относительно identity по 24 оценкам: −0,0031 BA.
- Isotonic улучшил 6, не изменил 11, ухудшил 7; среднее изменение: −0,0062 BA.

Средняя BA SVC по Pack/direction:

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

Температурная калибровка не дала устойчивого выигрыша классификации. Не включать affine/isotonic в final pipeline как доказанное улучшение. EXP-002 использует парные неразмеченные TRAIN-измерения целевого сенсора; допустимость по правилам должна быть подтверждена отдельно.

## 8. Ключевые открытые вопросы

1. Подтвердить у организаторов физические пары экспериментов A/B в каждом Pack.
2. Получить подтверждённое соответствие Analyte_1…Analyte_6 реальным веществам и уточнить, одинаковы ли номера внутри одного Pack для A и B.
3. Получить исходный notebook/example_run.ipynb или transform source, сверить src/preprocessing.py на нескольких одинаковых measurements и исправить выявленные различия.
4. Уточнить допустимость использования неразмеченных записей целевого сенсора, парной калибровки и любой domain adaptation по правилам хакатона.
5. Разобрать фазовые границы/циклы и специфические проблемы Pack_3 и Pack_4.
6. Зафиксировать финальный submission protocol: что именно доступно на этапе обучения и инференса, как формируется hidden test и какая метрика официальная.

## 9. Команды для локальной работы (Windows CMD)

Выполнять из корня репозитория.

Установка и unit-tests:

~~~bat
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
~~~

Пересборка manifest из полного strict-sync отчёта (только если manifest/folds нужно обновить):

~~~bat
py scripts\mox_prepare_manifest.py --input reports\strict_sync\row_alignment_1to1.csv --config configs\baseline_protocol.json --out reports\baseline
~~~

Построение локального feature cache:

~~~bat
py scripts\mox_build_features.py --data-root "<DATA_ROOT>"
~~~

Обучение baseline:

~~~bat
py scripts\mox_train_baseline.py
~~~

Диагностика признаков A/B:

~~~bat
py scripts\mox_feature_shift_diagnostics.py
~~~

Аудит температурных диапазонов:

~~~bat
py scripts\mox_temperature_range_audit.py --data-root "<DATA_ROOT>"
~~~

Smoke-test независимого выбора температурных участков:

~~~bat
py scripts\mox_joint_direction_diagnostics.py --data-root "<DATA_ROOT>" --max-pack4 5 --controls-per-pack 2
~~~

Полный диагностический прогон независимых/совместных вариантов:

~~~bat
py scripts\mox_joint_direction_diagnostics.py --data-root "<DATA_ROOT>"
~~~

EXP-002 smoke:

~~~bat
py scripts\mox_train_temperature_calibrated_baseline.py --data-root "<DATA_ROOT>" --smoke-per-class-date 1 --out reports\temperature_calibrated_baseline_smoke
~~~

EXP-002 full:

~~~bat
py scripts\mox_train_temperature_calibrated_baseline.py --data-root "<DATA_ROOT>" --out reports\temperature_calibrated_baseline_full
~~~

Не запускать полную обработку заново, если уже есть валидный manifest/cache и задача не требует их пересчёта. Feature cache и raw CSV не коммитить.

## 10. Локальная среда и воспроизводимость

По текущим файлам:
- поддерживаемая версия Python указана в README как 3.11+;
- requirements.txt фиксирует numpy==2.5.4 и pandas==3.1.2;
- scipy и scikit-learn указаны без точных pin-версий;
- тесты: tests/test_preprocessing.py и tests/test_temperature_calibration.py.

В истории работы пользователь запускал unit suite: 5 тестов прошли; smoke и full EXP-002 завершились без ошибок. Это сведения о предыдущем локальном запуске пользователя, а не утверждение, что текущий commit был повторно протестирован в новой среде. Для полной воспроизводимости следует зафиксировать все версии зависимостей и выполнить чистую установку.

## 11. Правила ведения документации

После каждого нового шага:
- добавлять отдельный experiment protocol или update к существующему;
- сохранять полный отчёт в reports/<experiment>/;
- записывать команду, параметры, число measurements/folds/predictions и errors;
- отдельно указывать smoke/full;
- записывать метрики по Pack и направлению;
- явно писать, что было измерено, что является гипотезой и какие условия остаются неподтверждёнными;
- обновлять docs/PROJECT_STATUS.md и, если затронуты постоянные решения, этот документ.


## 12. Последнее обновление: EXP-006 и EXP-007

### EXP-006 — temporal embargo sensitivity

Три полных локальных запуска выполнены с embargo 0, 30 и 60 минут. Каждый дал 96 metric rows и 0 fold errors. Запуск 0 минут точно воспроизвёл baseline по всем 96 строкам (максимальная разница BA — 0.0). Embargo 30/60 минут исключил 107/212 TRAIN measurements; все 12 folds сохранили все 6 классов.

Cross-sensor A→B почти не изменился. В B→A наблюдалось умеренное снижение в отдельных Pack при более широком embargo; same-sensor controls также слегка снизились. Поэтому 30/60-минутный embargo не объясняет baseline transfer gap и не заменяет primary date-blocked CV. Это sensitivity analysis, а не доказанный session-independent split.

### EXP-007 — mask-aware feature-domain shift

Добавлены скрипт scripts/mox_exp007_domain_shift.py, unit tests tests/test_exp007_domain_shift.py и protocol experiments/exp007_mask_aware_domain_shift.md. Скрипт читает готовые локальные NPZ features и fold assignments, выбирает единственный TEST fold для каждого sample_id и формирует:
- paired per-channel metrics для 17 каналов отдельно по cooling/heating;
- signal medians по собственной validity mask каждого сенсора;
- curve MAE/correlation только по общим valid points (при менее чем 3 точках — NaN);
- mask coverage/disagreement;
- class separability A/B отдельно внутри каждого Pack;
- опциональную post-hoc связь sample shift score с OOF errors SVC_RBF через --predictions.

EXP-007 не меняет preprocessing/cache и не обучает classifier или adaptation. Пользователь подтвердил py_compile без ошибок, 5/5 focused unit tests, 28/28 полный suite, smoke-test 40 measurements / 1 360 channel rows / 0 errors и полный прогон 2 439 measurements / 82 926 channel rows / 0 errors. Требуется разобрать report.md и выполнить OOF prediction join с EXP-006.


## EXP-007 initial review

Полный EXP-007: 2 439 measurements, 82 926 channel rows, 0 errors. Pack_4 median common validity coverage равен 0% в обеих фазах, поэтому paired curve metrics для него не поддержаны. Наибольший robust score R11 Pack_3 heating (до 119) ненадёжен из-за ранее отмеченных near-zero signal levels R11/R12 и малого нормирующего IQR. Кандидаты R1/R2 Pack_3 требуют дополнительной проверки абсолютных значений и разбиения по классу/дате. OOF shift/error Spearman не показывает устойчивой положительной связи; class/date confounding не контролировался. Подробный review — experiments/exp007_results_review_2026-12-18.md. После исправления subset error rates в OOF association скрипте требуется повторить только OOF join, не полный feature audit.


### EXP-007 OOF join dtype correction

В режиме `--oof-only` sample-shift CSV читается с dtype=str, поэтому pandas median на coverage/disagreement строках вызывал TypeError. Скрипт обновлён: `sample_shift_score`, `median_common_coverage_pct` и `median_mask_disagreement_pct` явно преобразуются через `pd.to_numeric(errors="coerce")` до merge/aggregation. Добавлен regression test, передающий string-valued sample metrics. Новый commit `b54cffd`; требуется локальная проверка (focused tests 7, весь suite 30) и повтор OOF-only join. Full EXP-007 NPZ analysis заново не нужен.


## 13. EXP-007 OOF denominator correction and EXP-008 protocol

The EXP-007 OOF join now preserves all SVC_RBF predictions with a left join. error_rate_all_predictions includes every prediction row; the scored-subset error rate and Spearman use only rows with a matched finite sample_shift_score. Missing sample-metric rows and blank shift-score rows are counted separately. Duplicate OOF prediction keys and duplicate sample-shift IDs are rejected. The corrected unit-test example has three errors among four total predictions (0.75) and one error among two scored predictions (0.50).

EXP-008 adds a read-only channel audit over the local 36×100 paired feature cache:
- channel-level valid/missing measurement counts, medians, IQRs and near-zero flags;
- pack-scoped class separation and shared-bin distribution overlap;
- independent TRAIN/TEST fold summaries, with channel ranks aggregated from TRAIN only and TEST marked diagnostic-only;
- SVC_RBF confusion matrices, off-diagonal class-pair errors and target-side mask-coverage error bins;
- Pack_4 per-sensor canonical-grid support and A∩B mask support.

No model is fitted and no feature selection/normalization is applied. All-measurement summaries are descriptive and cannot be used to select features. Local outputs are written under reports/exp008_channel_informativeness/ and ignored by Git. Пользователь подтвердил локальную компиляцию, smoke-run (40 measurements / 2 720 channel rows / 0 errors), full-run (2 439 measurements / 165 852 channel rows / 816 fold-stability rows / 576 OOF confusion rows / 0 errors) и полный unit suite 44/44. Локальные report/CSV остаются вне Git и требуют содержательного review. Production preprocessing и baseline cache не менялись.


### EXP-008 row-count and channel-error diagnostic clarification

The EXP-008 channel table is sensor-specific: 2,439 measurements × 2 sensors × 2 phases × 17 channels = 165,852 rows. There are 12 date folds in total across all Packs, so the fold-stability table is 12 × 2 × 2 × 17 = 816 rows. The optional channel-margin diagnostic compares each OOF target sample to source-TRAIN class medians per channel; it is univariate diagnostic evidence, not direct attribution of a fitted RBF SVC.


## 14. EXP-008 local validation (18.12.2026)

Пользователь выполнил после pull commit `1db57ee`:
- `py -m unittest discover -s tests -v`: **44 tests, OK**;
- EXP-008 smoke: 40/40 measurements, 2 720 channel rows, 0 errors;
- EXP-008 full: 2 439/2 439 measurements, 165 852 channel rows, 816 fold-stability rows, 576 OOF confusion rows, 0 errors.

Это подтверждает исполнение кода на локальном cache и прохождение unit tests, но не является научным выводом о полезности отдельных каналов. Содержательный review `reports/exp008_channel_informativeness/report.md` и агрегированных CSV ещё не выполнен. До review не применять feature selection, normalization или domain adaptation; production preprocessing/baseline остаются неизменными.


## 15. EXP-008 review и EXP-009 protocol

По переданному пользователем EXP-008 report R1/R2 стабильно занимают первые два места в source-sensor TRAIN-fold rankings. В 14–15 из 17 каналов отмечены near-zero signal/variability по текущему компенсированному cache; это не доказывает, что физические каналы сенсора мертвы, поскольку причиной могут быть clipping/сегментная компенсация/реконструкция preprocessing. Разделимость R1/R2 зависит от Pack и сенсора: Pack_3 B лучше остальных (ratio до 3.35, mean overlap около 0.38–0.45), Pack_2 B заметно хуже (overlap около 0.89–0.91). A/B rank agreement в большинстве групп низок или нестабилен.

Pack_4 median canonical-grid coverage: A cooling/heating 8%/13%, B 19%/15%; median A∩B coverage 0% в обеих фазах. OOF error rates по coverage не показывают универсального монотонного паттерна в Pack_1–3. Для Pack_4 почти все OOF измерения имеют coverage <25%, поэтому сравнивать bins нельзя. Эти данные поддерживают гипотезу о domain/support mismatch, но не доказывают, что низкий mask coverage является единственной причиной ошибок.

EXP-009 сравнивает baseline_full, train_top2 и train_all_scored. Каналы выбираются отдельно для source sensor, Pack, fold, direction и phase по labeled TRAIN measurements only; выбранные каналы применяются к target sensor без использования target TEST labels/features при выборе. Учитываются same-sensor controls. Full run должен точно воспроизвести EXP-001 baseline metrics в baseline_full ветке до интерпретации ablation. Код/tests опубликованы; локальные compile/tests/smoke/full run ожидают проверки. Production preprocessing и baseline cache остаются неизменными.


## 16. EXP-009 local execution (18.12.2026)

Пользователь выполнил после pull commit `162ef23`:
- compile: OK;
- focused EXP-009 tests: 6/6 OK;
- полный suite: 50/50 OK;
- smoke: один fold, 24 metric rows, 3 480 predictions, 0 errors;
- full: 12/12 folds, 288 metric rows, 58 536 predictions, 0 errors.

EXP-009 сравнивает baseline_full, train_top2 и train_all_scored; выбор каналов выполняется только по labeled TRAIN source sensor отдельно для fold/direction/phase. Production preprocessing/cache остались неизменными. Baseline parity подтверждён по переданному report: 96 matched rows, max absolute BA delta = 0.0.

## 17. EXP-009 results review (18.12.2026)

`train_top2` сокращает flattened tensor с 3 600 до 600 features. По среднему SVC_RBF BA выигрыш относительно baseline есть в 6/8 комбинаций Pack × transfer direction:

| Pack | A→B baseline → top-2 | B→A baseline → top-2 |
|---|---:|---:|
| Pack_1 | 0.1667 → 0.1750 | 0.2340 → 0.2488 |
| Pack_2 | 0.1639 → 0.1667 | 0.1639 → 0.1777 |
| Pack_3 | 0.1667 → 0.1806 | 0.1829 → 0.1961 |
| Pack_4 | 0.1624 → 0.1624 | 0.1761 → 0.1761 |

По отдельным folds A→B: 5 улучшений, 2 ухудшения, 5 равенств; B→A: 7 улучшений, 2 ухудшения, 3 равенства. В Pack_4 результаты baseline и обоих ablation вариантов совпадают на всех трёх датах. Поэтому рост средних значений в Pack_1–3 не следует трактовать как гарантированный междатный выигрыш.

Same-sensor контроль A→A: 1 fold лучше, 8 хуже, 3 равны; B→B: 2 лучше, 6 хуже, 4 равны. Заметная цена отбора наблюдается в Pack_3 B→B, где top-2 снижает BA на 0.0951 в fold 2026-10-17. Следовательно, сокращение признаков иногда помогает transfer, но отбрасывает признаки, полезные для внутрисенсорной классификации.

Канальный отбор стабилен: top-2 всегда выбирает R1/R2 для обеих фаз и обоих source sensors во всех folds и направлениях. `train_all_scored` совпадает с top-2 кроме Pack_3 source B, где к R1/R2 каждый fold добавляется R11 для cooling и heating. В Pack_3 B→A средняя BA all-scored 0.1884 против 0.1961 top-2; B→B 0.5117 против 0.5078. Это не подтверждает, что третий канал улучшает transfer.

Итог: EXP-009 даёт ограниченный exploratory сигнал для межсенсорного переноса в Pack_1–3, но не новый baseline: метрики всё ещё близки к random six-class benchmark, folds немного, а same-sensor controls часто ухудшаются. Production preprocessing/cache/baseline не изменять. Дальнейший приоритет — разобрать confusion matrices и per-class recall/error pairs для cross-sensor `baseline_full` vs `train_top2`; отдельно проверить, не связаны ли небольшие выигрыши BA с нестабильным восстановлением отдельных классов.

## 18. EXP-009 pooled OOF class-error review (18.12.2026)

Для cross-sensor SVC_RBF `baseline_full` vs `train_top2` пользователь свёл `confusion_matrix.csv` по folds и рассчитал pooled OOF per-class recall.

Основные изменения:
- Pack_1 A→B: baseline распознаёт только Analyte_6 (recall 1.000); top-2 восстанавливает часть Analyte_1/2/3 (0.115/0.185/0.133), но Analyte_6 снижается до 0.632; Analyte_4/5 остаются 0.
- Pack_3 A→B: baseline также распознаёт только Analyte_6; top-2 повышает recall Analyte_4 до 0.220 и Analyte_5 до 0.308, но Analyte_6 падает до 0.473.
- Pack_2 A→B: baseline recall Analyte_1/5 = 0.558/0.391; top-2 меняет доминирующий распознаваемый класс на Analyte_2/5 = 0.569/0.391, Analyte_1 становится 0.
- Pack_3 B→A: Analyte_6 растёт 0.062→0.479 и Analyte_1 0.507→0.581, но Analyte_5 падает 0.308→0.035.
- Pack_1 B→A: улучшаются Analyte_1/2/6, ухудшаются Analyte_4/5.
- Pack_4 per-class recall совпадает у baseline и top-2.

Топовые ошибочные пары подтверждают перераспределение ошибок. Для Pack_3 A→B baseline часто предсказывает Analyte_6 для истинных Analyte_1–5; top-2 снижает эти counts (например, true Analyte_2→predicted Analyte_6: 173→75), но создаёт/увеличивает ошибки в Analyte_5 (true Analyte_1→predicted Analyte_5: 0→75; true Analyte_3→Analyte_5: 0→71). В Pack_3 B→A истинный Analyte_6→predicted Analyte_5 снижается 57→3, но растут некоторые ошибки в Analyte_6. Вывод: top-2 меняет confusion topology; это не равнозначно устранению domain shift.

Pooled OOF recall вычислен по суммарным counts, не как среднее per-fold recall; не смешивать эти величины. Каждый Pack использует собственное пространство шести классов, labels между Pack не объединять. Физическая семантика Analyte_1…6 и корректность A/B pairing всё ещё требуют официального подтверждения.

Дальнейшая работа: read-only аудит predictions/confusion с per-fold/per-class recalls, support counts, истинным/predicted class distribution и confusion pair changes; оценить consistency эффектов по датам. Пока не запускать новый estimator sweep и не менять production baseline/preprocessing/cache.

## 19. EXP-010 — prediction-level error transition audit (18.12.2026)

EXP-009 is the last completed model evaluation. Its local output consists of 58 536 prediction rows across 12 date folds; local CSV outputs remain outside Git. EXP-010 is a read-only analysis of those predictions only. It must not fit estimators, rerun preprocessing, touch data/processed/baseline_features, or overwrite historic baseline metrics.

Inputs under reports/exp009_channel_ablation/:
- predictions.csv: fold_id, pack, direction, variant, model, sample_id, true_label, predicted_label;
- metrics_by_fold.csv: additionally supplies test_date, n_test and balanced_accuracy;
- confusion_matrix.csv: fold-level 6×6 cells, including zeros;
- selected_channels_by_fold.csv: selected phase/channel, source sensor, TRAIN-only selection scope and score.

The audit key is Pack × fold_id × direction × variant × model × sample_id. Variant alignment must be exact for all three variants: baseline_full, train_top2 and train_all_scored. Pack labels stay pack-scoped. Any duplicate, missing/extra sample_id, true_label mismatch, wrong Pack class, metrics mismatch, confusion mismatch or invalid selection audit blocks subsequent analysis; do not silently inner-join or compare unpaired samples.

For each Pack/date/fold/direction/variant/model/class report support, correct, recall, TEST share, predicted count/share and predicted-minus-true class share. For each sample compare baseline_full to train_top2 and baseline_full to train_all_scored using five mutually exclusive states: wrong_to_correct, correct_to_wrong, wrong_to_same_wrong, wrong_to_different_wrong and correct_to_correct. A change between two wrong predicted classes is not an error correction. Confusion-pair changes are computed per fold and as pooled raw counts. Recalculate Balanced Accuracy from predictions per fold and require absolute parity to metrics_by_fold.csv within 1e-12, also requiring n_predictions == n_test.

The protocol is experiments/exp010_prediction_error_audit.md. Local outputs are reports/exp010_prediction_error_audit/: per_fold_class_recall.csv, class_distribution.csv, error_transitions.csv, confusion_pair_changes.csv, integrity_checks.csv, report.md and balanced_accuracy_reconciliation.csv. Do not commit the local predictions, confusion exports, or other large generated reports.

The EXP-010 implementation (scripts/mox_exp010_prediction_error_audit.py) and regression tests (tests/test_exp010_prediction_error_audit.py) have now been added to the dedicated GitHub branch. Their local compile/test validation is pending; do not consider them verified until the user runs the CMD commands in the protocol. Full EXP-009 output has not yet been audited. Therefore no EXP-010 numerical results, integrity status or conclusion about sample-level benefit are currently known. After local CMD execution, use the actual output to evaluate Pack/direction/date consistency. Because each Pack has only 2–4 date folds, any consistency statement remains exploratory.

Document conflict noted during this step: README originally marked EXP-005 incomplete and pointed to it as the next stage, while the later PROJECT_STATUS/PROJECT_CONTEXT and EXP-009 protocol confirm EXP-005/006/007/008/009 completion and identify per-sample error audit as the next step. README milestone summary was updated to reflect the later tracked record. No official organizer rule was inferred or changed.


## 20. EXP-011 — date-aware model development: full results (18.12.2026)

EXP-011 выполнен на 12 прежних outer leave-one-acquisition-date-out folds. Результаты опубликованы в `reports/exp011_model_development_v2/` на ветке `exp011-model-development`, commit `70a1f66`. В GitHub опубликованы только агрегаты и отчёт; `predictions.csv` оставлен локально.

Проверки:
- 384 fold-level metric rows; 128 summary rows; 78 048 sample-level predictions локально; 144 tuning records; 0 fold errors.
- Confusion matrix содержит 13 824 ячейки для 384 групп.
- `baseline_full + SVC_RBF_baseline` воспроизводит EXP-001 в 48/48 cross-sensor и same-sensor строках, max |ΔBA| = 0.
- Проверка `outer_train_dates`/ `inner_fold_dates` не выявила пересечения inner train/validation или попадания outer TEST date во внутренний CV.
- 12 tuning fallbacks записаны явно: 8 Pack_2 из-за одной acquisition date в outer TRAIN; 4 Pack_4 train_top2 из-за неудачного inner top-2 selection. Они не заменены случайным sample split.
- Top-2 channel selection содержит 96 записей; scope везде `source_sensor_labeled_TRAIN_only`; в этих folds выбраны R1/R2.
- Локально пройдены py_compile, focused EXP-011 tests 8/8, полный unit suite 74/74, smoke и full run.
- `LinearSVC_fixed`: C=1, max_iter=20 000, tol=1e-3, dual=True. ConvergenceWarning оставались в smoke/full run; результат не считать надёжным без отдельной проверки сходимости.

### Cross-sensor BA: ExtraTrees baseline_full vs EXP-001 SVC_RBF baseline

| Pack | A→B ExtraTrees | A→B SVC_RBF | B→A ExtraTrees | B→A SVC_RBF |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2606 | 0.1667 | 0.2360 | 0.2340 |
| Pack_2 | 0.2070 | 0.1639 | 0.1457 | 0.1639 |
| Pack_3 | 0.2659 | 0.1667 | 0.2473 | 0.1829 |
| Pack_4 | 0.1822 | 0.1624 | 0.1781 | 0.1761 |

ExtraTrees с baseline_full улучшил A→B относительно SVC_RBF baseline на всех 12/12 outer folds. В B→A он дал 6 улучшений и 6 ухудшений; сильный положительный сигнал в Pack_3, отрицательный в Pack_2. LinearSVC_fixed имеет высокие B→A mean BA, но ConvergenceWarning не позволяют объявить его победителем. train_top2 и tuned RBF не дают универсального преимущества.

Вывод: ExtraTrees + baseline_full — исследовательский кандидат для A→B, но не универсальный transfer model и не production baseline. Cross-sensor BA остаётся низкой и зависит от Pack/direction. Production preprocessing/cache/baseline не изменялись.

Следующий этап — EXP-012: PyTorch source-only MLP на признаках 36×100, прежние outer date-blocked folds, pack-scoped classes, отдельные A→B/B→A, train-only normalization и inner date-grouped CV строго внутри outer TRAIN. Компактную 1D-CNN рассматривать только после успешного MLP baseline. Подробный протокол — experiments/exp012_pytorch_source_only.md.


## 21. Переход на PyTorch для соответствия техническим требованиям (18.12.2026)

В конкурсном задании в разделе «Техническая среда» и в п. 6.2 Положения прямо указано «PyTorch и/или TensorFlow». Проект принимает консервативную трактовку: основная финальная ML-модель должна обучаться и выполнять inference в PyTorch. scikit-learn SVC/ExtraTrees/LinearSVC из EXP-001/011 остаются историческими исследовательскими ориентирами и не используются как основная финальная модель без письменного исключения.

### EXP-012: source-only PyTorch baseline

- Стартовая архитектура: компактный MLP, вход — исходное измерение 36×100 (flatten 3 600). После smoke/integrity review можно добавить компактную 1D-CNN как отдельный кандидат.
- Основной протокол: те же 12 leave-one-acquisition-date-out folds внутри Pack; A→B и B→A отдельно; A→A/B→B — диагностические controls.
- Scaler/нормализация реализуются средствами NumPy/PyTorch и fit только на source TRAIN. Валидность масок сохраняется; mask channel не стандартизируется.
- Оптимизатор, class weights, early stopping и hyperparameters выбираются без outer TEST; inner CV по acquisition-date groups, только если все классы представлены. Иначе используется заранее определённый fallback, не случайный sample split.
- Target unlabeled measurements, paired target calibration и target labels не используются. Это source-only reference до письменного уточнения target-data policy.
- Метрики и отчёты вычисляются без sklearn estimator path; sample-level predictions остаются локальными.
- Повторяемость фиксируется по seed, версиям Python/PyTorch/NumPy, device и детерминированным настройкам. PyTorch предупреждает, что абсолютная воспроизводимость между релизами и CPU/GPU-платформами не гарантируется; сравнение повторов выполнять на одной версии/device.

Официальный framework wording цитируется в [compliance audit](official/COMPLIANCE_AUDIT_2026-12-18.md); протокол EXP-012 находится в [experiments/exp012_pytorch_source_only.md](../experiments/exp012_pytorch_source_only.md).


## 22. EXP-013 full run и актуальное решение (18.12.2026)

EXP-013 PyTorch source-only top-2 полностью выполнен и опубликован в ветке exp011-model-development, commit ce5d327. Технический итог: 12/12 outer folds, 48 metric rows, 80 tuning records, 0 fold errors, CUDA на NVIDIA RTX 3060 Laptop GPU. Raw data, NPZ cache, predictions.csv и training_history.csv в GitHub не загружались.

Средняя BA по всем outer folds:
- A→B: 0.2110;
- B→A: 0.2078;
- A→A control: 0.3290;
- B→B control: 0.3594.

EXP-012 на тех же folds:
- A→B: 0.2124;
- B→A: 0.2100;
- A→A control: 0.3326;
- B→B control: 0.3637.

Следовательно, top-2 не улучшил cross-sensor transfer. В 24 final source-model runs селектор всегда выбрал cooling R1/R2 и heating R1/R2. Pack_2 (4 model runs) использовал fallback из-за недостатка acquisition dates для inner CV. Pack_4 (4 runs, outer dates 2026-10-20 и 2026-10-21) использовал fallback_inner_channel_selection_failed:ValueError; точная первопричина не записана, потому что runner сохраняет только тип исключения.

**Историческая запись после EXP-013 (до реализации PT-004F/G/H; не текущая задача):** EXP-013 оставлен как отрицательный/нейтральный research result; его не следует заменять на EXP-012. На момент этого исторического snapshot следующим шагом считалось получение шести ответов. Этот план superseded актуальным четырёхпунктным follow-up от 20.12.2026 (см. [текущий follow-up](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md)); compensation sign и interpolation domain больше не входят в вопросы организаторам.

Подробнее:
- reports/exp013_pytorch_source_top2/report.md;
- experiments/exp013_pytorch_source_top2.md;
- docs/PROJECT_STATUS.md, раздел 22;
- docs/CHATGPT_HANDOFF.md — актуальный рабочий промт для нового чата.


## W0045 model strategy decision (2026-12-27)

One phase-residual mask-aware MLP candidate is selected for design: keep semantic purge reference, analyte-minus-purge response and post-air-minus-purge recovery residual separate; independent masks; current MLP family, no architecture sweep. It is motivated by EXP-026/028 and M10 but is not yet validated. Compare to PT-005 using identical raw observations, cohort/support/folds/directions/seeds. Never reconstruct independent phases from the compensated PT-005 cache.

The local Pack_3 working cohort is fixed at 1,025 paired IDs by the owner for local Source-only work. The separate official-core count remains 1,024 with unavailable membership; do not claim official coverage or silently drop one ID. W0036 hold remains active until Q40 event eligibility, independent final Target evaluation, measured compute cap and final preregistration are satisfied. No model run is currently authorized.
