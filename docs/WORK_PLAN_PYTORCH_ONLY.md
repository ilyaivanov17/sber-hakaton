# Current research overlay - W0045 phase-residual candidate and static compatibility review / 2026-12-27

Release state: PR #8 remains open against `main`, unmerged, at head `6c4d9506b445a3cd3cc8e2b3ed17c539cd4b379b`. This W0045 branch is based on that exact head. The original clone, its local raw dataset and untracked artifacts remain untouched. W0045 is published at `f6c63985ae262137e5888623c7441975c494b945` on `research/w0045-phase-residual-static-review-20261227`; draft PR #9 is stacked on the PR #8 branch (https://github.com/ilyaivanov17/sber-hakaton/pull/9).

## Selected model candidate (design only)

One candidate only: preserve three semantic phase blocks separately - purge reference, analyte-minus-purge response, and post-air-minus-purge recovery residual - each with its own validity mask. Compare against PT-005 compensation recomputed from the exact same raw Source observations, IDs and common eligibility support. Retain the seven-class MLP topology (128/64, GELU, dropout 0.20); no CNN, loss, depth/width or hyperparameter sweep.

The local Pack_3 working cohort is owner-confirmed at 1,025 paired IDs. Retain all 1,025 for a local Source-only comparison. Do not claim the cohort is the official 1,024-pair core; the unresolved official membership is a separate claim, not a local-cohort blocker.

## Static implementation-compatibility review (read-only)

- The current `src/torch_native/model.py` mask-aware MLP consumes `X[36,100]` (3,600 values) plus `M_feature[2,17,100]` (3,400 mask values), for a 7,000-wide first layer: `7000 -> 128 -> 64 -> 7`.
- The W0045 candidate draft has three blocks of `[2,17,100]`, so the value tensor is `[3,2,17,100]` (10,200 values). Appending the corresponding three independent masks adds another 10,200 values: candidate input width **20,400**. `phase_temperature_masks[3,2,100]` are retained as support/provenance masks and are not extra neural input features in this draft; changing that choice would change the width and requires a new review.
- Dense-layer forward cost per sample, excluding bias/activation: baseline `7000*128 + 128*64 + 64*7 = 904,640 MAC`; candidate `20400*128 + 128*64 + 64*7 = 2,619,840 MAC`, a **2.896x** ratio. Parameter counts are 904,839 and 2,620,039 respectively. This is an analytical count, not measured training runtime or a measured per-fit FLOPs cap.
- The existing `MLPClassifier` validates only `X[N,36,100]` and `M_feature[N,2,17,100]`. `fit_normalizer`/`apply_normalizer` use that same fixed contract. `train_source_model` also validates the baseline shape and its custom factory accepts only `MLPClassifier` or `MaskedCNN1D`. Therefore the phase candidate cannot be plugged into the current pipeline by merely changing `input_dim`; it needs a separately versioned phase-input contract, Source-TRAIN-only normalization for the three blocks, and an explicitly validated trainer/model adapter. Production M0/PT-004/P8 code must remain unchanged.
- No code, tests, preprocessing, cache, model, training or inference were changed/run in this review. The static review does not close the W0036 resource gate: a measured per-fit runtime/FLOPs budget remains open.

## W0036 authorization and gates

W0036 remains in force. EXP-029 and the W0045 phase-residual comparison are **NOT AUTHORIZED**. Q40 event-level eligibility is not proven by W0044: the audit validates the frozen selector on accepted Source A windows, not a complete service-event detector. No independent organizer-authorized Target evaluation set has been established for a final KPI claim. Final preregistration, uncertainty/failure rules and a measured per-fit compute budget are incomplete. Do not use the reused local Target holdout for iterative selection.

Production M0/PT-004/P8 defaults, the PT-005 cache and prior experiment artifacts remain unchanged. No raw CSV, cache tensor, checkpoint, sample-level prediction or Target artifact may be staged.

**Exactly one next task:** obtain organizer-backed labelled Q40 examples and boundary handling for normal V-sweeps versus service/gas-replacement/hold/transition intervals; until event-level eligibility can be validated, keep implementation and execution on hold. Do not reopen the Pack_3 local cohort decision or repeat W0044.

---

# Previous overlay — W0043 data contract and phase-aware builder design / 2026-12-27

Release state: PR #8 remains open against `main`, unmerged. Branch: `research/exp026-aggregate-review-20261226`. Main remains `a04df4714ea844e38de31f34a296ab8f4c67b1e7`. Local clone remains at `c3b1653` with 287 untracked entries and zero tracked changes; do not pull/checkout, mass-stage, delete, reset or clean before reconciling those paths.

## Research objective and evidence guard

The owner's long-term stretch KPI is **Target BACC 0.90**; **0.80** remains an intermediate research objective. Neither is an achieved result or a confirmed official minimum. Source OOF BACC is not Target progress. M18 remains a historical reused local Target reference, not an independent final test.

Completed evidence is retained: EXP-025 actual run-bound cross-sensor Source OOF, EXP-026 matched common-ID cross/same comparison, EXP-027 heterogeneous-shift NO-GO, EXP-028 corrected Source OOF error decomposition, W0036 strategy reset, W0037 measurement-physics audit, W0040 project-scoped organizer answers, W0041 phase-aware candidate design, W0042 code/cache audit and W0042-A aggregate Source/cache review. Do not repeat these studies or revive the shared multi-team Q&A inventory.

## W0043 — current data contract and builder design

Full design: `docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md`.

- Pack_3 has 1,025 files/IDs on each local side (2,050 files total); local measurement manifest, strict-sync roster and fold assignments all have 1,025 IDs. The recorded organizer-confirmed paired-core size is 1,024, but the exact official 1,024-ID membership list is not present locally.
- The one local ID absent from the historical P5 repeat-0 1,024-ID subset is `Pack_3__Analyte_4__20261019_184001`. Both files exist, strict-sync coverage is high, and it has a 50 ms cadence on both sides versus the common 100 ms Pack_3 cadence. This is not a proven exclusion reason. Do not silently include or exclude it as official.
- Active MOX phase semantics: `UserLabel` means `purge → analyte → air`; `run_type` is the file-level class. Keep them separate. Use the temperature profile/peak to corroborate phase/sweep structure, not to infer the chemical class.
- Q40 requires only informative V-shaped cooling/heating observations in target features. Exclude gas-replacement, approx. 300 °C service holds, short service loops/transitions and unstable segments. Do not blanket-delete ordinary monotonic crossings through 300 °C; ambiguous events fail closed. Current PT-005's 295–305 °C / 2.5 s rule is engineering-only and not a complete event mask.
- The active project-scoped MOX answers provide no universal numeric lower-temperature cutoff. Do not invent a 200 °C exclusion. Use measured common support only, no extrapolation; preserve ADC-censored and structurally missing channels as missing.
- W0043 defines a separate raw-Source phase builder that stores three phase curves and independent masks before compensation. Existing PT-005 cache/code remains unchanged as the historical control.

## Current decision and authorization

The semantic data contract is drafted. **Pack_3 official exact roster remains BLOCKED; Q40 event-level eligibility remains NOT PROVEN.** W0043 proposes the phase-aware builder and one matched Source OOF comparison but is design-only, not preregistered and not authorized to implement/run.

W0036's eight gates still apply: decision question, falsifiable mechanism, novelty/evidence, protocol eligibility, independent validation, preregistered GO/NO-GO, bounded resource plan and expected KPI relevance. The resource gate still needs a measured representative builder/fit pilot before a full-run cap can be registered. No new EXP number, training, inference, Target use, calibration, transform fitting, preprocessing edit or cache rebuild is authorized. The reused local Target holdout must not be used for iterative selection.

## Five-step plan status

1. **PT-005 audit:** complete (W0042).
2. **Data correctness / data contract:** partial. Pack-local labels, Source file accounting and saved-cache integrity pass. Pack_3 exact official roster and Q40 event-level eligibility remain open.
3. **PT-005 vs phase-aware Source OOF:** design only / not authorized. Requires exact cohort, validated service-event mask, new raw-Source builder, parity checks and all W0036 gates.
4. **Remove confirmed limitations:** not started; no causal correction has been experimentally validated.
5. **Independent Target evaluation:** not authorized; no independent, role-authorized evaluation cohort is established.

## Exactly one next task

Close the Pack_3 roster gate using an authoritative 1,024-ID organizer artifact if one exists in the source materials; validate its set against local exp167/exp168 files, strict-sync and Pack-local class coverage. If no such artifact is available, keep the official-core gate explicitly BLOCKED—do not substitute the historical P5 1,024-ID subset. Do not send the archived W0035/W0037 follow-up or infer a roster.

---

---
> Historical W0026 EXP-025 figures below were derived from the alternate 2,867-ID lineage; its preflight and summary disagree on training status. W0035 provenance erratum in PROJECT_STATUS/RESEARCH_WORKLOG supersedes those metrics for the actual 72-fit run.
# Historical research overlay - W0030 and earlier (superseded by W0031)
---
# Historical research overlay — W0026 / 25.12.2026 (superseded by W0027)

**Latest completed milestone:** W0026. PT-005 resumable Source cache completed and independently audited; cache reader validated; preregistered EXP-025 pack-local date-held-out cross-sensor Source CV completed and independently audited. Older "next action = preregister Source CV" statements below are historical and superseded.

**PT-005 cache**
- 5,736/5,736 raw sensor files; 5,731 ready, five selector rejections, zero exceptions.
- Full cache fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743; %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3.
- All raw and tensor hashes independently checked; exact parity with prior full feature audit.
- Cache build 601.92 s on four workers. Do not repeat raw preprocessing for model experiments.

**EXP-025 outcome — Source only**
- 12/12 date folds passed preflight, all seven classes present; 72 fits, three seeds, fixed 30 epochs; 144 OOF prediction sets.
- Independent audit: 72/72 fit checkpoints valid, complete duplicate-free OOF coverage, all 48 aggregates independently recomputed, zero errors.
- A→A 0.490973; B→B 0.504948; A→B 0.298496; B→A 0.264680; cross-sensor mean 0.281588; same-sensor mean 0.497961.
- Cross-sensor by Pack: P1 0.319785; P2 0.255798; P3 0.276243; P4 0.274526.
- This identifies a substantial residual domain-shift penalty (~0.216 BACC). It is not Target BACC; it does not evidence progress toward Target 0.90.

**Current research task:** inspect fold confusion matrices / per-class errors and design one preregistered Source-only mechanistic analysis for sensor baseline, gain and temperature-response mismatch. Do not launch a model zoo or pool Pack-local Analyte suffixes.

**Hard boundaries:** Q40 exact numeric sweep limits and UserLabel/physical cycle mapping unresolved; PT-005 not production approved. Q58 chemistry mapping unresolved; no cross-Pack pooled training. No Target raw data, labels, inference or target adaptation. M0/P8 unchanged; M23 preregistration remains frozen. Keep caches/checkpoints/sample-level predictions outside Git.

**Runtime optimization:** fast 55/55 PASS; preprocessing 194 PASS +4 SKIP; full 407 PASS +10 expected CUDA SKIP. Full cache builds once; all later code iteration must use fast/focused tests and cached tensors. Benchmark 1/2/4/8 preprocessing workers favours 4; 4 Torch threads are ~1.52× faster than one with exact class-prediction parity.

Chronology/evidence: docs/RESEARCH_WORKLOG.md W0026; docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md; reports under reports/exp025_pt005_pack_local_source_cv_20261225/.

---
# Current research overlay - 2026-12-25

**Engineering milestone:** P1-P5 are complete. P6 remains the governing competition scoring, held-out protocol and submission workstream. Older EXP-014/M12 task statements below are historical and do not override this current research overlay.

**Latest research state:** M22 nested Source CV passed (BACC 0.599583 / Macro-F1 0.571029), but strict-zero-shot Target evaluation was NO-GO (BACC 0.403021 / Macro-F1 0.361270). M18 remains the best validated local target reference (BACC 0.406282 / Macro-F1 0.365621). Production M0, preprocessing and P8 defaults are unchanged.

**Target KPI:** BACC 0.80 primary; latest target gap 0.396979 (39.70 percentage points). BACC 0.90 stretch; latest target gap 0.496979 (49.70 percentage points). Source BACC must never be substituted for target BACC. A reliable number of future experiments cannot be forecast from the current evidence.

**Current research task:** M23 remains preregistered (alpha=0.25), unimplemented and untrained. Q58 remains a hard blocker: M13 `stack_batches()` strips `Pack::` and pools local `Analyte_i` suffixes into one global class id, while organizers say these suffixes may represent different chemicals. Do not train pooled M23/M24+ until Pack × local Analyte → actual substance mapping is available. Q40 evidence must be interpreted by pipeline version: W0023 found the old PT-004 Pack_4 selector produced 0/3,811 selected phase pairs inside the broad full-V diagnostic envelope; PT-005 v2 was audited separately in W0024 and accepted 17,202 phase segments with broad full-cycle source evidence, with 11 rejected segments and no audit exceptions. PT-005 v2 is not yet an official Q40 PASS because exact organizer-defined bounds and UserLabel-to-physical-thermocycle mapping remain unresolved. Do not mix PT-004 and PT-005 caches/results.

**Engineering optimization completed:** `scripts/run_test_tiers.py` provides fast / preprocessing / full unit test tiers. Verified: 42/42 fast (15.341 s); 181 passed + 4 skipped, no failures (19.254 s) in preprocessing; 394 passed + 10 skipped, no failures (38.156 s) in full. Full raw Source selector + feature-build passes took 75:34.2 combined, so full cohort work must not be repeated for small edits. See `docs/TEST_EXECUTION_OPTIMIZATION.md`.

**Engineering/cache milestone completed (W0025):** a separate resumable PT-005 Source cache is built and independently audited. 5,736/5,736 files processed; 5,731 ready; 5 selector rejections; zero no_feature_support, exceptions or preflight errors. Integrity PASS after rehashing all raw CSVs and validating every tensor/mask entry; zero drift against the prior full feature audit. Full build 601.92 s with 4 workers; exact 56-file benchmark parity at 1/2/4/8 workers; use 4. Reports: `reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json`, `pt005_worker_benchmark.json`.

**Pack_3 cohort reconciliation (W0025):** the 1,025 SourcePlan IDs exactly match the 1,025 local strict-sync pairs, measurement-manifest rows and fold-assignment ID set. Historical P5 repeat-0 cohort has 1,024 IDs per direction and omits only Pack_3__Analyte_4__20261019_184001; this ID is primary-CV-eligible and exists in both raw files with strict-sync coverage. Its P5 omission cause and official per-ID status are not proven. Retain it in SourcePlan pending an organizer-approved per-ID core list. Detailed report: reports/pt005_source_pilot_20261225/pack3_pair_cohort_reconciliation.json.

**Next action:** preregister a Pack-local Source CV from the completed PT-005 cache. Use only pack-local seven-class labels, preserve the existing Pack/date outer folds and nested three-fold inner selection, source-only normalizer fit, fixed seeds and outer-test isolation. This is a within-Pack source-domain diagnostic and cannot be called Target/cross-sensor BACC. No cross-Pack local-analyte pooling (Q58), Target access/inference, or production PT-005 promotion (Q40 remains unresolved). Local Target remains a repeated research holdout, not untouched independent evaluation.

**Chronology:** docs/RESEARCH_WORKLOG.md W0025 (latest); W0022/W0023 remain authoritative for Q58 and old PT-004 audit. Q58/Q40 code evidence: docs/AUDIT_Q58_Q40_2026-12-25.md; PT-005 v2 protocol/results: experiments/exp024_paired_vcycle_preprocessing_preregistration.md §§9–10; runtime strategy: docs/TEST_EXECUTION_OPTIMIZATION.md. Organizer answers: docs/ORGANIZER_QA_REGISTER_2026-12-21.md and docs/ORGANIZER_MEETING_2026-12-25.md.

---

# План этапов: PyTorch-only pipeline и журнал работ

**Актуальность:** 22.12.2026. P4 и P5 завершены и опубликованы. EXP-014 (ветка `exp014-domain-shift` от `a8d5fc0`): выполнена диагностика провалов/domain shift и отдельный не-strict target-batch alignment; strict-универсального улучшения нет, MLP остаётся provisional default, production pipeline не менялся; отчёты — `reports/exp014_domain_shift_research_20261221/`. Полный 7-class cache/evaluation: 48 source-CV + 32 strict zero-shot transfer runs, 0 errors; соответствующая требованиям clean venv Windows 11 x64 / Python 3.12.1 воспроизвела результаты. Python 3.10.20 также проверен только как дополнительная диагностика, но ниже конкурсного минимума. Полный свежий suite после публикации: 276/276 OK (14.995 s), py_compile и git diff --check — exit 0 (пользовательский запуск DeepSeek). Установленная RAM — 32 GB по подтверждению пользователя; это укладывается в лимит. Peak memory процесса отдельно не измерен. MLP остаётся provisional default по source CV, не окончательный победитель; preprocessing остаётся provisional reconstruction, official numerical parity не заявлена; BA aggregation и физический sensor A/B mapping остаются не полностью уточнены.

**Репозиторий:** ilyaivanov17/sber-hakaton
**Рабочая ветка:** exp014-domain-shift (PR #3 Draft; main не изменяется)
**Исторический PT-004H code checkpoint:** 539accb56fc8f307be5d3ec599839358eafa6099. Последний code commit: 333829e; публикация P4/P5-отчётов: 5115a4c; последующие коммиты этой ветки синхронизируют только документацию.

**Статус этапов:** P1/P2 grouped segmentation, PT-004 raw→feature pipeline, P3 seven-class manifests, P4 full baseline/evaluation и P5 Windows reproducibility выполнены. P4/P5 code, regression tests, scripts, зависимости и агрегированные outputs опубликованы. Raw data, feature caches, venv и sample-level predictions остаются локальными. Конфиг configs/pt004_provisional_pipeline.json и preprocessing — provisional reconstruction, не доказательство numerical parity с закрытым organizer transform code. Официальный baseline определяет compensation air−p2 и interpolation cubic R(T) → G=1/R. **Текущий этап — P6:** зафиксировать точные scoring/held-out rules, физический A/B mapping и оставить target adaptation выключенной в primary strict zero-shot.

> **Этот файл — единственная точка правды о текущем этапе инженерной миграции.**
> docs/PROJECT_STATUS.md остаётся источником фактов о завершённых исследованиях и метриках. Этот файл отвечает на вопросы: что делаем сейчас, что уже завершили, что заблокировано, что делать следующим и какие правила нельзя нарушать.

## EXP-014 research track — состояние на 22.12.2026

- M6/M7: supervised few-shot и compact representation показали частичный прирост, но остаются отдельно маркированными non-strict режимами; strict M7 standalone хуже исходного M0.
- M8: phase-preserving multi-view pilot отрицательный; остановлен по stopping rule.
- M9: протокольные/leakage audits выполнены; tested UDA и fixed one-analyte corrections не дали универсального улучшения.
- M10: 255 physics-aware features; same-sensor LDA `0.5901`, full cross-sensor `0.2399` против M0 `0.2581`; R1/R2-only `0.2704` с Air recall trade-off.
- M11: cross-Pack PDS NO-GO (`0.1541`, shuffled control `0.1520`, `0/24` contexts improved).
- M12: best soft M0+M10 `0.2832` vs common-cohort M0 `0.2577`, but misses +0.03 GO threshold and A5 preservation; no production change.
- Текущая инженерная задача: M12 OOF/ID/probability hardening and local-only sample audit; full M12 rerun without retraining; thereafter branch reconciliation with current `main`.
- См. `docs/EXP014_M9_M12_RESEARCH_SUMMARY.md` and `docs/PROJECT_STATUS.md` for detailed findings. Do not publish sample-level audit, predictions, checkpoints, caches or raw inputs.

## 1. Как не терять контекст между сессиями

### В начале каждой рабочей сессии

1. Проверить, что работа ведётся в `exp014-domain-shift`, не в `main`; актуальный remote HEAD и статус PR #3 сверять перед Git-операциями.
2. Прочитать `AGENTS.md`, этот файл, `docs/PROJECT_STATUS.md` и `docs/CHATGPT_HANDOFF.md`.
3. Прочитать исходный код и тесты, относящиеся к **текущей задаче**.
4. Продолжать только задачу, указанную в разделе «Текущая задача». Не начинать параллельно следующий этап, пока критерии текущего этапа не выполнены или явно не зафиксирован блокер.

### В конце каждой рабочей сессии

Обязательно обновить этот файл:
- статус текущего этапа и задачи;
- какие файлы реально изменены;
- какие проверки действительно выполнены и их результат;
- какие вопросы или блокеры остались;
- ровно один следующий конкретный шаг.

Не отмечать задачу выполненной по намерению или по написанному коду. Статусы проверок фиксировать отдельно: `not run`, `compile passed`, `unit tests passed`, `smoke passed`, `full run passed`, `reviewed`. Не утверждать, что локальная команда выполнена, пока нет реального лога пользователя или доступного подтверждения запуска.

### Правило восстановления

Если содержание чата расходится с этим файлом или файлами репозитория, сначала сверить ветку, коммиты, файлы и логи. Не восстанавливать статус по памяти ассистента. Не просить пользователя повторно сообщать сведения, которые уже зафиксированы в репозитории.

## 2. Зафиксированное техническое решение

Пользователь выбрал **PyTorch как единственный численный и ML framework всего финального проекта**, а не только нейросетевой модели.

В финальном вычислительном pipeline:
- PyTorch выполняет все численные операции и операции с тензорами: фильтрацию, интерполяцию, вычисление проводимости, компенсацию, маски, признаки, нормализацию, отбор признаков, обучение, inference и метрики.
- Python Standard Library используется для файлового ввода-вывода, CSV/JSON, конфигураций, логирования, CLI и управления экспериментами.
- NumPy, pandas, SciPy и scikit-learn не используются в финальном вычислительном pipeline.
- Не использовать мосты через NumPy: `torch.from_numpy()`, `.numpy()`, `np.load()` и аналогичные пути не должны оставаться в финальном train/inference path.
- Формат новых численных артефактов — PyTorch tensors / `.pt`, если отдельный формат не обоснован и не согласован.

Это более строгое внутреннее требование проекта. Официальное соответствие выбранного подхода всё ещё ожидает письменного подтверждения организаторов.

## 3. Неизменяемые ограничения

1. Текущая рабочая ветка — `exp014-domain-shift`; PR #3 открыт в Draft. `main` не менять; перед интеграцией выполнить отдельную проверку ancestry и privacy.
2. Исторические EXP-001–013 не переписывать. В частности, EXP-012 и EXP-013 остаются архивными PyTorch/NumPy research runs и не объявляются полностью PyTorch-only.
3. Не менять `src/preprocessing.py`, существующий baseline NPZ cache и результаты старых экспериментов до отдельного parity-протокола и решения о миграции.
4. Организаторы 18.12.2026 подтвердили, что example_run.ipynb и код transform-классов не планируется предоставлять. Нужно самостоятельно воспроизвести processing по письменному описанию. Текущая реконструкция не считается официальной; parity требует проверки.
5. Следовать явной спецификации baseline: compensation=(p1+p3)/2−p2 (air−p2), interpolation=cubic по R с последующим G=1/R. Технический слайд содержит обратную физическую differential-ориентацию, но его примечание отсылает за знаком baseline к подробному pipeline description. Не заявлять полную numerical parity с закрытыми transform-классами. Отдельно выяснить mapping UserLabel phases purge/analyte/air к физическим p1/p2/p3.
6. Основной конкурсный baseline — strict zero-shot: не использовать target TRAIN/labels, paired target features, калибровку, pseudo-labeling, CORAL, DANN или другую target adaptation при fit. Организаторы обозначили zero-shot как наиболее ценный эксплуатационный сценарий; менее предпочтительные варианты калибровки не включать в основной score.
7. Единица наблюдения — measurement/sample. В source-side date validation обе стороны pair остаются одной measurement unit. Для paired transfer evaluation один и тот же sample_id намеренно играет две роли: source sensor TRAIN и синхронный target sensor TEST; старый disjoint FoldPlan для этого сценария не использовать.
8. Source-side validation/diagnostics: leave-one-acquisition-date-out внутри Pack, с семью классами. Основная transfer evaluation: paired cross-sensor zero-shot на синхронных A/B измерениях, раздельно A→B и B→A, внутри каждого Pack/domain. Непарные записи разрешены для source-only training в отдельном варианте, но исключаются из paired TEST. Не публиковать общий aggregate score до уточнения организаторами четырёх экспериментов и формулы агрегации.
9. Не загружать raw CSV, cache/NPZ, sample-level predictions, training history, checkpoints или секреты в GitHub.
10. Не использовать `git add .` или `git add -A`; не удалять неизвестные/untracked файлы пользователя. Перед staging проверить `git status --short`, `git diff --check` и точный список staged-файлов.
11. После изменения Python-кода выполнить `py_compile` и соответствующие тесты; smoke/full run отмечать только после фактического запуска.
12. Не запускать новые модельные переборы ради метрики. На этом этапе задача — инженерная миграция и проверяемость, а не повышение BA.

## 4. Этапы работ

| Этап | Содержание | Статус | Условие завершения |
|---|---|---|---|
| 0 | Создать постоянный план, журнал и ссылки из входных документов | **DONE** | План доступен из AGENTS/README/status/handoff/context |
| 1 | Аудит зависимостей финального пути, архитектура модулей, tensor/API contracts и матрица тестов | **DONE** | Спецификация и dependency map опубликованы в `PYTORCH_ONLY_ARCHITECTURE.md` |
| 2 | Реализовать базовые численные примитивы на PyTorch: contracts, source-TRAIN-only normalization, BA/macro metrics, confusion matrix | **DONE** | Пользователь подтвердил py_compile и 23/23 tests в Python 3.12 / PyTorch 2.16.0+cu135; оба CUDA-теста реально прошли |
| 3 | Реализовать metadata CSV и sensor-isolated `.pt` storage/loader | **DONE** | Пользователь подтвердил `py_compile` и 37/37 focused tests в Windows venv (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True), включая все 3 CUDA-specific tests; старый NPZ cache не затронут |
| 4 | Реализовать preprocessing на PyTorch по письменному описанию: CSV ingestion, segmentation, filtering, interpolation, conductance, compensation, masks | **IMPLEMENTED PROVISIONAL — raw→feature pipeline/cache builder, mask-aware ML path и source-only workflow готовы; official parity blocked by unresolved policies** | CSV reader/normalization, primitives, orchestrator, shared+per-channel masks, cache builder, eligibility, mask-aware model/training/inference и source-only plan/target-paired workflow реализованы; bounded smoke выполнен; требуется policy review/официальное подтверждение |
| 5 | Базовая source-only инфраструктура: tensor IO, модель, обучение, checkpoint, legacy one-fold helper | **DONE (PT-005A–PT-005D)** | Пользователь подтвердил 89/89 focused tests, включая 6 CUDA tests |
| 6 | Ввести конкурсный 7-классовый контракт и paired zero-shot transfer runner | **DONE (PT-006A/B; user verified)** | Пользователь подтвердил py_compile и 99/99 focused tests, включая все 7 CUDA-specific tests; synthetic tests подтверждают source-only fit и target TEST loading только после fit |
| 7 | Реализовать torch-native preprocessing/cache builder, full 7-class orchestration и воспроизводимые проверки | **P4/P5 DONE; P6 IN PROGRESS** | Full cache, source CV, strict zero-shot transfer, Pack_4 diagnosis and Windows clean-venv reproducibility are complete and published. P6 waits for scoring/held-out clarifications and formal A/B mapping; final submission packaging follows after protocol is fixed. |

**Важно:** этап 4 активен как инженерная реконструкция по письменному описанию. Official parity заблокирована отсутствием исходного notebook/transform code и нерешёнными вопросами из PT-004 audit. Не подменять отсутствие оригинала предположением, что реконструкция совпадает; provisional behavior должен быть явно версионирован.

## 5. Исторический этап P6 — зафиксировать официальный протокол и подготовить submission
> Этот раздел сохраняет план P6 на момент его актуальности. Текущая инженерная задача после M9–M12 — M12 audit hardening, Windows verification и последующая безопасная синхронизация `exp014-domain-shift`; см. раздел EXP-014 выше и `docs/EXP014_M9_M12_RESEARCH_SUMMARY.md`.


**P4/P5 завершены.** Full 7-class cache построен; source-domain LODO CV — 48 runs, strict zero-shot transfer — 32 runs, 0 errors. P5 подтвердил воспроизводимость на чистых Windows CPU-only venv Python 3.12.1 и 3.10.20; все агрегированные результаты опубликованы в GitHub. В локальном P5 suite выполнено 266 тестов, ещё 10 CUDA-only тестов skipped; отдельный свежий post-publication run сообщил 276/276 OK.

**Подтверждено организаторами:**
- 7-й класс air полноценный supervised class.
- Strict zero-shot — наиболее предпочтительный эксплуатационный вариант; calibration examples по одному/нескольким аналитам или синхронным парам имеют возрастающую сложность. Это приоритет, а не исчерпывающий формальный список разрешений.
- Q13 (20.12): Cycle=1 — историческое значение; три участка описываются UserLabel.
- Q14 (20.12): Pack_1 exp150/151, Pack_2 exp161/165, Pack_3 exp167/168, Pack_4 exp171/172 подтверждены; синхронные эксперименты имеют одинаковые временные метки.
- Q16 (20.12): разрешена сдача без готовых весов, если предусмотрено полное переобучение из исходных данных.
- Официальное Положение (PDF в корне репозитория): Windows 10–11 или Ubuntu 22.04+, Python >=3.11, x64, RAM до 32 GB; обучение/проверка локальные, внешние сервисы запрещены; фиксировать seeds, configs и версии библиотек. Более ранний Q17 (Ubuntu 24/26, Python >=3.10) считать superseded.

**Остаётся открытым:**
- Q11 и Q15: точная агрегация BA₁/BA₂, веса четырёх сценариев/экспериментов и точное формирование source held-out/deferred/hidden test.
- Физическое соответствие каждого experiment sensor A/B и точное правило сопоставления measurement files.
- Формальный список допустимых optional target calibration/adaptation; primary benchmark остаётся strict zero-shot.
- Связь Timestamp cadence с fs=40 Hz, resampling и production gap boundary.
- Mapping UserLabel=purge/analyte/air на физические p1/p2/p3, repeated phases и multi-Cycle behavior.

**Текущая работа:** не запускать массовые эксперименты и не объединять BA в официальный score до ответов. Сохранить per-Pack × direction результаты, подготовить целевые вопросы организаторам, после ответов закрепить протокол, а затем сделать финальную pre-submission проверку.

**P7 follow-up — root-cause закрыт (21.12.2026, ветка `exp014-domain-shift`, HEAD `a8d5fc0`):** temperature-aligned sweep-matched raw analysis на всех eligible sample IDs Pack_2/Pack_4 (900 пар, 1800 raw-файлов; те же production sweeps, grid 168–395/100 и masks). `raw_all_row_p7` точно воспроизводит P7-A; raw на тех же sweeps/grid/masks совпадает с cache по eta² (Δ≤0.0023 heating R1/R2) и sample-level Pearson 0.9986–0.99997. Вывод: расхождение raw/cache — **preprocessing/alignment effect** (выбор sweeps + temperature alignment + общие masks), не физическая инверсия сенсоров, не Butterworth/cubic и не ADC; на matched production-сегментах порядок сенсоров сохраняется (Pack_2 A≫B, Pack_4 A>B). Production preprocessing/ADC/model/inference не менялись; M0 остаётся default, M2/M3 — отдельные не-strict режимы. Отчёт: [reports/p7_followup_sweep_matched_20261221/report.md](../reports/p7_followup_sweep_matched_20261221/report.md). **Следующий шаг:** закрыть root-cause и перейти к финализации submission (без новых диагностик).

**P8 Competition Submission (21.12.2026, та же ветка):** собран пакет `submission/`: `P8_SUBMISSION.ipynb` (загрузка checkpoint или optional training → raw files → transfer → CSV/metadata; M0 default, M2/M3 явные опции), `run_p8_inference.cmd`, `run_p8_training.cmd`, `README.md`, `SUBMISSION_READINESS_REPORT.md`, `verification/`. Реальный CPU smoke в clean venv Python 3.12.1/torch 2.16.0+cpu, offline (unroutable proxy + `PIP_NO_INDEX=1`): notebook code cells выполнены последовательным cell runner (Jupyter не установлен — это не Jupyter-kernel execution); default M0 14/14; optional full 2-epoch Pack_2 MLP training + M0 14/14, M2 14/14, M3 12 (+2 calibration excluded); multi-run M0 A/B 14/14; CMD M0/M2/M3, training и inference с новым manifest — exit 0. Production preprocessing/ADC/model/inference не менялись; commit/push не выполнялись. Финальный audit (`submission/P8_FINAL_AUDIT.md`): raw smoke 4 Packs × 2 directions 8/8 (112 rows, 0 baseline mismatches), training→source-only checkpoint/class order и sample-ID uniqueness/metadata checks PASS; **Jupyter-kernel compatibility NOT VERIFIED** — Jupyter tooling отсутствует локально, notebook code cells проверены только sequential cell runner. Следующий шаг — финализация submission; новых исследований не требуется.

**M6 supervised few-shot stage (21.12.2026, та же ветка):** Stage 1 ceiling: same-sensor LODO OOF BACC 0.25–0.61 (max Pack_3 B MLP 0.605; Pack_4 0.25–0.35); cross-sensor ниже target-sensor ceiling на 4–34 pp → и feature/classifier ceiling, и sensor domain shift. Stage 2 M6 (MLP, all 4 Packs, K=1/3/5 всех 7 классов включая air, 3 calibration repeats, seeds 42/43/44 для head/prototypes): `M6_head` K=5 лучший — mean BACC 0.3498 vs M0 0.2553 (+9.45 pp), 7/8 контекстов положительны, 6/8 контекстов улучшены во всех 9 seed×repeat; weak classes A1/A2/A3/A4/A6 растут, A5 падает; Pack_4 B→A не улучшен; prototypes second (0.3301), last_block слабый (0.2999, seed42 only). M4 K5 .2912 / M5 K5 .2701; 0.8 не достигнут (same-sensor ceiling ≤.605); production/P8 не менялись, M0 default, M6 — только отдельный supervised few-shot non-strict вариант. Отчёты: `reports/m6_supervised_fewshot_20261221/`; код: `scripts/run_m6_supervised_fewshot.py`, `src/torch_native/m6_fewshot.py`, `configs/m6_fewshot.json`; commit/push не выполнялись. Следующий шаг — решить, принимать ли M6_head K=5 как optional non-strict режим, и/или работать над feature representation (текущий потолок ~.6, цель .8 недостижима адаптацией классификатора).

**M7 Feature Representation Improvement (21.12.2026, та же ветка):** компактное представление из существующих cache X/M (250 features: shape 96 + relative 86 + mask 68; общие правила для всех Pack, без production changes). Same-sensor date-grouped OOF (24 folds, 0 sample-ID overlap): `all` mean 0.4705 vs baseline MLP 0.4400/CNN 0.4070 (+3.05 pp; best Pack_3 B .690 vs .605); Pack_4 mean 0.290 vs 0.298 (neutral); Analyte_5 mean .324 vs .219, Pack_4 A5 .340 vs .115; A3/A4 slight drops (−.055/−.031). Transfer `all` на тех же P7/M6 splits (K=3/5, 3 repeats, seeds 42/43/44): M7+M6_head K5 mean **0.3825** vs old M6 0.3498 (+3.27 pp; 6/8 contexts better), **Pack_4 A→B .323 (+.062), B→A .307 (+.140)**; A5 .162→.206 (+.044), A1 .347→.240 (−.107); strict M7 M0 .2067 vs old M0 .2553 (−4.86 pp). 0.8 не достигнут; Pack_4 same-sensor остаётся нейтральным; вердикт — partial improvement, M7 research-only, production/P8 не менялись, M0 default; commit/push нет. Отчёты: `reports/m7_representation_20261221/`; код: `src/torch_native/m7_features.py`, `scripts/run_m7_same_sensor.py`, `scripts/run_m7_transfer.py`, `configs/m7_representation.json`.

**M8 phase-preserving multi-view (21.12.2026, та же ветка): NEGATIVE pilot, stopped.** Pack_4 only: raw phase views (purge/analyte/air-post-purge/heating/cooling) from existing raw parsing/sweeps/temperature alignment + multi-view model (raw phase encoders + compensated + M7 shape/relative/mask) tested on 3 date folds (6 same-sensor folds, 0 overlap). CE .258 mean (A .233/B .282), SupCon .231, metric .250, pair-aware .207 — все ниже M7 .290/MLP .298; Analyte_5 вырос (.404–.436 vs .115/.340), но A1/A2/A4 collapse; transfer и M6 K=5/10/20 не запускались по stopping rule; production/P8 не менялись, commit/push нет. Отчёты: `reports/m8_phase_multiview_20261221/`; код: `scripts/build_m8_phase_features.py`, `src/torch_native/m8_multiview.py`, `scripts/run_m8_same_sensor.py`, `scripts/run_m8_pair_aware.py`, `configs/m8_multiview.json`.

Локальная разработка по решению пользователя ведётся только в Windows; Не устанавливать Linux/WSL/VM/Docker без отдельного разрешения пользователя. Официально допустимы Windows 10–11 и Ubuntu 22.04+; фактическая локальная верификация пока только Windows.

---

## 6. Историческая запись PT-004 preprocessing reconstruction

> Материал ниже сохраняет предыдущие snapshot-статусы и инженерную историю PT-004. Формулировки «текущая задача/следующий шаг» в старых записях относятся к соответствующей исторической дате; активная задача указана выше.



**Этап:** 4 — torch-native preprocessing по письменному описанию  
**Статус:** IN PROGRESS по overall PT-004. PT-004A/B/C локально проверены (124/124, 139/139, 158/158); PT-004C `py_compile` passed. PT-004D reader/inventory: 182/182 tests; bounded inventory 6 040 CSV (6 021 accepted, 19 rejected), одна схема 59 columns. PT-004E raw-row normalizer: 196/196 tests и one-file real smoke. **PT-004D-FULL-AUDIT: CLOSED 19.12.2026.** На последнем коммите после исправления phase/cycle diagnostics: focused suite **200/200 OK (7.105 s)**, `py_compile` — **exit code 0**. Существующий metadata-only отчёт в `%TEMP%` (JSON и Markdown; создан 18.12.2026 19:54 после checkout `b9131ca`) проверен: 6 021/6 021 accepted файлов нормализованы, 0 file errors, 0 row-accounting failures; 13 808 437 accepted rows, 46 779 rejected (`missing_user_label`), 5 290 917 duplicate Timestamp rows, 5 551 файл с out-of-ADC warning, 11 полностью пустых R-каналов. Полный project suite в этой сессии не перезапускался; исторически: 225 tests, 214 passed, 11 import errors из-за отсутствующих pandas/scikit-learn (assertion failures нет). **PT-004D завершён как CSV inventory and metadata-only normalization audit; feature preprocessing, raw→feature orchestration, feature cache и конкурсный ML pipeline не завершены.** По фактическим данным: во всех 6 021 файлах ровно 3 phase groups, `cycle=1`, порядок первого появления фаз **purge → analyte → air**; `configs/baseline_protocol.json` исправлен 19.12.2026 на наблюдаемый порядок `purge → analyte → air`; grouped numeric/annotation contract и config guard добавлены. Compensation direction и interpolation policy не утверждены; official preprocessing parity не заявлена. Cache orchestration remains open. **P1 full-data segmentation closeout (19.12.2026):** interval distributions and threshold effects audited across all accepted CSV; conservative 10× diagnostic cutoff = 1,000 ms for Pack_1–3, 500 ms for Pack_4, 510 ms for UNMAPPED. Under this rule 6,020/6,021 files and 2,875/2,876 paired records remain feature_ready; only `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv` is flagged (3→8 segments, air +2, analyte +3). All 269 UNMAPPED files remain ready. Exact numeric group preservation follows from the unchanged `result.groups` tuple and explicit synthetic equality tests; independent raw numeric preservation audit found 0 mismatches across 13,855,216 groups. 10× is PROVISIONAL diagnostic policy, not production/organizer default; no feature cache or model run. See [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md). **Full-data grouped validation 19.12.2026:** 6 021/6 021 accepted files, 0 file errors, все expected counts, 10/10 guards, raw numeric preservation 0 mismatches; дальнейшие общие normalization audits остановлены. **Phase segmentation integration 19.12.2026:** `segment_timestamp_groups` (непрерывные LABELED-блоки, gaps break, sweeps 0.2 °C, explicit tie-break, phase order guard, fail-closed unknown phase/missing cycle, all numeric records preserved); 10 synthetic tests; torch-native suite 229/229 OK; следующий шаг — инженерная синхронизация P2.3: unknown→AMBIGUOUS normalization, earliest tie-break in spec, minimum-four sweep statuses and synthetic tests; затем bounded differential check readiness impact.

### P2.1 — reconciliation of organizer answers (documentation update, 20.12.2026)

- Ответы организаторов № 1–9 уже были зафиксированы в `ORGANIZER_CLARIFICATIONS_2026-12-18.md`; они сверены с текущим mission и project constraints. Дублировать или переинтерпретировать их не требуется.
- **Q10 resolved:** организаторы разрешают BME688_H/T/P и другие environmental inputs. Вопрос о допустимости закрыт; остаются read-only coverage/semantics/deployment checks и duplicate-Timestamp policy перед интеграцией.
- MOX R1–R17 + chip-temperature profile остаются проверенной reference веткой. BME/environmental signals разрешены, но не включаются автоматически: нужно проверить finite/missing coverage, units, semantics по Pack × sensor × class, deployment availability и обработку duplicate Timestamp. В duplicate audit BME688 differ в 2 650 653 duplicate groups.
- Сформированы draft вопросы № 11–15 по scoring aggregation, конкретной карте пар, семантике air, знаку компенсации и допустимости отдельных target-adaptation режимов. Они помечены как **неотправленные вопросы**, не как ответы организаторов.
- Изменения этой сессии ограничены документацией. Вычислительный код, конфигурации preprocessing, старые cache/NPZ и исторические EXP-001–013 не менялись. Feature cache и обучение не запускались.
- **Проверки:** содержимое актуальных GitHub docs и branch head сверены; документационные изменения проверены на наличие целевых anchor/replace points. Python tests и py_compile не запускались (код не менялся).

**Статус P2.1:** ответы Q1–10 зафиксированы; Q10 о допустимости environmental inputs закрыт положительно. Q11–16 (scoring aggregation, concrete pair map, air edge cases, compensation, adaptation modes, repeated phases/multiple Cycle) остаются follow-up неопределённостями. Q17 о Timestamp gap/cadence добавлен после анализа exact-gap событий. Это не разрешает другие preprocessing ambiguities и не разблокирует cache.

### P2.2 — feature-level missing/validity contract (specification, 19.12.2026)

- Изучены фактические структуры `NumericTimestampRecord`, `ResistanceStatus`, `resistance_valid_mask`, `resistance_out_of_range_mask`, `CompensatedBlock.mask`, `assemble_feature_sample` и tests. Выявлено, что raw `resistance_valid_mask` означает ADC-in-range, а mask row в X означает общую temperature coverage, не channel validity.
- Определены отдельно: raw `observed [N,17]`, raw `ADC in-range [N,17]`, diagnostic `out-of-range [N,17]`, shared `temperature_support [2,100]` и per-channel `feature_usable [2,17,100]`.
- Зафиксировано: empty channel не отбрасывает measurement и не сдвигает channel indexes; сохраняется canonical R1–R17; один и тот же ordered channel list должен применяться к A/B; dynamic target-statistics-based selection запрещён.
- Зафиксирован candidate feature-record interface: текущий `X float32 [36,100]` сохраняется; per-channel `M_feature bool [2,17,100]` передаётся рядом как sidecar в mask-aware model path. Shared mask rows 17/35 остаются только temperature-support masks. Masked feature cells используют finite sentinel только вместе с false mask.
- Полная спецификация и required test matrix: [PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md).

**Остающиеся блокеры:** fill/imputation for MISSING/INVALID; clip vs reject for finite out-of-range; точная поддержка канала при недостатке точек; статический Pack-specific channel subset и проверка физического соответствия A/B; обновление `PreprocessingSpec`, feature assembler, tensor contracts, cache schema и model/training API для sidecar. Следовательно, P2.2 документально специфицирован, но инженерная реализация не принята; cache и обучение не разблокированы.

**Проверки:** GitHub source/docs audit на HEAD `f2d20e4`; определение масок сверено с исходниками и существующими synthetic tests. Изменения только документальные; Python tests и `py_compile` не запускались. Feature cache не создавался, обучение не запускалось.



### P2.3 — phase/sweep selection contract (documentation, 19.12.2026)

- Перепроверены `segment_timestamp_groups`, `_build_segment`, `find_longest_directional_sweep`, `_canonical_phase`, `PreprocessingSpec` и существующие phase segmentation tests на HEAD `f2d20e4`.
- Выбран project primary tie-break `earliest`: при одинаковой максимальной длине брать earliest-by-Timestamp run. Это решение должно быть включено в PreprocessingSpec fingerprint; текущий кодовый field пока None.
- Закреплён минимум 4 distinct temperature samples для interpolation-eligible sweep (согласовано с `interpolation_min_points=4`). 2/3-sample candidate сохраняет bounds как diagnostic, но получает `TOO_SHORT`; no qualifying run — `MISSING`. Текущий код пока считает любой non-None bounds готовым, поэтому требуется code change.
- Структурное условие primary measurement: ровно три continuous phase blocks purge→analyte→air, один общий normalized Cycle, по два sweep каждого блока, каждый ≥4 samples. Split-phase/multi-cycle сохраняются, но остаются non-ready; auto-pick/merge/average запрещены.
- Unknown nonempty phase переводится в `AMBIGUOUS` на normalization boundary, phase/Cycle не назначаются, raw label и diagnostic reason сохраняются. Это устраняет current behavior, где unknown text может стать LABELED и отвергается лишь позднее segmentation.
- `max_timestamp_gap_ms` остаётся explicit required input; P1 10× cadence threshold — PROVISIONAL diagnostic only.
- Подробная спецификация и test matrix: [PT004 phase/sweep contract](PT004_PHASE_SWEEP_CONTRACT_2026-12-19.md). Draft organizer question №16 о multi-cycle/split-phase добавлен в follow-up sheet.

**Остающиеся блокеры P2.4:** решение/проверка production gap cutoff; filter short-series minimum; monotonicity after filtering; channel/missing and ADC policies; compensation direction; interpolation domain; sampling frequency/resampling and phase/sweep interaction. Full-data P2.3 readiness differential audit и exact-gap inspection выполнены. CLI import-path fix проверен прямым запуском; пользователь подтвердил полный `tests\\torch_native` suite **245/245 OK (9.591 s)**. Exact-gap result: 24/24 affected files, 30 unique same-phase/Cycle events; per-policy counts 3× 30, 4× 20, 5× 17, 10× 5; 0 consistency mismatches, 0 file errors. Relative gap bands: (3×,4×] — 10; (4×,5×] — 3; (5×,10×] — 12; >10× — 5. См. [exact-gap inspection report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md). Пользовательские exact ms/UTC/source-line rows reviewed и опубликованы; production threshold не выбран. Отдельный organizer question Q17 о cadence/допустимых паузах остаётся открытым. Cache/training remain blocked.

**Проверки:** GitHub source audit on HEAD `f2d20e4`; documentation anchors and current code/test behavior reviewed. No source code or tests changed; Python tests and `py_compile` not run. No feature cache or model training.

**P2.3 — engineering synchronization (19.12.2026):**
- `normalization.py`: неизвестные непустые phase labels теперь закрываются как `AMBIGUOUS`, без phase/Cycle, с raw label и `UNKNOWN_PHASE_LABEL`; numeric group не отбрасывается.
- `segmentation.py`: для cooling/heating добавлены отдельные `READY / TOO_SHORT / MISSING` статусы; bounds коротких runs остаются в диагностике, но не допускаются к interpolation eligibility при длине менее `interpolation_min_points=4`.
- Measurement `feature_ready` требует ровно три блока в порядке purge→analyte→air, единый Cycle и два READY sweeps в каждом блоке.
- `PreprocessingSpec` default tie-break установлен в `earliest`; schema/identifier обновлены до v2, tie-break входит в fingerprint. Explicit `max_timestamp_gap_ms` без default сохранён; latest остаётся только explicit diagnostic option.
- Обновлены synthetic regression tests для unknown labels, 2/3/4 sample sweeps, sweep statuses, preservation и exact block gate. Пользователь подтвердил полный `tests\\torch_native` прогон: **241/241 tests OK (5.982 s)** после синхронизации ветки до `8fcae1c`. После этого пользователь выполнил `py_compile` для изменённых preprocessing source modules и P2.3 test modules; команда завершилась без ошибок (**compile passed**, 20.12.2026).
- **Bounded full-data readiness differential завершён 20.12.2026:** полная методика и результаты — [P2.3 gap-policy audit](PT004D_GAP_POLICY_AUDIT_2026-12-20.md). Exact-gap case inspection и review всех 30 UTC/source-line событий завершены; 24 файла, 199–7 600 ms, все Cycle 1. Пять событий >10× сосредоточены в одном Pack_4 sensor-A Analyte_6 файле. Их наличие объясняет конкретные segmentation boundaries, но не устанавливает физическую причину/допустимость пауз. Следующий шаг — получить acquisition/device protocol или явную organizer clarification; production cutoff не выбирать.

**Статус P2.3:** code/document synchronization опубликована; полный локальный `tests\\torch_native` suite **241/241 OK** (5.982 s), `py_compile` изменённых source/test modules завершился без ошибок (пользовательские логи, 20.12.2026). **Bounded full-data readiness differential audit выполнен 20.12.2026:** 6 021/6 021 accepted files, 2 876/2 876 manifest pairs, 0 file errors, 0 normalization rejects; baseline без практического cutoff — 6 021 files и 2 876 pairs ready. Candidate impact: 1.5× — 2 593 files / 1 443 pairs lost; 2× — 680 / 646; 3× — 24 / 23; 4× — 16 / 16; 5× — 13 / 13; 10× — 1 / 1. Per-Pack breakdown и метод — [P2.3 audit report](PT004D_GAP_POLICY_AUDIT_2026-12-20.md). Никакой production gap threshold не выбран: 10× и остальные multipliers остаются diagnostic candidates. Следующий шаг — проверить конкретные affected measurements/gap durations и unresolved physical semantics. Feature cache и training запрещены до закрытия P2 preprocessing blockers.

### PT-004F — raw→feature orchestration and cache builder (реализовано 20.12.2026, provisional; обновления code review — PT-004G ниже)

- **Новые файлы:** `src/torch_native/preprocessing/pipeline.py`, `src/torch_native/preprocessing/cache_builder.py`, `scripts/build_torch_cache.py`, `configs/pt004_provisional_pipeline.json`, `tests/torch_native/test_feature_pipeline.py`; обновлены `io.py`, `contracts.py`, `spec.py`, package exports.
- **Цепочка:** raw CSV → `normalize_timestamp_groups_csv` → `segment_timestamp_groups` (explicit `max_timestamp_gap_ms`) → per-phase cooling/heating sweeps → Butterworth filter mean-temperature coordinate (per selected sweep, original Timestamp order) → cooling orientation → explicit monotonicity → channel-policy acceptance → per-channel not-a-knot cubic spline on canonical 168–395 °C / 100 grid → conductance (`clip 1..10.4M`; reciprocal; `G≤1`) → three-phase compensation (`air_minus_cycle2` в provisional config) → shared temperature masks + per-channel `M_feature` → `X[36,100]` → `.pt` + sidecar + manifests/metadata.
- **Explicit provisional config (not official):** `reject_malformed`; `zero_phase_filtfilt` + `steady_state` + `skip` + `filter_min_samples=6`; `resistance` + not-a-knot; `drop_non_increasing`; `air_minus_cycle2`; `missing_resistance_policy=exclude_points`; `out_of_range_policy=clip`; после PT-004G — Pack map `Pack_1–3=1000 ms, Pack_4=500 ms`; `feature_mask_sentinel=0.0`. Variants `fill_adc_max` и `exclude_points` (out-of-range) реализованы и покрыты tests; все choices входят в SHA-256 pipeline fingerprint.
- **Masks:** shared rows 17/35 остаются temperature support; `M_feature bool[2,17,100]` true только при shared support + accepted channel support во всех трёх phase curves + ≥4 accepted distinct temperatures на channel/phase + target grid point внутри accepted interval каждой phase + finite interpolation/compensation; false signal cells = deterministic `0.0`. Fully empty channel all-false, canonical R1–R17 order preserved. `fill_adc_max` — явно policy-tagged variant, считает synthetic fills для частично наблюдаемого канала; полностью пустой канал остаётся false. `clip` считает clipped out-of-range значения accepted support.
- **Cache (после PT-004G):** main `feature_manifest.csv` содержит только classification-eligible пары; `feature_ineligible_manifest.csv` — технически обработанные no-support пары со статусом `no_feature_support`; `feature_mask_manifest.csv` + `cache_metadata.json` несут mask paths, config, per-Pack gap/versions, full fingerprint, counts и diagnostics. `X` files keep existing feature schema; masks в `cache_masks/`; `load_sensor_feature_record` returns one sensor's `(X, M_feature)` без доступа к opposite sensor и отвергает no-support по умолчанию; `.pt` serialization byte-reproducible across clean builds with same config/inputs. Manifest `preprocessing_version` — per-Pack resolved identity; labels используются только как metadata; no target statistics/adaptation.
- **Checks (исходный PT-004F, 20.12.2026; актуальные проверки — PT-004G):** `py_compile` exit 0; new `test_feature_pipeline.py` 7/7 OK; full `tests\torch_native` **252/252 OK (10.800 s)**; initial smoke 4 sensor pairs cached; rebuild byte-identical `.pt`/manifests; Pack_4 A zero support recorded. Full cache/training not run.
- **Open/blocked:** official/production decisions for compensation sign/order, interpolation domain, filter application/edge/short-series/cadence, monotonicity, missing/out-of-range policies, production gap cutoff, Pack-specific A/B channel subset и official mask-aware input contract; official parity. Full cache command (after policy review):
  `py scripts\build_torch_cache.py --data-root "<DATASET_ROOT>" --manifest reports\baseline\measurement_manifest.csv --config configs\pt004_provisional_pipeline.json --out data\processed\pt004_features`
  Output directory is local-only; use `--overwrite` only for an explicit rebuild; do not upload cache/raw data.

### PT-004H — sensor-level eligibility and model guard (implementation added 20.12.2026)

- Sensor cache is independent: sensor_feature_manifest.csv contains one row per technically ready sensor and stores each sensor's feature/mask paths independently. A technically failed B no longer prevents a usable A record from being cached; a no_feature_support A no longer disqualifies a usable B record from its own source-only training set.
- Paired transfer remains strict: feature_manifest.csv contains only synchronized pairs for which both A and B are classification-eligible. feature_ineligible_manifest.csv remains the audit record for pairs where both sensors were technically ready but at least one has no feature support. A pair with a technical failure is omitted from paired manifests but its other sensor remains in the sensor-level manifest.
- New single-sensor APIs: load_sensor_source_train_batch selects only eligible rows for the requested sensor, reattaches labels from the validated plan (now SourceTrainPlan from full measurement/fold assignments; FoldPlan still supported), skips missing/no-support records for that sensor, and fails closed if any of the seven classes disappears.
- Model boundary guard: mask-aware MLPClassifier.forward now requires at least one true M_feature point for every sample. predict_classes inherits the same guard.
- Regression coverage added: one asymmetric cache integration test covers A empty/B good and A good/B technically failed, pair-manifest strictness, source-only loading for both sensors and label isolation; an additional model test checks direct forward and predict_classes with all-false masks.
- Validation state: исходная PT-004H implementation была committed; последующая интеграция source-only workflow и фактические проверки — в PT-004H follow-up ниже. Full cache/model training не запускались; provisional policies и official parity open.

### PT-004H follow-up — source-only workflow integration (20.12.2026, provisional)

- **Source TRAIN plans (`source_plan.py`):** `SourceTrainPlan` + builders from the full measurement manifest / original fold assignments, without reading `feature_manifest.csv`. `build_source_train_plan_from_measurements` builds a full source cohort plan; `build_lodo_source_train_plans` derives seven-class leave-one-date-out plans; `read_source_train_plans`/`build_source_train_plans_from_fold_assignments` use original fold TRAIN rows and validate labels against the full measurement manifest. By default only unassigned rows explicitly identified as eligible air controls (`run_type=air`, `excluded_reason=control_only_not_supervised_class`) are added to TRAIN by date. A sparse-exclusion reason removes the entire Pack/date (including any air control) from full/LODO/fold source plans; unknown/empty eligibility metadata fails closed; unassigned primary-eligible supervised non-air rows indicate an incomplete split and are rejected. `include_unassigned_by_date=False` keeps strict fold-only semantics; `excluded_dates` filters dates.
- **Labels/coverage:** labels come from validated measurement manifest (`run_type` + matching `class_label`) or fold TRAIN rows; `sensor_feature_manifest.csv` remains label-free. `SourceTrainPlan` requires aligned unique IDs, Pack-scoped labels and all seven canonical classes; the sensor loader re-checks all seven classes after skipping missing/no-support sensor rows.
- **Source loading:** `load_sensor_source_train_batch` accepts `SourceTrainPlan` or historical `FoldPlan` (positional `fold_plan`/keyword `source_plan`), loads only the requested sensor from `sensor_feature_manifest.csv`, includes eligible unpaired records present in the source plan, and skips absent or `no_feature_support` rows. Opposite-sensor paths and target labels are never consulted.
- **Target TEST strictness:** `build_paired_transfer_plan` gains optional `target_dates`; target plans always come from `feature_manifest.csv` paired rows. Unpaired sensor-level records never enter target plans/evaluation. `target_dates` must exist and are checked against `excluded_dates`.
- **Real workflow integration:** `run_paired_transfer_inference` has an explicit source-only mode (`sensor_feature_manifest_rows` + `source_train_plan`); `run_source_only_paired_transfer_inference` is the standard source-only entrypoint. Source plan training happens before target loading; results expose `source_sample_ids`/`source_plan_id`; `evaluate_source_only_paired_transfer_result` evaluates against the strict paired target plan. `run_transfer_inference` legacy path is unchanged.
- **Baseline tests (user-reported at base `933e0ba`; historical implementation baseline):** `test_source_only_workflow.py` then had 4 integration tests and full `tests\torch_native` **270/270 OK (18.709 s)**; `py_compile` passed. Post-review Windows verification on code HEAD `539accb56fc8f307be5d3ec599839358eafa6099` subsequently passed with 6/6 focused tests and 272/272 full tests; see the final verification log row below. No preprocessing/compensation/interpolation/filter/timestamp threshold changes; no full cache/training.
- **Open as of the initial PT-004H implementation snapshot:** official/production policies, full cache/training, Pack-specific A/B channel subset, official mask-aware input contract and official parity remained open. The note that local Windows runtime verification was pending at that point was superseded by the user's 20.12.2026 post-review log (6/6 focused and 272/272 full suite); full cache/training remain open.

### PT-004G — code review fixes: mask-aware ML path, eligibility, Pack-specific gap (20.12.2026, provisional)

- **M_feature -> ML pipeline:** `dataset.py`/`paired_transfer.py` loaders возвращают `feature_masks [N,2,17,100]`; `normalization.fit_normalizer`/`apply_normalizer` принимают optional `feature_mask`, не включают sentinel zeros в статистики, сохраняют `0.0` в mask-false позициях и поддерживают empty channels (neutral mean=0/scale=1/count=0); `training.train_source_model` принимает `feature_mask`/`validation_feature_mask`, проверяет support и использует mask-aware модель; `inference`/`paired_transfer` передают source/target masks раздельно и загружают target masks только после fit. Legacy X-only путь сохранён для старых вызовов.
- **Model/checkpoint:** legacy `MLPClassifier` — 3600 inputs X-only; `use_feature_mask=True` добавляет flattened M_feature к flattened masked X (7000 inputs; `mlp_7000_128_64_7_gelu`). Checkpoint schema 2 читает/пишет обе архитектуры; старые X-only checkpoints совместимы. `predict_classes` принимает optional mask.
- **Eligibility:** `FeatureBuildResult` разделяет technical `feature_ready` и `classification_eligible = M_feature.any()`; добавлены `has_feature_support`, `no_feature_support`, `eligibility_status`, `diagnostic_codes`. Cache builder сохраняет no-support artifacts и diagnostics (`status=no_feature_support`, `technical_status=feature_ready`), пишет `feature_ineligible_manifest.csv`; main `feature_manifest.csv` содержит только eligible пары. Source/target/pair loaders и training отвергают no-support; paired plan пропускает `no_feature_support` rows. Raw CSV не изменяются и не удаляются.
- **Pack-specific gap:** main config: `max_timestamp_gap_ms_by_pack={Pack_1:1000, Pack_2:1000, Pack_3:1000, Pack_4:500}`, `gap_cutoff_policy=provisional_diagnostic_10x_cadence`; unknown Pack fail closed. `FeaturePipelineConfig.resolve_for_pack` даёт scalar config; builder резолвит gap per row, пишет per-Pack versions в manifests/metadata; metadata содержит `resolved_gap_cutoffs_ms` и `pack_preprocessing_versions`. Base fingerprint/config identity включает map; per-Pack resolved identities: Pack_1–3 `pt004_provisional_pipeline_v1:6c55bad8b1480dee`, Pack_4 `pt004_provisional_pipeline_v1:394fc1d76feeed76`; base identity `pt004_provisional_pipeline_v1:41179faef66aae98`. `--max-timestamp-gap-ms` / scalar config — явный all-Pack diagnostic override. Значения остаются provisional, не official.
- **Loader label-free:** `load_sensor_from_manifest`/`load_sensor_feature_record` читают только sample/status/version/selected-sensor path; class_label и opposite-sensor path не инспектируются; status `no_feature_support` и all-false masks отвергаются (audit override `require_feature_support=False`).
- **Tests (actual):** `py_compile` всех изменённых source/test/CLI файлов — exit 0; новые `test_mask_aware_pipeline.py` (6 tests) и `test_feature_eligibility_and_gap.py` (5 tests); обновлены `test_inference.py`, `test_paired_transfer.py`, `test_feature_pipeline.py`; full `tests\torch_native` — **263/263 OK (16.733 s)**. Покрыты: cache->loader->normalizer->mask-aware training->inference->checkpoint полный путь на 14 synthetic pairs; artificial sentinel/empty-channel normalization; mask влияет на logits; удаление unused source-TEST-A/target-TRAIN-B artifacts перед inference; label guard; no-support pipeline/cache/manifests/loaders/training; Pack_4 500 ms cutoff на 800 ms gap; map resolution/versioning в builder.
- **Bounded real smoke:** 4 manifest pairs / 8 sensor files (Pack_1–4 × A/B): **8/8 sensor technical feature_ready; 3 eligible pairs in main manifest; 1 no_feature_support pair (Pack_4 A shared support 0)** in ineligible manifest; B sensor Pack_4 individually eligible; gap cutoffs applied 1000/500; ineligible loader rejection + audit load (`mask.any()=False`, finite X) verified. Full cache/training не запускались.
- **Full cache command (после policy review; без изменений):**
  `py scripts\build_torch_cache.py --data-root "<DATASET_ROOT>" --manifest reports\baseline\measurement_manifest.csv --config configs\pt004_provisional_pipeline.json --out data\processed\pt004_features`
  Главный manifest теперь eligible-only; no-support пары идут в `feature_ineligible_manifest.csv`; `cache_metadata.json` содержит `resolved_gap_cutoffs_ms` и `pack_preprocessing_versions`; для обучения ожидаемая `preprocessing_version` берётся per Pack (resolved identity). Local-only; `--overwrite` only for explicit rebuild.
- **Still open:** official/production policies (compensation sign/order, interpolation, filter/cadence, monotonicity, missing/out-of-range, production gap cutoff, Pack-specific A/B channel subset, official mask-aware input contract) и official parity; full cache/training запрещены до review.

### Источники, проверенные в текущем ходе

- 2026.07.14 - data_preprocessing_pipeline.md в корне репозитория — описание notebook default pipeline.
- src/preprocessing.py — существующая независимая reconstruction, изучена read-only.
- В src/torch_native/preprocessing добавлены spec.py, segmentation.py, features.py, filtering.py, interpolation.py и csv_reader.py; exports обновлены. Synthetic tests находятся в test_preprocessing.py, test_filtering.py, test_interpolation.py и test_csv_reader.py. 20.12.2026 добавлены pipeline.py, cache_builder.py, scripts/build_torch_cache.py и configs/pt004_provisional_pipeline.json; см. PT-004F. PT-004G обновил ML path (`contracts.py`, `io.py`, `normalization.py`, `model.py`, `training.py`, `dataset.py`, `inference.py`, `paired_transfer.py`, `checkpoint.py`, `pipeline.py`, `cache_builder.py`, CLI) и добавил `test_mask_aware_pipeline.py`, `test_feature_eligibility_and_gap.py`; см. PT-004G.

Подробное сравнение каждого этапа и unresolved questions: [PT-004 preprocessing audit](PT004_PREPROCESSING_RECONSTRUCTION_AUDIT.md). Формальный feature validity contract: [P2.2 validity specification](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md).

### PT-004A — опубликованные torch-native primitives (локально проверены)

Добавлены:

- `src/torch_native/preprocessing/spec.py`: immutable `PreprocessingSpec` v1 с documented constants и SHA-256 fingerprint; неоднозначные параметры по умолчанию не заданы, включая sweep tie-break остаётся None в коде до синхронизации с выбранной в P2.3 политикой earliest; `require_executable()` закрывает запуск при незаполненных policies.
- `segmentation.py`: PyTorch longest contiguous heating/cooling sweep, строгие пороги ±0.2 °C, включение обеих endpoint samples; tie-break earliest/latest обязателен и задаётся отдельно.
- `features.py`: ADC clipping и `G=1/R`; compensation трёх сегментов с обязательным явным direction; пересечение трёх masks; сборка feature sample `float32 [36,100]`.
- `tests/torch_native/test_preprocessing.py`: 25 тестов на spec/fingerprint, sweep boundaries/tie policies, clipping, оба знака компенсации, mask intersection, layout и CUDA.

**PT-004A local verification:** пользователь подтвердил полный focused suite **124 tests, OK за 12.306 s** после sync до `6981fc2`. Отдельного `py_compile` log в том сообщении не было. Реализация покрывает только отдельные segmentation/conductance/compensation/layout primitives; raw CSV и cache builder не входят в этот acceptance.

### PT-004B — first-order Butterworth temperature filter (локально проверен)

Добавлен `src/torch_native/preprocessing/filtering.py`:

- коэффициенты первого порядка строятся билинейным преобразованием для документированных `fs=40 Hz`, `fc=1 Hz`;
- signal recurrence выполняется исключительно PyTorch; поддерживаются float32/float64 и CPU/CUDA;
- `causal` и forward-backward `zero_phase_filtfilt` режимы;
- initialization/edge policy задаётся явно: `steady_state`, `zero_state`, либо `reflect_pad` (только для zero-phase, с обязательным `filter_pad_length`);
- `filter_min_samples` и `short_filter_policy=reject|skip` обязательны; никаких молчаливых коротких-series fallbacks;
- добавлен `tests/torch_native/test_filtering.py`: 15 synthetic tests, включая CUDA.

Это самостоятельная детерминированная реализация. Она **не заявляется как parity-equivalent** SciPy `filtfilt` или внутреннему transform организаторов: edge initialization/padding в описании не заданы.

**PT-004B user verification:** пользователь сообщил `Ran 139 tests ... OK`. Отдельный вывод `py_compile` не приложен, поэтому compile status не повышаю. В этой версии полный suite включал 15 новых filter tests.

### PT-004C — cubic temperature-grid interpolation (локально проверена)

Добавлены:

- `src/torch_native/preprocessing/interpolation.py`: PyTorch not-a-knot cubic spline. Система вторых производных решается батчево для 17 каналов; cooling разворачивается в возрастающую температуру; `reject` либо `drop_non_increasing` выбирается явно.
- `interpolate_resistance_segment(...)` строит каноническую сетку, возвращает `values [17,100]`, общую mask и retained source indices. Вне наблюдавшегося диапазона — нули и `False` mask.
- `interpolation_domain` обязателен: `resistance` (R → cubic → reciprocal) или `conductance` (reciprocal → cubic); default отсутствует.
- `not_a_knot` и `interpolation_min_points=4` включены в fingerprint `PreprocessingSpec`. Это явная реконструкция, не parity claim.
- `tests/torch_native/test_interpolation.py`: 19 synthetic tests, включая analytical cubic reproduction, both domains, monotonicity, masks, cooling orientation и CUDA.

**PT-004C local verification:** пользователь подтвердил `py_compile` без ошибок и полный suite **158 tests, OK за 18.256 s** после sync до `fe99bbb`. Реальный feature cache не строился.

### PT-004D — strict Standard Library raw CSV reader (реализован и локально проверен)

Добавлены:

- `src/torch_native/preprocessing/csv_reader.py`: reader на `csv.reader(strict=True)`, без pandas/NumPy. Сохраняет исходный порядок строк, текст ячеек, дубликаты Timestamp и номера физических строк для диагностики.
- Header contract: обязательны `Timestamp`, `UserLabel` и один полный источник температуры — `T_mean`, пара `Chip_T0_C/Chip_T1_C` либо `Chip_T(R1)/Chip_T(R2)`. `Cycle` и отдельные R1–R17 не обязательны на этапе чтения; отсутствующие каналы не имитируются и не заполняются.
- UTF-8-BOM по умолчанию; другая кодировка задаётся явно (например, `cp1251`), автоматический fallback отключён.
- Неправильная ширина строки и повреждённые кавычки вызывают диагностическую ошибку. Пустые физические строки пропускаются и считаются.
- `strict_known_repairs` намеренно не реализован: точные правила организаторской починки UserLabel не опубликованы. При запросе этого режима reader явно завершится ошибкой, а не будет угадывать.
- Добавлены exports и `tests/torch_native/test_csv_reader.py`: **24 synthetic tests** на encoding, quoted cells, multiline records, row width, headers, temperature schema, порядок строк, bounded sample и fail-closed behavior.
- Добавлен `inspect_raw_measurement_csv(...)` и обновлён `scripts/inspect_torch_raw_csv.py`: по умолчанию проверяет заголовок и максимум 25 логических записей на файл, пишет прогресс каждые 250 файлов, размер файла и ошибки; не сканирует все строки и не сохраняет measurement values. `--sample-records 0` включает header-only режим.

Пока не выполняются numeric conversion, timestamp sorting/deduplication, UserLabel/Cycle split, state conversion, resistance imputation или сборка сегментов. Reader только структурно читает и проверяет raw CSV.

**PT-004D local verification (user-reported):** `python -m unittest discover -s tests\\torch_native -v` завершился `Ran 182 tests in 11.434s — OK`. Отдельный `py_compile` после изменений не представлен. Реальный bounded inventory завершился: 6 040 файлов; 6 021 приняты по заголовку и выборке до 25 логических записей; 19 отклонены. `full_file_validation=false`: строки за пределами выборки не проверялись.
**Результат schema/error inventory:** все 6 021 принятых файлов имеют один идентичный заголовок из 59 столбцов. Среди 19 rejected: 16 файлов без `Timestamp` и `UserLabel`; три пустых `errors.csv` в служебных каталогах `mox_strict_sync_report*`. Это исключения inventory, не подтверждённые как measurement-файлы.

### PT-004E — typed raw-row normalization (реализован, локальная проверка ожидается)

Добавлены:

- `src/torch_native/preprocessing/normalization.py`: преобразует структурно прочитанный CSV в типизированные `RawMeasurementRecord`, сохраняя исходный путь и физический номер строки.
- `Timestamp` парсится как Unix milliseconds и также представляется как UTC datetime. Непарсибельные/непредставимые timestamps попадают в row diagnostics.
- `UserLabel` делится по первой запятой; непустой отдельный `Cycle` имеет приоритет, иначе используется embedded suffix. Числовые формы cycle вроде `1.0` нормализуются в `1`. Класс сохраняется как исходная строковая метка — simplification и Pack mapping остаются следующим отдельным шагом.
- Явно заданы legacy-compatible policies: stable ascending timestamp sort и exact duplicate `keep_first` в исходном порядке при равных timestamps. Это поведение текущей локальной реконструкции, а не независимо подтверждённый код организаторов.
- Источник температуры выбирается по header precedence: `T_mean`, затем `Chip_T0_C/Chip_T1_C`, затем `Chip_T(R1)/Chip_T(R2)`. Исходные numeric temperature values сохраняются как tuple; среднее ещё не вычисляется скалярно, оно должно быть рассчитано batch-тензором PyTorch.
- Значения `R1`–`R17` парсятся в float/None, но здесь не clipping/imputation. Пустые и нечисловые ячейки отдельно считаются по каналам; отсутствующие колонки также отражаются в summary. Строка не отбрасывается только из-за пропуска resistance channel.
- Точные state tokens `OPEN/CLOSE` и `ON/OFF` преобразуются в metadata pairs `1/0`; прочие управляющие значения не угадываются.
- Строки с отсутствующей меткой, cycle, некорректной температурой или timestamp получают отдельные reason codes и source line numbers. Дубликаты получают отдельный список diagnostics, не смешанный с другими row rejects.
- Добавлены 14 synthetic tests в `tests/torch_native/test_row_normalization.py`, exports в preprocessing packages и `scripts/inspect_torch_normalized_csv.py`. Инспектор берёт accepted file из inventory, по умолчанию обрабатывает один полный CSV и выводит только counts/reasons/label-cycle/channel-missing metadata, без sensor values.

**PT-004E local verification (user-reported):** `py_compile` successful; `Ran 196 tests — OK`. One-file full raw-row normalization smoke passed: 1 834 logical data records, 1 828 accepted, 6 rejected (all `missing_user_label`).

### PT-004D-FULL-AUDIT — полный metadata-only аудит нормализации датасета (ЗАКРЫТ 19.12.2026)

Цель подзадачи — пройти все 6 021 inventory-accepted CSV ровно один раз и охарактеризовать фактические строки без построения признаков. Существующий `scripts/inspect_torch_normalized_csv.py` расширен флагом `--full-audit`; исходный one-file smoke mode и его CLI defaults сохранены. Второй CLI и второй нормализатор не создавались.

Изменения:

- `src/torch_native/preprocessing/csv_reader.py`: `RawCSVReadResult.physical_line_count` хранит число физических строк, включая header и physical lines внутри quoted multiline fields. Значение получается из `csv.reader.line_num` после EOF.
- `tests/torch_native/test_csv_reader.py`: добавлены assertions для multiline и blank physical lines.
- `scripts/inspect_torch_normalized_csv.py`: `audit_full_dataset(...)` читает каждый accepted inventory path один раз за запуск через существующий `read_raw_measurement_csv` и затем вызывает существующий `normalize_raw_measurement_rows`. Повторяющиеся inventory paths приводят к preflight error; unsafe paths/file missing/full-read failures записываются как file-level errors, не скрываются под normalized status.
- Сверяются file size и фактический header с bounded inventory. Отдельно записываются schema variants из bounded inventory и полного прохода; header/size mismatch становится флагом. Успешный exit code требует, чтобы все accepted files были нормализованы, row-accounting прошёл и все успешно прочитанные файлы совпали с inventory по file size и header; file errors и snapshot mismatch оставляют отчёт, но дают nonzero exit code. Успешно оценённые каналы используют знаменатели успешных normalizations; file-level errors указываются отдельно как not assessed.
- `experiment_class` берётся дословно из `reports/baseline/measurement_manifest.csv:run_type`; `manifest_class_label` сохраняется отдельно. Источник называется baseline manifest, а не official/organizer-verified mapping. Если файла нет в manifest, experiment_class остаётся unknown; из filename class не выводится.
- `phase_label` классифицируется отдельно в audit metadata (`air/analyte/purge/unknown`) и не маппится в competition class. Конкурсный семиклассовый список из `configs/competition_transfer_protocol.json` сохраняется только как reference; mapping не выполняется.
- Для каждой channel R1–R17 отдельно считаются raw denominators (все nonblank logical data records) и accepted denominators (accepted normalized rows). Missing, invalid, finite numeric, below/above ADC range и coverage не смешиваются. Значения не заполняются, не обрезаются и не экспортируются.
- Температурная статистика считает выбранный header source, missing/invalid cell rows на raw/accepted denominator. Фильтрация/сегментация/interpolation/compensation не запускаются.
- Phase/cycle distributions, first-appearance order и реальные `(UserLabel,Cycle)` group keys сохраняются per file. Row rejections и duplicate Timestamp rows имеют отдельные reason/source-line metadata.
- Строятся overall, per Pack, per Pack × manifest run_type и per sensor experiment/side aggregates; channel absence/partial fill/high-invalid diagnostics сохраняются.
- Short-series detection — только cohort-relative warning по числу уникальных валидных Timestamp после duplicate keep-first: значение < 0.5 × median внутри Pack × manifest experiment_class cohort при cohort >=5 files. Это warning only; файлы не удаляются, нормализатор не меняется.
- Добавлен `tests/torch_native/test_dataset_normalization_audit.py`: 4 synthetic audit tests на denominators, phase/experiment separation, channel stats, file errors, duplicate inventory paths, header drift и Markdown rendering.

**Denominators and definitions:**

- physical file lines: physical lines consumed by csv reader, includes header and multiline quoted cells;
- logical data records: nonblank logical CSV records after header;
- valid Timestamp: finite numeric Unix milliseconds that also convert to UTC datetime;
- duplicate Timestamp: exact numeric timestamp duplicates excluded by explicit stable keep-first policy;
- accepted: unique valid-timestamp rows with non-empty UserLabel, usable cycle and finite selected temperature;
- rejected: all normalizer row rejects (reason code + physical line); duplicates are reported separately;
- raw channel denominator: every nonblank logical data record, including rows later rejected and duplicate timestamps;
- accepted channel denominator: accepted normalized records only;
- finite numeric resistance outside ADC interval remains numeric and is separately counted as below/above; no clipping or imputation.

Outputs are local only:
`pt004d_normalization_full_audit.json` and `pt004d_normalization_full_audit.md`. JSON stores metadata only; no resistance/temperature readings, tensor values, or sample-level predictions.

**PT-004D-FULL-AUDIT closure (19.12.2026, фактически проверено):**

- Полный отчёт по 6 021 accepted CSV существует локально в `%TEMP%`; JSON — metadata-only и содержит per-file `duplicate_row_details` (поэтому JSON крупный), Markdown — агрегированный. Отчёт не перезаписывался.
- Покрытие: 6 040 CSV в inventory; 6 021 accepted; 19 rejected; одна схема из 59 columns; 6 021/6 021 успешно нормализованы; 0 file errors; 0 row-accounting failures; 6 021 файлов обработаны ровно один раз; все inventory entries учтены.
- Rows: 19 146 133 logical data records; 13 808 437 accepted; 46 779 rejected (`missing_user_label`); 5 290 917 duplicate Timestamp rows (отдельно от rejected); 0 invalid Timestamp.
- Channels: R3–R10 и R13–R15 полностью пусты во всех записях (11 каналов); R1, R2, R11, R12, R16, R17 частично заполнены; invalid (non-numeric) = 0; 5 551 файл с warning по out-of-ADC значениям (≥1% raw records). Значения не клипировались и не заполнялись.
- Фазы: во всех 6 021 файлах ровно 3 группы `(UserLabel, Cycle)`; `cycle=1` для всех 13 808 437 accepted rows; порядок первого появления — purge → analyte → air; missing phases = 0; incomplete cycles = 0; unrecognized phase labels = 0.
- Проверка после последнего phase/cycle fix: `py_compile` — **exit code 0**; focused suite — **200/200 OK**. Полный project suite в этой сессии не перезапускался; ранее — 225 tests, 214 passed, 11 import errors из-за pandas/scikit-learn. Это ограничение окружения для исторических модулей; не устанавливать эти зависимости в основное PyTorch-only окружение.
- **Статус PT-004D: CLOSED как CSV inventory and metadata-only normalization audit.** Это не означает завершения feature preprocessing, raw→feature orchestration, feature cache builder или конкурсного ML pipeline. Official preprocessing parity не заявлена, compensation/interpolation/monotonicity/filter/channel-validity policies не утверждены.
- Отдельный dataset-wide duplicate-Timestamp/UserLabel conflict audit выполнен 19.12.2026 (не повтор PT-004D); результаты — в разделе ниже и в [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md).

### PT-004D duplicate Timestamp / UserLabel conflict audit (19.12.2026)

Отдельный Standard Library-only потоковый read-only проход по всем 6 021 accepted CSV; скрипт [audit_duplicate_timestamp_conflicts.py](../scripts/audit_duplicate_timestamp_conflicts.py), regression test [test_duplicate_timestamp_conflict_audit.py](../tests/torch_native/test_duplicate_timestamp_conflict_audit.py). Raw CSV не изменялись; outputs: `%TEMP%\pt004d_duplicate_conflict_audit_20261219.json` (59 333 bytes) и `.md` (8 808 bytes). Файловых ошибок 0; 6 021/6 021 файлов; 19 146 133 rows; 0 invalid Timestamp; 5 290 917 duplicate rows removed — точно совпадает с PT-004D и per-Pack counts. Всего **5 274 804 duplicate groups** (размер 2 — 5 258 691, размер 3 — 16 113; групп >3 нет). **R1–R17 differ = 0; chip temperatures differ = 0** во всех группах. UserLabel: identical 5 270 403 (15 572 all-blank, 5 254 831 same nonblank); conflicting 4 401; blank+nonblank 1 483; multiple distinct nonblank 2 918; first row blank 17 055; ровно **1 483** группы, где keep-first сохраняет blank и отбрасывает nonblank. Auxiliary: BME688 differ 2 650 653; control differ 46 785; only aux differ 2 671 209; only UserLabel differs 1 640; label+aux 2 761; all compared fields identical 2 599 194. **Вывод:** для sensed-значений R1–R17 и температур чипа keep_first безопасен (все значения совпадают); для фазовой разметки политика не нейтральна (1 483 группы с потерей nonblank label при сохраняемой blank-строке; 4 401 конфликтная группа), поэтому для legacy row API это остаётся историческим ограничением; новый grouped contract описан в разделе Phase-aware. Auxiliary differences не влияют на 36×100 features, если BME688/control не используются как входы. Добавлен synthetic regression test; после него focused suite — **201/201 OK**, `py_compile` exit code 0. PT-004D closeout-факт **200/200** после последнего phase/cycle fix сохранён. Полный dataset-wide interval audit — в JSON/MD и в decision register, п. 7: p50=100 мс overall; Pack_1/2/3 p50=100 мс, Pack_4 p50=50 мс; это не решение о filter `fs`.

### Phase-aware measurement normalization layer (19.12.2026)

Реализован отдельный grouped contract, не ломающий legacy row API: `normalize_timestamp_groups` / `normalize_timestamp_groups_csv` возвращают `groups` (один numeric record на unique Timestamp) и `TimestampAnnotation`. Статусы **LABELED / UNLABELED / AMBIGUOUS**; AMBIGUOUS не получает phase/cycle, UserLabel не восстанавливается, `AMBIGUOUS` не входит в classification `CLASS_NAMES`. Numeric layer сохраняет R1–R17 и chip temperatures по first row, missing/invalid/out-of-range resistance с `ResistanceStatus`/masks; auxiliary/control поля не включены. Добавлены 16 синтетических tests и 2 config guard; torch-native suite **219/219 OK**; full project suite — 244 tests, 233 OK, 11 legacy import errors из-за отсутствующих pandas/sklearn. Ограниченный real-data smoke (8 файлов: Pack_1–Pack_4, A/B; примеры blank+phase, purge→analyte, analyte→air и ordinary groups) — 25 584 rows, 18 277 numeric groups, 18 208 LABELED, 62 UNLABELED, 7 AMBIGUOUS, 0 rejected. **configs/baseline_protocol.json** исправлен на `segments_expected_in_order = ["purge", "analyte", "air"]`; regression guard — [test_phase_order_contract.py](../tests/torch_native/test_phase_order_contract.py). **Full-data validation 19.12.2026 (фактически выполнен):** 6 021/6 021 accepted CSV, 0 file errors, 0 rejected rows; 19 146 133 rows; 13 855 216 unique/numeric groups; LABELED 13 805 519; AMBIGUOUS 4 401; UNLABELED 45 296; per-Pack/per-sensor shared aggregates match; 10/10 guards; all 6 021 files phase order purge→analyte→air; numeric checks: all groups have ≥1 missing R, 3 279 804 groups with ≥1 out-of-range R, 0 mask mismatches; reports в `%TEMP%\pt004d_grouped_full_validation_20261219.json`/`.md` и `%TEMP%\pt004d_grouped_numeric_preservation_20261219.json`/`.md` (raw preservation: 0 mismatches на 13 855 216 группах; 235 538 672 R-ячеек; 27 710 432 temperature values). Feature cache/training/inference не запускались; общие normalization audits остановлены; phase segmentation integration реализована 19.12.2026 (10 synthetic tests, torch-native 229/229 OK; полный real-data segmentation не запускался); следующий шаг — P2.3 phase/sweep contract; cache и filtering остаются заблокированы до закрытия semantic policies.

### Ключевые документированные параметры

- Реальные данные (PT-004D full audit, 19.12.2026): во всех 6 021/6 021 принятых файлах ровно **3 группы** `(UserLabel, Cycle)`, `cycle=1`, порядок первого появления фаз **purge → analyte → air**; пропущенных фаз и unknown labels нет. Это **не** «cycles 1–3», а три фазы одного цикла. [configs/baseline_protocol.json](../configs/baseline_protocol.json) исправлен 19.12.2026 с обратного порядка на `segments_expected_in_order = ["purge", "analyte", "air"]`; добавлен guard. Позиционная формула `(first + third)/2 - second` при фактическом порядке даёт `(purge + air)/2 - analyte`; это совместимо с air-estimate-minus-analyte, но требует явного guard и решения, а не молчаливого предположения.
- Heating/cooling: соседний рост строго >0.2 °C / падение строго <−0.2 °C; выбирается самый длинный непрерывный run.
- Каноническая temperature grid: 168–395 °C, 100 evenly spaced points.
- Butterworth low-pass первого порядка, fs=40, fc=1; фильтруется только temperature coordinate.
- Cubic interpolation на канонической сетке внутри наблюдавшегося диапазона; вне диапазона — нули + validity mask. В реконструкции выбран и fingerprinted `not_a_knot`; это provisional algorithmic choice, not official parity.
- Conductance formula: G(T)=1/R(T), resistance clipped to [1, 10,400,000].
- Две compensation blocks: cooling и heating; по 17 signal channels и одной общей mask row каждая; итог (36,100).

### Выявленные расхождения и блокеры

- В письменном описании resistance cubic-interpolate, затем reciprocal; `PreprocessingSpec.interpolation_domain` теперь явно поддерживает `resistance` и `conductance`, но не выбирает между ними. Это разные численные алгоритмы; официальный/legacy parity не установлен.
- Текущий код использует SciPy filtfilt и пропускает фильтр на коротких сегментах; письменное описание не фиксирует padding/edge policy и short-segment behavior.
- Текущая reconstruction удаляет немонотонные temperature points после фильтра; письменное описание говорит о строгой монотонности, но не определяет repair/reject policy.
- Strict CSV repair из EsmellRawDataset не воспроизведён эквивалентно текущим parser.
- Организаторы разрешают пустые каналы, но current feature layout содержит только общие temperature masks; смысл per-channel validity необходимо сверить.
- Compensation sign противоречив: письменный pipeline задаёт air−cycle2, технический слайд указывает обратную разность. Не выбирать default без надёжного основания.

### Правила PT-004

- Не менять src/preprocessing.py, NPZ cache и результаты EXP-001–013.
- Не использовать NumPy/pandas/SciPy в новом final compute path: CSV parsing — Standard Library, все численные преобразования — PyTorch.
- Target sensor не участвует в preprocessing fit, calibration или joint A/B transforms; каждый raw measurement обрабатывается per-sensor независимо.
- Не строить real-data competition cache и не публиковать 7-class real-data BA до решения compensation и review parity-critical behavior.
- Любые provisional choices должны быть заданы явными versioned parameters и включены в preprocessing identity.

**Отложенная последующая задача (PT-004 environmental input audit):** read-only Standard Library inventory BME688_H/T/P and candidate environmental columns across 6 021 accepted CSV (per Pack × sensor × class coverage, finite/missing/non-numeric values, ranges and duplicate-Timestamp groups). This audit is intentionally deferred; it is not the current priority. Do not choose keep-first/mean/last before a dedicated policy review; do not change grouped numeric contract as part of this follow-up.

## Закрытая задача PT-006

**ID:** PT-006A / PT-006B  
**Этап:** 6 — competition class contract and paired zero-shot transfer  
**Статус:** DONE — implementation and local user verification confirmed

### Подтверждённое завершение PT-005D

Пользователь подтвердил в Windows CMD:
- py_compile для PT-005D модулей завершился без ошибок.
- Полный python -m unittest discover -s tests\torch_native -v: **89 tests, OK**.
- Все **6 CUDA-specific tests** действительно выполнились и прошли.
- Этот прогон относится к предыдущему six-class runtime; он не подтверждает текущие изменения до семи классов.

### Основание для PT-006

Организаторы на вводной конференции 18.12.2026 дали ответы, записанные в ORGANIZER_CLARIFICATIONS_2026-12-18.md. Основные изменения:
- Air — полноценный седьмой supervised class.
- Наиболее ценный сценарий — zero-shot без использования целевого сенсора при fit.
- Целевой TEST включает синхронные с обучающими измерения source sensor пары. Один sample_id поэтому может фигурировать в source TRAIN и target TEST, но только в разных sensor-specific файлах.
- Проверяются оба направления A→B и B→A; непарные source измерения допустимы только в отдельном source-only варианте, непарные target не входят в paired TEST.
- Команды выбирают собственный воспроизводимый split; универсальная формула агрегации четырёх экспериментов пока не уточнена.

### Текущая реализация

- contracts.py: canonical Pack-scoped order air, Analyte_1 … Analyte_6; CLASS_COUNT=7.
- model.py: output width derives from CLASS_COUNT; MLP is now 3600→128→64→7.
- training.py, metrics.py, folds.py, dataset.py: source fit/validation and class coverage use seven classes.
- checkpoint.py: schema v2 and architecture fingerprint mlp_3600_128_64_7_gelu; six-class schema v1 checkpoints cannot be silently loaded.
- scripts/mox_prepare_manifest.py can mark air supervised through config. Legacy configs/baseline_protocol.json remains six-class; its phase-order field corrected 19.12.2026 (see PT-004 phase-order guard).
- configs/competition_transfer_protocol.json is the separate competition config; it defines paired zero-shot evaluation, both directions, 7-class BA and current exclusions.
- src/torch_native/paired_transfer.py adds PairedTransferPlan, source-only and target-only sensor loaders, paired zero-shot inference and evaluator. Pair IDs intentionally overlap across source TRAIN and target TEST, while model/training APIs receive only one sensor and target labels are absent.
- tests/torch_native/test_paired_transfer.py adds seven synthetic tests, including both directions, class coverage, label guard, and CUDA. tests/torch_native/test_manifest_protocol.py adds three subprocess tests for the manifest config behavior.

### Paired transfer contract

1. Build the metadata-only plan from paired feature manifest rows in one Pack, excluding predeclared dates such as Pack_4 / 2026-10-22.
2. Load only the source sensor files and source-side labels; fit normalizer, class weights and model on source data.
3. Only after training returns, open target sensor files for the exact paired IDs; normalize with the frozen source normalizer and produce predictions.
4. The inference result contains predictions and pair IDs only, no target labels. The evaluator scores after predictions are fixed, using the class identity of each synchronized measurement pair.
5. The same runner is executed separately for A→B and B→A. No paired target features enter fitting; no target adaptation.
6. Existing date LODO FoldPlan remains a source-side validation/diagnostic tool. It is not the paired competition TEST split.

### Data counts and limitations

- Existing strict-sync manifest: 2,876 candidate paired records; 430 air records in total.
- One air record lies on the already excluded sparse Pack_4 date 2026-10-22; therefore **429 air records** remain in the current 12-date eligible cohort. The historic baseline had 2,439 eligible analyte records; the 7-class competition manifest should therefore yield 2,868 eligible pairs before feature extraction failures.
- These records still depend on the provisional exp-pair map (exp150/151, exp161/165, exp167/168, exp171/172). The organizer confirmed synchronized testing in principle but has not explicitly approved this concrete map.
- **Historical PT-006 checkpoint (18.12.2026, before PT-004F/G/H):** this was metadata/synthetic integration only; the new .pt feature cache and real-data 7-class BA had not yet been built at that historical point. PT-004F/G later added the provisional cache pipeline and bounded smoke; BA for the new implementation still has not been measured.
- src/preprocessing.py, historic NPZ caches, EXP-001–013 and six-class metrics are unchanged.

### Current checks and acceptance

- PT-005D old-contract user log: **89/89 passed**, 6 CUDA tests passed.
- PT-006 local verification, first run (user Windows CMD, after fast-forward to 4e8ca12): all listed files passed `py_compile`; full suite ran **99 tests** with **97 OK / 2 FAIL**. All **7 CUDA-specific tests passed**. Both failures were test assertion regex mismatches only: checkpoint wrong-class-order expected a different canonical error string; training duplicate-class-order expected "seven unique" while validator returns "7 unique labels". Runtime exceptions were the intended ValueErrors; no numerical/leakage test failed.
- Corrected only the two test expectations in commits `6ee66b1` and `bd6580b`; runtime code was unchanged by the fix.
- User then fast-forwarded to `f831a00`, ran `py_compile` on `test_checkpoint.py` and `test_training.py` successfully, and re-ran the complete suite: **99 tests, OK** (18.839 s). All **7 CUDA-specific tests** passed.
- PT-006 acceptance is **confirmed by the user's Windows CMD log**; these are synthetic/integration checks, not real-data evaluation.
- Do not claim any new model quality or preprocessing parity from these synthetic checks.

**Результат:** PT-006 закрыт. Активная задача переключена на PT-004; её read-only audit записан в docs/PT004_PREPROCESSING_RECONSTRUCTION_AUDIT.md.

## 5.1. Закрытая задача PT-003

**Этап:** 3 — metadata CSV и sensor-isolated `.pt` IO  
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- `src/torch_native/io.py` — Standard Library manifest CSV, path validation, атомарные save/load для sensor tensors.
- `src/torch_native/__init__.py` — экспорт публичного IO API.
- `tests/torch_native/test_io.py` — 14 новых IO tests.
- `tests/torch_native/test_dependency_policy.py` охватывает новый IO module.
- Каждый sample/sensor хранится отдельно в `.pt`; загрузка выполняется через `torch.load(..., map_location="cpu", weights_only=True)`.
- Loader выбранного сенсора не открывает и не требует наличия файла второго сенсора.
- Legacy NPZ cache, raw CSV, `src/preprocessing.py`, старые scripts и historical experiments не изменялись.

### Acceptance criteria

- [x] Manifest CSV использует Python Standard Library; Unicode round-trip проверен.
- [x] Sensor A/B сохраняются в отдельных детерминированных и path-safe `.pt` файлах.
- [x] Payload и tensor schema валидируются при загрузке с `weights_only=True`.
- [x] Duplicate IDs, missing fields, invalid status, reused paths, cross-Pack labels и unsafe paths отклоняются.
- [x] Загрузка одного сенсора не требует наличия файла другого сенсора.
- [x] Dependency-policy test запрещает banned imports и NumPy bridges в новом runtime package.
- [x] Пользовательский `py_compile` прошёл без ошибок.
- [x] Все focused unit tests прошли в пользовательском Windows venv.

### Фактическая проверка пользователя

Пользователь прислал полный лог запуска после `git pull --ff-only` до commit `8f36a69` на `exp011-model-development`:

- Python 3.12; PyTorch `2.16.0+cu135`; `torch.cuda.is_available()` → `True`.
- `py_compile` для всех перечисленных runtime-модулей и тестов, включая `io.py` и `test_io.py`, завершился без ошибок.
- `python -m unittest discover -s tests\torch_native -v`: **37 tests, OK**.
- Все 14 IO tests прошли; все 3 CUDA-specific tests реально выполнились и завершились успешно.
- Это подтверждает unit/compile acceptance для PT-003. Smoke/full project run, preprocessing parity и model training в рамках этого этапа не выполнялись.

### Ограничения

PT-003 не строит cache из raw CSV и не реализует preprocessing. Он принимает готовые feature tensors. Неподтверждённый preprocessing остаётся отдельным блокером PT-004.

## 5.2. Закрытая задача PT-002

PT-002 выполнена. Пользователь предоставил фактический лог запуска в локальном Windows CMD:
- branch: `exp011-model-development`;
- Python environment: `%LOCALAPPDATA%\\sber-hakaton-pytorch-venv\\Scripts\\python.exe`;
- PyTorch: `2.16.0+cu135`, CUDA available: `True`;
- `py_compile` для всех новых модулей и тестов завершился без ошибок;
- `python -m unittest discover -s tests\\torch_native -v`: **23 tests, OK**; оба CUDA-specific tests выполнены и прошли;
- никаких локальных full project tests, real-data runs или model training для PT-002 не запускалось.

Untracked user files observed before pull (`git`, `py`, local reports, predictions, training histories) остаются пользовательскими и не изменяются. Не добавлять и не удалять их автоматически.

## 5.3. Закрытая задача PT-005A

**Этап:** 5 — fold-plan integrity  
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация и гарантии

- src/torch_native/folds.py: FoldPlan и read_fold_assignments().
- tests/torch_native/test_folds.py: 12 synthetic tests.
- Parser читает metadata rows и date-fold CSV; не открывает .pt tensors.
- Проверяет Pack/sample/date/split consistency, cohort completeness, duplicate IDs, exactly-once TEST assignment across folds и шесть TRAIN classes.
- Возвращаемый FoldPlan содержит TRAIN labels, но для TEST хранит только sample IDs; TEST class_label из CSV не читается.

### Фактическая проверка пользователя

Пользователь подтвердил в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True):
- py_compile для folds.py и test_folds.py завершился без ошибок.
- Полный python -m unittest discover -s tests\torch_native -v: 49 tests, OK.
- Все 12 fold tests прошли, включая тест отсутствующих колонок после исправления тестового DictWriter helper; все 3 существующих CUDA-specific tests также прошли.

PT-005A не подтверждает official split approval и не меняет блокировку PT-004.

## 5.4. Закрытая задача PT-005B

**Этап:** 5 — single-sensor MLP model contract
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- src/torch_native/model.py: MLPClassifier, историческая PT-005B архитектура 3600 → 128 → 64 → 6 (сейчас заменена на 7-class competition model), GELU, Dropout 0.20; predict_classes() для одного сенсора.
- tests/torch_native/test_model.py: 8 synthetic tests.
- Модель валидирует feature contract, возвращает конечные logits [N,6], не принимает парный сенсор или labels для inference и восстанавливает исходное train/eval state после prediction.
- Нормализация и preprocessing в модели отсутствуют; вызывающий код обязан применять source-TRAIN-only normalizer.
- Один synthetic AdamW/CrossEntropy optimizer step проверяет backward, finite gradients и обновление весов.

### Фактическая проверка пользователя

Пользователь подтвердил в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True):
- py_compile для __init__.py, model.py и test_model.py завершился без ошибок.
- Полный focused suite: 57 tests, OK.
- Все 4 CUDA-specific tests прошли, включая MLP forward/backward/inference на CUDA.

Synthetic model tests не являются real-data smoke, training evaluation или подтверждением preprocessing parity.

## 5.5. Закрытая задача PT-005C1

**Этап:** 5 — source-only MLP training loop
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- src/torch_native/training.py: TrainingConfig, EpochRecord, TrainingResult, train_source_model().
- Training использует только переданный source TRAIN и optional inner validation. Внешний TEST/target отсутствует в API.
- Normalizer и class weights fit только по source TRAIN; validation нормализуется уже fitted state и используется только для Balanced Accuracy early stopping/best epoch.
- AdamW + CrossEntropyLoss, seeded CPU torch.Generator для minibatch order; при отсутствии validation выполняется заранее заданное max_epochs.
- tests/torch_native/test_training.py: 11 synthetic tests.

### Фактическая проверка пользователя

Пользователь подтвердил в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True):
- py_compile для __init__.py, training.py и test_training.py завершился без ошибок.
- Полный focused suite: 68 tests, OK; все 4 CUDA-specific tests прошли (CUDA-specific test coverage находится в metrics, IO, model и normalization; training loop проверялся синтетически на CPU).

PT-005C1 не запускает real MOX training и не снимает блокировку PT-004.

## 5.6. Закрытая задача PT-005C2

**Этап:** 5 — safe inference checkpoint  
**Статус:** DONE — реализация и локальная проверка подтверждены пользователем.

### Реализация

- src/torch_native/checkpoint.py: versioned inference checkpoint schema v1, atomic save/load, загрузка только с weights_only=True.
- Checkpoint фиксирует model architecture ID, model state, source-TRAIN NormalizerState, Pack/class/sensor/preprocessing identity, TrainingConfig, aggregate epoch history и best epoch.
- Caller обязан явно подтвердить Pack, порядок классов, сенсор и preprocessing version. Несовпадение или повреждённая схема/state отклоняются.
- Это inference artifact, не resumable training snapshot: optimizer state не сохраняется.
- tests/torch_native/test_checkpoint.py: 13 synthetic tests.

### Фактическая проверка пользователя

Пользователь выполнил git pull --ff-only, py_compile и полный focused unittest в Windows CMD:
- Python 3.12; PyTorch 2.16.0+cu135; CUDA доступна.
- py_compile завершился без ошибок.
- python -m unittest discover -s tests\torch_native -v: **81 tests, OK**.
- Все **5 CUDA-specific tests** реально выполнились и прошли, включая CUDA checkpoint save/load и inference.

Smoke/full real-data run не выполнялись; PT-004 preprocessing parity остаётся заблокированным.

## 6. Предварительный эскиз архитектуры

Детальная и актуальная спецификация модулей, API и тестов находится в [PYTORCH_ONLY_ARCHITECTURE.md](PYTORCH_ONLY_ARCHITECTURE.md). Эскиз ниже сохранён как краткая схема; при расхождении приоритет у отдельной спецификации.

```text
src/torch_native/
    __init__.py
    contracts.py       # shape/dtype/schema validation
    folds.py            # validated Pack-scoped date-fold plan; no TEST labels exposed
    model.py            # single-sensor MLP model contract
    io.py              # stdlib CSV/JSON input and metadata
    preprocessing.py   # torch-only signal operations (after parity spec)
    normalization.py   # source-TRAIN-only statistics
    metrics.py         # BA, macro precision/recall, confusion matrix
    dataset.py         # sensor-specific tensor dataset
    training.py        # source-only train/validation loop
    checkpoint.py      # planned safe checkpoint save/load
    inference.py       # single-sensor inference

tests/torch_native/
    test_contracts.py
    test_model.py
    test_folds.py
    test_io.py
    test_preprocessing.py
    test_normalization.py
    test_metrics.py
    test_dataset.py
    test_training.py
    test_checkpoint.py
    test_checkpoint.py  # planned
```

Не обязательно создавать все эти файлы сразу. На каждом этапе добавлять только то, что требуется для текущего закрываемого контракта.

### Предварительные численные контракты

- Один готовый feature sample: `float32 [36, 100]`, если parity audit не потребует уточнения.
- Batch: `float32 [N, 36, 100]`.
- В текущем layout validity masks расположены в строках 17 и 35; signal rows должны нормализоваться отдельно, маски — оставаться бинарными и неизменёнными.
- Labels для классификации: `torch.int64 [N]`; mapping классов задаётся отдельно внутри каждого Pack.
- Нормализационные statistics fit только на valid points исходного source TRAIN соответствующего fold. TEST/target не участвуют в fit; binary masks не нормализуются.
- Окончательные dtype для промежуточной обработки сигналов, детали фильтра/интерполяции и компенсации фиксировать только после PT-001 и parity specification.

## 7. Что уже завершено до миграции

- EXP-011: исторический sklearn research reference.
- EXP-012: PyTorch source-only MLP, но вычислительные части используют NumPy.
- EXP-013: PyTorch source-only top-2, наследует NumPy-based helpers; улучшения transfer относительно EXP-012 нет.
- Внутренние date-blocked folds и A/B pairing задокументированы. Это внутренний протокол, не подтверждённый официальный hidden-test split.

Подробные результаты и ограничения находятся в `docs/PROJECT_STATUS.md` и соответствующих `experiments/` документах. Здесь не дублировать все таблицы метрик.

## 8. Журнал изменений плана

| Дата | Изменение | Основание |
|---|---|---|
| 18.12.2026 | Создан единый поэтапный план PyTorch-only миграции и правило обновления после каждой рабочей сессии | Пользователь попросил работать последовательно и устранить потерю контекста между чатами |
| 18.12.2026 | PT-001 закрыт: проверены реальные импорты и путь CSV → NPZ → EXP-012/013 → prediction/metrics; опубликована архитектура, tensor contracts и test matrix | Фактический аудит исходников в ветке; код/кэш не менялись |

## 9. Формат записи после каждой сессии

Добавлять новую строку в журнал, а разделы 4–5 обновлять по фактическому результату:

| Дата | Task ID | Что изменено | Проверки (фактический результат) | Статус / следующий шаг |
|---|---|---|---|---|
| 18.12.2026 | PT-001 | Создана `docs/PYTORCH_ONLY_ARCHITECTURE.md`; подтверждены зависимости и data flow; согласован per-sensor `.pt` cache contract и test matrix | GitHub source audit завершён; локальные тесты не запускались; production code/cache не менялись | DONE; следующий шаг PT-002: contracts, normalization, metrics на PyTorch |
| 18.12.2026 | PT-002 | Созданы PyTorch-native contracts, normalization, metrics и 21 unit/dependency test; старый pipeline/cache не менялись | Изолированная проверка: py_compile passed; 23 tests total, 21 passed и 2 CUDA-specific tests skipped (CPU-only environment), Python 3.13 / PyTorch 2.10.0+cpu. Проверка в пользовательском Windows venv с CUDA ожидается | IMPLEMENTED; user env check pending; следующий шаг — локальная проверка |
| 18.12.2026 | PT-002 user verification | Пользователь выполнил pull, py_compile и focused unittest в Windows CMD; рабочие untracked файлы не тронуты | Python 3.12 / PyTorch 2.16.0+cu135; CUDA=True; py_compile без ошибок; 23/23 tests OK, включая CUDA tests | DONE; следующий шаг PT-003: sensor-isolated `.pt` IO |
| 18.12.2026 | PT-003 implementation | Добавлены `src/torch_native/io.py`, exports и 14 IO tests; cache и legacy preprocessing не менялись | GitHub source review выполнен; py_compile и локальные tests ещё не запускались | IMPLEMENTED; user verification pending |
| 18.12.2026 | PT-003 user verification | Пользователь выполнил `git pull --ff-only`, затем py_compile всех PT-002/PT-003 модулей и focused unittest после обновления ветки | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; CUDA=True; py_compile без ошибок; **37/37 tests OK**, включая 14 IO tests и все 3 CUDA-specific tests | DONE; следующий этап PT-004 заблокирован до получения официального preprocessing reference |
| 18.12.2026 | PT-005A implementation | Добавлены `src/torch_native/folds.py`, exports и 12 synthetic fold-integrity tests; work plan, architecture и handoff переключены на проверку PT-005A; PT-004 остался заблокирован | GitHub source review; пользовательские py_compile/unit tests ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — проверить parser локально в Windows venv |

| 18.12.2026 | PT-005A user verification / fixture fix | Пользователь выполнил pull, py_compile и 49 focused tests. 48 tests passed; `test_rejects_missing_required_columns` завершился ERROR внутри test helper: DictWriter получил лишний key `test_date` при заголовке без этого столбца. Исправлен helper `test_folds.py`: `extrasaction="ignore"`, чтобы сформировать намеренно malformed CSV и проверить parser | Реальный пользовательский лог: py_compile без ошибок; unittest — 49 run, 1 error, остальные 48 OK. Исправление опубликовано commit a96c33bb8ee3e8f57755be56ecfbb4eadc97c979; новый локальный прогон ещё не выполнен | PT-005A IMPLEMENTED; retest pending; следующий шаг — pull + py_compile + 49/49 retest |

| 18.12.2026 | PT-005A user verification | Пользователь повторил py_compile и focused unittest после исправления test fixture | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; py_compile без ошибок; 49/49 tests OK, включая 12 fold tests и 3 CUDA-specific tests | DONE; следующий шаг PT-005B: single-sensor MLP model contract |
| 18.12.2026 | PT-005B implementation | Добавлены src/torch_native/model.py, exports и 8 synthetic model tests: forward, validation, one-step train, prediction, determinism, CUDA | GitHub source review; пользовательские py_compile/unit tests ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка полного focused suite (57 tests) |

| 18.12.2026 | PT-005B user verification | Пользователь выполнил py_compile для model.py/exports/tests и полный focused unittest после pull | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; py_compile без ошибок; **57/57 tests OK**, включая 4 CUDA-specific tests, в том числе CUDA MLP forward/backward/inference | DONE; следующий шаг PT-005C1: source-only training loop |
| 18.12.2026 | PT-005C1 implementation | Добавлены src/torch_native/training.py, exports и 11 synthetic training tests: source-only normalizer/class weights, seeded batch order, optional validation-BA early stopping | GitHub source review; py_compile/unit tests для новых файлов ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка focused suite (68 tests) |

| 18.12.2026 | PT-005C1 user verification | Пользователь выполнил py_compile и полный focused unittest после pull | Windows CMD; Python 3.12 / PyTorch 2.16.0+cu135; py_compile без ошибок; **68/68 tests OK**, включая все 4 CUDA-specific tests, source-only normalizer/class weights, validation early stopping и repeatability tests | DONE; следующий шаг PT-005C2: safe inference checkpoint schema/save-load |
| 18.12.2026 | PT-005C2 implementation | Добавлены src/torch_native/checkpoint.py, public exports и 13 synthetic checkpoint tests; безопасный payload primitive+tensors only, schema validation, weights_only=True, identity gate и atomic save | GitHub source review; py_compile/unit tests для новых файлов ещё не запускались | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка focused suite (81 tests) |
| 18.12.2026 | PT-005C2 user verification | Пользователь выполнил git pull --ff-only, py_compile и полный focused unittest в Windows CMD | Python 3.12 / PyTorch 2.16.0+cu135; CUDA=True; py_compile без ошибок; **81/81 tests OK**, включая все 5 CUDA-specific tests | DONE; следующий шаг PT-005D: synthetic fold/dataset/transfer inference integration |
| 18.12.2026 | PT-005D implementation | Добавлены label-free sensor reference loader, source TRAIN / target TEST batches и one-fold A→B/B→A inference runner; добавлены synthetic leakage tests | GitHub source review; локальные py_compile/unit tests ещё не запускались; ожидается 89 tests, 6 CUDA-specific | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка полного focused suite |

| 18.12.2026 | PT-005D user verification | Пользователь выполнил py_compile и полный focused unittest после обновления ветки до 76ad17f | Windows CMD; **89/89 tests OK**, включая **6 CUDA-specific tests** | DONE; следующий этап — внедрить официальное требование air как 7-го класса и paired zero-shot evaluation |
| 18.12.2026 | PT-006A/B implementation | Переведены class contracts/model/training/folds/checkpoint на 7 классов; добавлены отдельный competition config, запись ответов организаторов, manifest builder behavior для supervised air, PairedTransferPlan и paired zero-shot inference/evaluator; добавлены 7 synthetic tests | GitHub source review; локальные py_compile/unit tests не запускались; ожидается 99 tests, 7 CUDA-specific | IMPLEMENTED; user verification pending; следующий шаг — локальная проверка обновлённого suite |

| 18.12.2026 | PT-006 first local verification | Пользователь выполнил fetch + fast-forward merge до 4e8ca12, py_compile всех перечисленных PT-006 файлов и полный unittest suite | Windows CMD; py_compile без ошибок; **99 tests: 97 OK, 2 FAIL**; все **7 CUDA-specific tests OK**. Два FAIL — несовпадение regex ожидаемого текста ValueError в test_checkpoint/test_training; runtime validation behavior был ожидаемым | Исправлены только два regex assertions в commits 6ee66b1 и bd6580b; далее ожидался полный rerun |
| 18.12.2026 | PT-006 user verification | Пользователь fast-forward обновил ветку до `f831a00`; py_compile двух исправленных test modules; полный focused suite повторно запущен | Windows CMD; py_compile без ошибок; **99 tests, OK (18.839 s)**; все **7 CUDA-specific tests** прошли | DONE; следующий шаг — PT-004 read-only preprocessing audit и спецификация torch-native transforms |
| 18.12.2026 | PT-004A implementation | Добавлены PreprocessingSpec v1 + SHA-256 cache identity, torch-native longest directional sweep, ADC clipping/conductance, explicit-direction compensation, mask intersection и feature layout assembly; добавлены 25 synthetic tests, включая CUDA | GitHub source review; local py_compile/unit tests ещё не запускались; полный suite ожидается 124 tests / 8 CUDA-specific | IMPLEMENTED; user verification pending; CSV reader, Butterworth filter и cubic interpolation остаются следующими отдельными шагами |
| 18.12.2026 | PT-004A user verification | Пользователь выполнил fetch + fast-forward merge до 6981fc2 и полный focused test suite | Windows CMD; **124 tests, OK (12.306 s)**. Присланный вывод содержит summary без verbose test-by-test строк; suite завершился успешно. Прежние untracked reports/git/py файлы остались вне staging | DONE; следующий шаг PT-004B: explicit-policy Butterworth temperature filtering |
| 18.12.2026 | PT-004B implementation | Добавлен torch-native first-order Butterworth filter: bilinear coefficients, causal/forward-backward modes, explicit state/edge initialization, reflect padding, short-series policy; 15 synthetic tests incl. CUDA | GitHub source review; local py_compile/unit tests pending; expected full suite **139 tests / 9 CUDA-specific** | IMPLEMENTED; user verification pending; next: cubic interpolation and raw CSV reader |

| 18.12.2026 | PT-004C user verification | Пользователь синхронизировал ветку до `fe99bbb`, выполнил `py_compile` и полный focused suite | Windows CMD; `py_compile` без ошибок; **158/158 tests OK за 18.256 s** | DONE; следующий шаг — PT-004D Standard Library raw CSV reader |
| 18.12.2026 | PT-004D implementation | Добавлены strict Standard Library CSV reader, raw header validation, explicit encoding, row-width diagnostics, exports, metadata-only bounded inventory CLI и 24 synthetic tests | GitHub source review; локальные `py_compile`/tests pending; ожидается 182 focused tests total | IMPLEMENTED; user verification pending; далее — raw-row normalization и сквозной feature-cache path |
| 19.12.2026 | PT-004D closeout | Проверен существующий metadata-only отчёт по 6 021 accepted CSV: 6 021/6 021 normalized; 0 file errors; 0 row-accounting failures; 13 808 437 accepted; 46 779 `missing_user_label`; 5 290 917 duplicate Timestamp; 5 551 ADC warning files; 11 empty R; phase order purge→analyte→air, cycle=1. После последнего phase/cycle fix: `py_compile` exit 0, focused suite **200/200 OK**. Отчёт не перезаписывался. | PT-004D **CLOSED** как CSV inventory and metadata-only normalization audit; feature preprocessing/cache/ML pipeline не завершены; official parity не заявлена |
| 19.12.2026 | PT-004D duplicate conflict audit / decision register | Отдельный Standard Library-only streaming audit всех 6 021 accepted CSV: 5 274 804 duplicate groups; 5 290 917 removed (совпадает с PT-004D); R1–R17 и chip-temperature differences = 0; 4 401 label-conflict groups; 1 483 blank-first keep-first losses; 2 671 209 only-aux groups. Добавлены `scripts/audit_duplicate_timestamp_conflicts.py` и regression test; создан `docs/PT004_PREPROCESSING_DECISION_REGISTER.md`. | Full run: 0 file errors, counts match PT-004D; focused suite после нового test **201/201 OK**, `py_compile` exit 0. Duplicate policy остаётся PROVISIONAL; следующий шаг — ревью и утверждение open policies без догадок. |
| 19.12.2026 | Phase-aware measurement normalization (next layer) | В `normalization.py` добавлен grouped contract `normalize_timestamp_groups`/`normalize_timestamp_groups_csv`: numeric record на unique Timestamp, first-row R/chip, per-channel R status/masks, отдельные AnnotationStatuses; legacy row API сохранён. Добавлены 16 synthetic tests + 2 config guard tests. | `py_compile` exit 0; torch-native suite **219/219 OK**; full project suite 244 tests, 233 OK, 11 import errors (pandas/sklearn legacy); smoke 8 files: 25 584 rows, 18 277 groups, 18 208 LABELED, 62 UNLABELED, 7 AMBIGUOUS, 0 rejected. Config phase order fixed; full 6 021 pass не повторялся на момент smoke. Duplicate numeric/annotation contract — DECIDED (project), feature integration open. |
| 19.12.2026 | Full-data grouped normalization validation | Full one-file-at-a-time прогон 6 021 accepted CSV через `normalize_timestamp_groups_csv`: 0 file errors; 19 146 133 rows; 13 855 216 numeric groups; LABELED 13 805 519; AMBIGUOUS 4 401 (1 483 + 2 918); UNLABELED 45 296 (15 572 + 29 724); rejected 0; per-Pack/per-sensor shared aggregates match; 10/10 guards; all files phase order purge→analyte→air; all cycles=1. Numeric: all groups ≥1 missing R; 3 279 804 groups with ≥1 out-of-range; 200 027 089 missing and 4 869 891 out-of-range R cells; 0 mask mismatches. | Full run actual: **714.6 s**, peak working set 541 233 152 bytes; reports `%TEMP%\pt004d_grouped_full_validation_20261219.json`/`.md`; raw numeric preservation: **0 mismatches** на 13 855 216 группах, 235 538 672 R-ячеек, 27 710 432 temperature values, 899.3 s, peak 553 218 048 bytes (`%TEMP%\pt004d_grouped_numeric_preservation_20261219.json`/`.md`). | **DONE**; further general normalization audits остановлены; следующий шаг — phase segmentation на grouped contract. |
| 19.12.2026 | Phase segmentation integration | `segmentation.py`: `segment_timestamp_groups`, `PhaseSegment`, `PhaseSegmentationResult`, `PhaseSegmentStatus`, `PhaseSegmentationError`; continuous LABELED blocks by `(phase, cycle)`, gaps break without merging, all numeric records preserved, per-block mean-temp cooling/heating sweeps via `find_longest_directional_sweep` (0.2 °C, explicit tie-break), phase-order guard, separate cycle tracking, fail-closed unknown phase/missing cycle. 10 synthetic tests. | `py_compile` exit 0; `test_phase_segmentation.py` **10/10 OK**; full `tests/torch_native` **229/229 OK**; no full real-data segmentation/cache/training; no legacy file changes. | **DONE**; open: tie-break policy in `PreprocessingSpec`, split-phase/multi-cycle semantics, unknown-label policy at normalization boundary, downstream integration into filtering/interpolation/compensation. |

| 19.12.2026 | P2.3 phase/sweep contract | Документально закреплены earliest tie-break, strict ±0.2 °C, минимум 4 samples, unknown phase → AMBIGUOUS, one-cycle purge→analyte→air readiness; подготовлен follow-up Q16 | Read-only review на HEAD f2d20e4; код не менялся; tests/py_compile не запускались; cache/training не запускались | DOCUMENTATION DONE; следующий шаг — code synchronization + synthetic tests |
| 20.12.2026 | PT-004F raw→feature pipeline / cache builder | Добавлены `pipeline.py`, `cache_builder.py`, `scripts/build_torch_cache.py`, `configs/pt004_provisional_pipeline.json`, `test_feature_pipeline.py`; shared+per-channel masks, sidecar cache, mask-aware loader, configurable missing/out-of-range variants, fingerprint/metadata, deterministic `.pt` serialization. | **py_compile exit 0**; new tests **7/7 OK**; full `tests\torch_native` **252/252 OK (10.800 s)**; bounded real smoke 4 manifest pairs/8 sensor files: 8/8 feature_ready, 4/4 pairs cached; rebuild byte-identical `.pt`/manifests and equal fingerprint; Pack_4 A zero shared support recorded as diagnostic. Full cache/training not run. | **IMPLEMENTED PROVISIONAL**; policies remain non-official; full cache/training blocked until review; official parity open. |
| 20.12.2026 | PT-004G code review fixes | M_feature end-to-end: dataset/paired loaders return `feature_masks`, normalizer fit/apply mask-aware (sentinel/empty-channel safe), mask-aware MLP (7000-input) in training/inference, checkpoint supports legacy+mask-aware; eligibility `no_feature_support` with eligible-only main manifest + `feature_ineligible_manifest.csv`, loaders/training reject no-support; Pack-specific gap map (Pack_1–3 1000 ms, Pack_4 500 ms) with resolve/versions; label-free sensor loaders; CLI/metadata updates. | **py_compile exit 0**; new `test_mask_aware_pipeline.py` 6/6 + `test_feature_eligibility_and_gap.py` 5/5; updated inference/paired/feature-pipeline tests; full `tests\torch_native` **263/263 OK (16.733 s)**; bounded real smoke 4 pairs/8 files: 8/8 technical feature_ready, 3 eligible pairs + 1 `no_feature_support` pair (Pack_4 A), gap cutoffs 1000/500, loader rejection/audit load verified. Full cache/training not run. | **IMPLEMENTED PROVISIONAL**; full cache/training and official parity remain blocked; next — policy review then full cache. |
| 20.12.2026 | PT-004H source-only workflow follow-up (implementation baseline) | SourceTrainPlan full/LODO/fold builders, selected-sensor source loader, strict paired target plan, post-fit target loading, exact target-date checks and eligibility validation integrated. | Initial user-reported baseline at 933e0ba: py_compile success, 4 source-only integration tests and 270/270 full suite; subsequent review fixes were added in later commits. | IMPLEMENTED; post-review verification is recorded in the next row. |
| 20.12.2026 | PT-004H post-review Windows verification | На HEAD 539accb56fc8f307be5d3ec599839358eafa6099 пользователь выполнил py_compile для source_plan.py, paired_transfer.py и test_source_only_workflow.py; focused source-only tests 6/6 и полный tests/torch_native 272/272 завершились OK. | Результат подтверждён присланным Windows CMD логом пользователя; assistant did not independently execute the tests. | **DONE** for PT-004H source-only integration; next task is organizer answers and decision register. |
| 20.12.2026 | PT-004H Pack_4 no-support root cause | Stage audit `scripts/diagnose_pack4_support.py` по пяти problem records: `feature_ready=true`, 3 segments, valid sweeps, kept_n=n, raw R1/R2 100% valid, gaps ≤100 ms, T0/T1 individually disjoint; `purge ∩ analyte ∩ air` temperature intersection = 0 в cooling и heating (`loss_stage=three_phase_temperature_intersection_empty`); config fingerprint match + independent raw recompute reproduce diagnostics; successful controls have common window. | Regression `test_disjoint_phase_temperature_windows_yield_no_feature_support`; `py_compile` exit 0; full `tests\torch_native` **273/273 OK (37.941 s)**; report `reports\pt004h_pack4_support_diagnosis_20261220.json`. | **DIAGNOSED** (data + no-extrapolation policy, not a bug); preprocessing/config/cache unchanged; next — full 7-class cache/evaluation (started in parallel per-Pack). |
| 20.12.2026 | Full 7-class primary cache + source-domain CV | Построены четыре local cache из `reports\competition_transfer_7class\measurement_manifest.csv` (`--eligible-only`): 793/415/1 024/485 eligible pairs; target cohort 2 717 rows, все 7 классов; Pack_4 149 no-support pairs. Source-domain LODO CV: 12 folds × 2 sensors × 2 models = 48 runs, 0 errors; MLP mean BA 0.432 vs CNN 0.402 (MLP выше в 6/8 contexts; Pack_4 coverage ниже). | Actual run: `reports\competition_transfer_7class_eval_20261220\source_cv_metrics.csv/json`, `source_cv_summary.csv`, `cohort_counts.json`; `py_compile` exit 0; targeted tests 3/3 OK. | **DONE (provisional)**; MLP selected predeclared candidate; target transfer run follows. |
**DONE (provisional, published in commits 333829e/5115a4c)**; official BA aggregation still pending; cross-sensor BA low, class recall skewed; no target adaptation.
Linux NOT tested; P5 evidence and aggregate reports published in commits 333829e/5115a4c.


## W0045 — model-improvement candidate (design only)

Selected candidate: phase-residual representation on the existing mask-aware MLP. Input blocks are semantic purge reference, analyte-minus-purge and post-air-minus-purge, each with independent support masks. Keep the existing MLP family and all Source-only fitting rules; do not run architecture/hyperparameter sweeps. Use PT-005 compensation recomputed from the same raw inputs as the matched control. Full design and GO thresholds: docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md.

Local Pack_3 Source cohort is owner-confirmed 1,025 IDs; use all 1,025 consistently in both variants, but do not claim this is the official 1,024-pair core. This removes the local cohort choice as a blocker only.

W0036 hold remains: no feature builder, preprocessing change, cache, training, inference or Target use. Q40 service-event eligibility, independent authorized Target evaluation source, measured compute budget and final preregistration remain open. Next single action: obtain organizer-backed labelled Q40 normal-V/service-event example intervals and boundary handling.
