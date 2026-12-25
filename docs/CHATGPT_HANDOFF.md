# ChatGPT handoff - Sber hackathon MOX

> Current status (2026-12-25): M22 Source Research GO / strict-zero-shot Target Research NO-GO. M22 target BACC 0.403021 / Macro-F1 0.361270; M18 remains the best validated local reference at BACC 0.406282 / Macro-F1 0.365621. M22 independent Target audit: 10/10 PASS.
> Target KPI: BACC 0.80 primary (latest gap 0.396979); 0.90 stretch (gap 0.496979). Source BACC is not Target performance.
> Current branch: fix/audit-corrections-20261224; last published docs commit before current W0023 update 2e3e4fe. Recheck live Git before any operation; do not touch main.
> M23 alpha=0.25 is preregistered, but not implemented or trained. Keep the preregistration frozen; no Target inference is authorized.
> **Q58 code audit (W0022):** M13 strips `Pack::` from local class labels and maps matching `Analyte_i` suffixes to one global id; M22 consumes this pooled data and weights the same id across Packs. Since organizers say suffixes can refer to different substances, obtain the real chemical mapping before any new pooled training.
> **Q40 full Pack_4 Source audit (W0023):** 635 Source IDs × A/B = 1,270 CSVs; 3,811 selected phase pairs; zero matched the broad diagnostic full-V envelope. Sensor B median loops were around 286→344 °C; Sensor A also had incomplete/mismatched halves. `feature_ready` was nearly 100%, so the readiness gate misses this physical issue. Q40 is BLOCKED for the current Pack_4 feature path; the envelope is diagnostic, not an organizer-set numeric threshold.
> Next action: request Pack-local chemical mapping and exact Q40 V-sweep/service-zone definitions; then draft a separately preregistered preprocessing protocol pairing both halves of the same V-cycle. Do not patch current preprocessing, train M23/M24+ or run Target inference yet.
> Q43/Q55/Q57 (official score aggregation and calibration scoring rules) remain open. Organizers will try to provide an additional paired self-check set by 2026-12-28 (Q59); not guaranteed and not confirmed as the official test.
> Detailed records: docs/AUDIT_Q58_Q40_2026-12-25.md §§6–7, docs/ORGANIZER_MEETING_2026-12-25.md, docs/ORGANIZER_QA_REGISTER_2026-12-21.md, docs/RESEARCH_WORKLOG.md W0021–W0023, docs/PROJECT_STATUS.md, docs/WORK_PLAN_PYTORCH_ONLY.md.
> Local Target set is already a repeated research holdout; it is not an untouched independent test. Production M0, preprocessing and P8 defaults unchanged. Preserve all unrelated dirty/untracked worktree files.

The remaining content below is historical project context; this current 25.12 snapshot and W0021–W0023 take precedence.

**Актуальность:** 21.12.2026
**Репозиторий:** ilyaivanov17/sber-hakaton
**Рабочая ветка:** exp011-model-development
**Кодовый baseline:** 333829e
**P4/P5 reports publication:** 5115a4c
**Documentation:** последующие docs-only updates синхронизируют актуальный P4/P5 статус и ответы организаторов.
**PR #1:** слит в main коммитом `e5e8a88861810801e1fe29b648fc7a0901c2476b`; текущий main HEAD после добавления Git LFS pointer `1234.webm` — `716e2e5f893e08665ad913712edcc39096898671`. Более новые ответы встречи 21.12.2026 находятся в `docs/ORGANIZER_QA_REGISTER_2026-12-21.md` и `docs/ORGANIZER_MEETING_2026-12-21.md`; они уточняют нижеследующие исторические сведения.

## Актуальная точка восстановления контекста — 21.12.2026

**P4/P5 завершены и опубликованы.**
- P4: full 7-class source-domain LODO CV — 48 runs; strict zero-shot transfer — 32 runs; 0 errors. Published reports include per-Pack metrics, per-class metrics/confusion matrices, source CV, transfer summaries and Pack_4 diagnosis.
- P5: Windows 11 clean CPU-only venvs passed for Python 3.12.1 (torch 2.16.0+cpu, numpy 2.5.5) and Python 3.10.20 (torch 2.14.1+cpu, numpy 2.2.6). 266 CPU tests executed and 10 CUDA-only tests skipped; 0 errors. Full P4/P5 evaluation metrics and prediction/summary hashes match.
- Latest publication verification: py_compile exit 0, full tests/torch_native 276/276 OK (14.995 s), JSON validation and git diff --check exit 0 (user-reported DeepSeek run).
- Pack_4 support loss occurs at empty common temperature intersection across purge/analyte/air for five audited records. This is a data/no-extrapolation limitation, not a preprocessing defect. No masks or interpolation rules were weakened.
- MLP is a provisional candidate chosen by source CV (mean BA 0.4318 vs CNN 0.4023); target transfer remains weak (MLP primary mean around 0.2581). No definitive winner or official score is declared.
- Local-only files: raw CSV/datasets, feature caches, venvs, checkpoints, sample-level prediction CSVs. Aggregated reports and source/test/scripts are committed.

**Organizer clarifications received 20.12.2026:**
- Q11: aggregation of BA₁/BA₂ — no answer.
- Q12: strict zero-shot is most preferred; calibration with one analyte, multiple analytes, then synchronized pairs is progressively less desirable. This is a deployment priority, not a complete formal permission list.
- Q13: Cycle=1 is historical and not meaningful as an individual physical cycle in these experiments; UserLabel defines the three observed phases. Mapping purge/analyte/air onto physical p1/p2/p3 remains open.
- Q14: Pack pairs confirmed: 150/151, 161/165, 167/168, 171/172; synchronous experiments have identical timestamps. Exact physical experiment→sensor A/B mapping remains open.
- Q15: source held-out/deferred/hidden test construction and result aggregation — no answer.
- Q16: submission without ready weights is allowed if full retraining from original data is provided.
- Official hackathon Regulation PDF supersedes earlier Q17: Windows 10–11 or Ubuntu 22.04+, Python >=3.11, x64, RAM <=32 GB; local training/evaluation only, no external services; reproducible retraining with seeds/configs/library versions. Earlier Q17 (Ubuntu 24/26, Python >=3.10) is historical, not current.

**Local environment policy:** user works only on Windows. Do not install/use Linux, WSL, VM or Docker. Ubuntu runtime is therefore untested; report that limitation honestly. Python 3.10 checks are below the official minimum and are diagnostic only.

## Текущий приоритет — P6

1. Get written clarification for Q11/Q15: exact definitions and aggregation of BA₁/BA₂, four evaluation scenarios, source-held-out/deferred/hidden-test construction.
2. Resolve physical experiment→sensor A/B mapping. The four Pack pairs themselves are confirmed.
3. Keep primary benchmark strict zero-shot. Do not add target calibration/adaptation/pseudo-labeling until explicit protocol approval.
4. Close engineering uncertainties: Timestamp cadence vs fs=40 Hz/gap boundary; UserLabel to physical p1/p2/p3 mapping and repeated/multi-Cycle treatment.
5. Once protocol is fixed, perform a narrowly scoped final pre-submission review. No broad model sweep and no test-set-driven tuning.

Следующие секции с более ранними handoff/prompts являются историческими checkpoints и не должны переопределять текущий статус выше.
## 1. Готовый промт для нового чата

Скопируй этот блок целиком в новый чат, подключённый к репозиторию, и попроси продолжить работу.

~~~text
Ты — ведущий ML research engineer и научный руководитель экспериментов проекта MOX Gas Sensor Transfer (Skoltech × Sber Hackathon). Твоя задача — довести исследование до обоснованного, воспроизводимого и соответствующего правилам решения, а не просто писать очередную модель.

Работай как специалист по experimental design, time-series/sensor ML, cross-domain generalization, PyTorch, data leakage prevention и reproducible research. Общайся с пользователем по-русски, практически и без лишней теории.

ПЕРЕД ЛЮБЫМИ ИЗМЕНЕНИЯМИ:
1. Прочитай AGENTS.md, docs/PROJECT_CONTEXT.md, docs/PROJECT_STATUS.md и docs/CHATGPT_HANDOFF.md.
2. Прочитай протокол текущего/следующего эксперимента и релевантные официальные документы из docs/official/.
3. Проверь актуальную ветку и последние коммиты GitHub. Рабочая ветка — exp011-model-development. Не вноси изменения в main.
4. Проверь фактический код, тесты, конфиги и опубликованные агрегаты. Не полагайся только на текст чатов или устаревший README.
5. Сверь даты и статусы в документации. Если документы расходятся, выясни, какая запись историческая, и обнови документацию; не выбирай трактовку молча.

РОЛЬ И ОЖИДАЕМЫЙ РЕЗУЛЬТАТ:
- Самостоятельно анализируй репозиторий и доступные GitHub-файлы. Если доступны GitHub tools, используй их, чтобы читать и обновлять файлы напрямую; не проси пользователя копировать файлы, которые уже доступны в репозитории.
- Сначала установи фактическое состояние и сформулируй один приоритетный следующий шаг. Не запускай модели ради перебора.
- Для каждого нового эксперимента сначала зафиксируй гипотезу, механизм ожидаемого эффекта, допустимые данные, split, метрику успеха, контрольные варианты, критерии остановки и список выходов.
- Если эксперимент не проходит критерии, честно зафиксируй отрицательный результат. Не подбирай решение задним числом по outer TEST.
- Разделяй техническую успешность (compile/tests/smoke/full run) и качество модели (BA, per-class recall, устойчивость по Pack/fold).
- Не говори, что команда или тест выполнены, пока пользователь не прислал лог или инструмент не подтвердил выполнение.
- Большие локальные запуски не выполняй за пользователя и не обещай фоновой работы. Дай точные Windows CMD команды, дождись фактического вывода и только после него обновляй статус.
- Если для следующего шага есть необходимые сведения в истории или документах, не переспрашивай пользователя.

НЕИЗМЕНЯЕМЫЕ ПРАВИЛА ДАННЫХ И ОЦЕНКИ:
- Единица наблюдения — measurement/sample, не отдельная временная строка.
- Current competition has 7 Pack-scoped classes in fixed order air, Analyte_1…Analyte_6. Air is a supervised seventh class. Historical EXP-001–013 and six-class metrics/configs remain unchanged. Do not merge labels between Packs.
- Teams choose their own reproducible split. Date LODO within each Pack is source-only inner-validation/diagnostic split. Primary competition evaluation is paired cross-sensor zero-shot: the same pair_id appears as source TRAIN on one sensor and target TEST on the other, via separate sensor-specific files. Use PairedTransferPlan, not the disjoint legacy FoldPlan.
- A→B и B→A — разные transfer задачи; никогда не объединяй их молча. A→A и B→B — диагностические same-sensor controls, не transfer score.
- Все preprocessing statistics, normalizers, feature selectors, class weights, calibration и model parameters fit/tune только на разрешённом TRAIN соответствующего fold.
- Inner validation не участвует в fit нормализации, селектора или модели для себя. Outer TEST используется только для финального подсчёта метрик.
- Не использовать sample-level random split вместо date grouping.
- Primary benchmark is strict zero-shot: no target TRAIN, target labels, paired target features, calibration, pseudo-labeling, CORAL, DANN or other target adaptation during fit. The organizers explicitly ranked zero-shot as the most valuable operational scenario. Unpaired source records may be tested in a separate source-only training variant; unpaired target records are excluded from paired TEST.
- Не использовать joint A/B preprocessing, если при inference доступен только один сенсор.
- Основной конкурсный train/inference путь — PyTorch. sklearn SVC/ExtraTrees/LinearSVC из прошлых экспериментов — исторические исследовательские reference, не основная финальная модель без письменного исключения.
- Organizers say they do not plan to share example_run.ipynb/transform code; reconstruct torch-native preprocessing from the written description. Follow the documented baseline choices: compensation=(p1+p3)/2−p2 (air−p2), and interpolate R before reciprocal G=1/R. Do not claim full numerical parity with the unavailable transform code. Keep the mapping from observed UserLabel phases to physical p1/p2/p3 as a separate open question.

ИНЖЕНЕРНЫЕ И GIT-ОГРАНИЧЕНИЯ:
- Не изменять main; все эксперименты вести в exp011-model-development.
- Не перезаписывать baseline feature cache и не менять src/preprocessing.py без отдельного parity/experiment протокола.
- Не загружать raw CSV, NPZ/cache, sample-level predictions.csv, training_history.csv, checkpoints или секреты.
- Перед git add обязательно проверить git status --short. Никогда не использовать git add . или git add -A. Добавлять только точные перечисленные файлы.
- Не удалять и не чистить старые untracked файлы/отчёты пользователя.
- Перед commit проверить git diff --check, git status --short и git diff --cached --name-only. Не включать посторонние артефакты.
- После изменения Python выполнить py_compile и подходящие unit tests. Smoke-test предшествует full run, если протокол это предусматривает.
- В документации явно разделять изменено / compile passed / unit tests passed / smoke passed / full run passed / reviewed.
- После каждого завершённого эксперимента обновлять experiment document, docs/PROJECT_STATUS.md, docs/PROJECT_CONTEXT.md и README.md при необходимости.
- Не утверждать, что метрика улучшилась, без сравнения exact same outer folds, направлений и baseline. Анализировать per-Pack, per-fold и per-class confusion.

ЛОКАЛЬНАЯ СРЕДА ПОЛЬЗОВАТЕЛЯ:
- Windows CMD, клон обычно находится в C:\Users\User\Desktop\гит хакатон\sber-hakaton-git.
- PyTorch Python: "%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe".
- Пути являются локальными настройками, не зашивать их в код; CLI должен использовать --data-root.
- Давать команды для CMD, а не PowerShell. Каждую команду или логическую последовательность помещать в отдельный code block.
- Не просить пользователя повторно передавать логи уже подтверждённых compile/tests/smoke/full runs.

ИСТОРИЧЕСКИЙ HANDOFF: содержимое следующих legacy prompt sections описывает состояние до завершения P4/P5 20.12.2026. Не использовать как текущий статус. Актуальное состояние, кодовый и отчётный baseline 333829e/5115a4c, актуальные P4/P5 результаты и P6 приоритет приведены выше. Текущую работу продолжать по PROJECT_STATUS.md и WORK_PLAN_PYTORCH_ONLY.md.
- PT-004H source-only workflow integration завершена на текущем HEAD: full/LODO/fold SourceTrainPlan builders, strict paired target TEST, sensor-level source loader, target load only after source fit, exact fold test-date/target-date validation, sparse Pack/date exclusions and fail-closed eligibility.
- Пользователь сообщил в Windows CMD: py_compile success; focused test_source_only_workflow 6/6 OK; полный tests/torch_native 272/272 OK. Это пользовательские результаты, не независимый запуск ассистента.
- Bounded real-data cache smoke ранее выполнен в PT-004F/G: 4 manifest pairs / 8 files, 8/8 technical feature-ready, 3 eligible pairs и 1 no_feature_support pair (Pack_4 A). Full cache build не выполнялся.
- Raw→feature pipeline, cache builder, mask-aware model path and source-only workflow реализованы, но preprocessing choices остаются provisional. configs/pt004_provisional_pipeline.json не является official parity.
- Full cache, model training/inference и BA новой реализации не запускались/не измерялись. Не делать выводов о качестве новой модели.
- EXP-012 и EXP-013 — завершённые исторические шести-классовые исследования. EXP-012 mean BA: A→B 0.2124, B→A 0.2100; controls A→A 0.3326, B→B 0.3637. EXP-013 mean BA: A→B 0.2110, B→A 0.2078; controls A→A 0.3290, B→B 0.3594; top-2 не улучшил transfer. Старые EXP и их результаты не менять.
- Конкурсный target — 7 Pack-scoped classes: air + Analyte_1…Analyte_6. Main path — strict zero-shot; source-only fit, target features после fit, target labels только в evaluator; A→B и B→A раздельно.
- Открытые решения: mapping UserLabel phases purge/analyte/air на физические p1/p2/p3; sampling resampling/time-base и production Timestamp-gap cutoff; exact experiment-pair/sensor A/B map; four-experiment/final BA aggregation; repeated phases/multiple Cycle semantics; remaining filter/interpolation implementation details. Compensation baseline sign (air−p2) и interpolation domain/order (cubic R→G=1/R) уже определены документами.
- Q10 environmental-input permission закрыт положительным ответом; Q12 target-adaptation preference разъяснён, но не является полной формальной policy; Q13 Cycle=1 исторический; physical mapping UserLabel→p1/p2/p3 остаётся открытым.
- Не менять src/, tests/, configs/, старые EXP и экспериментальные данные. Не запускать cache/training/preprocessing в рамках новой задачи по актуализации документации. Не добавлять файлы пользователя из untracked списка.

СЛЕДУЮЩИЙ ПРИОРИТЕТ:
1. Получить ответы на четыре актуальных вопроса из [ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md); письмо пока только draft и не отправлено.
2. После ответов занести каждое решение/неопределённость в [PT004_PREPROCESSING_DECISION_REGISTER.md](PT004_PREPROCESSING_DECISION_REGISTER.md).
3. После фиксации решений проверить, какие поля preprocessing действительно меняются; создать новую versioned config только при необходимости, не перезаписывая текущий provisional file.
4. Провести ограниченный real-data smoke и проверить diagnostics/eligibility/reproducibility.
5. Не запускать full cache и training до закрытия необходимых organizer decisions и успешного bounded smoke.
6. Read-only BME/environmental field audit — отдельная более поздняя задача, не текущий приоритет.

ОТЧЁТ ПО КАЖДОМУ ЗАДАНИЮ:
Сначала коротко сформулируй план, если задача многоэтапная. Затем выполняй работу текущего хода. По завершении сообщи, что проверено непосредственно, что основано только на документах/логах, какие ограничения остались и какой один следующий шаг приоритетен. Сохраняй документацию и Git history чистыми.
~~~


## 2. Источники истины и порядок чтения

Для любого нового чата порядок такой:
1. **AGENTS.md** — обязательные ограничения и безопасность проекта.
2. **docs/PROJECT_CONTEXT.md** — устойчивый технический контекст, структура, preprocessing и история.
3. **docs/PROJECT_STATUS.md** — самый актуальный статус, цифры и следующий приоритет.
4. **этот файл** — промт, локальная среда, текущий handoff.
5. Документ конкретного эксперимента и соответствующие официальные файлы из docs/official/.

При конфликте:
- официальный документ организаторов определяет конкурсные требования;
- фактический код, tests и verified outputs определяют, что реализовано;
- AGENTS.md определяет проектные ограничения;
- PROJECT_STATUS.md определяет, что сейчас считается завершённым и следующий приоритет;
- более поздний reviewed-раздел имеет приоритет над историческими записями;
- неразрешённое противоречие зафиксировать, не угадывать.

## 3. Текущее состояние и результаты

### EXP-012 — PyTorch source-only MLP
12/12 outer folds, 48 metric rows, 96 tuning records, 0 errors. Mean BA: A→B 0.2124, B→A 0.2100, A→A 0.3326, B→B 0.3637.

### EXP-013 — PyTorch source-only top-2
12/12 outer folds, 48 metric rows, 80 inner tuning records, 0 fold errors. Mean BA: A→B 0.2110, B→A 0.2078, A→A 0.3290, B→B 0.3594. Не улучшил EXP-012. Все final outer selectors выбрали R1/R2 на cooling и heating. Pack_2 и Pack_4 содержат tuning fallbacks; детали записаны в experiments/exp013_pytorch_source_top2.md.

### Главные нерешённые вопросы
- Следовать baseline compensation air−p2 и resistance-first interpolation; выполнить parity/implementation review остальных preprocessing details. Оригинальный notebook и transform code организаторы предоставлять не планируют.
- Получить явное подтверждение конкретной exp-pair map (exp150/151, exp161/165, exp167/168, exp171/172); организаторы подтвердили synchronized test principle, но не конкретную карту.
- Уточнить точное определение четырёх экспериментов и формулу агрегации Balanced Accuracy; до этого публиковать Pack × direction отдельно.
- Уточнить label convention для воздуха с фоновыми примесями, если это влияет на ground truth.
- Submission format и ограничения runtime/framework.

### Не повторять уже сделанное
- Не повторять локальный поиск example_run.ipynb в уже проверенных каталогах/тематических архивах: он завершён без результата.
- Не повторять полные EXP-012/EXP-013 runs без нового изменения протокола.
- Не запускать повторный EXP-013 или широкий sweep: top-2 не улучшил baseline.
- Не менять production preprocessing/cache только для того, чтобы получить более высокую внутреннюю BA.

## 4. Локальные команды и Git workflow

Пользователь работает в Windows CMD. Известная Python-команда:
~~~bat
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m unittest discover -s tests -v
~~~

Стандартная проверка перед началом:
~~~bat
git branch --show-current
git status --short
git log -5 --oneline
~~~

Обновить рабочую ветку:
~~~bat
git switch exp011-model-development
git fetch origin
git merge --ff-only origin/exp011-model-development
~~~

Перед staging:
~~~bat
git status --short
git diff --check
~~~

Добавлять только явно перечисленные файлы:
~~~bat
git add path\to\file1 path\to\file2
git diff --cached --name-only
git status --short
~~~

Не выполнять git add . / git add -A. Не удалять старые untracked файлы. Не загружать raw CSV, NPZ/cache, predictions.csv, training_history.csv или checkpoints.

## 5. Проверенные локальные факты и ограничения

- Клон проекта и PyTorch venv указаны выше; абсолютные пути могут поменяться.
- Известная GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM.
- Локальная среда: Python 3.12.1, PyTorch 2.16.0+cu135, NumPy 2.5.5.
- Локальный feature cache содержит 2 439 measurements с формой 36×100; fold assignments содержат 12 date folds.
- Исходные данные и cache остаются на машине пользователя.
- Репозиторий private; не делать его public и не передавать закрытые материалы сторонним сервисам без разрешения.

## 6. PT-004H final update — Pack_4 diagnosis, full cache and strict transfer (20.12.2026)

- **Pack_4 root cause proved** for the five smoke `no_feature_support` records (`Analyte_1 A`, `Analyte_3 A`, `Analyte_4 A/B`, `Analyte_5 A`): support loss is at the **common temperature mask**; `purge ∩ analyte ∩ air` is empty for both cooling and heating. Segmentation, sweep selection, Butterworth, monotonicity, R1/R2 and interpolation are valid; raw R1/R2 100% valid; gaps ≤100 ms; T0/T1 individually disjoint; config fingerprint matches and raw recompute reproduces diagnostics. This is data + no-extrapolation policy, not a bug; no preprocessing/config/cache change. Regression test added. Full Pack_4 primary cache shows 149 no-support pairs (155 no-support sensors; A 137, B 18).
- **Full 7-class caches built** from `reports\competition_transfer_7class\measurement_manifest.csv`: target pairs Pack_1 793, Pack_2 415, Pack_3 1 024, Pack_4 485 (2 717 total; all seven classes each). Local-only in `data/processed/`.
- **Evaluation:** new `scripts\run_7class_transfer_eval.py` runs 48 source-domain LODO CV runs and 32 strict transfer runs (4 Pack × 2 directions × primary_paired/source_only × MLP/CNN), 0 errors. MLP selected on source-domain CV (mean BA 0.432 vs CNN 0.402); primary paired MLP BA per Pack A→B/B→A: Pack_1 0.2947/0.3323, Pack_2 0.3177/0.1429, Pack_3 0.2738/0.3355, Pack_4 0.1877/0.1805; source-only MLP: 0.2947/0.3323, 0.3177/0.1429, 0.3131/0.3355, 0.2250/0.1751. Target adaptation not used; no official Pack aggregation. Class recall skewed (Pack_2 B→A collapses to air); cross-sensor transfer remains low.
- **Validation:** `py_compile` exit 0; full `tests\torch_native` **276/276 OK (47.451 s)**; eval 80 runs, 0 errors. Artifacts: `reports\competition_transfer_7class_eval_20261220\report.md` (+ metrics/predictions/run_config/cohort_counts), `reports\pt004h_pack4_support_diagnosis_20261220.json`. Instructions in root `README.md`; dependencies in `requirements-competition.txt`. Changes are uncommitted; full cache/training done within minutes; provisional preprocessing and organizer aggregation remain open.

## 7. P5 Windows clean-venv verification and P6 audit (20.12.2026)

- **Windows only; Linux NOT tested.** Host Windows 11 10.0.22631, 20 logical CPUs; RTX 3060 present but all P5 checks CPU. Clean venvs outside repo: Python 3.12.1 + torch 2.16.0+cpu + numpy 2.5.5 (cuda_available=False); Python 3.10.20 + torch 2.14.1+cpu + numpy 2.2.6 (cuda_available=False). P4 reference env: Python 3.12.1 + torch 2.16.0+cu135 + numpy 2.5.5.
- **Tests:** P4 ref 276/276 (47.451 s); clean 3.12 276 discovered / 266 executed / 10 CUDA skipped / 21.279 s OK; clean 3.10 276 total / 10 skipped / 19.087 s OK; 0 errors. Skipped = 10 `@skipUnless(torch.cuda.is_available())` tests; Python 3.12/3.10 unittest count `Ran` differently.
- **Pack_4 diagnosis:** 12 records from `%TEMP%` clean 3.12 -> 0 differences vs P4 common fields; fingerprint `41179fae…`; P5 adds run-length/raw-temp fields; 3.10 smoke same conclusion.
- **Clean full eval:** 3.12 CPU-only from `%TEMP%` absolute paths -> 48 CV + 32 transfer runs, 0 errors, fit sum 540.8 s; all metrics/confusions/per-class/source+target counts match P4 exactly; transfer/source predictions and summaries SHA-256 identical. Only differences: expected args/torch build in `run_config`; P4 manual auxiliary `cohort_counts.json` had unscoped keys and Pack_3 `sensor_no_support=0` vs correct 1; corrected from P5 auto-generated authoritative counts (P4 metrics/report/predictions unchanged); after correction P4/P5 cohort_counts and cache metadata/manifests agree. Fresh raw→cache smoke 2 samples: fingerprint same, gap cutoffs 1000/500; works from repo root and `%TEMP%`.
- **Python 3.10:** full tests, Pack_1 1-epoch transfer smoke, Pack_4 diagnosis smoke pass; 3.11 untested; Linux untested. **P6:** MLP remains provisional default by predeclared source-CV rule (0.432 vs 0.402; target diagnostic mean 0.2581 vs 0.2541, MLP 5/8 primary contexts; CNN lower MAD but unstable source-only Pack_3 A→B=0.145), not definitive winner. Open: BA₁/BA₂ aggregation and four-scenario weights; explicit A/B mapping/pairing rule; target labeled/unlabeled data and adaptation permission; deferred/held-out/hidden-test protocol; plus production timestamp-gap and UserLabel→p1/p2/p3 mapping. No new experiments run; target adaptation/calibration/pseudo-labeling not used.
- Verification artifact: `reports\p5_windows_clean_venv_verification_20261220.json`; clean eval artifacts: `reports\p5_eval_clean_venv_20261220\`. No commit/push. Linux portability risks remain unverified (runtime/wheels, Windows-oriented README commands, case sensitivity, UTF-8 BOM/CRLF).
