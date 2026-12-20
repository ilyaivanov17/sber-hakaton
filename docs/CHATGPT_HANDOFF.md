# ChatGPT handoff — Sber hackathon MOX

> **Organizer-answer update (20.12.2026):** The user supplied a consolidated table of answers to Q1–Q10. Q10 now explicitly says **“Да допускается использовать”** BME688_H/T/P and other environmental fields. This resolves organizer permission; it does not mean fields are integrated. Current duplicate-Timestamp audit found BME688 differences in 2,650,653 duplicate groups, while the grouped numeric contract currently retains MOX R1–R17/chip temperature and has no BME aggregation policy. Next engineering task: read-only field coverage/range/missingness and duplicate-group audit across 6,021 accepted CSV, with no cache/training. Preserve sensor-isolated strict zero-shot. The exact-gap review remains complete, but Q17 on actual sampling cadence and permitted Timestamp pauses has not been answered; no production gap cutoff. Q11–16 remain open where noted in the organizer follow-up.


> **Superseding update (20.12.2026):** P2.3 exact-gap rows were supplied by the user and reviewed. There are 30 same-phase/Cycle events across 24 files, 199–7 600 ms; phases purge/analyte/air = 10/8/12. Pack_4 contributes 28 events (sensor A 25, B 3), Pack_1 contributes 1, and metadata-UNMAPPED contributes 1 (its relative path begins with Pack_1, but its inspector fields remain UNMAPPED). The five >10× events are all in `Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv`: three analyte gaps (901, 7 600, 7 501 ms) and two air gaps (4 050, 5 700 ms). Exact UTC boundaries and CSV line numbers are in [PT004D exact-gap inspection report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md). Many shorter Pack_4 gaps are close to integer multiples of the 50 ms median cadence, but timestamps do not establish why acquisition paused or whether the pause is permitted. **No production gap cutoff selected; 10× diagnostic only.** Next input: acquisition/device protocol or organizer clarification. Full suite remains user-confirmed at 245/245; no cache/training/inference.


**Последнее обновление P2.3 (19.12.2026):** phase/sweep contract documented in [PT004_PHASE_SWEEP_CONTRACT_2026-12-19.md](PT004_PHASE_SWEEP_CONTRACT_2026-12-19.md): primary tie-break `earliest`; strict ±0.2 °C directional steps; minimum 4 distinct temperature samples; unknown nonempty phase → AMBIGUOUS at normalization boundary; exactly one purge→analyte→air block triplet in one Cycle. Split-phase/multi-cycle remain diagnostic/non-ready; no auto-merge or cycle selection. Current code still needs synchronization and synthetic tests; old P1 feature-ready counts need a bounded delta check after min-four logic. P2.2 mask spec remains documented; its fill/clip/model blockers remain. Documentation-only; no preprocessing code/cache/training changed.


> **PT-004G code review update (20.12.2026):** M_feature now flows through dataset/paired loaders → normalization → mask-aware MLP → training/inference → checkpoint. Legacy 3600-input X-only model/checkpoint remain supported; mask-aware model uses 7000 inputs (flattened masked X + flattened M_feature). `no_feature_support` is separated from technical `feature_ready`: main `feature_manifest.csv` is eligible-only, no-support pairs are retained in `feature_ineligible_manifest.csv`/diagnostics/cache artifacts, and loaders/training/paired plans reject or skip them. Provisional config now uses Pack-specific Timestamp gap cutoffs (`Pack_1–3=1000 ms`, `Pack_4=500 ms`) with fail-closed resolution and per-Pack manifest versions; it remains a provisional diagnostic policy, not official. `py_compile` exit 0; full `tests\\torch_native` **263/263 OK (16.733 s)**; bounded real smoke: 4 pairs/8 files, 8/8 technical feature_ready, 3 eligible pairs + 1 `no_feature_support` pair. Full cache/training not run; no GitHub commit/push for these review fixes. Details: [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) PT-004G, [PROJECT_STATUS.md](PROJECT_STATUS.md), [validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §11.


> **PT-004H source-only workflow follow-up (20.12.2026):** Standard source TRAIN plans are now built from the full measurement manifest / original fold assignments (`source_plan.py`: full, LODO and fold-derived; historical six-class folds add only explicitly eligible air-control rows by date; any sparse-excluded row removes its entire Pack/date (including any air control), and other unassigned primary-eligible supervised rows fail closed; no feature_manifest dependency). `load_sensor_source_train_batch` consumes `sensor_feature_manifest.csv`, includes eligible unpaired source records, skips missing/no_feature_support rows, takes labels from the validated measurement/fold plan (sensor manifest stays label-free), and re-checks all seven classes after filtering. Target TEST stays strictly paired from `feature_manifest.csv`; fold-based source-only inference requires `target_dates` to match source `test_date` exactly. `run_source_only_paired_transfer_inference` and source-only mode of `run_paired_transfer_inference` are the real workflow; target features/masks load only after source fit, and results expose source IDs/plan. At base `933e0ba`, the user reported `py_compile` success and full `tests\\torch_native` **270/270 OK (18.709 s)**. Later review commits restricted source eligibility (air-control-only fold augmentation, sparse-date exclusion, fail-closed unknown/empty flags), enforced exact fold/target-date matching, and expanded tests; these later changes still require local Windows test reruns. No preprocessing changes; full cache/training not run. Details: [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) PT-004H follow-up, [validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §13.


**Актуальность:** 19.12.2026 — P1 grouped phase segmentation and full-data gap validation closed; see [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md).
**Репозиторий:** ilyaivanov17/sber-hakaton  
**Рабочая ветка:** exp011-model-development  
**Текущий инженерный статус:** 19.12.2026 реализован phase-aware grouped numeric/annotation contract (16 synthetic tests + 2 config guards; torch-native 219/219 OK); **выполнен full-data validation 6 021/6 021 accepted CSV: 0 file errors, 13 855 216 numeric groups, LABELED 13 805 519, AMBIGUOUS 4 401, UNLABELED 45 296, 10/10 semantic guards; raw numeric preservation — 0 mismatches на 13 855 216 группах; phase segmentation integration реализована (10 synthetic tests, torch-native 229/229 OK); общие normalization audits остановлены, следующий шаг — downstream filtering/interpolation/compensation**; `configs/baseline_protocol.json` order исправлен на purge → analyte → air. Ранее: PT-006 локально подтверждён: py_compile и **99/99 focused tests OK**, все **7 CUDA-specific tests passed**. PT-004A/B/C подтверждены пользователем: **124/124**, **139/139**, **158/158 tests OK**; для PT-004C также подтверждён py_compile. PT-004D reader/inventory: **182/182 tests OK за 11.434 s**, 6 040 CSV inventory, 6 021 accepted, 19 rejected, один header schema из 59 столбцов. PT-004E raw-row normalizer опубликован с 14 synthetic tests; пользователь подтвердил `py_compile`, **196/196 tests OK** и one-file real-data smoke (1 834 logical rows, 1 828 accepted, 6 missing UserLabel rejects). PT-004D-FULL-AUDIT расширяет существующий inspector флагом --full-audit, содержит physical line accounting, raw/accepted denominators, actual header-vs-inventory checks, per Pack/class/sensor channel summaries, phase/cycle metadata, file accounting and JSON/Markdown report rendering; добавлены 4 synthetic tests. Пользователь подтвердил **200/200 focused tests OK за 4.403 s**. Полный suite: 225 tests, 214 passed, 11 import errors — 10 из-за отсутствующего pandas, 1 из-за scikit-learn; assertion failures нет. Эти зависимости нужны только для исторических EXP modules и не должны добавляться в основное PyTorch-only окружение. **После последнего phase/cycle fix: focused suite 200/200 OK, `py_compile` exit code 0; PT-004D full metadata-only отчёт по 6 021 accepted CSV проверен и не перезаписывался. PT-004D завершён как CSV inventory and metadata-only normalization audit; это не означает, что feature preprocessing, raw→feature orchestration, cache, 7-class ML pipeline или official parity завершены.**
**Активная задача и единственная точка правды:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Перед продолжением прочитать этот план, соответствующие исходники и тесты; работать только над указанной активной задачей.
**Последние подтверждённые пользовательские результаты:** PT-004D reader/inventory: **182 tests, OK за 11.434 s** и bounded inventory 6 040 CSV (6 021 accepted, 19 rejected, один 59-column schema). 16 rejected files не имеют Timestamp/UserLabel, 3 — пустые service `errors.csv`. PT-004E raw-row normalizer: пользователь подтвердил `py_compile`, **196/196 tests OK** и one-file smoke (1 834 rows, 1 828 accepted, 6 missing UserLabel rejects). PT-004D-FULL-AUDIT **закрыт 19.12.2026**: полный отчёт в `%TEMP%` проверен; 6 040/6 021/19; 6 021/6 021 normalized; 0 file errors; 0 row-accounting failures; 13 808 437 accepted rows; 46 779 rejected (`missing_user_label`); 5 290 917 duplicate Timestamp rows; 5 551 файл с out-of-ADC warning; 11 полностью пустых R-каналов; 0 invalid Timestamp. Фазы: 6 021/6 021 файлов имеют 3 phase groups, cycle=1, порядок purge → analyte → air; 19.12.2026 `configs/baseline_protocol.json` исправлен на purge → analyte → air, regression guard добавлен. Focused suite после последнего fix: **200/200 OK**, `py_compile` exit code 0. Reports локально в `%TEMP%`; raw CSV не загружаются; отчёт не перезаписывался.
**Отдельный dataset-wide duplicate Timestamp / UserLabel audit (19.12.2026):** [scripts/audit_duplicate_timestamp_conflicts.py](../scripts/audit_duplicate_timestamp_conflicts.py), [test_duplicate_timestamp_conflict_audit.py](../tests/torch_native/test_duplicate_timestamp_conflict_audit.py). 6 021/6 021 файлов, 0 file errors; 5 274 804 duplicate groups; 5 290 917 rows removed (совпадает с PT-004D); R1–R17 и chip temperatures differ **0**; 4 401 label-conflict groups; 1 483 группы, где keep-first сохраняет blank и отбрасывает nonblank; 2 918 групп с несколькими nonblank labels; 2 671 209 групп с различиями только auxiliary. **Вывод:** keep_first безопасен для sensed R/chip-значений, но не нейтрален для фазовой разметки; duplicate policy остаётся PROVISIONAL для legacy row API. Отчёт в `%TEMP%` (JSON 59 333 bytes, MD 8 808 bytes) не перезаписывался. После добавления regression test focused suite — **201/201 OK**, `py_compile` exit code 0.
**Phase-aware measurement normalization (19.12.2026):** [normalization.py](../src/torch_native/preprocessing/normalization.py) получил grouped contract `normalize_timestamp_groups`/`normalize_timestamp_groups_csv`: `NumericTimestampRecord` (один record на unique Timestamp; first-row R1–R17/chip temps; per-channel `ResistanceStatus`/masks; auxiliary/control не включены), `TimestampAnnotation` с **LABELED/UNLABELED/AMBIGUOUS**, canonical phase aliases и сохранением cycle; AMBIGUOUS не получает phase/cycle, UserLabel не восстанавливается, `AMBIGUOUS` не входит в `CLASS_NAMES`. Старый API сохранён. 16 synthetic tests в [test_timestamp_group_normalization.py](../tests/torch_native/test_timestamp_group_normalization.py) + 2 config guards в [test_phase_order_contract.py](../tests/torch_native/test_phase_order_contract.py); torch-native suite **219/219 OK**; full project suite 244 tests, 233 OK, 11 import errors из-за отсутствующих pandas/sklearn (assertion failures нет). Limited real-data smoke 8 файлов (Pack_1–Pack_4, A/B): 25 584 rows, 7 307 duplicates, 18 277 numeric groups, 18 208 LABELED, 62 UNLABELED, 7 AMBIGUOUS, 0 rejected; blank+nonblank 3, purge→analyte 2, analyte→air 2; phase first-appearance order purge→analyte→air во всех 8 файлах. **Full-data validation 19.12.2026 (фактически выполнен):** 6 021/6 021 accepted CSV, 0 file errors, 0 rejected rows; 19 146 133 rows; 13 855 216 unique/numeric groups; LABELED 13 805 519; AMBIGUOUS 4 401 (1 483 blank+nonblank; 2 918 conflicting nonblank); UNLABELED 45 296 (15 572 all-blank duplicate groups; 29 724 unique blank timestamps); per-Pack и per-sensor shared aggregates совпали с PT-004D/conflict audit; 10/10 semantic guards pass; all 6 021 files phase order purge→analyte→air; все LABELED cycles = 1; numeric: all 13 855 216 groups have ≥1 missing R, 3 279 804 groups with ≥1 out-of-range R, total missing 200 027 089, out-of-range 4 869 891, missing→None, out-of-range not clipped, masks consistent; processing 714.6 s, peak working set 541 233 152 bytes; reports `%TEMP%\pt004d_grouped_full_validation_20261219.json`/`.md`. **Raw numeric preservation audit 19.12.2026:** все 13 855 216 groups (235 538 672 R cells; 27 710 432 temperature values) сравнены с independent raw first-row parse; **0 mismatches**, 0 file errors; 899.3 s, peak working set 553 218 048 bytes; report `%TEMP%\pt004d_grouped_numeric_preservation_20261219.json`/`.md`. Feature cache/training/inference не запускались; общие normalization audits остановлены; phase segmentation integration реализована (10 synthetic tests, 229/229 OK); следующий шаг — downstream filtering/interpolation/compensation.
**P1 full-data validation (19.12.2026):** [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md); 6,021/6,021 accepted CSV evaluated; 10× cadence-relative diagnostic thresholds; 6,020/6,021 files and 2,875/2,876 paired records feature-ready; one Pack_4 sensor-A Analyte_6 file flagged after 5 extra segments. Numeric groups preserved by segmentation API and equality-tested; independent raw numeric preservation audit: 0 mismatches. No cache/training/inference; 10× remains provisional diagnostic only.
**Phase segmentation integration (19.12.2026):** [segmentation.py](../src/torch_native/preprocessing/segmentation.py) расширен `segment_timestamp_groups(grouped, *, tie_break_policy, threshold_c=0.2)`, `PhaseSegment`, `PhaseSegmentationResult`, `PhaseSegmentStatus`, `PhaseSegmentationError`. Непрерывные LABELED-блоки по `(phase, cycle)`; смена phase/cycle, AMBIGUOUS или UNLABELED завершает блок; gaps не склеиваются; все numeric records сохраняются в `result.groups` со связью numeric↔annotation по Timestamp. Для каждого блока — longest cooling/heating sweeps через `find_longest_directional_sweep` (0.2 °C, явный tie-break); неполные sweeps получают diagnostic status. Проверка порядка purge→analyte→air и отдельный `cycle_sequence`; unknown nonempty phase в LABELED и LABELED без cycle fail closed. 10 synthetic tests в [test_phase_segmentation.py](../tests/torch_native/test_phase_segmentation.py); `tests/torch_native` **229/229 OK**; full-data gap-policy segmentation audit completed on 6,021 accepted CSV; see P1 closeout. P2.3 synchronization: tie-break `earliest` включён в `PreprocessingSpec` v2; split-phase/multi-cycle measurements остаются non-ready по exact-three-block gate; неизвестная фаза теперь даёт `AMBIGUOUS`/`UNKNOWN_PHASE_LABEL` на normalization boundary. Полный локальный P2.3 `tests\\torch_native` suite подтверждён пользователем: 241/241 OK (5.982 s); отдельный `py_compile` после финального source sync — success; full-data P2.3 gap-policy differential audit выполнен 20.12.2026 на 6 021/6 021 accepted files и 2 876/2 876 manifest pairs, 0 file errors/rejected rows. Baseline без practical cutoff: 6 021 files и 2 876 pairs ready; newly lost files/pairs: 1.5× — 2 593/1 443; 2× — 680/646; 3× — 24/23; 4× — 16/16; 5× — 13/13; 10× — 1/1. Подробный Pack breakdown — `docs/PT004D_GAP_POLICY_AUDIT_2026-12-20.md`. No production gap threshold selected; 10× remains diagnostic-only. Downstream filtering/interpolation/compensation policies remain open.
**Назначение:** этот файл — готовый рабочий промт и актуальная сводка для нового чата. Он дополняет, но не заменяет AGENTS.md.
**Единый план текущих задач:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Ответы конференции: [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md). Реестр preprocessing-решений: [PT004_PREPROCESSING_DECISION_REGISTER.md](PT004_PREPROCESSING_DECISION_REGISTER.md). Перед продолжением обязательно прочитать эти документы и выполнять только указанную там активную задачу; после сессии обновлять её статус и журнал.

**Актуальность:** 19.12.2026
**Репозиторий:** ilyaivanov17/sber-hakaton  
**Рабочая ветка:** exp011-model-development  
**Исторический commit полного EXP-013:** ce5d327 (это исследовательский результат, не последняя инженерная проверка).  
**Назначение:** этот файл — готовый рабочий промт и актуальная сводка для нового чата. Он дополняет, но не заменяет AGENTS.md.
**Единый план текущих задач:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Перед продолжением обязательно прочитать его и выполнять только указанную там активную задачу; после сессии обновлять её статус и журнал.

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
- Organizers say they do not plan to share example_run.ipynb/transform code; reconstruct torch-native preprocessing from the written description. Do not guess the compensation sign/order: it remains ambiguous and parity is not established.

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

ТЕКУЩЕЕ СОСТОЯНИЕ:
- EXP-012: full PyTorch source-only MLP завершён, 12/12 folds, 48 metric rows, 96 tuning rows, 0 fold errors. Средняя BA: A→B 0.2124, B→A 0.2100; controls A→A 0.3326, B→B 0.3637.
- EXP-013: full PyTorch source-only top-2 завершён, 12/12 folds, 48 metric rows, 80 tuning rows, 0 fold errors; результаты опубликованы в commit ce5d327.
- EXP-013 mean BA: A→B 0.2110, B→A 0.2078; controls A→A 0.3290, B→B 0.3594. Δ против EXP-012: A→B −0.0014, B→A −0.0022. Top-2 не дал улучшения transfer.
- Финальный selector выбрал cooling R1/R2 и heating R1/R2 во всех 24 source-model runs.
- Fallbacks EXP-013: Pack_2 — 4 runs из-за недостатка inner acquisition dates; Pack_4 — 4 runs на датах 2026-10-20/21 из-за fallback_inner_channel_selection_failed:ValueError. Точная причина ValueError не записана; не угадывать.
- EXP-013 smoke, focused tests (4/4), py_compile и полный CUDA-run подтверждены пользователем.
- Raw/sample-level файлы остались локальными; в GitHub есть только 8 разрешённых агрегированных файлов.
- Инженерная миграция: PT-001, PT-002 и PT-003 завершены и локально проверены. Для PT-003 пользователь подтвердил 37/37 focused tests, включая все 3 тогдашних CUDA-specific tests.
- PT-004 активен только в части unresolved policies и raw→feature path: PT-004A/B/C локально проверены пользователем (124/124, 139/139, 158/158; у PT-004C `py_compile` passed); PT-004D reader/inventory — 182/182, PT-004E raw-row normalizer — 196/196. **PT-004D full metadata-only audit завершён и проверен (19.12.2026):** 6 021/6 021 accepted files normalized, 0 file errors, 0 row-accounting failures; 13 808 437 accepted rows, 46 779 rejected (`missing_user_label`), 5 290 917 duplicate Timestamp rows, 5 551 файл с out-of-ADC warning, 11 полностью пустых R; после последнего phase/cycle fix focused suite **200/200 OK**, `py_compile` exit code 0. Фазы: 3 phase groups в каждом файле, `cycle=1`, порядок purge → analyte → air; 19.12.2026 `configs/baseline_protocol.json` исправлен на purge → analyte → air и покрыт guard. `strict_known_repairs` не реализован без точных organizer repair rules. Отдельный dataset-wide duplicate Timestamp/UserLabel audit выполнен 19.12.2026: 6 021/6 021 файлов, 0 file errors; 5 274 804 duplicate groups; 5 290 917 rows removed; R1–R17 и chip temperatures differ 0; 4 401 label-conflict groups; 1 483 blank-first keep-first losses. **Full-data grouped validation 19.12.2026:** 6 021/6 021 accepted files, 0 file errors, все expected counts и per-Pack/per-sensor shared aggregates совпали, 10/10 semantic guards; 269 unmapped files явно сохранены как UNMAPPED; raw numeric preservation — 0 mismatches на 13 855 216 группах (235 538 672 R-ячеек, 27 710 432 temperature values; 0 file errors); phase segmentation integration реализована (10 synthetic tests, 229/229 OK); общие normalization audits остановлены, следующий шаг — downstream filtering/interpolation/compensation. Raw→feature orchestration и cache builder остаются следующими инженерными задачами; compensation sign/order, interpolation domain, monotonicity, filter application/edge/short-series, sampling frequency, missing-R и empty-channel meaning не угадывать; unknown-label fail-closed policy реализована в P2.3 (local acceptance and readiness delta audit pending); feature-usable mask semantics остаётся открытой; см. [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md).
- PT-005A fold-plan integrity завершён: folds.py читает metadata CSV без .pt tensors; сверяет date/Pack/cohort, проверяет TEST exactly once и TRAIN class coverage; FoldPlan не содержит TEST labels. Пользователь подтвердил py_compile и 49/49 tests OK в Windows CMD (Python 3.12 / PyTorch 2.16.0+cu135, CUDA=True), включая все 3 тогдашних CUDA-specific tests.
- PT-005B single-sensor MLP contract завершён: model.py содержит архитектуру 3600→128→64→6 с GELU и dropout 0.20; predict_classes() принимает один sensor tensor. Пользователь подтвердил py_compile и 57/57 tests OK, включая все 4 CUDA-specific tests, в том числе CUDA forward/backward/inference.
- PT-005C1 source-only training loop завершён: training.py реализует source-TRAIN-only normalization/class weights, AdamW/CrossEntropy, seeded minibatch order и optional inner-validation BA early stopping. В API нет outer TEST/target аргументов. Пользователь подтвердил py_compile и **68/68 tests OK**; все 4 CUDA-specific tests прошли, а training loop проверен на синтетических CPU данных.
- PT-005C2 завершён и локально проверен: checkpoint schema v1, atomic save/load, weights_only=True и обязательный Pack/class/sensor/preprocessing identity gate. Пользователь подтвердил py_compile и **81/81 tests OK**, включая все 5 CUDA-specific tests.
- PT-005D legacy date-fold runner: user-verified, **89/89 tests OK**, 6 CUDA-specific tests passed.
- PT-006 завершён и локально подтверждён: seven-class contracts/model/training/folds/checkpoint; separate competition config; manifest support for supervised air; PairedTransferPlan and post-fit target-only paired zero-shot inference/evaluator. Seven paired-transfer synthetic tests and three manifest-protocol tests добавлены. Пользователь исправил только два test regex expectations в commits 6ee66b1/bd6580b, затем подтвердил py_compile и полный результат **99/99 tests OK**, включая **7 CUDA tests**.
- Current class order is Pack::air, Pack::Analyte_1 … Pack::Analyte_6. checkpoint schema v2/architecture `mlp_3600_128_64_7_gelu`.
- Primary paired runner takes source sensor tensors/labels only during fit; same pair IDs map to target sensor TEST, opened only after training. The model never receives pair IDs or target labels. The evaluator scores after predictions using the class identity of the synchronized physical measurement.
- Old EXP-001–013, six-class configs, raw NPZ caches, src/preprocessing.py and local untracked reports remain unchanged. Do not add/delete or commit user artifacts.
- External compute services (VM/Kaggle/Colab) are allowed, but final train/inference must run locally offline.

P2.3 phase/sweep code sync published; user-confirmed full `tests\\torch_native` suite **241/241 OK (5.982 s)** and separate `py_compile` successful (20.12.2026); full-data P2.3 readiness differential audit subsequently completed across 6 021 accepted files and 2 876 paired manifest rows with zero file errors or normalization rejects. Aggregate impact: 1.5× 2 593 files / 1 443 pairs lost; 2× 680 / 646; 3× 24 / 23; 4× 16 / 16; 5× 13 / 13; 10× 1 / 1. See `docs/PT004D_GAP_POLICY_AUDIT_2026-12-20.md`. Gap threshold remains unselected; no feature cache/training.

СЛЕДУЮЩИЙ ПРИОРИТЕТ:
1. Exact-gap inspector CLI import-path bug fixed (`REPO_ROOT` is inserted into `sys.path` from `__file__`); subprocess test covers direct `--help` invocation from an external CWD. User confirmed full `tests\\torch_native` suite **245/245 OK (9.591 s)** and reran inspector: **24/24 affected files; 30 unique same-phase/Cycle gap events; policy counts 3×=30, 4×=20, 5×=17, 10×=5; 0 consistency mismatches, 0 file errors**. Relative bands: `(3×,4×]` 10; `(4×,5×]` 3; `(5×,10×]` 12; `>10×` 5. See `docs/PT004D_GAP_CASE_INSPECTION_2026-12-20.md`. Exact UTC/ms/source-line rows are still local and need inspection; no production cutoff has been selected.
2. Следующий анализ — изучить локальные строки `%TEMP%` exact-gap JSON/Markdown: точные UTC boundaries, gap ms, phase/Cycle, file and source line. Сопоставить затронутые pauses с acquisition/device protocol или organizer clarification; без этого не выбирать production cutoff.
3. Прочитать [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md) и закрывать/явно помечать UNKNOWN/PROVISIONAL решения без догадок. Phase contract: 3 phase groups, `cycle=1`, purge → analyte → air; config/guard выполнены, organizer semantics не подтверждена.
4. Не строить feature cache до закрытия policies: gap cutoff, compensation direction, interpolation domain, filter application/edge/short-series, monotonicity, sampling frequency/resampling, missing R/ADC, per-channel validity, duplicate Timestamp policy и UserLabel repair.
5. После утверждения policies — versioned raw→feature orchestrator/cache builder, limited end-to-end smoke, затем paired 7-class A→B/B→A baseline.
6. В 7-class evaluation: source-only fit; target features только после fit; target labels только в evaluator; результаты Pack × direction раздельно; pooled score не публиковать без confirmed aggregation rule.
7. Не менять `src/preprocessing.py`, старые NPZ/cache, EXP-001–013 и локальные untracked reports; не заявлять official preprocessing parity.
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
- Разрешить знак/порядок compensation и выполнить parity audit для нового PyTorch preprocessing; оригинальный notebook организаторы не предоставят.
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
