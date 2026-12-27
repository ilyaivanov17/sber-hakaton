# ГЛАВНЫЙ ПРИОРИТЕТ ПРОЕКТА — ОБЯЗАТЕЛЬНО ПРОЧИТАТЬ

Перед любой задачей AI agent обязан прочитать `docs/COMPETITION_MISSION.md`. Это обязательная основа проекта: семь Pack-scoped классов; strict zero-shot как главный reference benchmark; отдельно маркируемые разрешённые режимы target calibration/adaptation; защита от data leakage; этапы P1–P6 и критерии готовности.

Если текущая задача или старый handoff уводят от цели, остановиться, сверить официальный документ и mission. Не начинать новую диагностику, повторный аудит или model sweep без обоснования пользы для сдачи. В конце каждой задачи назвать этап P1–P6, фактические проверки и один следующий шаг.

# Инструкции для AI-ассистентов и разработчиков

Этот файл — обязательная точка входа для любого нового чата или AI-агента, работающего с репозиторием.

## С чего начинать

1. Прочитать этот файл.
2. Прочитать docs/PROJECT_CONTEXT.md — устойчивый технический контекст, структура, протоколы и ограничения.
3. Прочитать docs/PROJECT_STATUS.md — актуальный статус, последние результаты и следующие действия.
4. Прочитать docs/CHATGPT_HANDOFF.md — подробный рабочий промт, актуальную сводку и handoff для нового чата.
5. Read docs/WORK_PLAN_PYTORCH_ONLY.md as the only current phase plan. Read docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md before tests/experiments. Read the W0035 EXP-025 provenance erratum in docs/RESEARCH_WORKLOG.md, docs/EXP-025_RUN_BOUND_PREREGISTRATION_PROVENANCE_2026-12-27.md, docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md and experiments/exp028_source_oof_error_decomposition_preregistration.md. Read the organizer QA applicability document; distinguish general organizer answers from other teams questions/proposals. Continue only the current planned task and update status/checks/one next step at the end.
6. Verify current branch, HEAD, upstream and PR state before any Git operation. PR #5/#6/#7 are merged into main; latest main HEAD is a04df4714ea844e38de31f34a296ab8f4c67b1e7. Make future changes on a separate feature branch and publish through PR; never force-push or modify main directly. Before push/merge verify PR head/base, staged paths, tests and live remote refs.
7. Перед изменением кода изучить фактическую реализацию и тесты. Не предполагать, что README полностью совпадает с кодом.
8. **Current research hold (W0036, reviewed through W0046, 2026-12-27):** do not implement a new feature builder/model input, change preprocessing, rebuild caches, run tests for the candidate, train/infer, access Target, or start a new model/diagnostic run until the W0036 eight gates explicitly pass. W0045 selected one phase-residual MLP candidate for design only; no experiment number is assigned. W0044 supports the frozen PT-005 selector on accepted Source A windows. W0046 clarifies the organizer's qualitative Q40 scope (V-sweeps only; service/transition zones excluded), but the executable event mask and validation are not yet proven. The owner confirmed 1,025 paired Pack_3 IDs as the local working cohort: retain all 1,025 for a local Source-only comparison and do not call it the official 1,024-pair core. The exact official-core membership remains unresolved but is not a blocker to the local 1,025-ID cohort. The old shared-table low-temperature question reference is archive-only; the active answered MOX record contains no universal numeric low-temperature cutoff. Remaining gates include validated Q40 event masking, an independent authorized Target evaluation path for any final KPI claim, a complete preregistration with uncertainty/failure rules, and a measured per-fit compute budget; Q43/Q55/Q57 official score/calibration details remain open. Do not pool Pack-local Analyte suffixes or use the reused local Target holdout for repeated model selection. PR #8 remains open and unmerged; the W0045/W0046 follow-up is published as draft PR #9, stacked on the PR #8 branch (do not merge either automatically). Preserve all untracked artifacts; no broad staging, cleanup, force-push or direct main writes.

Если документы расходятся:
- фактический код и проверяемые выходные файлы определяют, что реализовано;
- официальные документы организаторов определяют требования хакатона;
- PROJECT_STATUS.md определяет актуальный статус экспериментов;
- при неразрешимом противоречии записать вопрос в документацию, не выбирать удобную трактовку молча.

## Рабочий язык и локальная среда

- Основной язык общения и документации — русский. Имена файлов, функций, моделей и метрик сохранять как в коде.
- Пользователь обычно работает на Windows из CMD. Давать готовые команды с префиксом py и Windows-разделителями путей.
- Известные локальные пути, сообщённые пользователем (могут измениться):
  - клон репозитория: C:\Users\User\Desktop\гит хакатон\sber-hakaton-git
  - датасет: C:\Users\User\Desktop\Датасеты для хакатона
- Не зашивать эти абсолютные пути в код или общие команды. Использовать аргумент --data-root и подставлять локальный путь только в пользовательскую команду запуска.

## Обязательные правила экспериментов

- Конкурсный class contract: 7 Pack-scoped classes в canonical order air, Analyte_1…Analyte_6. Исторические EXP-001–013 остаются шестиклассовыми и их метрики не переименовывать. Не смешивать одноимённые классы между Pack.
- Единица наблюдения — measurement/sample, а не отдельная строка временного ряда.
- Команды выбирают собственный reproducible split. Date LODO внутри Pack остаётся source-only inner-validation/diagnostic split. Для paired transfer TEST синхронный target sensor counterpart намеренно совпадает по sample_id с source TRAIN, но используется только отдельный sensor-specific file; это отдельный PairedTransferPlan, не disjoint FoldPlan.
- Все scaler, classifier и параметры адаптации обучаются только на TRAIN соответствующего fold.
- TEST используется только для оценки. Не настраивать гиперпараметры, preprocessing, пороги или правила выбора по итоговым TEST-метрикам и затем не выдавать ту же оценку за независимую.
- A→B и B→A — разные задачи; не объединять их в одно число без явного описания агрегации.
- A→A и B→B — диагностические same-sensor controls, не результаты переноса.
- Основная конкурсная ML-модель должна обучаться и выполнять inference на PyTorch или TensorFlow согласно технической среде задания и п. 6.2 Положения; проект выбирает PyTorch. sklearn estimators из старых экспериментов — только исторические исследовательские reference, не основная финальная модель без письменного исключения организаторов.
- Организаторы по Q21 разрешили общедоступные библиотеки, включая NumPy, SciPy и scikit-learn, для подготовки признаков, анализа и baseline-сравнений при условии локального выполнения на типовом ноутбуке. Текущий production classifier проекта остаётся PyTorch-моделью по выбранной архитектуре; использование sklearn estimator вместо основного PyTorch classifier требует отдельного архитектурного решения и документирования, но само по себе не запрещено ответом Q21.
- Основной reference benchmark проекта — strict zero-shot: fit модели, scaler и learned parameters только на source TRAIN; target labels и target features не используются при fit; paired target measurement используется только для оценки после source-only fit. Это наиболее ценный по эксплуатационной простоте режим по мнению организаторов. **Уточнение встречи 21.12.2026:** организаторы прямо подтвердили возможность использовать неразмеченные target data и описали few-shot calibration по небольшому количеству target files с известными аналитами; также формально допустима межсенсорная calibration function по другим Pack. Эти режимы разрешены как отдельные, явно маркированные варианты, но не должны называться strict zero-shot или смешиваться с его метриками. Для few-shot/cross-Pack заранее фиксировать калибровочные примеры и не использовать метки evaluation-части. Чем меньше калибровочных файлов/аналитов/синхронных пар, тем выше эксплуатационная ценность. Unpaired source records разрешены в source-only training; unpaired target records не входят в primary paired TEST.
- Совместный выбор температурного окна по A и B нельзя считать допустимым inference-алгоритмом, если при реальном применении доступен только один сенсор.
- Организаторы подтвердили, что example_run.ipynb и transform code предоставлять не планируют. Нынешний preprocessing — самостоятельная реконструкция по текстовому описанию; полная numerical parity с закрытым transform code не подтверждена. Следовать baseline: compensation=(p1+p3)/2−p2 (air−p2), interpolation — cubic по R с последующим G=1/R. Технический слайд содержит обратную физическую differential-ориентацию, но отсылает за знаком baseline к подробному pipeline description. Отдельно выяснить mapping UserLabel phases purge/analyte/air на физические p1/p2/p3.
- Пустые сенсорные каналы допустимы, если вещество не нанесено на все дорожки. Сохранять validity masks и не отбрасывать измерение только из-за пустого канала.
- Официальное Положение: Windows 10–11 или Ubuntu 22.04+, Python >=3.11, x64, RAM <=32 GB; обучение и проверка выполняются локально, внешние сервисы запрещены. Не использовать VM/Kaggle/Colab или облачные вычисления для конкурсного обучения/проверки.
- Допускаются PyTorch и/или TensorFlow, готовые модели с локальным inference. Обеспечивать повторное обучение с воспроизводимым результатом; сохранять seeds, configs и точные версии библиотек. Официальный PDF: `Положение_хакатона_Сколтех_Сбер_ценные_призы.pdf`.
- Проверять A→B и B→A раздельно в каждом Pack/domain. Пока не уточнены определения четырёх экспериментов и aggregation rule, не объединять результаты в один score. Экспериментальная exp-pair map остаётся provisional.

## Работа с файлами и Git

- Никогда не загружать исходные CSV, локальные NPZ-кэши и другие сырые измерения в GitHub.
- Feature cache хранится локально в data/processed/baseline_features/ и исключён через .gitignore.
- Перед git add выполнять git status --short. Не добавлять predictions.csv, большие диагностические таблицы или другие артефакты автоматически: сначала проверить размер и необходимость.
- В GitHub хранить воспроизводимый код, конфигурации, протоколы и агрегированные отчёты.
- После изменения Python-кода запускать py_compile для изменённых файлов и подходящие unit-тесты.
- После любого завершённого эксперимента обновлять PROJECT_STATUS.md, соответствующий experiment-документ и README при необходимости.
- Не говорить, что код протестирован, если запуск фактически не выполнялся. Чётко разделять: изменено, скомпилировано, unit-tested, smoke-tested, full-run.
- Не переписывать исходную историю экспериментов. Новые результаты добавлять отдельными файлами/папками с датой и параметрами.

## Test verification policy

Use the smallest valid test tier; do not run the full suite after documentation-only changes.

- Markdown/docs only: `git diff --check` and inspect the exact diff.
- One Python script: `py -m py_compile path\to\changed_script.py` plus directly affected focused tests or `py scripts\run_test_tiers.py --tier fast`.
- Preprocessing/segmentation/filter/mask/cache-reader changes: fast tier, then `py scripts\run_test_tiers.py --tier preprocessing`.
- Milestone/release/core-contract changes: full tier after focused checks, using `py scripts\run_test_tiers.py --tier full`.

For long Source operations, reuse verified PT-005 cache and its fingerprint; do not repeat full cache builds or EXP-025/026/027 without a material input/config/code/protocol change. Before a full experiment, run the preregistered smoke gate and use checkpoint/resume. Exact policy and evidence: `docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md`.

## Критерии хорошего следующего шага

Не запускать новые модели только ради перебора. Сначала сформулировать гипотезу, проверить качество входных данных/предобработки и определить метрику успеха. Изменения production preprocessing делать только после отдельного эксперимента с теми же folds и сопоставимым baseline.
