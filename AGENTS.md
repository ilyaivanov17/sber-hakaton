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
5. Прочитать `docs/WORK_PLAN_PYTORCH_ONLY.md` — единственный актуальный план этапов и журнал инженерной миграции. Для ответов организаторов прочитать `docs/ORGANIZER_QA_REGISTER_2026-12-21.md`, `docs/ORGANIZER_MEETING_2026-12-21.md` и последнюю `docs/ORGANIZER_MEETING_2026-12-25.md`; они дополняют и уточняют исторический `docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md`. Обязательный технический разбор новых ограничений Q58/Q40 — `docs/AUDIT_Q58_Q40_2026-12-25.md`. Открытые вопросы — в `docs/ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md`. Продолжать только указанную в плане текущую задачу; в конце каждой рабочей сессии обновлять статус, проверки и следующий шаг.
6. Проверить актуальную рабочую ветку, HEAD, upstream и PR. Текущая интеграционная ветка — fix/audit-corrections-20261224; W0027 worktree includes the four latest commits from origin/main (including Target-label access isolation). Работать в feature branch. Не делать прямые изменения/force-push в main: публикация — только через owner-authorized PR. Перед push/merge сверить PR head/base, staged paths, tests and current remote refs. Не считать старые сообщения чата более актуальными, чем файлы репозитория.
7. Перед изменением кода изучить фактическую реализацию и тесты. Не предполагать, что README полностью совпадает с кодом.
8. **Current hard stop (W0027, 25.12.2026):** do not implement/train M23 or start M24+ pooled experiments until (a) organizers provide Pack × local Analyte label → actual chemical substance mapping (Q58; current M13/M22 pooled path strips Pack scope), and (b) organizers clarify Q40 permitted V-cycle/service-zone boundaries and UserLabel-to-physical-cycle mapping. The old PT-004 Pack_4 audit found 0/3,811 selected phase pairs in a broad diagnostic full-V envelope. PT-005 is a distinct pipeline/version and is not automatically a Q40 PASS. Do not patch preprocessing ad hoc. Read docs/AUDIT_Q58_Q40_2026-12-25.md §§6–7 and worklog W0027 first. Preserve M23 preregistration unchanged. No Target inference without separate authorization. After EXP-026, the next task is read-only review of existing EXP-026 aggregate diagnostics; do not rerun EXP-025/026 or rebuild the audited PT-005 cache.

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

## Минимальная проверка после изменений

~~~bat
py -m unittest discover -s tests -v
py -m py_compile src\preprocessing.py
git status --short
~~~

Для каждого изменённого скрипта добавить его py_compile-команду. Перед полным запуском тяжёлого эксперимента сначала выполнить smoke-test, если протокол эксперимента это предусматривает.

## Критерии хорошего следующего шага

Не запускать новые модели только ради перебора. Сначала сформулировать гипотезу, проверить качество входных данных/предобработки и определить метрику успеха. Изменения production preprocessing делать только после отдельного эксперимента с теми же folds и сопоставимым baseline.
