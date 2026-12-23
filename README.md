# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon

Проект по переносу классификации между двумя экземплярами MOX-газовых сенсоров.

> **Главный приоритет разработки:** [docs/COMPETITION_MISSION.md](docs/COMPETITION_MISSION.md). Каждый разработчик и AI coding agent обязан прочитать его до начала работы. Документ фиксирует цель хакатона, семь классов, приоритет strict zero-shot и отдельные разрешённые режимы калибровки, ограничения, этапы P1–P6 и критерии готовности.

## Актуальный статус — 22.12.2026

**Рабочая ветка:** `exp014-domain-shift`; **PR #3:** Draft в `main`, не слит. Опубликованы offline checkpoint inference и исследовательские модули M6–M12 с конфигурациями, tests и агрегированными M10/M11/M12 reports.

- M0 остаётся primary strict zero-shot production baseline; M6/M2/M3/UDA — отдельные non-strict варианты.
- M10 показывает повышение same-sensor separability, но не решает общий sensor transfer; M11 PDS и M12 ensemble не прошли production GO criteria.
- Production preprocessing, M0 weights, checkpoint inference default и P8 submission не менялись.
- Raw data, feature caches, checkpoints и sample-level predictions/audits остаются локальными и не публикуются.
- Подробности: [EXP-014 M9–M12 research summary](docs/EXP014_M9_M12_RESEARCH_SUMMARY.md), [Project status](docs/PROJECT_STATUS.md), [PR #3](https://github.com/ilyaivanov17/sber-hakaton/pull/3).
## Historical baseline status — 21.12.2026 (P4/P5)

**Кодовый baseline:** commit 333829e (P4 runtime/scripts/tests); **публикация P4/P5 отчётов:** commit 5115a4c; последующие изменения этой ветки — документационная синхронизация. **PR #1:** слит в main (`e5e8a88861810801e1fe29b648fc7a0901c2476b`); текущий main HEAD после добавления записи через Git LFS — `716e2e5f893e08665ad913712edcc39096898671`.
**Последний code commit:** 333829e (P4 runtime/scripts/tests); **последний P4/P5 report commit:** 5115a4c. Актуализация ответов организаторов находится в [PR #2](https://github.com/ilyaivanov17/sber-hakaton/pull/2) из ветки `docs/organizer-meeting-2026-12-21` и пока не слита.

- **P4 завершён:** полный 7-class source-domain CV (48 runs) и strict zero-shot transfer evaluation (32 runs), 0 errors. Агрегированные отчёты, метрики, confusion matrices и Pack_4 diagnosis опубликованы в Git.
- **P5 завершён:** соответствующая официальному минимуму среда Windows 11 x64 + Python 3.12.1 (torch 2.16.0+cpu, NumPy 2.5.5) проверена в clean venv; отдельная дополнительная диагностика также выполнена на Python 3.10.20, но эта версия ниже конкурсного минимума и не считается compliant. Clean evaluation и P4 совпали по метрикам и SHA-256 prediction/summary outputs.
- **Pack_4:** пять проверенных no-support records теряют общий температурный support на пересечении трёх фаз. Это подтверждённая особенность данных при no-extrapolation policy; preprocessing не ослаблялся.
- **Модель:** MLP — provisional default по source CV (mean BA 0.4318 против CNN 0.4023), но target transfer остаётся слабым (primary target mean BA около 0.2581); финальный победитель не объявлен.
- **Локально не коммитятся:** raw CSV/датасеты, feature caches, virtual environments, checkpoints и sample-level prediction CSV. В Git опубликованы code, tests, configs и агрегированные отчёты.
- **P6 продолжается:** ждём письменные уточнения по BA aggregation, A/B physical mapping и held-out/deferred protocol; timebase/gap и physical phase mapping также остаются инженерными вопросами.
- **Среда:** локальная разработка и проверки выполняются только в Windows. Официальное Положение: Windows 10–11 или Ubuntu 22.04+, Python >=3.11, x64, RAM до 32 GB; обучение и проверка локальные, внешние сервисы запрещены. Windows 11, Python 3.12.1 и x64 (AMD64) подтверждены артефактами P5. Пользователь подтвердил установленную RAM 32 GB — ровно в пределах официального лимита. Независимый аппаратный inventory ассистентом не выполнялся; пиковое потребление процесса отдельно не измерено. Ubuntu не тестировалась, но это не блокирует выбор разрешённой Windows-среды.

## Точка входа для нового чата или разработчика

Актуальные ответы встречи 21.12.2026: [единый реестр Q&A](docs/ORGANIZER_QA_REGISTER_2026-12-21.md), [заметки встречи](docs/ORGANIZER_MEETING_2026-12-21.md), [стартовый промт нового чата](docs/NEXT_CHAT_HANDOFF_2026-12-21.md).


Перед продолжением работы прочитайте:
1. [AGENTS.md](AGENTS.md) — обязательные правила работы с проектом.
2. [docs/COMPETITION_MISSION.md](docs/COMPETITION_MISSION.md) — цель, конкурсный протокол, режимы переноса и ограничения.
3. [docs/NEXT_CHAT_HANDOFF_2026-12-21.md](docs/NEXT_CHAT_HANDOFF_2026-12-21.md) — стартовый промт нового чата.
4. [docs/ORGANIZER_QA_REGISTER_2026-12-21.md](docs/ORGANIZER_QA_REGISTER_2026-12-21.md) — полный реестр ответов организаторов.
5. [docs/ORGANIZER_MEETING_2026-12-21.md](docs/ORGANIZER_MEETING_2026-12-21.md) — разбор менторской встречи.
6. [docs/ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md](docs/ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md) — открытые вопросы для следующего контакта.
7. [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — результаты экспериментов и текущие технические риски.
8. [docs/WORK_PLAN_PYTORCH_ONLY.md](docs/WORK_PLAN_PYTORCH_ONLY.md) — текущий план и очередность работ.
9. [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — устойчивый технический контекст.
10. [configs/competition_transfer_protocol.json](configs/competition_transfer_protocol.json) — конфигурация primary competition protocol.

## Цель

Разработать воспроизводимый метод предобработки и/или ML-модель, обученную на данных одного сенсора и применимую к парному аналогичному сенсору с минимальной потерей качества.

## Исторический обзор исследований до 18.12.2026

### Выполнено
- [x] Data inventory, strict A/B timestamp synchronization, metadata manifest и 12 date-blocked folds.
- [x] Reconstructed preprocessing и paired 36×100 feature cache для 2 439 eligible measurements.
- [x] EXP-001 baseline и same-sensor controls.
- [x] EXP-002–008: temperature calibration, trace, session, embargo, domain-shift и channel diagnostics.
- [x] EXP-009 train-only channel ablation и EXP-010 prediction-level error audit.
- [x] EXP-011 model development: 12/12 outer folds, 384 metric rows, 78 048 local predictions, 144 tuning rows, 0 fold errors; SVC baseline parity 48/48, max |ΔBA| = 0. Все агрегаты опубликованы в `reports/exp011_model_development_v2/`.
- [x] EXP-012 PyTorch source-only MLP: 12/12 outer folds, 48 metric rows, 96 tuning records, 0 errors на CUDA; 10/10 unit tests и py_compile пройдены.
- [x] EXP-013 PyTorch source-only top-2 channel selection: 12/12 outer folds, 48 metric rows, 80 tuning records, 0 fold errors; aggregates published. Top-2 не улучшил EXP-012 transfer BA (A→B 0.2110 против 0.2124; B→A 0.2078 против 0.2100).

### Последний результат EXP-011
Для `baseline_full` средняя cross-sensor Balanced Accuracy:

| Pack | A→B ExtraTrees | A→B SVC baseline | B→A ExtraTrees | B→A SVC baseline |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2606 | 0.1667 | 0.2360 | 0.2340 |
| Pack_2 | 0.2070 | 0.1639 | 0.1457 | 0.1639 |
| Pack_3 | 0.2659 | 0.1667 | 0.2473 | 0.1829 |
| Pack_4 | 0.1822 | 0.1624 | 0.1781 | 0.1761 |

ExtraTrees улучшил A→B на 12/12 outer folds; B→A неоднороден — 6 folds лучше, 6 хуже. LinearSVC оставлен вспомогательным из-за ConvergenceWarning. Ни одна модель не объявлена production baseline.

### Текущая конкурсная постановка — 7 классов и paired zero-shot transfer

EXP-012 и EXP-013 остаются историческими шестиклассовыми PyTorch experiments; EXP-013 top-2 не улучшил cross-sensor transfer относительно EXP-012 (A→B 0.2110 против 0.2124, B→A 0.2078 против 0.2100). Эти цифры нельзя напрямую считать конкурсной семиклассовой метрикой.

По ответам организаторов от 18.12.2026 конкурсная задача включает 7 Pack-scoped классов: air + Analyte_1…Analyte_6. Основной сценарий — strict zero-shot: обучение только на source sensor, тест — синхронные target sensor измерения, парные с source TRAIN, но загружаемые в модель только после завершения fit. Проверяются отдельно A→B и B→A по каждому Pack/domain. Непарные target измерения исключаются; непарные source можно проверить отдельным вариантом.

Ветка `exp011-model-development` содержит PT-006: новый 7-class contract, checkpoint schema v2, отдельную competition config, manifest generator с настраиваемой семантикой air и synthetic paired zero-shot runner. Последние результаты локальной проверки PT-006 и grouped normalization нужно сверять с локальным worktree и handoff: часть результатов от 19.12.2026 сообщена пользователем, но на момент этой GitHub revision ещё не была подтверждена как опубликованная в удалённой ветке. Не считать отсутствие локальных изменений в GitHub доказательством, что задача не выполнена.

P1/P2 grouped preprocessing and phase segmentation, P3 seven-class manifests, P4 full 7-class evaluation and P5 Windows clean-venv reproducibility are complete and published. **Текущий этап — P6:** закрыть scoring/held-out protocol, документировать физическое соответствие experiment→sensor A/B, подтвердить лимит RAM и подготовить воспроизводимый локальный submission package. До письменного уточнения BA₁/BA₂ и deferred/hidden test protocol не рассчитывать официальный aggregate score. Primary остаётся strict zero-shot; target adaptation не использовать. Preprocessing сохраняется как versioned provisional reconstruction без заявления numerical parity с закрытым organizer transform code.

Не переписывать исторические EXP-001–013; не менять raw data/cache без отдельного основания; не использовать target TRAIN/labels/adaptation при fit. Сохранять PyTorch как основной train/inference path. Подробности и единственный следующий шаг — в `docs/WORK_PLAN_PYTORCH_ONLY.md` и `docs/COMPETITION_MISSION.md`.

Подробные рабочие правила для нового чата: [AGENTS.md](AGENTS.md), [PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md), [PROJECT_STATUS.md](docs/PROJECT_STATUS.md), [CHATGPT_HANDOFF.md](docs/CHATGPT_HANDOFF.md).

## Структура

- docs/ — документация проекта и официальные документы;
- experiments/ — гипотезы и протоколы;
- configs/ — конфигурации split/preprocessing/model;
- src/ — повторно используемый preprocessing;
- scripts/ — CLI для данных, диагностики и экспериментов;
- tests/ — синтетические unit/regression tests;
- reports/ — агрегированные результаты;
- data/ — только инструкции; raw data и feature cache локальные, исключены из Git.

## Локальный запуск

Из Windows CMD в корне репозитория:

~~~bat
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
~~~

Команды экспериментов и ограничения см. в [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) и [scripts/README.md](scripts/README.md).

## 7-class competition pipeline (20.12.2026)

Актуальный воспроизводимый путь для 7 классов и strict zero-shot transfer A→B / B→A. Требуется Python >= 3.11 по официальному Положению; финальный pipeline использует только PyTorch, NumPy и стандартную библиотеку, без CUDA-зависимости (CPU-only запуск проверен). Соответствующая требованиям clean-venv проверка: Windows 11 x64, Python 3.12.1 + torch 2.16.0+cpu + NumPy 2.5.5; P4 reference env: Python 3.12.1 + torch 2.16.0+cu135 + NumPy 2.5.5 (CPU execution). Python 3.10.20 + torch 2.14.1+cpu + NumPy 2.2.6 прошёл дополнительную диагностику, но ниже официального минимума и не является конкурсной средой. Ubuntu/Linux не тестировались.

Установка минимальных зависимостей:

~~~bat
py -m pip install -r requirements-competition.txt
~~~

Подготовка локального feature cache из исходных CSV (кэш исключён из Git; подставить свой `--data-root`):

~~~bat
py scripts\build_torch_cache.py --data-root "<DATASET_ROOT>" --manifest reports\competition_transfer_7class\measurement_manifest.csv --config configs\pt004_provisional_pipeline.json --out data\processed\pt004_7class_primary_20261220 --eligible-only
~~~

Оценка: source-domain date-blocked CV + strict zero-shot target TEST для MLP и compact 1D CNN, отдельно по каждому Pack и направлению:

~~~bat
py scripts\run_7class_transfer_eval.py --cache-root data\processed\pt004_7class_primary_20261220 --out reports\competition_transfer_7class_eval_20261220 --mode both --models mlp cnn
~~~

Существующий непустой `--out` не перезаписывается; для повторного запуска выберите новый путь.

В текущем локальном прогоне cache собирался четырьмя параллельными per-Pack запусками из тех же строк manifest (`--eligible-only`, тот же config); эквивалентная команда оценки по per-Pack кэшам:

~~~bat
py scripts\run_7class_transfer_eval.py --cache-root "data\processed\pt004_7class_{pack}_20261220" --out reports\competition_transfer_7class_eval_20261220 --mode both --models mlp cnn
~~~

Основные P4/P5 отчёты и метрики опубликованы в Git; локальными остаются feature caches, raw data, virtual environments, checkpoints и sample-level prediction CSV.

### Результаты (20.12.2026)

- **Cohort:** 2 717 paired target rows (Pack_1 793, Pack_2 415, Pack_3 1 024, Pack_4 485), все 7 классов в каждом Pack; counts — в `cohort_counts.json`. Pack_4: 149 paired записей `no_feature_support`; source-only вариант может использовать 497 A и 617 B eligible source-записей.
- **Source-domain LODO CV (48 runs, 0 errors):** MLP mean BA **0.432** vs CNN **0.402** по 8 Pack×sensor контекстам; MLP выше в 6/8. Pack_4 coverage ниже (A test 50/75, B 68/75); в Pack_4 source CV CNN немного выше.
- **Strict zero-shot target TEST (32 runs, 0 errors; без target adaptation):**

| Pack | A→B MLP primary | B→A MLP primary | A→B MLP source-only | B→A MLP source-only |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2947 | 0.3323 | 0.2947 | 0.3323 |
| Pack_2 | 0.3177 | 0.1429 | 0.3177 | 0.1429 |
| Pack_3 | 0.2738 | 0.3355 | 0.3131 | 0.3355 |
| Pack_4 | 0.1877 | 0.1805 | 0.2250 | 0.1751 |

- **Выбор модели:** MLP выбран predeclared кандидатом по source-domain CV; CNN сравнение и все per-class recall/confusion matrices — в `report.md`. CNN дал более высокий BA в Pack_1 A→B (0.378) и Pack_4 A→B (0.234), но был менее стабилен (Pack_3 A→B source-only 0.145 при том же source-only протоколе) и ниже по source CV. MLP primary_paired — основной строгий результат; source-only MLP — отдельно маркированный вариант с небольшим улучшением Pack_3/Pack_4 A→B и без изменения Pack_1–2. Официальная агрегация по четырём Pack не выполнялась.
Для опубликованной оценки использован фиксированный seed 42; seed, версии Python/PyTorch/NumPy, platform, device и гиперпараметры сохранены в `run_config.json` и run metadata. Агрегированные P4/P5 артефакты опубликованы; локальные cache и sample-level prediction CSV не коммитятся.
- **Проверки:** `py_compile` изменённых source/script/test файлов — exit 0; полный `tests\torch_native` — **276/276 OK (47.451 s)**; evaluation 80 runs (48 CV + 32 transfer) — 0 errors.

### Windows clean-venv проверка и Linux-статус (P5, 20.12.2026)

Официальное Положение хакатона (PDF в корне репозитория) задаёт Windows 10–11 или Ubuntu 22.04+, Python >=3.11, x64, RAM до 32 GB; обучение/проверка локальные, внешние сервисы запрещены. Это требование имеет приоритет над более ранним ответом Q17 (Ubuntu 24/26, Python >=3.10). Все фактические локальные проверки проекта выполнены в Windows; Linux runtime не проверялся.

- Windows 11 10.0.22631, 20 logical CPUs; все P5-проверки — CPU, GPU не использовался. Соответствующая конкурсному минимуму clean venv: Python 3.12.1 + torch 2.16.0+cpu + NumPy 2.5.5 (cuda_available=False). Дополнительный диагностический venv: Python 3.10.20 + torch 2.14.1+cpu + NumPy 2.2.6 (cuda_available=False); Python 3.10 не соответствует минимальному требованию. x64 подтверждается `64 bit (AMD64)` в run_config. Установленная RAM — 32 GB по подтверждению пользователя; peak working set полного train/evaluation run отдельно не измерен.
- Tests: clean 3.12 CPU — 276 discovered, 266 executed (10 CUDA-only skipped), 21.279 s, OK; clean 3.10 CPU — 276 total, 10 skipped, 19.087 s, OK; P4 reference env — 276/276, 47.451 s. Ошибок 0; пропущены только `@skipUnless(torch.cuda.is_available())` тесты.
- Clean full evaluation из `%TEMP%` с абсолютными путями: 48 CV + 32 transfer runs, 0 errors; все метрики/confusion matrices/prediction outputs совпали с P4 (SHA-256 идентичны). Pack_4 diagnosis: 12 записей, 0 различий с P4. Fresh cache smoke из raw: fingerprint `41179fae…`, gap cutoffs 1000/500. Подробности — `reports\p5_windows_clean_venv_verification_20261220.json` и `reports\p5_eval_clean_venv_20261220\`.
- **Linux фактически не тестировался.** Статический аудит: pathlib/PurePosixPath, explicit UTF-8, нет OS-specific вызовов и абсолютных путей, CUDA не требуется. Непроверенные риски: Linux runtime/wheels, default pip torch может установить CUDA-wheel, Windows-oriented команды README, case sensitivity, UTF-8 BOM/CRLF; Python 3.10 проверен только на Windows, но не соответствует минимальному конкурсному требованию Python >=3.11. Подробный P5/P6 отчёт — в [PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

### P6 — открытые вопросы и выбор модели

MLP остаётся **predeclared provisional default** по source-domain CV (mean BA 0.432 vs CNN 0.402; 6/8 контекстов), но **не объявляется окончательным победителем**: target-сравнение смешанное (диагностический mean 0.2581 vs 0.2541; MLP лучше в 5/8 primary contexts; CNN ниже MAD, но нестабилен в source-only Pack_3 A→B = 0.145). Выбор по target был бы test-set selection; target adaptation/calibration/pseudo-labeling не использовались. Новых экспериментов в P5/P6 не запускалось.

**Открыто/не подтверждено:** формула агрегации BA₁/BA₂ и веса сценариев (Q11/Q15 без ответа); явное соответствие experiment IDs физическим сенсорам A/B; детали формирования source held-out/deferred/hidden test (Q15 без ответа); production Timestamp cadence/gap boundary; mapping UserLabel→physical p1/p2/p3 и repeated/multi-Cycle. По target adaptation организаторы обозначили приоритет strict zero-shot, но не дали исчерпывающий формальный список разрешённых методов. До уточнений официальный aggregate score не рассчитывается, target-side fit/calibration не используется.

### Checkpoint saving и offline inference (21.12.2026)

`run_7class_transfer_eval.py` поддерживает опциональное сохранение transfer-моделей (MLP и CNN), normalizer и метаданных в локальный `.pt` + `checkpoint_manifest.json`; для этого добавьте `--save-checkpoints <LOCAL_DIR>` (например, `data\processed\p4_transfer_checkpoints_20261221`). Checkpoint содержит Pack, source sensor, canonical class order, preprocessing version, training config/history, нормализатор и веса; target labels и target features в checkpoint не попадают. Checkpoints и predictions остаются локальными и не коммитятся.

Инференс без повторного обучения (загрузка checkpoint, проверка identity/preprocessing version, нормализация и predict):

~~~bat
py scripts\predict_7class_checkpoint.py --checkpoint-manifest data\processed\p4_transfer_checkpoints_20261221\checkpoint_manifest.json --run-id Pack_1_A_to_B_primary_paired_mask_aware_mlp_7000_128_64_7_gelu --config configs\pt004_provisional_pipeline.json --csv "<RAW_CSV>" --measurement-sensor B --out reports\local_predictions.csv
~~~

Для одного файла можно вместо manifest передать `--checkpoint <path>.pt`. Для инференса по кэшированным признакам передавайте в `--cache-dir` каталог, непосредственно содержащий `sensor_feature_manifest.csv`; по умолчанию CLI выбирает все записи указанного Pack и target sensor, а не только paired TEST. Чтобы ограничить инференс заранее заданной когортой (например, конкретным TEST-набором), передайте `--sample-ids-file` со списком `sample_id` по одному на строку; этот список не интерпретируется автоматически как TEST. Raw input проходит тот же `build_feature_sample_from_csv` и требует ожидаемых pipeline фазовых/цикловых аннотаций, включая `UserLabel`; отсутствующие аннотации не угадываются и не восстанавливаются. Записи со status `no_feature_support`/technical failure не получают prediction и явно отмечаются в выходном CSV. Скрипт не читает target labels, не выполняет fit/calibration/adaptation и поддерживает MLP/CNN checkpoints. Выходной CSV содержит `sample_id`, `input_file`, `pack`, `source_sensor`, `measurement_sensor`, `model_architecture`, `preprocessing_version`, `status`, `predicted_class`, `predicted_index`, `diagnostic_detail`.

### EXP-014: диагностика domain shift и эксперименты (21.12.2026)

Исследование на ветке `exp014-domain-shift` (от `a8d5fc0`); production preprocessing/model/inference не менялись; все артефакты — в [reports/exp014_domain_shift_research_20261221/](reports/exp014_domain_shift_research_20261221/README.md).

- **Причины:** сильный class-specific domain shift; `air` сенсорно-стабилен (mean |SMD| 0.96, recall 0.81), analytes сдвигаются сильнее (|SMD| 1.25–1.92, recall 0.06–0.28); активны только R1/R2/R11/R12 (Pack_1 A также R16/R17); class separability (heating R1/R2) падает в Pack_2 B и Pack_4; support Pack_4 — 1.6–1.7% M_feature и 2.4% common temperature support.
- **Strict zero-shot:** 3-seed primary mean BA MLP 0.2555 / CNN 0.2421; лучшего универсального strict-улучшения не найдено. Per-sample transforms, clipping, ensembles и source-only не дали устойчивого выигрыша; MLP остаётся provisional default, окончательный выбор не сделан.
- **Отдельный не-strict режим:** unsupervised target-batch zscore даёт CNN primary mean BA 0.2958 (+5.37 pp, 7/8 контекстов) и source-only CNN 0.3011 (+6.56 pp, 7/8), но ухудшает Pack_2 A→B и требует unlabeled target batch + разрешения организаторов; со strict zero-shot не смешивать.
- Полный отчёт, команды, ограничения и следующие шаги: [final_recommendations.md](reports/exp014_domain_shift_research_20261221/final_recommendations.md), [failure_analysis_report.md](reports/exp014_domain_shift_research_20261221/failure_analysis_report.md), [domain_shift_report.md](reports/exp014_domain_shift_research_20261221/domain_shift_analysis/domain_shift_report.md).

### P7: root-cause Pack_2 B/Pack_4 и M0–M5 (21.12.2026)

Отдельный отчёт: [reports/p7_root_cause_adaptation_20261221/](reports/p7_root_cause_adaptation_20261221/README.md). Ответы организаторов (адаптация разрешена в отдельных режимах; M0 strict — основной reference; M1–M5 — отдельные режимы) и P7-протокол — в remote-ветке `docs/p7-source-of-truth-2026-12-21`.

- **P7-A:** 1 800 raw-файлов Pack_2/Pack_4: порядок фаз purge→analyte→air во всех файлах; дубликаты Timestamp в Pack_2 ~49.9% (production dedup keep_first); R11/R12 missing Pack_2 B ~70% vs A 32–37%, Pack_4 100%; R1/R2 выше ADC: Pack_2 B ~9–11%, Pack_4 3–12%; сырая phase-compensated heating separability Pack_2 A .29/.32 vs B .07/.07 (совпадает с cache); для Pack_4 raw/cache расходятся — причина physical vs preprocessing/alignment не разделена; петли ~295–300 °C подтверждены как trace-феномен, физическая причина неизвестна (Q28/40).
- **P7-B:** тот же cohort 758/380/989/450; M0 strict mean BA MLP .2553/CNN .2419; M2 (target-batch z-score, не strict) .2860/.2947; M4 multi-analyte K=2–3 — knee (MLP source-only .2957–.2970); M3 one-analyte `Analyte_1` K=3–5 ~.279–.284; M1 cross-Pack affine провалился (~.12–.13); M5 pair-affine не upper bound (.264–.270). Pack_2 A→B под M2 деградирует (air recall MLP .941→.176, CNN .794→.029) — там применять только M0. Полный протокол/таблицы: [adaptation_modes_report.md](reports/p7_root_cause_adaptation_20261221/adaptation_modes_report.md), [final_recommendations.md](reports/p7_root_cause_adaptation_20261221/final_recommendations.md).

**P7 follow-up (21.12.2026):** единый CPU inference entrypoint `scripts/predict_7class_checkpoint.py --mode M0|M2|M3` (+ notebook `notebooks/p7_inference_modes.ipynb`); ADC `exclude_points` vs `clip` ablation (Pack_2/Pack_4) и raw→cache consistency test. Отчёты и артефакты — [reports/p7_followup_adc_inference_20261221/](reports/p7_followup_adc_inference_20261221/README.md). ADC exclude не дал устойчивого BA-выигрыша и снизил support Pack_2 на ~18–23%; production config не менялся. Raw→cache rebuild exact 112/112; расхождение raw/cache eta² объясняется разной агрегацией (unaligned all-row vs selected-sweep masked grid), а не каналами/фазами/сеткой/масками.

**P8 Competition Submission (21.12.2026):** пакет [submission/](submission/README.md): финальный notebook `submission/P8_SUBMISSION.ipynb` (M0 default; M2/M3 явные опции; optional training или existing checkpoint → raw files → transfer → predictions CSV + metadata), Windows CMD wrappers, `SUBMISSION_READINESS_REPORT.md` и verification logs. Production preprocessing/ADC/model/inference не менялись; commit/push не выполнялись.

## Важные ограничения

1. Не загружать исходные CSV и локальные NPZ-файлы в GitHub.
2. Использовать 7 Pack-scoped классов в новом конкурсном pipeline: air, Analyte_1…Analyte_6; исторические EXP-001–013 остаются шестиклассовыми.
3. Считать подтверждёнными пары Pack_1 exp150/151, Pack_2 exp161/165, Pack_3 exp167/168, Pack_4 exp171/172 (ответ организаторов Q14). Отдельное соответствие каждого experiment физическому обозначению sensor A/B остаётся не подтверждено.
4. Не считать torch-native preprocessing официально численно эквивалентным закрытой реализации: notebook/transform code не предоставляются. Baseline compensation air−p2 и interpolation cubic R(T) → G=1/R подтверждены письменным описанием; открыты exact implementation parity, timebase/gap и phase-to-physical-p mapping.
5. Основной benchmark — strict zero-shot без target data при fit. Target TEST содержит синхронные пары с source TRAIN, но target sensor features открываются только после обучения. Unpaired target не входят в primary TEST.

Официальные PDF находятся в корне репозитория; ссылки собраны в [docs/official/README.md](docs/official/README.md).
