# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon

Проект по переносу классификации между двумя экземплярами MOX-газовых сенсоров.

> **Главный приоритет разработки:** [docs/COMPETITION_MISSION.md](docs/COMPETITION_MISSION.md). Каждый разработчик и AI coding agent обязан прочитать его до начала работы. Документ фиксирует цель хакатона, семь классов, strict zero-shot protocol, ограничения, этапы P1–P6 и критерии готовности.

## Точка входа для нового чата или разработчика

Перед продолжением работы прочитайте:
1. [docs/COMPETITION_MISSION.md](docs/COMPETITION_MISSION.md) — обязательный главный контракт проекта и приоритет P1–P6.
2. [AGENTS.md](AGENTS.md) — обязательные правила работы с проектом и экспериментами.
2. [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — цель, архитектура, данные, протоколы, результаты и технические ограничения.
3. [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — актуальный статус и следующий приоритетный шаг.
4. [docs/WORK_PLAN_PYTORCH_ONLY.md](docs/WORK_PLAN_PYTORCH_ONLY.md) — единый план этапов, текущая задача и журнал выполненной работы.
5. [docs/CHATGPT_HANDOFF.md](docs/CHATGPT_HANDOFF.md) — подробный промт для нового чата и локальный handoff.
6. [docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md](docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md) — ответы вводной конференции: air как 7-й класс, paired zero-shot TEST и оценка обоих направлений.
7. [configs/competition_transfer_protocol.json](configs/competition_transfer_protocol.json) — отдельная конкурсная конфигурация; исторический baseline config не изменён.

## Цель

Разработать воспроизводимый метод предобработки и/или ML-модель, обученную на данных одного сенсора и применимую к парному аналогичному сенсору с минимальной потерей качества.

## Текущий статус — 18.12.2026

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

Текущий инженерный этап по главному mission — P1: интеграция grouped timestamp normalization с фазовой сегментацией. Пользователь сообщил PASS full-data grouped validation 6 021/6 021 файлов 19.12.2026; повторный аудит не запускать без конкретной причины. Далее — P2 end-to-end feature pipeline, P3 семиклассовая выборка, P4 семиклассовая PyTorch оценка, P5 финальный inference и P6 комплект сдачи. Подробности — в COMPETITION_MISSION.md.

Следующий этап после локальной проверки PT-006 — самостоятельная PyTorch-реконструкция preprocessing по письменному описанию. Организаторы сообщили, что example_run.ipynb/transform code не предоставляют. До устранения противоречия знака/порядка compensation parity не заявлять и новую конкурсную оценку не запускать.

Не менять `src/preprocessing.py`, старый feature cache и EXP-001–013; не использовать target TRAIN/labels/adaptation при fit; не объединять BA по четырём экспериментам до уточнения их определения и формулы агрегации. Сохранять PyTorch как основной train/inference path.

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

## Важные ограничения

1. Не загружать исходные CSV и локальные NPZ-файлы в GitHub.
2. Использовать 7 Pack-scoped классов в новом конкурсном pipeline: air, Analyte_1…Analyte_6; исторические EXP-001–013 остаются шестиклассовыми.
3. Считать пары exp150/151, exp161/165, exp167/168, exp171/172 предварительными до явного подтверждения конкретной карты.
4. Не считать torch-native preprocessing официально валидированным без parity audit; организаторы не предоставляют notebook, а compensation sign/order всё ещё неоднозначен.
5. Основной benchmark — strict zero-shot без target data при fit. Target TEST содержит синхронные пары с source TRAIN, но target sensor features открываются только после обучения. Unpaired target не входят в primary TEST.

Официальные PDF находятся в корне репозитория; ссылки собраны в [docs/official/README.md](docs/official/README.md).
