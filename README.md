# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon

Проект по переносу классификации между двумя экземплярами MOX-газовых сенсоров.

## Точка входа для нового чата или разработчика

Перед продолжением работы прочитайте:
1. [AGENTS.md](AGENTS.md) — обязательные правила работы с проектом и экспериментами.
2. [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — цель, архитектура, данные, протоколы, результаты и технические ограничения.
3. [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — актуальный статус и следующий приоритетный шаг.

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
- [ ] EXP-013 PyTorch source-only top-2 channel selection: runner, tests and protocol staged; compile/tests/smoke/full run pending.

### Последний результат EXP-011
Для `baseline_full` средняя cross-sensor Balanced Accuracy:

| Pack | A→B ExtraTrees | A→B SVC baseline | B→A ExtraTrees | B→A SVC baseline |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2606 | 0.1667 | 0.2360 | 0.2340 |
| Pack_2 | 0.2070 | 0.1639 | 0.1457 | 0.1639 |
| Pack_3 | 0.2659 | 0.1667 | 0.2473 | 0.1829 |
| Pack_4 | 0.1822 | 0.1624 | 0.1781 | 0.1761 |

ExtraTrees улучшил A→B на 12/12 outer folds; B→A неоднороден — 6 folds лучше, 6 хуже. LinearSVC оставлен вспомогательным из-за ConvergenceWarning. Ни одна модель не объявлена production baseline.

### Текущий этап — PyTorch-реализация под требования хакатона
Публичное описание организаторов формулирует задачу как перенос модели распознавания запахов с одного сенсора на другой с сохранением BACC и минимальной дополнительной калибровкой. EXP-011 — source-only, zero-extra-calibration reference; он полезен как контроль, но сам по себе ещё не реализует и не подтверждает метод адаптации.

Технические требования конкурсного задания и п. 6.2 Положения прямо указывают PyTorch и/или TensorFlow. Поэтому основную модель переносим на PyTorch; SVC/ExtraTrees из EXP-011 сохраняются только как исследовательские ориентиры. EXP-012 source-only MLP завершён, но качество cross-sensor transfer пока ограничено. Следующий узкий тест — EXP-013: PyTorch MLP с двумя source-TRAIN-selected физическими каналами на каждую температурную фазу; селекция заново выполняется внутри каждого inner fold. Протокол не использует target TRAIN и не меняет EXP-012 baseline. Параллельно необходимо сверить reconstructed preprocessing с исходным notebook организаторов. Остаётся закрыть следующие вопросы:
- допустимая информация/данные целевого сенсора и объём калибровки;
- официальный состав классов и сопоставление Pack/сенсоров;
- способ построения hidden test и точное агрегирование BACC;
- требуемый формат submission и ограничения на preprocessing/inference.

EXP-012 full run завершён: 12/12 folds, 48 metric rows, 96 tuning records, 0 errors на RTX 3060/CUDA. Средняя transfer BA: A→B 0.2124, B→A 0.2100; same-sensor controls: A→A 0.3326, B→B 0.3637. Перенос немного выше uniform reference 0.1667, но заметно уступает controls и имеет классовые провалы (особенно Analyte_4 в A→B и Analyte_2/4 в B→A). Pack_2 использовал фиксированный fallback без inner CV. Итог и сравнение с EXP-011 описаны в [EXP-012 review](experiments/exp012_pytorch_source_only.md#14-полный-12-fold-запуск-и-review-результатов-18122026).

Реконструированный `src/preprocessing.py` ещё не сверен с оригинальным `example_run.ipynb`/transform code. Официальный split/scoring и правила target-data также требуют уточнения. Поэтому текущие метрики остаются исследовательскими. Target adaptation пока не используем. Протокол следующего теста: [EXP-013](experiments/exp013_pytorch_source_top2.md). См. [официальные документы](docs/official/README.md), [статус проекта](docs/PROJECT_STATUS.md), [контекст](docs/PROJECT_CONTEXT.md) и [handoff](docs/CHATGPT_HANDOFF.md).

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
2. Не смешивать Analyte_1…Analyte_6 между разными Pack без подтверждения организаторов.
3. Считать пары exp150/151, exp161/165, exp167/168, exp171/172 предварительными до подтверждения.
4. Не считать реконструированный preprocessing официально валидированным без сравнения с notebook организаторов.
5. Не использовать paired-unlabeled target records или совместный A/B preprocessing в финальном решении без подтверждения правил и реального inference-сценария.

Официальные PDF находятся в корне репозитория; ссылки собраны в [docs/official/README.md](docs/official/README.md).
