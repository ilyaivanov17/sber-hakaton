# MOX Gas Sensor Transfer — Skoltech × Sber Hackathon

Проект по переносу классификации между двумя экземплярами MOX-газовых сенсоров.

## Точка входа для нового чата или разработчика

Перед продолжением работы прочитайте:
1. [AGENTS.md](AGENTS.md) — обязательные правила работы с проектом и экспериментами.
2. [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — цель, архитектура, данные, протоколы, результаты и технические ограничения.
3. [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — актуальный статус и следующий приоритетный шаг.
4. [docs/WORK_PLAN_PYTORCH_ONLY.md](docs/WORK_PLAN_PYTORCH_ONLY.md) — единый план этапов, текущая задача и журнал выполненной работы.
5. [docs/CHATGPT_HANDOFF.md](docs/CHATGPT_HANDOFF.md) — подробный промт для нового чата и локальный handoff.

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

### Текущий этап — preprocessing parity и подтверждение правил

EXP-012 и EXP-013 завершены как source-only PyTorch baseline/ablation. EXP-013 top-2 не улучшил cross-sensor transfer относительно EXP-012; средние BA по 12 folds: A→B 0.2110 против 0.2124, B→A 0.2078 против 0.2100. Same-sensor controls EXP-013: A→A 0.3290, B→B 0.3594. Отбор каналов на всех 24 final source-model runs дал cooling R1/R2 и heating R1/R2. Полный review: [EXP-013](experiments/exp013_pytorch_source_top2.md) и [PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

Следующий приоритет — получить и сверить оригинальный example_run.ipynb/transform code организаторов с реконструированным src/preprocessing.py, а также закрыть вопросы об официальном split/scoring, class mapping, target-data policy и условиях inference. Локальный поиск исходного notebook по уже проверенным пользовательским папкам и тематическим архивам завершён; не повторять тот же поиск без новых указаний. Использовать [список вопросов организаторам](docs/official/ORGANIZER_QUESTIONS_2026-12-18.md) и [compliance audit](docs/official/COMPLIANCE_AUDIT_2026-12-18.md).

До получения подтверждений:
- reconstructed preprocessing не называть официальным parity;
- не менять src/preprocessing.py и baseline feature cache;
- не использовать target TRAIN, paired-unlabeled target records, target labels или target adaptation;
- не запускать широкий model/hyperparameter sweep и не выбирать по outer TEST;
- сохранять PyTorch как основной train/inference path; sklearn результаты EXP-001/011 — только исторические research references.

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
2. Не смешивать Analyte_1…Analyte_6 между разными Pack без подтверждения организаторов.
3. Считать пары exp150/151, exp161/165, exp167/168, exp171/172 предварительными до подтверждения.
4. Не считать реконструированный preprocessing официально валидированным без сравнения с notebook организаторов.
5. Не использовать paired-unlabeled target records или совместный A/B preprocessing в финальном решении без подтверждения правил и реального inference-сценария.

Официальные PDF находятся в корне репозитория; ссылки собраны в [docs/official/README.md](docs/official/README.md).
