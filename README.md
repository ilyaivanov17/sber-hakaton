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

### Выполнено (актуально на 18.12.2026)

- [x] Data inventory, strict A/B timestamp synchronization, metadata manifest и 12 date-blocked folds.
- [x] Reconstructed preprocessing, paired 36×100 feature cache для 2 439 eligible measurements.
- [x] EXP-001 baseline и same-sensor controls.
- [x] EXP-002 temperature-calibrated classifier; устойчивого общего выигрыша нет.
- [x] EXP-003 Pack_4 native temperature traces.
- [x] EXP-004 absolute/relative temperature feature diagnostics; общего улучшения нет.
- [x] EXP-005 acquisition-time integrity audit.
- [x] EXP-006 temporal embargo sensitivity; embargo 30/60 min не объяснил низкий cross-sensor BA.
- [x] EXP-007 mask-aware domain-shift audit.
- [x] EXP-008 channel informativeness audit.
- [x] EXP-009 train-only channel ablation: 12 folds, 288 metric rows, 58 536 predictions, 0 errors; baseline parity exact.

### Текущий этап — EXP-011

EXP-010 завершён: 58 536 OOF predictions, 288 prediction groups, 879 integrity checks без ошибок; все 288 Balanced Accuracy совпали с пересчётом из predictions (max |ΔBA| = 0). Агрегированные отчёты опубликованы в reports/exp010_prediction_error_audit/.

Подготовлен EXP-011 date-aware model development: сравнение baseline SVC RBF, tuned RBF-SVC, LinearSVC и ExtraTrees на тех же внешних date-blocked folds. Внутренний подбор и train_top2 selection ограничены outer TRAIN; код, tests и protocol добавлены. Локальная проверка и запуск пока ожидаются. См. [protocol](experiments/exp011_model_development.md).

### Главный нерешённый результат

Cross-sensor классификация остаётся слабой: средние SVC Balanced Accuracy для A→B/B→A близки к случайному ориентиру 0,1667 для шести классов. EXP-009 показал среднее улучшение train_top2 в 6 из 8 Pack × direction комбинаций, но fold-level результаты смешанные, same-sensor controls часто ухудшились, а pooled OOF review указывает на перераспределение ошибок между классами. До sample-level EXP-010 review это не подтверждённое улучшение классификации.

README содержит историческую сводку и раньше отмечал EXP-005 незавершённым; этот milestone block синхронизирован с более поздними PROJECT_STATUS/PROJECT_CONTEXT и протоколами. Официальные требования хакатона этим изменением не интерпретируются и не дополняются.
 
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
