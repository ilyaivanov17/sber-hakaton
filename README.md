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

- [x] Инвентаризация исходных CSV: 6 021 файл, около 19,1 млн строк.
- [x] Предварительное сопоставление пар измерений внутри четырёх пакетов.
- [x] Строгая one-to-one проверка синхронизации: 2 876 кандидатных пар, 0 ошибок.
- [x] Manifest и 12 date-blocked folds с отдельными классами внутри каждого Pack.
- [x] Реконструкция preprocessing по техническому Markdown и синтетические тесты.
- [x] Построение признаков для 2 439 CV-eligible пар: 2 439 успешно, 0 ошибок.
- [x] EXP-001 SVC baseline и same-sensor controls: 96 строк метрик, 19 512 predictions, 0 fold errors.
- [x] Диагностика feature shift, validity masks, температурных диапазонов и выбора heating/cooling интервалов.
- [x] Полный EXP-002 temperature-calibrated classification: 2 439 measurements, 12/12 folds, 144 metric rows, 29 268 predictions, 0 errors.
- [x] Полный joint-direction diagnostics: 571 пар, 51 390 candidate rows, 0 pair-level errors.
- [x] EXP-003 Pack_4 native temperature traces: 535 пар, 9 630 pair rows, 176 195 runs, 0 errors.
- [x] EXP-004A/EXP-004B: два полных варианта признаков и оценки SVC на тех же 12 folds; по 2 439 пар, по 96 строк метрик, 0 fold errors.
- [ ] EXP-005: аудит фактических Timestamp, временных групп и пересечения с date folds; скрипт и тесты добавлены, полный локальный запуск ожидается.

### Главный нерешённый результат

Cross-sensor классификация пока не продемонстрирована: SVC BA близка к 0,1667 для шести классов. Same-sensor controls существенно выше в Pack_1–3, особенно Pack_3 B→B (0.5512). Простая affine/isotonic температурная калибровка не дала устойчивого выигрыша в классификации.

EXP-003 подтвердил низкий температурный overlap Pack_4 даже при выборе runs на полном независимом потоке каждого сенсора; дальнейший перебор longest/max-span не даёт существенного улучшения. EXP-004 завершён: ни абсолютный новый selector, ни relative temperature не дали устойчивого общего улучшения cross-sensor. Следующий этап — EXP-005: аудит реальных Timestamp-интервалов и чувствительности date folds к непрерывным временным группам. Baseline не менять. Официальный preprocessing, физическая карта пар A/B, семантика меток и inference/paired-data rules всё ещё требуют подтверждения.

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
