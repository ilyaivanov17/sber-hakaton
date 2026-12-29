# W0081 — аудит готовности Source-only preregistration

**Дата:** 28.12.2026  
**Статус:** DOCUMENT REVIEW COMPLETE; PREREGISTRATION NOT FROZEN; SOURCE EXECUTION NOT AUTHORIZED.  
**Источники:** W0052 preregistration draft, W0058 consistency review, W0060 confirmed-vs-unknown register, W0061 freeze checklist, W0062 static audit, W0078 report и текущий MASTER_PROJECT_CHECKLIST. Raw data, cache, labels, predictions, checkpoints и Target artifacts не открывались.

## 1. Что уже определено в проектном дизайне

- Один кандидат: существующий W0047 Phase-Residual MLP; один matched control: неизменённый PT-005 compensated-feature path.
- Pack-local ontology; семь классов в каждом Pack; cross-Pack pooling `Analyte_i` запрещён без официального chemical crosswalk.
- A→B и B→A рассматриваются отдельно.
- EXP-025 fold template: 12 Pack/date outer folds (P1=3, P2=2, P3=4, P4=3), но повторное использование допустимо только после сверки с окончательным Q40 cohort.
- Восемь reporting contexts: 4 Packs × 2 directions.
- Три seed предусмотрены дизайном, но freeze checklist требует записать точные значения до запуска.
- Candidate/control должны использовать одни и те же cohort IDs, raw observations, Q40 masks, folds, directions, class order и seeds.
- Source normalizer и все trainable parameters — только Source TRAIN.
- Outer TEST не участвует в preprocessing fit, normalization, early stopping или model selection.
- Draft GO/NO-GO thresholds: +0.03 equal-weight mean BACC, улучшение минимум в 6/8 contexts, не хуже −0.03 ни в одном context. Это внутренние research thresholds, не organizer pass criteria.

## 2. Что не позволяет заморозить протокол

| Блок | Что отсутствует или не подтверждено | Состояние |
|---|---|---|
| F00 | Явное разрешение на конкретный Source-only этап | STOP по решению владельца |
| F01 / R2 | Авторитетный physical experiment ID → sensor A/B mapping; p1/p2/p3 aliases; chemical crosswalk | OPEN |
| F02 | Финальный ID-level cohort manifest с raw hashes и зафиксированным cohort role | NOT FROZEN |
| F03 / R4 | Политика conflicting duplicate timestamps, ADC sentinel и common-support/resampling полностью не заморожена | OPEN |
| F04 / H1 | Реальные Q40 positive/negative intervals, независимые reviewers, adjudication, governance authority и cross-Pack/both-sensor audit | BLOCKED |
| F05 | Финальный fold/group manifest, точные seed values, проверка class support и fixed-epoch vs validation policy | NOT FROZEN |
| F06 | Builder provenance binding и точное применение Q40 masks до interpolation; candidate/control parity на одинаковой eligible support | NOT COMPLETE |
| F07 / R1 | Официальные BA1/BA2 формула и scored information regime | OPEN; для Source OOF внутренние метрики можно отдельно обозначать research-only |
| F08 | Полностью зафиксированные stopping/failure rules, включая отсутствие всех 7 классов во внутренней validation | PARTIAL |
| F09 | Uncertainty estimator, air-recall numeric limit и окончательно утверждённые GO/NO-GO thresholds | PARTIAL |
| F10 / H4 | Измеренный builder/fit runtime, peak RAM и matched compute cap | BLOCKED |
| F11 | Полный machine-readable preregistration manifest и approving owner | NOT READY |
| F12 | Разрешение на Source execution | NOT AUTHORIZED |

H2 (independent Target cohort/interface) нужен для независимой Target-оценки; он не является техническим условием самого Source TRAIN. Однако H2 остаётся обязательным до любого независимого Target evaluation.

## 3. Важные уточнения

1. Pack_3 local 1,025 paired IDs — локальный owner-confirmed cohort, но не официальный organizer-confirmed 1,024-pair core. Нельзя удалять или добавлять спорный ID по догадке.
2. 0.03 / 6-of-8 / −0.03 — черновые внутренние пороги из проектного дизайна, не официальные проходные требования.
3. Равные epochs не означают равный compute. H4 требует измерений и разрешённого bounded pilot либо доказательства применимости существующих measurements.
4. Официальный BA1/BA2 и calibration/information regime остаются открытыми. Source OOF нельзя называть официальным BA.
5. W0078 synthetic attestation не закрывает H1 и не доказывает real Q40 truth.
6. W0079 provenance gap означает, что нынешняя Q40 boundary не доказывает происхождение Phase-Residual tensors.

## 4. Решение W0081

Source-only preregistration **не готова к freeze**. Документальная часть достаточно определяет общую структуру исследования, но обязательные значения и доказательства F00/F01/F02/F04/F05/F06/F09/F10/F11 отсутствуют или частичны.

По текущему решению владельца:
- реальные Source-only training/OOF/preprocessing/cache operations не запускать;
- W0036 hold сохраняется;
- не создавать новый EXP ID;
- не открывать Target и не выполнять calibration/adaptation;
- продолжать только безопасные статические проверки, provenance API design, Python 3.12 environment preparation и документационную сверку.

## 5. Следующие технические условия готовности

1. Закрыть W0079 builder-to-attestation provenance и synthetic adversarial tests.
2. Восстановить отдельное Python 3.12.1 окружение с согласованными PyTorch/NumPy/pytest versions; подтвердить import и test tiers.
3. После этого повторить только synthetic Q40/Phase-Residual tests.
4. Подготовить freeze manifest template с полями cohort hash, fold/group IDs, seeds, class order, builder/config/code hashes, uncertainty, air-recall threshold, failure policy и compute cap; неизвестные значения оставить UNKNOWN, не угадывать.
5. Дождаться отдельного решения владельца о разрешении Source-only execution. Это решение не отменяет H1/H3/H4 evidence requirements.

**Итог:** W0081 static review завершён, но протокол не frozen. Никакого обучения не было.
