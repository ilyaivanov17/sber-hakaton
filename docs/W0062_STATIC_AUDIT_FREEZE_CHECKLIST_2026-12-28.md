# W0062 — статический аудит Freeze Checklist и требований к сдаче

**Дата:** 28.12.2026  
**Статус:** завершён; документационный аудит и узкие правки.  
**Ветка:** `research/w0050-shared-organizer-qa-provenance-20261228`  
**HEAD:** `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`  
**Область:** W0061, W0052, W0045, AGENTS.md, COMPETITION_MISSION.md, PROJECT_CONTEXT.md, WORK_PLAN_PYTORCH_ONLY.md, MASTER_PROJECT_CHECKLIST.md, PROJECT_STATUS.md, README.md. Raw data/cache/labels/predictions не открывались.

## 1. Итоги аудита

| ID | Проверка | Источник и вывод | Решение |
|---|---|---|---|
| A01 | Air-recall guardrail | W0045 §5 предлагал loss не более 0.03 в любом Pack×direction context. W0052 §6 оставил качественное “does not materially degrade”; W0058/W0060 называют численное значение unresolved. | Исправлена формулировка W0061: 0.03 — прежний внутренний draft, не утверждённый/frozen порог. Численное правило остаётся OPEN до preregistration freeze. |
| A02 | P6 presentation | COMPETITION_MISSION.md §7 требует презентацию PDF на 1–3 слайда, а не документ на 1–3 страницы. | Исправлен F14.4 W0061. |
| A03 | Полный состав P6 package | COMPETITION_MISSION.md §7 требует ZIP/TAR.GZ с кодом, notebooks/scripts, dependencies/configs; README; weights/checkpoints, если применимо; Markdown-отчёт с BA/precision/recall/confusion matrices/sample-split/parameters; PDF 1–3 слайда; список сторонних библиотек/моделей и лицензий; воспроизводимость и offline inference. | В W0061 добавлены F14.7–F14.9; README, weights, pinned requirements, checksums и clean-environment verification сохранены как полезные контрольные проверки. |
| A04 | Обязательность notebook/demo | Mission перечисляет notebooks/scripts как допустимое содержимое архива, но не устанавливает отдельный обязательный notebook/demo-интерфейс. | F14.4 теперь требует презентацию; notebook/demo проверяется, только если включён в комплект. |
| A05 | H4 compute deadlock | W0036 hold запрещает pilot; W0052 и W0061 требуют измерить builder/fit budget. Исторические PT-005 runtime и 2.896× MAC ratio не являются измерением W0047. | Оставлено BLOCKED. Нужна отдельная bounded-pilot authorization либо доказательство применимого pre-existing measurement. Никакого pilot в W0062. |
| A06 | H2 applicability to Source OOF | W0052 separates Source OOF gate from independent Target evaluation; W0061 F12 требует, чтобы gate owner явно записал, нужен ли H2 для конкретного Source-only этапа. | Формулировка корректна: не объявлять H2 автоматически обязательным или снятым для Source OOF; applicability должен определить gate owner. H2 остаётся обязательным для независимой Target оценки. |
| A07 | EXP-025 fold template | W0052 §5 задаёт 12 Pack/date folds (P1=3, P2=2, P3=4, P4=3), но только как starting template после проверки Q40 cohort/pair identity. Три seed values, exact fold IDs и final manifest не зафиксированы. | F05 корректно называет шаблон условным, а не замороженным split. Не добавлялись новые seeds/folds. |
| A08 | Runtime/platform | COMPETITION_MISSION.md фиксирует Windows 10–11 или Ubuntu 22.04+, Python 3.11+, x64, RAM ≤32 GB, local training/evaluation и запрет external services. | F14.2 остаётся корректным. Нельзя считать Ubuntu проверенной; локальная рабочая среда проекта — Windows. |
| A09 | Official score | W0052 и organizer register не дают окончательной BA1/BA2 формулы и scored information regime. | F07 корректно оставлен OPEN; Source OOF не маркируется официальной BA1/BA2. |
| A10 | Organizer provenance | Владелец подтвердил отсутствие новых ответов; W0051 — oral/ASR без формального статуса. | Не запрашивались запись/новые ответы; Master checklist синхронизирован с этим решением. |

## 2. Узкие изменения

Изменённые файлы:
- `docs/W0061_PREREGISTRATION_FREEZE_CHECKLIST_2026-12-28.md` — уточнён статус air-recall 0.03; F14.4 приведён к PDF 1–3 слайда; добавлены требования к архиву, Markdown-отчёту и лицензиям.
- `docs/MASTER_PROJECT_CHECKLIST.md` — актуализирован верхний статус W0062; закрыта устаревшая задача повторно искать запись W0051; разрешённый scope и следующий шаг синхронизированы.

Не переписывались исторические snapshots W0050 и предыдущих итераций. Обнаруженные устаревшие верхние snapshots в `AGENTS.md`, `COMPETITION_MISSION.md`, `PROJECT_CONTEXT.md`, `WORK_PLAN_PYTORCH_ONLY.md` остаются предметом отдельной W0063, чтобы не смешивать аудит W0061 с широкой синхронизацией всех entry-point документов.

## 3. W0036 и ограничения

- H1 Q40 — BLOCKED.
- H2 independent Target — BLOCKED.
- H3 preregistration — PARTIAL.
- H4 compute — BLOCKED.
- R1 official scoring/information regime — OPEN.
- R2 physical sensor/ontology mapping — OPEN.
- R3 W0051 provenance — oral/ASR only; no further source request.
- R4 raw data contract — OPEN.

W0062 не закрывает ни один W0036 gate и не разрешает исполнение.

## 4. Что не выполнялось

- Не читались raw Source/Target CSV, caches, labels, annotations, predictions, checkpoints или sample-level features.
- Не запускались tests, py_compile, preprocessing, cache build, Source OOF, training, inference, calibration, Target evaluation, BACC, compute pilot или experiment.
- Не менялись код, runtime, модели, конфигурации и данные.
- Не выполнялись Git stage/commit/push/PR/merge.

## 5. Проверки и состояние Git

- Итоговый `git diff --check` после всех правок завершился с exit 0; присутствуют только предупреждения LF→CRLF, ошибок whitespace check нет.
- Ветка осталась `research/w0050-shared-organizer-qa-provenance-20261228`; HEAD остался `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`.
- Индекс Git пуст (staged paths: 0).
- Существующие локальные изменения, untracked artifacts и удаление `1234.webm` сохранены.

## 6. Следующий шаг

**W0063 — согласовать верхние entry-point snapshots** (`AGENTS.md`, `COMPETITION_MISSION.md`, `PROJECT_CONTEXT.md`, `WORK_PLAN_PYTORCH_ONLY.md`, `PROJECT_STATUS.md`, `CHATGPT_HANDOFF.md`) с W0062/W0061 и текущей веткой. Только документация; без данных, тестов и изменения кода.
