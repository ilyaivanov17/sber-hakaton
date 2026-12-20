# Документация проекта

## Восстановление текущего контекста — читать в этом порядке

1. [CHATGPT_HANDOFF.md](CHATGPT_HANDOFF.md) — актуальная точка переноса контекста: текущий HEAD, PT-004H acceptance, открытые organizer questions и следующий шаг.
2. [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) — единственная точка правды по текущей задаче, gate и очередности работ.
3. [PROJECT_STATUS.md](PROJECT_STATUS.md) — актуальные технические статусы, результаты пользовательских проверок и история экспериментов.
4. [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — устойчивый технический контекст, протокол оценки, preprocessing и ограничения.
5. [ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md) — шесть открытых вопросов и готовый, но не отправленный draft письма.
6. [PT004_PREPROCESSING_DECISION_REGISTER.md](PT004_PREPROCESSING_DECISION_REGISTER.md) — статусы preprocessing decisions; provisional/unknown choices и gate перед cache/training.
7. [../AGENTS.md](../AGENTS.md) — обязательные правила для AI-ассистентов и разработчиков.

Остальные разделы:
- [official/](official/) — официальные документы хакатона; исходные PDF находятся в корне репозитория и доступны по ссылкам из official/README.md.
- [../experiments/](../experiments/) — гипотезы и протоколы отдельных экспериментов.
- [../reports/](../reports/) — фактические выходы запусков, таблицы и интерпретации.

## Правила документирования

- Не переписывать официальные требования организаторов как подтверждённые факты без ссылки на исходный документ.
- Неоднозначности отмечать как открытые вопросы.
- Разделять smoke-test и full-run.
- Для каждого результата фиксировать параметры, число measurements/folds/predictions и ошибки.
- Отличать измеренные результаты от гипотез и рекомендаций.
- После каждого существенного эксперимента обновлять PROJECT_STATUS.md и соответствующий файл в experiments/.
