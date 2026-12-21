# Задание DeepSeek: P7 — диагностика физики сенсора, phase mapping и адаптации MOX

## Роль и результат

Работай как lead ML researcher/engineer проекта Сколтех × Сбер. Это исполнительское ТЗ: изучи репозиторий и локальные артефакты EXP-014, проверь гипотезы, запусти воспроизводимые эксперименты, исправляй код только при доказанной необходимости, добавляй regression tests и подготовь отчёты.

**Сначала прочитай целиком:**
1. AGENTS.md
2. docs/COMPETITION_MISSION.md
3. docs/PROJECT_CONTEXT.md
4. docs/PROJECT_STATUS.md
5. docs/WORK_PLAN_PYTORCH_ONLY.md
6. docs/ORGANIZER_QA_REGISTER_2026-12-21.md
7. docs/ORGANIZER_MEETING_2026-12-21.md
8. docs/MOX_PROJECT_SOURCE_OF_TRUTH_2026-12-21.md

Если формулировка в старом handoff расходится с source-of-truth, ориентируйся на прямые ответы организаторов. Не повторяй вопрос, разрешена ли target adaptation: ответы №2/36 и встреча уже подтвердили, что она допустима в отдельных режимах.

## 0. Безопасность и стартовый аудит — обязательно

Сначала только read-only:
- git status --short
- git branch --show-current
- git log -5 --oneline
- git diff --stat
- git diff --cached --stat

Проверь, что локальная рабочая ветка — exp014-domain-shift и её база — a8d5fc0. Если branch/HEAD отличаются, ничего не переключай и сначала опиши фактическое состояние. Не делай reset/checkout/clean/stash и не удаляй/не перезаписывай пользовательские reports, patches, scripts, checkpoints, caches, predictions или raw data. Не используй git add . / git add -A. Не делай commit/push и не меняй main без отдельного прямого разрешения пользователя. Raw CSV, cache, checkpoints, sample-level predictions и training history в Git не добавлять.

Рабочая среда пользователя — Windows CMD. Не требуй WSL/Linux/VM/Docker. В коде не зашивай абсолютные пользовательские пути, используй CLI args. Формальный контракт проекта записывает Python >=3.11 и Windows 10–11 или Ubuntu 22.04+; устный ответ №17 упомянул вероятный Ubuntu 24/26 и Python >=3.10. Не понижай compatibility target ниже Python 3.11 без письменного изменения. По Q5 организатор разрешил VM/Kaggle/Colab при условии, что итоговый код не зависит от внешнего сервиса и запускается локально без интернета; при возможном конфликте с формальным Положением не делай безоговорочных заявлений.

## 1. Повторный аудит EXP-014

Прочитай локально reports/exp014_domain_shift_research_20261221/ и все 7 новых scripts/config. Проверь:
- согласованность failure_analysis_report, domain_shift_report, final_recommendations и experiment_comparison.csv;
- 96 transfer groups, 2 717 paired samples total (793 + 415 + 1 024 + 485 по Pack);
- что M0 strict не смешан с M2 target-batch adaptation;
- что M2 описан как разрешённый transductive/batch-dependent режим, а не strict;
- что 0.3011 — локальная provisional metric, не официальный score;
- что MLP остаётся provisional, не универсальным победителем;
- что test results (270 tests, 10 skipped, py_compile/diff-check) указаны как подтверждённые только если есть реальные логи.

Не изменяй production preprocessing или production train/inference path только ради эксперимента.

## 2. P7-A — root-cause analysis Pack_2 B и Pack_4

Главные failure cases:
- Pack_2 B→A MLP: 6/6 run×seed near-collapse в air; air share 0.981–0.998, BA=1/7.
- Pack_2 B: heating separability eta² около 0.07–0.08 против 0.72–0.73 для Pack_2 A.
- Pack_4: common temperature support ~2.4%, M_feature coverage ~1.6–1.7%, низкие метрики в обоих направлениях.
- Pack_3 A→B и другие контексты с низким recall отдельных analytes.

Проверь по порядку:
1. На репрезентативных raw CSV построй Chip_T1_C/Chip_T0_C и MOX traces с UserLabel; восстанови Purge→Analyte→Air. Cycle=1 не интерпретируй как номер фазы. Сегментацию проверяй прежде всего по температуре, как рекомендует организатор.
2. Покажи temperature-aligned traces отдельно для heating/cooling и подозрительных петель около 295–300 °C. Не объясняй петли физикой/гистерезисом без доказательств; Q28/40 остаётся открытым.
3. Проверь раздельно влияние ADC invalids, пропусков R11/R12, masks, active channel support и верхней температурной границы. Не считать пустые каналы Pack_4 автоматически corruption.
4. Проверь duplicate handling Pack_2/3 и исключение ADC saturation plateaus.
5. Сопоставь raw traces, phase aggregates, температурные features и class-conditional distributions на обеих сторонах.
6. Для каждой гипотезы укажи evidence-supported / plausible but unproven / rejected / unknown. Отделяй физику чипа от preprocessing/phase mapping.
7. BME688 анализируй как optional block: phase-difference, per-cycle aggregate, missing/zero fallback. Обязательная модель должна работать без BME.
8. Исключай файлы только по объективным corruption/invalidity признакам, записывая sample ID и причину.

## 3. P7-B — отдельная оценка режимов M0–M5

Сравни на одном и том же post-calibration evaluation cohort внутри каждого Pack/direction:

- **M0:** strict zero-shot, без target data.
- **M1:** unlabeled inter-sensor calibration по небольшому числу синхронных пар других Pack; Pack оценки исключён.
- **M2:** unlabeled target-batch adaptation; воспроизведи CNN + target-batch z-score из EXP-014 и проверь sensitivity к batch size/composition. Отдельно проверь Pack_2 A→B и air recall.
- **M3:** few-shot calibration по одному аналиту; ищи минимальный достаточный K.
- **M4:** few-shot calibration по нескольким аналитам; сравни стоимость/качество с M3.
- **M5:** calibration по синхронным парам; используй как upper-bound/контроль, а не автоматически как основной режим.

Организаторы не задали точный calibration budget. Экспериментальная сетка K должна быть явно названа внутренней, не официальным лимитом. Для каждого режима:
- заранее фиксируй calibration IDs/labels;
- исключай calibration rows из evaluation metric;
- evaluation labels открывай только после фиксации predictions;
- используй несколько seeds и повторов calibration selection;
- фиксируй число файлов, число классов, синхронность и происхождение calibration data;
- не выбирай конфигурацию по тем же evaluation меткам, которыми затем отчитываешься.

В M1 не использовать пары или labels оценочного Pack. В M2 не включать label/metadata columns в batch statistics. Для M0 target features недоступны до inference. Не смешивать метрики режимов.

## 4. Общая методика и временные домены

Preprocessing и architecture должны быть общими для всех четырёх Pack. Организаторы разрешили временные домены и отдельное обучение при обосновании. Поэтому используй одну воспроизводимую процедуру сегментации временных доменов, а не произвольные pack-specific hyperparameters. Покажи robustness к drift и стоимость периодической calibration. Не подгоняй границы по скрытому TEST.

Сохраняй canonical class order: air, Analyte_1…Analyte_6. Проверяй оба направления и каждый Pack отдельно. Официальную агрегацию BA₁/BA₂ не вычисляй до ответа Q11/35.

## 5. Отчётность и критерии

В каждой таблице показывай Pack, direction, mode, architecture, seed, calibration budget, BA, per-class precision/recall/F1/support, confusion matrix, долю air, prediction distribution, temperature/feature coverage и evaluation cohort size.

Создай отдельный каталог reports/p7_root_cause_adaptation_YYYYMMDD/; EXP-014 не перезаписывать. Ожидаемые артефакты:
1. README.md с командами запуска и data scope.
2. organizer_protocol_delta.md — подтверждённые правила и исправления старых трактовок.
3. root_cause_report.md — фазы, temperature traces, channel/mask support и причины failure.
4. adaptation_modes_report.md — M0–M5 и quality-vs-calibration-budget.
5. CSV с метриками, confusion matrices, prediction distributions, calibration/evaluation IDs, coverage.
6. Коды, configs и regression tests.
7. final_recommendations.md — основной и fallback режимы, минимальный calibration budget, ограничения.
8. open_organizer_questions.md — только открытые №11/35, №15, №28/40, №39, №41, №42, №43. Не включай повторный запрос общего разрешения на adaptation.

Regression tests должны ловить target-label leakage; для few-shot — применение только calibration labels и исключение calibration rows из evaluation; для M1 — исключение Pack оценки; для M2 — исключение labels/metadata из batch stats; проверять общую config/architecture по Pack, class order, sample IDs, duplicates, masks и deterministic inference.

После изменений Python выполнить py_compile, полный tests/torch_native и CPU CLI smoke. Не утверждай, что что-либо прошло без реального лога. Windows CMD команды должны быть воспроизводимы; Linux runtime не заявлять проверенным, если его не запускали.

**Условие завершения P7:** root-cause для главных провалов проверен насколько позволяют данные; M0–M5 честно сравнимы без leakage; минимальный calibration budget измерен; M2 отделён от strict; общая методика соблюдена; regressions покрыты; исходные пользовательские артефакты сохранены. В финале перечисли фактические команды/логи, изменённые файлы, непроверенные вопросы и один следующий шаг.
