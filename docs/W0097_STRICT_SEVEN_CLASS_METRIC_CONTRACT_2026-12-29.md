# W0097 — Strict seven-class metric contract

**Дата:** 2026-12-29  
**Статус:** strict future-metric contract реализован; интеграция в legacy M40 намеренно отложена отдельным патчем.  
**Исходная Git-точка:** branch research/exp026-aggregate-review-20261226, HEAD c3b1653c1c74f6542f1866409dcc88d1e810daae (проверено до и после изменений).

## 1. Цель и границы

W0097 устраняет неодинаковую семантику Balanced Accuracy в будущих экспериментальных расчётах: обязательный Pack-local набор из семи истинных классов, строгий invalid status при неполной поддержке, единый знаменатель и сохраняемые diagnostics.

Прочитаны PROJECT_WORKING_PROTOCOL_2026-12-29.md, MASTER_PROJECT_CHECKLIST.md, W0095_OFFICIAL_SCORING_AND_REPORTING_CONTRACT_2026-12-29.md, W0096_OFFICIAL_SCORING_IMPLEMENTATION_AUDIT_2026-12-29.md, RESEARCH_WORKLOG.md.

На старте worktree был dirty: 535 porcelain entries, staged entries = 0. Все предсуществующие изменения сохранены. HEAD и branch не менялись.

Запрещённые данные не открывались: raw CSV, prediction CSV, cache tensors, Target и Target-derived artifacts. Экспериментальные скрипты, обучение, inference, calibration и полный pipeline не запускались.

## 2. Аудит M40: подтверждённая проблема

Файл scripts/team6_m40_ensembles.py:

| Строки | Участок | Фактическое поведение |
|---|---|---|
| 17 | import | Импортируется sklearn.metrics.balanced_accuracy_score. |
| 58–68 | summarize(p, labels) | Строка 63 считает fold BACC по g["true"], g["pred"] без фиксированного labels; строки 64–68 строят объединённую confusion table и отдельно reindex-ят её на labels. |
| 70–78 | summarize result | Строка 70 усредняет fold BACC; 72 считает pooled BACC; 74 и 75 отдельно считают by-direction и by-date BACC. Все вызовы sklearn не передают фиксированный семиклассовый список. |
| 83–107 | main | Строка 106 получает labels из sorted(...["true"].unique()) для текущего Pack/context. Но этот список используется в confusion table, а не передаётся в sklearn BACC. |
| 147–150 | equal_pack_* | Усредняются четыре Pack-level fold means; это внутренний агрегат, не official score. |

**Как формируется список классов.** labels передаётся в summarize вызывающим кодом; основной путь выводит его из true.unique() текущего Pack. Однако параметр labels не участвует в вызовах balanced_accuracy_score.

**Может ли отсутствующий класс исчезнуть из знаменателя.** Да. sklearn получает только y_true и y_pred, без фиксированного списка labels. Если в конкретном (direction, date) fold отсутствует истинный класс, sklearn усредняет recall по классам, фактически присутствующим в y_true; отсутствующий класс может исчезнуть из знаменателя.

**Проверяется ли support до BACC.** Нет. Строка 63 вычисляет BACC до какого-либо fail-closed support guard. Строка 68 позднее показывает None для recall без support в confusion table, но не инвалидирует ранее рассчитанную BACC.

**Что происходит при неполном наборе.** Fold BACC всё равно становится числом; затем попадает в fold_mean_bacc. Pooled/by-direction/by-date метрики также используют sklearn без фиксированного семиклассового знаменателя. Отображение полной confusion table само по себе этого не исправляет.

**Семантика против canonical Torch scorer.** Не совпадает. src/torch_native/metrics.py:34–42, 56–99 при require_all_true_classes=True отклоняет отсутствующий true class; valid BACC — арифметическое среднее recall по всем семи индексам. src/torch_native/contracts.py:10–11, 263–295 задаёт канонический порядок и pack-scoped labels (Pack::air, Pack::Analyte_1 … Pack::Analyte_6).

## 3. Почему M40 не изменён в этом патче

Пользовательский guard W0097 запрещает менять историческую семантику M40 и требует остановиться, если безопасное исправление повлияет на неё. Замена sklearn-вызовов или включение strict invalid handling прямо в summarize изменило бы результаты при повторном запуске M40 на тех же prediction inputs: folds с отсутствующими классами вместо прежних чисел стали бы INVALID. Это повлияло бы на fold_mean_bacc и equal_pack_*.

Поэтому scripts/team6_m40_ensembles.py, его конфигурации, исторические prediction artifacts и summary outputs не изменялись. Исторические числа не пересчитывались и не переименовывались. **Legacy M40 остаётся небезопасным для новых семиклассовых сравнений до отдельной миграции; настоящая задача не объявляет его исправленным.**

## 4. Реализованный контракт для будущих расчётов

Добавлен src/torch_native/strict_seven_class_metrics.py:

- pack, direction и полный class_order обязательны; разрешены только направления A_to_B и B_to_A.
- class_order должен точно совпадать с pack_class_order(pack): Pack::air, Pack::Analyte_1 … Pack::Analyte_6.
- Метки кодируются через существующий encode_labels; чужие Pack-local метки отклоняются. Одинаковый suffix Analyte_1 разных Packs не алиасится.
- До возврата VALID рассчитывается support каждого true class; любой нулевой support даёт status=INVALID и balanced_accuracy=None.
- Невалидный class ordering, неизвестные Pack-local labels, длины и направление также дают явный INVALID без числовой BACC.
- Для диагностируемых входов сохраняются confusion matrix (строки=true, столбцы=predicted), true support каждого класса, predicted support и per-class recall. Recall класса с нулевым support — None, а не искусственный ноль.
- Для валидных входов итоговый BACC берётся непосредственно из canonical compute_classification_metrics(..., require_all_true_classes=True). Параллельная реализация формулы не вводилась.
- Контракт не вычисляет BA1, BA2, T и не создаёт официальный scoring adapter. R1 остаётся PARTIAL.

## 5. Тесты

Добавлен tests/torch_native/test_strict_seven_class_metrics.py с проверками:

1. Все семь классов присутствуют.
2. Отсутствует air.
3. Отсутствует один analyte.
4. Отсутствует несколько классов.
5. Нулевой support явно отражён в support и recall diagnostics.
6. Неправильный class ordering.
7. Pack-local labels другого Pack и смешанные Pack-local labels не склеиваются по suffix.
8. Точное совпадение valid BACC и confusion matrix с canonical Torch scorer.
9. Дополнительно: неявное/неподдерживаемое направление возвращает INVALID.

Результат целевого запуска (unittest):
=== C:\Users\User\Desktop\гит хакатон\sber-hakaton-git\tests\torch_native\test_strict_seven_class_metrics.py ===
python.exe : ..........
строка:28 знак:14
+     $lines = & $python $p 2>&1
+              ~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (..........:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
 
----------------------------------------------------------------------
Ran 10 tests in 0.093s

OK
exit_code=0
=== C:\Users\User\Desktop\гит хакатон\sber-hakaton-git\tests\torch_native\test_metrics.py ===
python.exe : .s...
строка:28 знак:14
+     $lines = & $python $p 2>&1
+              ~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (.s...:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
 
----------------------------------------------------------------------
Ran 4 tests in 0.016s

OK (skipped=1)
exit_code=0
=== C:\Users\User\Desktop\гит хакатон\sber-hakaton-git\tests\torch_native\test_contracts.py ===
python.exe : ..........
строка:28 знак:14
+     $lines = & $python $p 2>&1
+              ~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (..........:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
 
----------------------------------------------------------------------
Ran 10 tests in 0.012s

OK
exit_code=0

Команды: прямой запуск новых strict tests, tests/torch_native/test_metrics.py и tests/torch_native/test_contracts.py штатным unittest runner через закреплённый Python 3.12 environment. pytest в этом окружении отсутствует; зависимости не устанавливались. Полный suite и pipeline не запускались.

## 6. Изменённые и неизменённые файлы

Новые:
- src/torch_native/strict_seven_class_metrics.py
- tests/torch_native/test_strict_seven_class_metrics.py
- docs/W0097_STRICT_SEVEN_CLASS_METRIC_CONTRACT_2026-12-29.md

Дополнены:
- docs/MASTER_PROJECT_CHECKLIST.md
- docs/RESEARCH_WORKLOG.md

Намеренно не изменялись:
- scripts/team6_m40_ensembles.py и прочие исторические scoring runners;
- src/torch_native/metrics.py и src/torch_native/contracts.py — canonical implementation переиспользуется без изменения;
- экспериментальные конфигурации, historical results, predictions, checkpoints, caches и Target;
- BA1/BA2/T implementation.

## 7. Влияние на сопоставимость будущих экспериментов

Будущие расчёты, использующие новый контракт, имеют единый семиклассовый знаменатель и не могут получить числовую BACC при нулевом true support. Каждая запись привязана к одному Pack и одному направлению; class order фиксирован. Это делает valid per-Pack/per-direction BACC семантически сопоставимыми при совпадающем evaluation scope, split/fold protocol и выборе данных.

Source BACC остаётся внутренней Source-метрикой и не называется официальной BA1 или BA2. Pack/direction/run aggregates остаются INTERNAL / RESEARCH-ONLY и не называются official score. Официальное агрегирование не реализовано, поскольку R1 PARTIAL.

## 8. Ограничения и следующий шаг

- Legacy M40 по-прежнему содержит sklearn calls без фиксированного семиклассового знаменателя. Не использовать его повторные результаты как strict seven-class metrics.
- Отдельный патч M40 должен создать явно версионированный strict reporting path, сохранять прежние outputs под legacy namespace и не перезаписывать historical results. Перед его интеграцией следует согласовать invalid-fold policy и отдельное имя новых агрегатов. Не подменять им BA1/BA2/T.
- Не делался анализ данных и не подтверждались реальные значения BACC; ни одна историческая метрика не менялась.
- Следующий шаг: отдельная ограниченная задача по M40 strict adapter / versioned output path. Официальный scoring adapter остаётся заблокированным до закрытия R1.

## 9. Git / приёмка

Branch до/после: research/exp026-aggregate-review-20261226.  
HEAD до/после: c3b1653c1c74f6542f1866409dcc88d1e810daae.  
Staged changes не создавались; stage/commit/push не выполнялись.