# EXP-007 — первичный review результатов (18.12.2026)

## Выполнение

Пользователь подтвердил локальный полный запуск на baseline feature cache:
- measurements: 2 439;
- channel rows: 82 926 (= 2 439 × 17 channels × 2 phases);
- cache errors: 0.
Также подтверждены smoke 40 measurements / 1 360 rows / 0 errors, `py_compile` без ошибок, focused tests 5/5 и полный unit suite 28/28 до корректировки OOF subset metrics.

OOF join выполнен по EXP-006 0-minute `predictions.csv`. Скрипт обновлён, чтобы в association CSV различать error rate по всем predictions и error rate по подмножеству с доступным sample shift score. Повторный запуск OOF join после обновления кода обязателен.

## Validity masks и сопоставимость A/B

| Pack | Cooling common coverage | Heating common coverage | Cooling mask disagreement | Heating mask disagreement |
|---|---:|---:|---:|---:|
| Pack_1 | 71.0% | 78.0% | 14.0% | 15.0% |
| Pack_2 | 68.5% | 74.0% | 18.0% | 17.0% |
| Pack_3 | 77.0% | 74.0% | 9.75% | 19.0% |
| Pack_4 | 0.0% | 0.0% | 18.0% | 24.5% |

Pack_1–3 имеют существенную, но не полную совместную поддержку температурной сетки. Pack_4 не имеет измеримого медианного common support в обеих фазах; paired curve MAE/correlation для него нельзя трактовать как представительное сравнение A/B. Нужен отдельный аудит реальных температурных диапазонов, фаз/сегментов и validity masks.

## Channel shift

Самые высокие значения robust shift сосредоточены в Pack_3 heating R11 (до 119). Не ранжировать R11/R12 по этому score: в предыдущем feature-shift audit их сигнал находился около нуля, а нормирующий межвыборочный IQR может быть очень мал. Это ожидаемый случай нестабильного знаменателя, а не доказательство гигантского физического сдвига.

Более интересные кандидаты для следующего просмотра — R1/R2 Pack_3, особенно Analyte_6:
- cooling R2: 5.332, R1: 4.689;
- heating R1: 3.908, R2: 3.754.

Это только ориентиры для проверки абсолютного масштаба, температурной поддержки и распределения по датам; они не являются выбором каналов для модели.

## Class separability

Наибольший показанный междуклассовый range / within-class IQR — Pack_3 cooling B: R2 3.348 и R1 3.346. Для A соответствующие значения R1 1.781 и R2 1.633. Это указывает на возможную разницу в описательной class separation на этих каналах, но не является CV-метрикой, не доказывает превосходство сенсора B и требует просмотра class/date/fold breakdown. Соотношение может быть нестабильным при малом within-class IQR.

## OOF errors и связь с shift score

Cross-sensor misclassification rates в association CSV до корректировки subset reporting были примерно 78–86% по Pack и направлению; это согласуется с крайне низкой transfer BA, но raw error rate не заменяет Balanced Accuracy.

Наблюдавшиеся Spearman correlations не показывают устойчивой положительной связи:
- Pack_1 и Pack_2 — близки к нулю;
- Pack_3 A→B: −0.228, B→A: +0.031;
- Pack_4 A→B: −0.267, B→A: +0.087.

Квартильные error rates также не монотонны: Pack_1/2 не показывают последовательного роста ошибок, Pack_3 A→B и Pack_4 A→B имеют более низкую ошибку в верхнем квартиле. Для Pack_4 shift score имеется лишь у 382/535 measurements, а median common coverage равен 0%; его корреляции нельзя трактовать как связь реального paired sensor shift с ошибками.

Эти Spearman/quartile результаты являются post-hoc описанием и не контролируют confounding по true class и acquisition date. Нельзя делать причинные выводы или использовать их для подбора преобразований.

## Исправление OOF summary

В первоначальном `exp007_oof_error_association.csv` `error_rate` рассчитывался по всем predictions, тогда как Spearman — только по строкам с ненулевым sample shift score. Для Pack_4 это 535 против 382 строк. Код исправлен:
- `error_rate_all_predictions` — доля ошибок на всех OOF predictions;
- `error_rate_with_shift_score` — доля ошибок на subset с доступным shift score;
- `error_rate` теперь соответствует scored subset, используемому Spearman;
- добавлены `n_missing_shift_score` и median mask support.

После обновления нужно повторить только OOF join, не полный EXP-007. Добавлен отдельный unit test для разницы этих двух subset rates.

## Следующий анализ до EXP-008

Перед любыми изменениями preprocessing или обучением domain adaptation нужно получить агрегированный channel summary по Pack/phase/channel, исключив R11/R12 из ranking, и посмотреть class/date rows для R1/R2 Pack_3. Не выбирать normalization только по одному глобальному shift score.

Ограничения остаются:
- реконструкция preprocessing ещё не сверена с оригинальным notebook организаторов;
- кандидатные A/B pairings и class semantics не подтверждены;
- правила использования target sensor unlabeled measurements/inference protocol не подтверждены;
- raw CSV/NPZ/pair-level outputs остаются локальными.
