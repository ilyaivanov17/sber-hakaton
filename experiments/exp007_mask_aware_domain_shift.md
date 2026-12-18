# EXP-007 — mask-aware диагностика сдвига домена сенсоров A/B

**Статус:** полный EXP-007 выполнен: 2 439 measurements / 82 926 channel rows / 0 errors. Первичный review: experiments/exp007_results_review_2026-12-18.md. OOF summary исправлен, чтобы error rates и Spearman относились к явно обозначенным subsets; повторить только OOF join.  
**Базовый feature cache:** data/processed/baseline_features (read-only).  
**Primary folds:** reports/baseline/fold_assignments.csv (12 date-blocked folds).  
**Production preprocessing:** не изменяется.

## 1. Гипотеза

Низкий A↔B transfer может быть связан с несколькими разными явлениями, которые нельзя смешивать в одну величину: различием распределений conductance features A/B; различием validity masks и температурной области; недостаточной class separability внутри одного сенсора; связью парного сдвига с ошибками cross-sensor OOF-классификации.

EXP-007 описывает эти факторы отдельно. Эксперимент не проверяет адаптацию и не меняет ни один признак.

## 2. Что делает скрипт

Для каждого из 2 439 TEST-fold measurements считывает готовые NPZ-тензоры (36, 100) и fold metadata. Классы не объединяются между Pack.

Для каждой из 17 conductance channels отдельно в cooling/heating:
- медиана и IQR каждого сенсора считаются по его собственной validity mask;
- median_delta_A_minus_B показывает парное различие медиан A и B;
- common_mae, common_p90_abs_error и Pearson correlation считаются только по точкам, где обе маски валидны и общих точек не меньше трёх;
- количество валидных, общих точек и mask disagreement сохраняются рядом с signal metrics.

Дополнительно формируется robust shift score: абсолютная парная разница медиан / межсенсорный pooled IQR для той же пары Pack × phase × channel. Итоговый sample_shift_score — медиана этих значений по каналам и двум фазам одного measurement. Это описательная нормировка, не оценка модели и не параметр preprocessing.

Class separability оценивается отдельно для A и B внутри Pack: range class medians / median within-class IQR. Значение носит описательный характер и не заменяет CV.

Опционально --predictions присоединяет OOF predictions SVC_RBF и показывает error rate по квартилям sample shift score и Spearman association. В association CSV отдельно записываются error rate по всем предсказаниям и по подмножеству с доступным shift score; поле error_rate совпадает с подмножеством, на котором рассчитан Spearman. Числовые поля sample-shift CSV явно преобразуются из строк в numeric перед агрегацией. Это post-hoc анализ связи, не причинный вывод. При низком common coverage интерпретация shift-score association ограничена: per-sensor medians могут соответствовать разным температурным областям.

## 3. Защита от методологических ошибок

- Единица наблюдения — measurement/sample, а не временная строка.
- Для каждой sample_id берётся её единственный TEST fold; TRAIN/TEST rows не размножают одну sample в диагностике.
- Классы Analyte_1…Analyte_6 остаются scoped внутри Pack.
- Парные curve errors не вычисляются вне пересечения validity masks. При нулевом пересечении значение остаётся NaN, а не нулём.
- Signal medians по собственным маскам нельзя интерпретировать без mask coverage: A и B могут поддерживать разные температурные интервалы.
- OOF error association является только анализом уже завершённых предсказаний. Error rates all-vs-scored subset указаны раздельно, Spearman использует только measurements с рассчитанным shift score. При низком common temperature support (особенно Pack_4) correlation не следует интерпретировать как sensor-shift effect. По этому post-hoc analysis нельзя подбирать и повторно оценивать преобразование на тех же TEST folds.
- Скрипт не обучает scaler, classifier или domain adaptation, не пишет в cache и не читает raw CSV.

## 4. Локальный запуск (Windows CMD)

Из корня репозитория:

~~~bat
py -m py_compile scripts\mox_exp007_domain_shift.py
py -m unittest discover -s tests -p test_exp007_domain_shift.py -v
~~~

Smoke-test:

~~~bat
py scripts\mox_exp007_domain_shift.py --max-samples 40 --out reports\exp007_domain_shift_smoke
~~~

Полный диагностический прогон:

~~~bat
py scripts\mox_exp007_domain_shift.py --out reports\exp007_domain_shift
~~~

При наличии OOF predictions (например, локального вывода EXP-006 с embargo 0 минут) дополнительно выполнить:

~~~bat
py scripts\mox_exp007_domain_shift.py --oof-only --sample-shift reports\exp007_domain_shift\exp007_sample_shift.csv --predictions reports\exp006_embargo_00\predictions.csv --out reports\exp007_domain_shift_with_oof
~~~

Сначала выполните полный прогон без predictions и проверьте число измерений/ошибок. OOF join запускается в режиме --oof-only по уже созданному exp007_sample_shift.csv и не перечитывает NPZ feature cache.

## 5. Выходные файлы

- exp007_pair_channel_metrics.csv — sample × phase × channel; локальная диагностическая таблица.
- exp007_sample_shift.csv — один sample-level shift score и mask summary.
- exp007_shift_by_class_date.csv — shift по Pack, классу, date-fold, phase и каналу.
- exp007_masks_by_class_date.csv — покрытие и disagreement validity masks.
- exp007_class_separability.csv — описательная class separability A/B по Pack/phase/channel.
- exp007_oof_error_association.csv и exp007_oof_error_by_shift_quartile.csv — только при --predictions.
- exp007_errors.csv, report.md — ошибки загрузки и сводка.

Сырые CSV, NPZ cache и полный pair-level output в GitHub не загружать. Для репозитория сохранять только короткую сводку и review после проверки результатов.

## 6. Критерии интерпретации и следующий шаг

- Большой class-conditional signal shift при хорошем common coverage — аргумент в пользу проверки TRAIN-only per-channel normalization в отдельном эксперименте.
- Большой mask disagreement / низкое common coverage — сначала разобраться с температурным диапазоном, сегментацией и validity masks; обычная feature normalization это не исправит.
- Низкая class separability A и B — domain adaptation сама по себе маловероятно решит задачу; сначала проверять признаки, метки и соответствие preprocessing.
- Сильная связь shift score с OOF errors может помочь локализовать проблемные measurement, но не доказывает причинность.
- Pack_4 heating при малом числе общих точек нужно помечать как unsupported/low-support, а не ранжировать по curve MAE/correlation.

Ни один вывод EXP-007 сам по себе не разрешает paired-target adaptation и не подтверждает физическую карту A/B пар. До отдельного эксперимента и подтверждения inference-протокола baseline остаётся неизменным.


## Initial result review

См. [первичный review результатов](exp007_results_review_2026-12-18.md). Ключевое ограничение: Pack_4 median common mask coverage равен 0% для обеих фаз. R11/R12 robust shift values не использовать для ranking из-за near-zero signal scale. OOF shift/error association не показывает устойчивой положительной связи и не контролирует class/date confounding.


## OOF join denominator correction

The OOF join now uses a left join so all SVC_RBF prediction rows remain in the all-predictions error-rate denominator. The fields n_missing_sample_metrics and n_missing_shift_score distinguish missing sample rows from rows whose shift score is blank/NaN. error_rate_all_predictions uses every SVC_RBF row; error_rate_with_shift_score and Spearman use only matched rows with a finite sample_shift_score. Duplicate prediction keys and duplicate sample-shift IDs are rejected. A dataset with zero matched sample IDs raises an explicit error.
